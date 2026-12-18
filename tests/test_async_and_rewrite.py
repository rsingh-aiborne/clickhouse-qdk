"""AsyncClient (fake async transport) and Select introspection / map_sources."""
import asyncio
import json

import pytest

from clickhouse_qdk import (AsyncClient, ClickHouseError, Column, MergeTree, NamedTable, Select, Subquery, Table,
                            TransportError, render_sql, select, types as t)


class Events(Table, name="events", engine=MergeTree(), order_by=["id"]):
    id = Column(t.UInt64)
    org = Column(t.UInt32)


class Users(Table, name="users", engine=MergeTree(), order_by=["id"]):
    id = Column(t.UInt64)
    org = Column(t.UInt32)


class FakeAsync:
    def __init__(self, failures=()):
        self.sent, self.failures, self.closed = [], list(failures), False

    async def send(self, sql, settings, query_id=None):
        self.sent.append((sql, settings))
        if self.failures:
            raise self.failures.pop(0)
        return json.dumps({"meta": [{"name": "x", "type": "UInt8"}], "data": [[1]]}).encode()

    async def close(self):
        self.closed = True


def run(coro):
    return asyncio.run(coro)


def test_async_execute_scalar_insert_and_close():
    tr = FakeAsync()

    async def go():
        async with AsyncClient(tr) as c:
            assert await c.scalar(select("1")) == 1
            assert await c.insert(Events, [{"id": 1, "org": 2}]) == 1
            assert await c.ping()

    run(go())
    assert tr.closed
    assert tr.sent[0][0].endswith("FORMAT JSONCompact")
    assert tr.sent[1][0].startswith("INSERT INTO \"events\" (\"id\", \"org\") FORMAT JSONEachRow\n")


def test_async_retries_reads_not_writes():
    tr = FakeAsync([TransportError("boom"), ClickHouseError("busy", code=202)])
    events = []

    async def go():
        c = AsyncClient(tr, backoff=0)
        c.on_query(events.append)
        await c.execute("SELECT 1")
        with pytest.raises(TransportError):
            tr.failures.append(TransportError("x"))
            await c.execute("INSERT INTO t VALUES (1)")

    run(go())
    assert events[0].ok and events[0].attempts == 3
    assert not events[1].ok and events[1].attempts == 1


def test_introspection():
    q = select(Events.c.id).from_(Events).join(Users, on=Events.c.id == Users.c.id).where(Events.c.org == 1)
    assert q.source is Events
    assert q.sources() == [Events, Users]
    assert q.joins[0].kind == "INNER" and q.joins[0].target is Users
    assert q.table_attached == {"table": Events, "joined_tables": [Users]}
    q.table_attached["joined_tables"].clear()
    assert q.table_attached["joined_tables"] == [Users]
    assert len(q.conditions) == 1


def sql_of(q):
    c = q.compile()
    return " ".join(render_sql(c.sql, c.params).split())


def test_map_sources_wraps_tables_in_filtered_subqueries():
    def policy(target):
        if isinstance(target, type) and issubclass(target, Table):
            return select("*").from_(target).where(target.c.org == 7).subquery(target.__table__.name)
        return target

    q = select(Events.c.id).from_(Events).join(Users, on=Events.c.id == Users.c.id)
    sql = sql_of(q.map_sources(policy))
    assert 'FROM (SELECT * FROM "events" WHERE "events"."org" = 7) AS "events"' in sql
    assert 'JOIN (SELECT * FROM "users" WHERE "users"."org" = 7) AS "users"' in sql
    assert "SELECT * FROM" not in sql_of(q)


def test_map_sources_cte_and_string_targets():
    base = select(Events.c.id).from_(Events).cte("base")
    q = select("id").from_(base)
    swapped = q.map_sources(lambda t: select(Users.c.id).from_(Users).cte("swapped") if t is base else t)
    sql = sql_of(swapped)
    assert '"swapped" AS' in sql and '"base" AS' not in sql
    named = select("x").from_("db.tbl").map_sources(lambda t: "db.other" if isinstance(t, NamedTable) else t)
    assert 'FROM "db"."other"' in sql_of(named)
    unchanged = q.map_sources(lambda t: t)
    assert sql_of(unchanged) == sql_of(q)


def test_insert_values_settings_precede_values():
    sql = sql_of(Events.insert({"id": 1, "org": 2}).settings(async_insert=1))
    assert sql == 'INSERT INTO "events" ("id", "org") SETTINGS async_insert = 1 VALUES (1, 2)'


def test_empty_select_uses_table_hook_and_namespace_is_dict_like():
    class Wide(Table, name="wide", engine=MergeTree(), order_by=["id"]):
        id = Column(t.UInt64)

        @classmethod
        def _select_all_columns(cls):
            return list(cls.c)

    assert sql_of(Select().from_(Wide)) == 'SELECT "wide"."id" FROM "wide"'
    assert sql_of(Select().from_(Events)) == 'SELECT * FROM "events"'
    assert Events.c.get("org") is Events.c.org and Events.c.get("nope") is None
    assert dict(Events.c.items())["id"] is Events.c.id and list(Events.c.values()) == list(Events.c)


def test_output_names():
    from clickhouse_qdk import fn

    q = Select(Events.c.id, fn.count().alias("n")).from_(Events)
    assert q.names == ["id", "n"]
    assert q.union_all(q).names == ["id", "n"]


def test_update_and_delete_expose_their_table():
    from clickhouse_qdk import Delete, Update

    assert Delete(Events).table is Events and Update(Events).table is Events
