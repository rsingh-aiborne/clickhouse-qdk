import datetime as dt
import json

import pytest

from clickhouse_qdk import (Client, Column, CompileError, ClickHouseError, CreateMaterializedView, Delete, Index,
                            Insert, MergeTree, ReplacingMergeTree, Replicated, ResultTooLarge, Schema, Select,
                            Table, TransportError, Update, col, fn, raw, select, table, types as t)
from clickhouse_qdk.transport import parse_server_error

schema = Schema()


class User(Table, schema=schema, name="users", engine=ReplacingMergeTree("updated_at"),
           order_by=["id"], partition_by=["toYYYYMM(created_at)"],
           indexes=[Index("idx_email", "email", "bloom_filter(0.01)", 4)], settings={"index_granularity": 4096},
           tenant_column="org_id"):
    id = Column(t.UInt64)
    org_id = Column(t.UInt32)
    email = Column(t.String, low_cardinality=True, comment="it's mail")
    nickname = Column(t.String, nullable=True)
    created_at = Column(t.DateTime, default=fn.now())
    updated_at = Column(t.DateTime, default=fn.now(), codec="Delta, ZSTD(1)")


class Event(Table, schema=schema, name="events", engine=MergeTree(), order_by=["user_id", "ts"]):
    user_id = Column(t.UInt64)
    ts = Column(t.DateTime)
    kind = Column(t.String)


# ------------------------------------------------------------------ select
def test_select_basic_and_params():
    q = (User.select(User.id, User.email).where(User.org_id == 7, User.email.like("%@x.com"))
         .order_by(User.id.desc()).limit(10, offset=5))
    sql, params = q.compile()
    assert sql == ('SELECT "users"."id", "users"."email"\nFROM "users"\n'
                   'WHERE "users"."org_id" = %(p1)s AND "users"."email" LIKE %(p2)s\n'
                   'ORDER BY "users"."id" DESC\nLIMIT 10 OFFSET 5')
    assert params == {"p1": 7, "p2": "%@x.com"}


def test_where_none_skipped_and_or_grouping():
    q = select("a").from_("t").where(None, (col("x") == 1) | (col("y") == 2), col("z") > 3)
    assert q.to_sql() == "SELECT \"a\"\nFROM \"t\"\nWHERE ((\"x\" = 1) OR (\"y\" = 2)) AND \"z\" > 3"


def test_immutability():
    base = select("a").from_("t")
    base.where(col("a") == 1)
    assert "WHERE" not in base.to_sql()


def test_none_comparison_and_in():
    q = select("a").from_("t").where(col("a") == None, col("b") != None, col("c").in_([1, 2]), col("d").in_([]))  # noqa: E711
    assert "\"a\" IS NULL AND \"b\" IS NOT NULL AND \"c\" IN (1, 2) AND 0" in q.to_sql()


def test_truthiness_guard():
    with pytest.raises(TypeError):
        bool(col("a") == 1)
    with pytest.raises(TypeError):
        (col("a") > 1) and (col("a") < 5)


def test_aggregates_if_combinator_and_alias():
    q = (Event.select(fn.count().alias("n"), fn.sum(Event.user_id).if_(Event.kind == "click").alias("clicks"),
                      fn.count(Event.user_id, distinct=True).alias("u"))
         .group_by(fn.toStartOfDay(Event.ts)).having(fn.count() > 1))
    sql = q.to_sql()
    assert 'count() AS "n"' in sql
    assert 'sumIf("events"."user_id", ("events"."kind" = \'click\')) AS "clicks"' in sql
    assert 'count(DISTINCT "events"."user_id")' in sql
    assert 'GROUP BY toStartOfDay("events"."ts")' in sql and sql.endswith("HAVING count() > 1")


def test_fn_underscore_and_raw():
    assert fn.if_(col("a") > 1, 1, 0).to_sql() == 'if(("a" > 1), 1, 0)'
    assert fn("weird-name", 1).to_sql() == "weird-name(1)"
    assert select(raw("1 + 1")).to_sql() == "SELECT 1 + 1"


def test_joins_alias_and_cte_hoisting():
    u2 = User.alias("u2")
    inner = Event.select(Event.user_id, fn.count().alias("n")).group_by(Event.user_id).cte("per_user")
    q = (User.select(User.id, inner.c.n).left_join(inner, on=inner.c.user_id == User.id)
         .inner_join(u2, on=u2.id == User.id))
    sql = q.to_sql()
    assert sql.startswith('WITH "per_user" AS (SELECT "events"."user_id"')
    assert 'LEFT JOIN "per_user" ON "per_user"."user_id" = "users"."id"' in sql
    assert 'INNER JOIN "users" AS "u2" ON "u2"."id" = "users"."id"' in sql


def test_join_strictness_and_requires_on():
    q = select("a").from_("t").left_join("s", using=["id"], strictness="any")
    assert 'LEFT ANY JOIN "s" USING ("id")' in q.to_sql()
    with pytest.raises(CompileError):
        select("a").from_("t").join("s")


def test_subquery_and_in_subquery():
    sub = Event.select(Event.user_id).where(Event.kind == "buy")
    q = User.select(User.id).where(User.id.in_(sub))
    assert 'IN (SELECT "events"."user_id"' in q.to_sql()
    d = sub.subquery("d")
    assert select(d.c.user_id).from_(d).to_sql().startswith('SELECT "d"."user_id"\nFROM (SELECT')


def test_union_all_final_prewhere_settings_limit_by():
    a = select("x").from_("a")
    b = select("x").from_("b")
    assert a.union_all(b).to_sql() == 'SELECT "x"\nFROM "a"\nUNION ALL\nSELECT "x"\nFROM "b"'
    q = (select("x").from_("a").final().prewhere(col("p") == 1).limit_by(2, "x").limit(5).settings(max_threads=4))
    assert q.to_sql() == ('SELECT "x"\nFROM "a" FINAL\nPREWHERE "p" = 1\nLIMIT 2 BY "x"\nLIMIT 5\nSETTINGS max_threads = 4')


def test_window_between_cast_arith():
    e = fn.row_number().over(partition_by=["g"], order_by=[col("t").desc()])
    assert e.to_sql() == 'row_number() OVER (PARTITION BY "g" ORDER BY "t" DESC)'
    assert (col("a") + 1).between(1, 2).to_sql() == '("a" + 1) BETWEEN 1 AND 2'
    assert col("a").cast("UInt8").to_sql() == 'CAST("a" AS UInt8)'


def test_count_helper_drops_order_limit():
    q = User.select(User.id).where(User.org_id == 1).order_by(User.id).limit(5).count()
    assert "ORDER BY" not in q.to_sql() and "LIMIT" not in q.to_sql() and 'count() AS "count"' in q.to_sql()


def test_injection_is_escaped():
    q = select("a").from_("t").where(col("n") == "x' OR 1=1 --\\")
    assert q.to_sql().endswith("""WHERE "n" = 'x\\' OR 1=1 --\\\\'""")
    with pytest.raises(CompileError):
        select("a").from_("t").limit("1; DROP TABLE t")  # type: ignore[arg-type]


def test_literals():
    q = select(fn.f(dt.datetime(2024, 1, 2, 3, 4, 5, 123), dt.date(2024, 1, 2), [1, "a"], (1, 2), {"k": 1}, None, True))
    assert q.to_sql() == "SELECT f('2024-01-02 03:04:05.000123', '2024-01-02', [1, 'a'], (1, 2), map('k', 1), NULL, 1)"
    with pytest.raises(CompileError):
        select(fn.f(object())).to_sql()


# ------------------------------------------------------------------ writes
def test_insert_values_dict_and_validation():
    s = Insert(User).values({"id": 1, "org_id": 2, "email": "a", "nickname": None, "created_at": dt.datetime(2024, 1, 1),
                             "updated_at": fn.now()})
    sql = s.to_sql()
    assert sql.startswith('INSERT INTO "users" ("id", "org_id", "email", "nickname", "created_at", "updated_at") VALUES\n(1, 2, \'a\', NULL')
    assert sql.endswith("now())")
    with pytest.raises(CompileError):
        User.insert({"id": 1, "nope": 2}).to_sql()
    with pytest.raises(CompileError):
        User.insert({"id": 1}).columns("id", "org_id").to_sql()


def test_insert_from_select():
    s = Insert("dst", ["a"]).from_select(select("a").from_("src").where(col("a") > 1))
    assert s.to_sql() == 'INSERT INTO "dst" ("a")\nSELECT "a"\nFROM "src"\nWHERE "a" > 1'


def test_update_delete_require_where():
    assert (Update(User).set(email="b").where(User.id == 1).to_sql()
            == 'ALTER TABLE "users" UPDATE "email" = \'b\' WHERE "users"."id" = 1')
    with pytest.raises(CompileError):
        Update(User).set(email="b").to_sql()
    assert Delete(User).where(User.id == 1).to_sql() == 'ALTER TABLE "users" DELETE WHERE "users"."id" = 1'
    assert Delete(User, lightweight=True).where(User.id == 1).to_sql() == 'DELETE FROM "users" WHERE "users"."id" = 1'
    with pytest.raises(CompileError):
        Delete(User).to_sql()
    assert "WHERE 1" in Delete(User).all_rows().to_sql()


# ------------------------------------------------------------------ DDL / tables
def test_create_table_full():
    sql = User.create_sql()
    assert sql.startswith('CREATE TABLE IF NOT EXISTS "users" (')
    assert '"email" LowCardinality(String) COMMENT \'it\\\'s mail\'' in sql
    assert '"nickname" Nullable(String)' in sql
    assert '"updated_at" DateTime DEFAULT now() CODEC(Delta, ZSTD(1))' in sql
    assert 'INDEX "idx_email" email TYPE bloom_filter(0.01) GRANULARITY 4' in sql
    assert ") ENGINE = ReplacingMergeTree(updated_at)\nPARTITION BY (toYYYYMM(created_at))\nORDER BY (id)\nSETTINGS index_granularity = 4096" in sql


def test_mergetree_without_order_by_gets_tuple():
    class Bare(Table, engine=MergeTree()):
        a = Column(t.UInt8)

    assert "ORDER BY tuple()" in Bare.create_sql()


def test_missing_engine_is_an_error():
    class NoEngine(Table):
        a = Column(t.UInt8)

    with pytest.raises(CompileError):
        NoEngine.create_sql()


def test_variant_and_inheritance_and_meta():
    staging = User.variant("_staging", engine=MergeTree())
    assert staging.__table__.name == "users_staging"
    assert "ENGINE = MergeTree()" in staging.create_sql()
    assert staging.id.table == "users_staging" and User.id.table == "users"
    assert staging not in list(schema)  # variants are never auto-registered
    assert User.__table__.meta == {"tenant_column": "org_id"}  # your own tags survive, unused by the library

    class Base(Table, abstract=True, engine=MergeTree(), order_by=["id"]):
        id = Column(t.UInt64)

    class Child(Base):
        x = Column(t.String)

    assert list(Child.__table__.columns) == ["id", "x"] and "ORDER BY (id)" in Child.create_sql()


def test_reserved_and_duplicate_column_names():
    with pytest.raises(CompileError):
        class Bad(Table, engine=MergeTree()):
            select = Column(t.String)
    with pytest.raises(CompileError):
        class Dup(Table, engine=MergeTree()):
            a = Column(t.String, name="same")
            b = Column(t.String, name="same")

    class Ok(Table, engine=MergeTree()):
        select_ = Column(t.String, name="select")

    assert Ok.select_.name == "select"


def test_replicated_engine_and_types():
    e = Replicated(ReplacingMergeTree("v"), path="/ch/{shard}/t")
    assert e.render() == "ReplicatedReplacingMergeTree('/ch/{shard}/t', '{replica}', v)"
    assert t.DateTime64(3, "UTC") == "DateTime64(3, 'UTC')" and t.Enum8({"a": 1}) == "Enum8('a' = 1)"
    with pytest.raises(CompileError):
        Column("Array(String")


def test_materialized_view_and_adhoc_table():
    ev = table("events")
    mv = CreateMaterializedView("daily", select(fn.toDate(ev.c.ts).alias("d"), fn.count().alias("n")).from_(ev)
                                .group_by("d"), to="daily_target")
    assert mv.to_sql().startswith('CREATE MATERIALIZED VIEW IF NOT EXISTS "daily" TO "daily_target" AS\nSELECT toDate("events"."ts") AS "d"')


def test_schema_ddl_order_and_duplicates():
    names = [s.split('"')[1] for s in schema.ddl()]
    assert names == ["users", "events"]
    with pytest.raises(Exception):
        schema.register(User)


# ------------------------------------------------------------------ client
class FakeTransport:
    def __init__(self, *responses):
        self.responses, self.calls = list(responses), []

    def send(self, sql, settings, query_id=None):
        self.calls.append((sql, settings))
        r = self.responses.pop(0)
        if isinstance(r, BaseException):
            raise r
        return r

    def close(self):
        pass


def _json(meta, data):
    return json.dumps({"meta": [{"name": n, "type": ty} for n, ty in meta], "data": data, "rows": len(data)}).encode()


def test_client_read_parses_types_and_appends_format():
    ft = FakeTransport(_json([("d", "Date"), ("ts", "Nullable(DateTime64(9))"), ("n", "UInt64")],
                             [["2024-01-02", "2024-01-02 03:04:05.123456789", 5], [None, None, 6]]))
    c = Client(ft)
    r = c.execute(User.select(User.id).where(User.id == 1))
    assert ft.calls[0][0].endswith("\nFORMAT JSONCompact")
    assert r.rows[0] == (dt.date(2024, 1, 2), dt.datetime(2024, 1, 2, 3, 4, 5, 123456), 5)
    assert r.rows[1][0] is None and r.dicts()[0]["n"] == 5 and r.column("n") == [5, 6]


def test_client_params_in_raw_sql_and_scalar():
    ft = FakeTransport(_json([("c", "UInt64")], [[3]]))
    assert Client(ft).scalar("SELECT count() FROM t WHERE a = %(a)s AND b IN %(b)s", {"a": "x'y", "b": (1, 2)}) == 3
    assert "a = 'x\\'y' AND b IN (1, 2)" in ft.calls[0][0]


def test_client_retries_reads_not_writes_and_never_toolarge():
    ok = _json([("x", "UInt8")], [[1]])
    ft = FakeTransport(TransportError("boom"), ClickHouseError("busy", 202), ok)
    c = Client(ft, backoff=0, max_backoff=0)
    assert c.scalar("SELECT 1") == 1 and len(ft.calls) == 3

    ft = FakeTransport(TransportError("boom"), b"")
    with pytest.raises(TransportError):
        Client(ft, backoff=0).execute("INSERT INTO t VALUES (1)")
    assert len(ft.calls) == 1

    ft = FakeTransport(ResultTooLarge("big", 396), b"")
    with pytest.raises(ResultTooLarge):
        Client(ft, backoff=0).execute("SELECT 1")
    assert len(ft.calls) == 1

    ft = FakeTransport(ClickHouseError("syntax", 62), b"")
    with pytest.raises(ClickHouseError):
        Client(ft, backoff=0).execute("SELEC 1")
    assert len(ft.calls) == 1  # syntax errors are not retried


def test_client_hook_receives_events_and_broken_hook_is_isolated():
    ft = FakeTransport(_json([("x", "UInt8")], [[1]]), ClickHouseError("nope", 60))
    c = Client(ft)
    events = []
    c.on_query(events.append)
    c.on_query(lambda e: 1 / 0)
    c.execute("SELECT 1")
    with pytest.raises(ClickHouseError):
        c.execute("SELECT 2")
    assert [e.ok for e in events] == [True, False] and events[0].rows == 1 and isinstance(events[1].error, ClickHouseError)


def test_bulk_insert_json_each_row():
    ft = FakeTransport(b"", b"")
    c = Client(ft)
    n = c.insert(Event, [{"user_id": 1, "ts": dt.datetime(2024, 1, 1), "kind": "a"},
                         {"user_id": 2, "ts": dt.datetime(2024, 1, 2), "kind": "b"}], chunk_size=1)
    assert n == 2 and len(ft.calls) == 2
    sql, settings = ft.calls[0]
    assert sql.startswith('INSERT INTO "events" ("user_id", "ts", "kind") FORMAT JSONEachRow\n')
    assert json.loads(sql.split("\n", 1)[1]) == {"user_id": 1, "ts": "2024-01-01 00:00:00", "kind": "a"}
    assert settings["date_time_input_format"] == "best_effort"
    with pytest.raises(CompileError):
        c.insert(Event, [{"user_id": 1, "bogus": 2}])


def test_error_parsing():
    e = parse_server_error(b"Code: 62. DB::Exception: Syntax error (SYNTAX_ERROR)", None, "q")
    assert type(e) is ClickHouseError and e.code == 62
    e = parse_server_error(b"Code: 396. DB::Exception: Limit for rows (TOO_MANY_ROWS_OR_BYTES)", None, None)
    assert isinstance(e, ResultTooLarge)


def test_schema_plan_creates_missing_and_adds_columns():
    class FakeClient:
        def __init__(self):
            self.ran = []

        def scalar(self, q, *a, **k):
            return "db"

        def execute(self, q, *a, **k):
            if isinstance(q, Select):
                return [("db", "users", n) for n in ("id", "org_id", "email")]  # users lacks 3 columns, events missing
            self.ran.append(q)

    fc = FakeClient()
    stmts = schema.migrate(fc)
    assert stmts[0].startswith('ALTER TABLE "users" ADD COLUMN IF NOT EXISTS "nickname" Nullable(String), ADD COLUMN')
    assert stmts[1].startswith('CREATE TABLE IF NOT EXISTS "events"')
    assert fc.ran == stmts
    assert schema.migrate(fc, dry_run=True) == stmts and fc.ran == stmts
