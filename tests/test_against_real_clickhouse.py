"""Runs generated SQL through a real ClickHouse parser/engine using `clickhouse-local`.

Skipped automatically when the binary is not installed. Each test uses an isolated --path.
"""
import datetime as dt
import json
import shutil
import subprocess

import pytest

from clickhouse_qdk import (Column, CreateMaterializedView, Index, MergeTree, ReplacingMergeTree, Schema,
                            SummingMergeTree, Table, fn, select, types as t)

pytestmark = pytest.mark.skipif(shutil.which("clickhouse-local") is None, reason="clickhouse-local not installed")

schema = Schema()


class User(Table, schema=schema, name="users", engine=ReplacingMergeTree("updated_at"), order_by=["id"],
           partition_by=["toYYYYMM(created_at)"], indexes=[Index("idx_email", "email", "bloom_filter(0.01)", 4)],
           settings={"index_granularity": 4096}):
    id = Column(t.UInt64)
    email = Column(t.String, low_cardinality=True, comment="it's mail")
    nickname = Column(t.String, nullable=True)
    created_at = Column(t.DateTime, default=fn.now())
    updated_at = Column(t.DateTime, default=fn.now(), codec="Delta, ZSTD(1)")


class Event(Table, schema=schema, name="events", engine=MergeTree(), order_by=["user_id", "ts"]):
    user_id = Column(t.UInt64)
    ts = Column(t.DateTime)
    kind = Column(t.String)


class Daily(Table, schema=schema, name="daily", engine=SummingMergeTree("n"), order_by=["d"]):
    d = Column(t.Date)
    n = Column(t.UInt64)


schema.add(CreateMaterializedView(
    "daily_mv", select(fn.toDate(Event.ts).alias("d"), fn.count().alias("n")).from_(Event).group_by("d"), to="daily"))


def run(tmp_path, *statements):
    script = ";\n".join(s if isinstance(s, str) else s.to_sql() for s in statements) + ";"
    proc = subprocess.run(["clickhouse-local", "--path", str(tmp_path / "ch"), "--multiquery"],
                          input=script, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def query_json(tmp_path, setup, q):
    out = run(tmp_path, *setup, q.to_sql() + "\nFORMAT JSONCompact")
    return json.loads(out)["data"]


def test_schema_ddl_and_round_trip(tmp_path):
    setup = schema.ddl() + [
        User.insert({"id": 1, "email": "a@x.com", "nickname": None, "created_at": dt.datetime(2024, 1, 2),
                     "updated_at": fn.now()},
                    {"id": 2, "email": "o'b@x.com", "nickname": "bo", "created_at": dt.datetime(2024, 2, 2),
                     "updated_at": fn.now()}),
        Event.insert((1, dt.datetime(2024, 1, 2), "click"), (1, dt.datetime(2024, 1, 3), "buy"),
                     (2, dt.datetime(2024, 1, 3), "click")).columns("user_id", "ts", "kind"),
    ]
    per = (Event.select(Event.user_id, fn.count().alias("n"), fn.countIf(Event.kind == "buy").alias("buys"))
           .group_by(Event.user_id).cte("per_user"))
    u1 = User.alias("u1")
    q = (select(u1.id, u1.email, per.c.n, fn.sum(per.c.buys).over(partition_by=[u1.id]).alias("w")).from_(u1).final()
         .left_join(per, on=per.c.user_id == u1.id)
         .where(u1.email.ilike("%X.com"), u1.id.between(1, 5), u1.id.in_(Event.select(Event.user_id)))
         .order_by(u1.id.desc("LAST")).limit(10).settings(max_threads=2))
    rows = query_json(tmp_path, setup, q)
    assert sorted(r[:2] for r in rows) == [[1, "a@x.com"], [2, "o'b@x.com"]]  # quote escaping round-trips
    assert query_json(tmp_path, [], select(fn.sum(Event.user_id).if_(Event.kind == "click").alias("c")).from_(Event)) == [[3]]
    assert query_json(tmp_path, [], select(fn.sum(Daily.n)).from_(Daily)) == [[3]]  # materialized view populated
