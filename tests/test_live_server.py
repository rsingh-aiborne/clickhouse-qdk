"""Live-server tests, parametrised over HTTP and gRPC. Enable with env vars, e.g.

    QDK_TEST_HTTP_URL=http://default:@127.0.0.1:8123/default QDK_TEST_GRPC_URL=grpc://default:@127.0.0.1:9100/default pytest

Each missing/unreachable URL skips its own cases.
"""
import datetime as dt
import os
import uuid

import pytest

from clickhouse_qdk import (Client, ClickHouseError, Column, MergeTree, Table, TransportError, fn, select, types as t)

URLS = {"http": os.environ.get("QDK_TEST_HTTP_URL"), "grpc": os.environ.get("QDK_TEST_GRPC_URL")}


@pytest.fixture(params=["http", "grpc"])
def client(request):
    url = URLS[request.param]
    if not url:
        pytest.skip(f"QDK_TEST_{request.param.upper()}_URL not set")
    if request.param == "grpc":
        pytest.importorskip("grpc")
    c = Client.from_url(url)
    if not c.ping():
        pytest.skip(f"{request.param} server not reachable")
    yield c
    c.close()


def test_roundtrip_types_and_bulk_insert(client):
    name = "qdk_live_" + uuid.uuid4().hex[:8]

    class Row(Table, name=name, engine=MergeTree(), order_by=["id"]):
        id = Column(t.UInt64)
        label = Column(t.String, nullable=True)
        ts = Column(t.DateTime)
        day = Column(t.Date)
        tags = Column(t.Array(t.String))
        big = Column(t.UInt64)

    client.execute(Row.create_sql())
    try:
        now = dt.datetime(2024, 5, 6, 7, 8, 9)
        rows = [{"id": i, "label": None if i % 2 else f"it's {i}", "ts": now, "day": now.date(),
                 "tags": ["a", "b'c"], "big": 2**63 + i} for i in range(5)]
        assert client.insert(Row, rows, chunk_size=2) == 5
        res = client.execute(Row.select().order_by(Row.id))
        assert len(res) == 5
        first = res.dicts()[0]
        assert first == {"id": 0, "label": "it's 0", "ts": now, "day": now.date(), "tags": ["a", "b'c"], "big": 2**63}
        assert res.dicts()[1]["label"] is None
        assert client.scalar(select(fn.count()).from_(Row)) == 5
        client.execute(Row.insert({"id": 9, "label": "x", "ts": now, "day": now.date(), "tags": [], "big": 1}))
        assert client.scalar(select(fn.count()).from_(Row)) == 6
    finally:
        client.execute(f'DROP TABLE IF EXISTS "{name}"')


def test_server_errors_are_typed(client):
    with pytest.raises(ClickHouseError) as ei:
        client.execute("SELEC 1")
    assert ei.value.code == 62
    with pytest.raises(ClickHouseError) as ei:
        client.execute("SELECT * FROM qdk_no_such_table")
    assert ei.value.code == 60


def test_params_and_hook(client):
    seen = []
    client.on_query(seen.append)
    assert client.scalar("SELECT %(s)s", {"s": "a'\\b"}) == "a'\\b"
    assert seen and seen[0].ok and seen[0].rows == 1


def test_unreachable_is_transport_error():
    url = URLS["grpc"] or ""
    if not url:
        pytest.skip("grpc url not set")
    c = Client.from_url("grpc://127.0.0.1:1/default", retries=0)
    c.transport.timeout = 2
    with pytest.raises(TransportError):
        c.execute("SELECT 1")
