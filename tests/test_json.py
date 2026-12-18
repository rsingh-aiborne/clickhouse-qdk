import json as pyjson
import shutil
import subprocess

import pytest

from clickhouse_qdk import Column, CompileError, MergeTree, Table, col, fn, jfn, select, types as t


class Ev(Table, name="ev", engine=MergeTree(), order_by=["id"]):
    id = Column(t.UInt64)
    payload = Column(t.String)
    doc = Column(t.JSON)


def test_sql_shapes():
    assert jfn.string(Ev.payload, "user", "name").to_sql() == """JSONExtractString("ev"."payload", 'user', 'name')"""
    assert jfn.int(col("p"), "items", -1, "qty", ci=True).to_sql() == """JSONExtractIntCaseInsensitive("p", 'items', -1, 'qty')"""
    assert jfn.extract(col("p"), "tags", type="Array(String)").to_sql() == """JSONExtract("p", 'tags', 'Array(String)')"""
    assert jfn.value(col("p"), "$.a.b").to_sql() == """JSON_VALUE("p", '$.a.b')"""
    assert jfn.sub(Ev.doc, "user.name", type="String").to_sql() == '"ev"."doc"."user"."name".:String'
    assert jfn.sub(Ev.doc, "a").to_sql() == '"ev"."doc"."a"'
    with pytest.raises(CompileError):
        jfn.sub(Ev.doc, "")
    # composes with the rest of the library
    q = select(jfn.string(Ev.payload, "k").alias("k")).from_(Ev).where(jfn.has(Ev.payload, "k") == 1)
    assert 'WHERE JSONHas("ev"."payload", \'k\') = 1' in q.to_sql()


@pytest.mark.skipif(shutil.which("clickhouse-local") is None, reason="clickhouse-local not installed")
def test_every_helper_runs_on_a_real_engine():
    doc = '{"user":{"name":"bo","age":31,"tags":["a","b"],"ok":true,"score":1.5},"items":[{"qty":1},{"qty":7}]}'
    p = fn.toString(doc)  # a string value
    d = "CAST('{\"a\":{\"b\":5},\"c\":\"x\"}' AS JSON)"
    calls = {
        "string": jfn.string(doc, "user", "name"), "int": jfn.int(doc, "user", "age"),
        "uint": jfn.uint(doc, "items", 2, "qty"), "neg_idx": jfn.int(doc, "items", -1, "qty"),
        "float": jfn.float(doc, "user", "score"), "bool": jfn.bool(doc, "user", "ok"),
        "raw": jfn.raw(doc, "user", "tags"), "array_raw": jfn.array_raw(doc, "items"),
        "keys": jfn.keys(doc, "user"), "extract": jfn.extract(doc, "user", "tags", type="Array(String)"),
        "kv_raw": jfn.keys_and_values_raw(doc, "user"), "kv": jfn.keys_and_values('{"a":1,"b":2}', type="Int64"),
        "ci": jfn.string(doc, "USER", "NAME", ci=True),
        "has": jfn.has(doc, "user", "name"), "length": jfn.length(doc, "items"), "type": jfn.type(doc, "user", "age"),
        "key": jfn.key(doc, 1), "is_valid": jfn.is_valid(doc), "array_length": jfn.array_length('[1,2,3]'),
        "value": jfn.value(doc, "$.user.name"), "query": jfn.query(doc, "$.items[0]"), "exists": jfn.exists(doc, "$.user.age"),
        "s_has": jfn.simple_has('{"a":1,"b":"x"}', "a"), "s_str": jfn.simple_string('{"a":1,"b":"x"}', "b"),
        "s_int": jfn.simple_int('{"a":1,"b":"x"}', "a"), "s_uint": jfn.simple_uint('{"a":1}', "a"),
        "s_float": jfn.simple_float('{"a":1.5}', "a"), "s_bool": jfn.simple_bool('{"a":true}', "a"),
        "s_raw": jfn.simple_raw('{"a":[1]}', "a"),
        "leaf": jfn.leaf_paths_and_values('{"a":{"b":1}}'), "to_string": jfn.to_string({"k": 1}), "merge": jfn.merge_patch('{"a":1,"b":2}', '{"b":null,"c":3}'),
        "remove": jfn.remove('{"a":1,"b":2}', "$.a"), "pretty": jfn.pretty('{"a":1}'),
    }
    cols = [e.alias(k) for k, e in calls.items()]
    out = _run(select(*cols).to_sql() + " FORMAT JSONEachRow")
    row = pyjson.loads(out.splitlines()[0])
    assert row["string"] == "bo" and row["int"] == 31 and row["uint"] == 7 and row["neg_idx"] == 7
    assert row["float"] == 1.5 and row["bool"] == 1 and row["raw"] == '["a","b"]'
    assert row["keys"] == ["name", "age", "tags", "ok", "score"] and row["extract"] == ["a", "b"]
    assert row["ci"] == "bo" and row["has"] == 1 and row["length"] == 2 and row["type"] == "Int64"
    assert row["key"] == "user" and row["is_valid"] == 1 and row["array_length"] == 3
    assert row["value"] == "bo" and row["exists"] == 1 and row["s_has"] == 1 and row["s_str"] == "x"
    assert row["s_int"] == 1 and row["s_float"] == 1.5 and row["s_raw"] == "[1]"
    assert row["to_string"] == '{"k":1}' and pyjson.loads(row["merge"]) == {"a": 1, "b": None, "c": 3}  # nulls are kept (documented)
    assert row["leaf"] == [{"path": "a.b", "value": "1"}]
    assert pyjson.loads(row["remove"]) == {"b": 2}


@pytest.mark.skipif(shutil.which("clickhouse-local") is None, reason="clickhouse-local not installed")
def test_json_column_type_helpers_on_a_real_engine():
    setup = (f'{Ev.create_sql()};\n'
             'INSERT INTO "ev" (id, payload, doc) VALUES (1, \'{}\', \'{"user":{"name":"bo"},"n":5}\'), '
             '(2, \'{}\', \'{"user":{"name":"al"},"m":1}\');\n')
    q = select(Ev.id, jfn.sub(Ev.doc, "user.name", type="String").alias("name"),
               jfn.sub(Ev.doc, "n", type="Int64").alias("n")).from_(Ev).order_by(Ev.id)
    paths = select(jfn.distinct_paths(Ev.doc).alias("p"), fn.count().alias("c")).from_(Ev)
    per_row = select(jfn.all_paths(Ev.doc).alias("p"), jfn.dynamic_paths(Ev.doc).alias("d"),
                     jfn.all_paths_with_types(Ev.doc).alias("pt"), jfn.all_values(Ev.doc).alias("v")).from_(Ev).order_by(Ev.id).limit(1)
    types_q = select(jfn.distinct_paths_and_types(Ev.doc).alias("dt")).from_(Ev)
    out = _run(setup + q.to_sql() + " FORMAT JSONEachRow;\n" + paths.to_sql() + " FORMAT JSONEachRow;\n"
               + per_row.to_sql() + " FORMAT JSONEachRow;\n" + types_q.to_sql() + " FORMAT JSONEachRow;")
    lines = [pyjson.loads(x) for x in out.splitlines()]
    assert lines[0] == {"id": 1, "name": "bo", "n": 5} and lines[1] == {"id": 2, "name": "al", "n": None}  # absent path reads as NULL
    assert sorted(lines[2]["p"]) == ["m", "n", "user.name"] and lines[2]["c"] == 2
    assert "user.name" in lines[3]["p"] and lines[3]["v"] and lines[3]["pt"] is not None
    assert lines[4]["dt"]


def _run(script: str) -> str:
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        proc = subprocess.run(["clickhouse-local", "--path", d, "--multiquery"], input=script, capture_output=True,
                              text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout
