"""``jfn``: helpers for ClickHouse's JSON functions and the JSON column type.

    from clickhouse_qdk import jfn
    jfn.string(Event.payload, "user", "name")          # JSONExtractString(payload, 'user', 'name')
    jfn.int(Event.payload, "items", -1, "qty")          # negative index = from the end, 1-based otherwise
    jfn.extract(Event.payload, "tags", type="Array(String)")
    jfn.has(Event.payload, "a") ; jfn.length(Event.payload, "items") ; jfn.type(Event.payload, "a")
    jfn.value(Event.payload, "$.user.name")             # JSON_VALUE (SQL/JSON path)
    jfn.sub(Event.doc, "user.name", type="String")      # "doc"."user"."name".:String   (JSON *column type*)

``path`` items are plain Python values: ``str`` = object key, ``int`` = array index. Pass ``ci=True`` for the
CaseInsensitive variants where ClickHouse has them. Anything not wrapped here is still one call away:
``fn.JSONExtractLeafPathsAndValues(col)``.
"""
from __future__ import annotations

from typing import Any, List, Optional

from .errors import CompileError
from .expr import Call, Ctx, Expr, quote_ident, wrap


def _call(name: str, json: Any, path: tuple, ci: bool = False, *extra: Any) -> Call:
    return Call(name + ("CaseInsensitive" if ci else ""), [wrap(json), *[wrap(p) for p in path], *[wrap(e) for e in extra]])


class SubColumn(Expr):
    """``json_col.a.b`` / ``json_col.a.b.:Type`` access on a ClickHouse ``JSON`` column."""

    def __init__(self, expr: Expr, path: str, type_: Optional[str] = None):
        parts = [p for p in path.split(".") if p]
        if not parts:
            raise CompileError("empty JSON sub-column path")
        self.expr, self.parts, self.type = expr, parts, type_

    def _sql(self, ctx: Ctx) -> str:
        text = self.expr._sql(ctx) + "." + ".".join(quote_ident(p) for p in self.parts)
        return f"{text}.:{self.type}" if self.type else text


class _JsonFunctions:
    # ---- extraction ---------------------------------------------------
    def extract(self, json: Any, *path: Any, type: str, ci: bool = False) -> Call:
        """``JSONExtract(json, path..., 'Type')``: any ClickHouse type, e.g. ``"Array(UInt32)"``."""
        return _call("JSONExtract", json, path, ci, type)

    def string(self, json: Any, *path: Any, ci: bool = False) -> Call:
        return _call("JSONExtractString", json, path, ci)

    def int(self, json: Any, *path: Any, ci: bool = False) -> Call:
        return _call("JSONExtractInt", json, path, ci)

    def uint(self, json: Any, *path: Any, ci: bool = False) -> Call:
        return _call("JSONExtractUInt", json, path, ci)

    def float(self, json: Any, *path: Any, ci: bool = False) -> Call:
        return _call("JSONExtractFloat", json, path, ci)

    def bool(self, json: Any, *path: Any, ci: bool = False) -> Call:
        return _call("JSONExtractBool", json, path, ci)

    def raw(self, json: Any, *path: Any, ci: bool = False) -> Call:
        """The sub-document as unparsed JSON text."""
        return _call("JSONExtractRaw", json, path, ci)

    def array_raw(self, json: Any, *path: Any, ci: bool = False) -> Call:
        return _call("JSONExtractArrayRaw", json, path, ci)

    def keys(self, json: Any, *path: Any, ci: bool = False) -> Call:
        return _call("JSONExtractKeys", json, path, ci)

    def keys_and_values(self, json: Any, *path: Any, type: str, ci: bool = False) -> Call:
        return _call("JSONExtractKeysAndValues", json, path, ci, type)

    def leaf_paths_and_values(self, json: Any) -> Call:
        """Every leaf as (path, value). Takes JSON *text*; for a ``JSON`` column use ``all_paths``/``all_values``."""
        return Call("JSONExtractLeafPathsAndValues", [wrap(json)])

    def keys_and_values_raw(self, json: Any, *path: Any, ci: bool = False) -> Call:
        return _call("JSONExtractKeysAndValuesRaw", json, path, ci)

    # ---- inspection ---------------------------------------------------
    def has(self, json: Any, *path: Any) -> Call:
        return _call("JSONHas", json, path)

    def length(self, json: Any, *path: Any) -> Call:
        return _call("JSONLength", json, path)

    def type(self, json: Any, *path: Any) -> Call:
        return _call("JSONType", json, path)

    def key(self, json: Any, *path: Any) -> Call:
        """Key name at a 1-based index: ``jfn.key(doc, 2)``."""
        return _call("JSONKey", json, path)

    def array_length(self, json: Any) -> Call:
        return Call("JSONArrayLength", [wrap(json)])

    def is_valid(self, json: Any) -> Call:
        return Call("isValidJSON", [wrap(json)])

    # ---- SQL/JSON (path syntax: '$.a.b[0]') ---------------------------
    def value(self, json: Any, path: str) -> Call:
        """``JSON_VALUE``: scalar at a JSONPath."""
        return Call("JSON_VALUE", [wrap(json), wrap(path)])

    def query(self, json: Any, path: str) -> Call:
        """``JSON_QUERY``: sub-document at a JSONPath (as JSON text)."""
        return Call("JSON_QUERY", [wrap(json), wrap(path)])

    def exists(self, json: Any, path: str) -> Call:
        return Call("JSON_EXISTS", [wrap(json), wrap(path)])

    # ---- fast, no-nesting variants (flat documents only) ----------------
    def simple_has(self, json: Any, field: str) -> Call:
        return Call("simpleJSONHas", [wrap(json), wrap(field)])

    def simple_string(self, json: Any, field: str) -> Call:
        return Call("simpleJSONExtractString", [wrap(json), wrap(field)])

    def simple_int(self, json: Any, field: str) -> Call:
        return Call("simpleJSONExtractInt", [wrap(json), wrap(field)])

    def simple_uint(self, json: Any, field: str) -> Call:
        return Call("simpleJSONExtractUInt", [wrap(json), wrap(field)])

    def simple_float(self, json: Any, field: str) -> Call:
        return Call("simpleJSONExtractFloat", [wrap(json), wrap(field)])

    def simple_bool(self, json: Any, field: str) -> Call:
        return Call("simpleJSONExtractBool", [wrap(json), wrap(field)])

    def simple_raw(self, json: Any, field: str) -> Call:
        return Call("simpleJSONExtractRaw", [wrap(json), wrap(field)])

    # ---- building / transforming ----------------------------------------
    def to_string(self, value: Any) -> Call:
        """``toJSONString(x)``: any value (map, tuple, array...) as JSON text."""
        return Call("toJSONString", [wrap(value)])

    def merge_patch(self, *docs: Any) -> Call:
        """Merge JSON documents, later ones winning. Observed on ClickHouse 26.x: a ``null`` in a later
        document stays as ``null`` in the result instead of deleting the key (unlike RFC 7396)."""
        return Call("JSONMergePatch", [wrap(d) for d in docs])

    def remove(self, json: Any, *paths: str) -> Call:
        return Call("JSON_REMOVE", [wrap(json), *[wrap(p) for p in paths]])

    def pretty(self, json: Any) -> Call:
        return Call("prettyPrintJSON", [wrap(json)])

    # ---- JSON *column type* ---------------------------------------------
    def sub(self, json_col: Any, path: str, type: Optional[str] = None) -> SubColumn:
        """Sub-column of a ``JSON`` column. ``type`` adds the ``.:Type`` read cast."""
        return SubColumn(wrap(json_col), path, type)

    def all_paths(self, json_col: Any) -> Call:
        return Call("JSONAllPaths", [wrap(json_col)])

    def all_paths_with_types(self, json_col: Any) -> Call:
        return Call("JSONAllPathsWithTypes", [wrap(json_col)])

    def all_values(self, json_col: Any) -> Call:
        return Call("JSONAllValues", [wrap(json_col)])

    def dynamic_paths(self, json_col: Any) -> Call:
        return Call("JSONDynamicPaths", [wrap(json_col)])

    def distinct_paths(self, json_col: Any) -> Call:
        """Aggregate: every distinct path present across rows."""
        return Call("distinctJSONPaths", [wrap(json_col)])

    def distinct_paths_and_types(self, json_col: Any) -> Call:
        return Call("distinctJSONPathsAndTypes", [wrap(json_col)])


jfn = _JsonFunctions()
