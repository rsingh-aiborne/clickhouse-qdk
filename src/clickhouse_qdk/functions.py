"""``fn``: call any ClickHouse function by its real name.

    fn.toStartOfDay(col)      -> toStartOfDay("col")
    fn.sum(x).if_(cond)       -> sumIf(x, cond)
    fn.if_(c, 1, 0)           -> if(c, 1, 0)        (trailing underscore is stripped)
    fn.count()                -> count()
    fn.count(x, distinct=True)-> count(DISTINCT x)

Python values become parameters; use ``col()`` / ``raw()`` for identifiers and raw SQL.
There is deliberately no hand-maintained list of wrappers: ClickHouse adds functions faster
than any wrapper can follow, and the real names are what the ClickHouse docs use.
"""
from __future__ import annotations

from typing import Any

from .expr import Call, wrap


class _Fn:
    def __getattr__(self, name: str):
        if name.startswith("__"):
            raise AttributeError(name)
        sql_name = name[:-1] if name.endswith("_") else name

        def build(*args: Any, distinct: bool = False) -> Call:
            return Call(sql_name, [wrap(a) for a in args], distinct=distinct)

        build.__name__ = sql_name
        return build

    def __call__(self, name: str, *args: Any, distinct: bool = False) -> Call:
        """``fn("my-odd-name", ...)`` for names that are not valid Python identifiers."""
        return Call(name, [wrap(a) for a in args], distinct=distinct)


fn = _Fn()
