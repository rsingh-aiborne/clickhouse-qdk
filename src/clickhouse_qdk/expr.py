"""Expression tree: values, columns, operators, function calls.

An expression compiles to SQL text plus a dict of parameters (``%(p1)s`` style).
Nothing here knows about tables, engines or transports.
"""
from __future__ import annotations

import datetime as _dt
import decimal
import enum
import json
import math
import re
import uuid
from typing import Any, Dict, List, NamedTuple, Optional, Sequence

from .errors import CompileError


# --------------------------------------------------------------------------- #
# Quoting & literal rendering
# --------------------------------------------------------------------------- #

def quote_ident(name: str) -> str:
    if not isinstance(name, str) or not name:
        raise CompileError(f"invalid identifier: {name!r}")
    return '"' + name.replace("\\", "\\\\").replace('"', '\\"') + '"'


def quote_str(value: str) -> str:
    return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"


class Json:
    """Wrap a Python object so it renders as a JSON string literal."""

    def __init__(self, value: Any):
        self.value = value


def render_literal(v: Any) -> str:
    """Render a Python value as a ClickHouse literal. Unknown types raise."""
    if v is None:
        return "NULL"
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, enum.Enum):
        return render_literal(v.value)
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if math.isnan(v):
            return "nan"
        if math.isinf(v):
            return "inf" if v > 0 else "-inf"
        return repr(v)
    if isinstance(v, decimal.Decimal):
        if not v.is_finite():
            raise CompileError(f"non-finite Decimal: {v}")
        return str(v)
    if isinstance(v, str):
        return quote_str(v)
    if isinstance(v, (bytes, bytearray)):
        return f"unhex('{bytes(v).hex()}')"
    if isinstance(v, _dt.datetime):
        if v.tzinfo is not None:
            v = v.astimezone(_dt.timezone.utc).replace(tzinfo=None)
        text = v.strftime("%Y-%m-%d %H:%M:%S")
        if v.microsecond:
            text += f".{v.microsecond:06d}"
        return quote_str(text)
    if isinstance(v, _dt.date):
        return quote_str(v.strftime("%Y-%m-%d"))
    if isinstance(v, uuid.UUID):
        return quote_str(str(v))
    if isinstance(v, Json):
        return quote_str(json.dumps(v.value, separators=(",", ":"), default=str))
    if isinstance(v, list):
        return "[" + ", ".join(render_literal(i) for i in v) + "]"
    if isinstance(v, tuple):
        return "(" + ", ".join(render_literal(i) for i in v) + ")"
    if isinstance(v, dict):
        return "map(" + ", ".join(f"{render_literal(k)}, {render_literal(x)}" for k, x in v.items()) + ")"
    raise CompileError(f"cannot render value of type {type(v).__name__} as a ClickHouse literal")


_PARAM_RE = re.compile(r"%\((\w+)\)s")


def render_sql(sql: str, params: Optional[Dict[str, Any]]) -> str:
    """Substitute ``%(name)s`` placeholders. Single pass: inserted text is never re-scanned."""
    if not params:
        return sql
    return _PARAM_RE.sub(lambda m: render_literal(params[m.group(1)]) if m.group(1) in params else m.group(0), sql)


class Compiled(NamedTuple):
    sql: str
    params: Dict[str, Any]


class Ctx:
    """Compile context. ``inline`` renders values directly; ``qualify`` prefixes columns with their table."""

    def __init__(self, inline: bool = False, qualify: bool = True):
        self.params: Dict[str, Any] = {}
        self.inline = inline
        self.qualify = qualify
        self._n = 0

    def param(self, value: Any) -> str:
        if self.inline:
            return render_literal(value)
        self._n += 1
        name = f"p{self._n}"
        self.params[name] = value
        return f"%({name})s"


# --------------------------------------------------------------------------- #
# Base classes
# --------------------------------------------------------------------------- #

class Statement:
    """Anything that compiles to a full SQL statement."""

    def _sql(self, ctx: Ctx) -> str:  # pragma: no cover - abstract
        raise NotImplementedError

    def compile(self) -> Compiled:
        ctx = Ctx()
        sql = self._sql(ctx)
        return Compiled(sql, ctx.params)

    def to_sql(self) -> str:
        return self._sql(Ctx(inline=True))

    def __str__(self) -> str:
        return self.to_sql()


class Queryable(Statement):
    """Marker for SELECT-like statements (Select, SetQuery) usable as subqueries."""


class Expr:
    """A SQL expression. Python operators build new expressions."""

    __hash__ = object.__hash__

    def _sql(self, ctx: Ctx) -> str:  # pragma: no cover - abstract
        raise NotImplementedError

    def _bare(self, ctx: Ctx) -> str:
        """Render without outer parentheses (used for top-level WHERE/ON conditions)."""
        return self._sql(ctx)

    def compile(self) -> Compiled:
        ctx = Ctx()
        return Compiled(self._sql(ctx), ctx.params)

    def to_sql(self) -> str:
        return self._sql(Ctx(inline=True))

    def __str__(self) -> str:
        return self.to_sql()

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.to_sql()}>"

    def __bool__(self) -> bool:
        raise TypeError("SQL expressions have no truth value; use & | ~ instead of and/or/not")

    # comparison ---------------------------------------------------------
    def __eq__(self, other):  # type: ignore[override]
        if other is None:
            return Postfix(self, "IS NULL")
        return Binary(self, "=", wrap(other))

    def __ne__(self, other):  # type: ignore[override]
        if other is None:
            return Postfix(self, "IS NOT NULL")
        return Binary(self, "!=", wrap(other))

    def __lt__(self, other):
        return Binary(self, "<", wrap(other))

    def __le__(self, other):
        return Binary(self, "<=", wrap(other))

    def __gt__(self, other):
        return Binary(self, ">", wrap(other))

    def __ge__(self, other):
        return Binary(self, ">=", wrap(other))

    # logic & arithmetic -------------------------------------------------
    def __and__(self, other):
        return Binary(self, "AND", wrap(other))

    def __rand__(self, other):
        return Binary(wrap(other), "AND", self)

    def __or__(self, other):
        return Binary(self, "OR", wrap(other))

    def __ror__(self, other):
        return Binary(wrap(other), "OR", self)

    def __invert__(self):
        return Prefix("NOT", self)

    def __neg__(self):
        return Prefix("-", self)

    def __add__(self, other):
        return Binary(self, "+", wrap(other))

    def __radd__(self, other):
        return Binary(wrap(other), "+", self)

    def __sub__(self, other):
        return Binary(self, "-", wrap(other))

    def __rsub__(self, other):
        return Binary(wrap(other), "-", self)

    def __mul__(self, other):
        return Binary(self, "*", wrap(other))

    def __rmul__(self, other):
        return Binary(wrap(other), "*", self)

    def __truediv__(self, other):
        return Binary(self, "/", wrap(other))

    def __rtruediv__(self, other):
        return Binary(wrap(other), "/", self)

    def __mod__(self, other):
        return Binary(self, "%", wrap(other))

    # fluent helpers -----------------------------------------------------
    def alias(self, name: str) -> "Alias":
        return Alias(self, name)

    label = alias

    def asc(self, nulls: Optional[str] = None) -> "Order":
        return Order(self, False, nulls)

    def desc(self, nulls: Optional[str] = None) -> "Order":
        return Order(self, True, nulls)

    def in_(self, values) -> "Expr":
        if isinstance(values, (list, tuple, set, frozenset)):
            if not values:
                return Raw("0")  # x IN () is always false
            return Binary(self, "IN", TupleExpr([wrap(v) for v in values]), paren=False)
        return Binary(self, "IN", wrap(values), paren=False)

    def not_in(self, values) -> "Expr":
        if isinstance(values, (list, tuple, set, frozenset)):
            if not values:
                return Raw("1")
            return Binary(self, "NOT IN", TupleExpr([wrap(v) for v in values]), paren=False)
        return Binary(self, "NOT IN", wrap(values), paren=False)

    def between(self, low, high) -> "Expr":
        return Between(self, wrap(low), wrap(high))

    def like(self, pattern: str) -> "Expr":
        return Binary(self, "LIKE", wrap(pattern), paren=False)

    def not_like(self, pattern: str) -> "Expr":
        return Binary(self, "NOT LIKE", wrap(pattern), paren=False)

    def ilike(self, pattern: str) -> "Expr":
        return Binary(self, "ILIKE", wrap(pattern), paren=False)

    def not_ilike(self, pattern: str) -> "Expr":
        return Binary(self, "NOT ILIKE", wrap(pattern), paren=False)

    def is_null(self) -> "Expr":
        return Postfix(self, "IS NULL")

    def is_not_null(self) -> "Expr":
        return Postfix(self, "IS NOT NULL")

    def cast(self, type_: str) -> "Expr":
        return Cast(self, type_)

    def over(self, partition_by: Sequence[Any] = (), order_by: Sequence[Any] = (), frame: Optional[str] = None) -> "Expr":
        return Over(self, list(partition_by), list(order_by), frame)


# --------------------------------------------------------------------------- #
# Nodes
# --------------------------------------------------------------------------- #

class Raw(Expr):
    """Verbatim SQL. The caller is responsible for its safety."""

    def __init__(self, sql: str):
        self.sql = sql

    def _sql(self, ctx: Ctx) -> str:
        return self.sql


class Value(Expr):
    """A Python value, passed as a parameter."""

    def __init__(self, value: Any):
        self.value = value

    def _sql(self, ctx: Ctx) -> str:
        return ctx.param(self.value)


class ColumnRef(Expr):
    def __init__(self, name: str, table: Optional[str] = None, column: Any = None):
        self.name = name
        self.table = table
        self.column = column  # the tables.Column definition, when known

    def _sql(self, ctx: Ctx) -> str:
        if self.table and ctx.qualify:
            return f"{quote_ident(self.table)}.{quote_ident(self.name)}"
        return quote_ident(self.name)


class Alias(Expr):
    def __init__(self, expr: Expr, name: str):
        self.expr = expr
        self.name = name

    def _sql(self, ctx: Ctx) -> str:
        return f"{self.expr._sql(ctx)} AS {quote_ident(self.name)}"


class Binary(Expr):
    def __init__(self, left: Expr, op: str, right: Expr, paren: bool = True):
        self.left, self.op, self.right, self.paren = left, op, right, paren

    def _bare(self, ctx: Ctx) -> str:
        return f"{self.left._sql(ctx)} {self.op} {self.right._sql(ctx)}"

    def _sql(self, ctx: Ctx) -> str:
        text = self._bare(ctx)
        return f"({text})" if self.paren else text


class Prefix(Expr):
    def __init__(self, op: str, expr: Expr):
        self.op, self.expr = op, expr

    def _sql(self, ctx: Ctx) -> str:
        return f"{self.op} ({self.expr._bare(ctx)})"


class Postfix(Expr):
    def __init__(self, expr: Expr, op: str):
        self.expr, self.op = expr, op

    def _sql(self, ctx: Ctx) -> str:
        return f"{self.expr._sql(ctx)} {self.op}"


class Between(Expr):
    def __init__(self, expr: Expr, low: Expr, high: Expr):
        self.expr, self.low, self.high = expr, low, high

    def _sql(self, ctx: Ctx) -> str:
        return f"{self.expr._sql(ctx)} BETWEEN {self.low._sql(ctx)} AND {self.high._sql(ctx)}"


class Cast(Expr):
    def __init__(self, expr: Expr, type_: str):
        self.expr, self.type = expr, type_

    def _sql(self, ctx: Ctx) -> str:
        return f"CAST({self.expr._sql(ctx)} AS {self.type})"


class Call(Expr):
    def __init__(self, fn: str, args: Sequence[Expr], distinct: bool = False):
        self.fn, self.args, self.distinct = fn, list(args), distinct

    def _sql(self, ctx: Ctx) -> str:
        inner = ", ".join(a._sql(ctx) for a in self.args)
        return f"{self.fn}({'DISTINCT ' if self.distinct else ''}{inner})"

    def if_(self, cond: Any) -> "Call":
        """Aggregate combinator: ``fn.sum(x).if_(c)`` -> ``sumIf(x, c)``."""
        return Call(self.fn + "If", self.args + [wrap(cond)], self.distinct)


class TupleExpr(Expr):
    def __init__(self, items: Sequence[Expr]):
        self.items = list(items)

    def _sql(self, ctx: Ctx) -> str:
        return "(" + ", ".join(i._sql(ctx) for i in self.items) + ")"


class ArrayExpr(Expr):
    def __init__(self, items: Sequence[Expr]):
        self.items = list(items)

    def _sql(self, ctx: Ctx) -> str:
        return "[" + ", ".join(i._sql(ctx) for i in self.items) + "]"


class SubqueryExpr(Expr):
    def __init__(self, query: Queryable):
        self.query = query

    def _sql(self, ctx: Ctx) -> str:
        return f"({self.query._sql(ctx)})"


class Order(Expr):
    def __init__(self, expr: Expr, desc: bool = False, nulls: Optional[str] = None):
        if nulls not in (None, "FIRST", "LAST"):
            raise CompileError("nulls must be 'FIRST' or 'LAST'")
        self.expr, self.desc, self.nulls = expr, desc, nulls

    def _sql(self, ctx: Ctx) -> str:
        text = f"{self.expr._sql(ctx)} {'DESC' if self.desc else 'ASC'}"
        return f"{text} NULLS {self.nulls}" if self.nulls else text


class Over(Expr):
    def __init__(self, expr: Expr, partition_by: List[Any], order_by: List[Any], frame: Optional[str]):
        self.expr, self.partition_by, self.order_by, self.frame = expr, partition_by, order_by, frame

    def _sql(self, ctx: Ctx) -> str:
        parts = []
        if self.partition_by:
            parts.append("PARTITION BY " + ", ".join(as_expr(e)._sql(ctx) for e in self.partition_by))
        if self.order_by:
            parts.append("ORDER BY " + ", ".join(as_expr(e)._sql(ctx) for e in self.order_by))
        if self.frame:
            parts.append(self.frame)
        return f"{self.expr._sql(ctx)} OVER ({' '.join(parts)})"


# --------------------------------------------------------------------------- #
# Coercion helpers
# --------------------------------------------------------------------------- #

def wrap(x: Any) -> Expr:
    """Turn a Python value into an expression. Strings are *values* here."""
    if isinstance(x, Expr):
        return x
    if isinstance(x, Queryable):
        return SubqueryExpr(x)
    if isinstance(x, tuple):
        return TupleExpr([wrap(i) for i in x])
    if isinstance(x, list):
        return ArrayExpr([wrap(i) for i in x])
    return Value(x)


def as_expr(x: Any) -> Expr:
    """Like ``wrap`` but strings are *identifiers* (used in select/group_by/order_by)."""
    if isinstance(x, str):
        return Raw("*") if x == "*" else ident(x)
    return wrap(x)


def ident(name: str) -> Expr:
    """A (possibly dotted) column identifier: ``ident('t.col')``."""
    return Raw(".".join(quote_ident(p) for p in name.split(".")))


def col(name: str, table: Optional[str] = None) -> ColumnRef:
    return ColumnRef(name, table)


def raw(sql: str) -> Raw:
    return Raw(sql)


def lit(value: Any) -> Expr:
    """Force a Python value to be treated as a value (even a str)."""
    return Value(value)


def join_conditions(conds: Sequence[Expr], ctx: Ctx) -> str:
    """AND-join conditions, keeping the output free of redundant parentheses."""
    conds = [c for c in conds if c is not None]
    if len(conds) == 1:
        return conds[0]._bare(ctx)
    out = []
    for c in conds:
        if isinstance(c, Binary) and c.op not in ("OR", "XOR"):
            out.append(c._bare(ctx))
        else:
            out.append(c._sql(ctx))
    return " AND ".join(out)
