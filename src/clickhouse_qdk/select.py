"""SELECT / INSERT / UPDATE / DELETE builders. Builders are immutable: every method returns a copy."""
from __future__ import annotations

import copy
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

from .errors import CompileError
from .expr import (Alias, ColumnRef, Ctx, Expr, Queryable, Raw, Statement, as_expr, join_conditions,
                   quote_ident, render_literal, wrap)
from .tables import ColumnNamespace, Table, TableRef


def _int(n: Any, what: str) -> int:
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise CompileError(f"{what} must be a non-negative int, got {n!r}")
    return n


def _setting(v: Any) -> str:
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, (int, float)):
        return str(v)
    return render_literal(str(v))


def _settings_sql(settings: Dict[str, Any]) -> str:
    return "SETTINGS " + ", ".join(f"{k} = {_setting(v)}" for k, v in settings.items())


def _name_sql(target: Any) -> str:
    """Quoted table name without alias (for INSERT/UPDATE/DELETE/DDL)."""
    if isinstance(target, str):
        return ".".join(quote_ident(p) for p in target.split("."))
    if hasattr(target, "_name_sql"):
        return target._name_sql()
    raise CompileError(f"not a table: {target!r}")


class NamedTable:
    """A table given as a plain string."""

    def __init__(self, name: str):
        self.name = name
        self.c = ColumnNamespace(factory=lambda n: ColumnRef(n, name.split(".")[-1]))

    def _from_sql(self, ctx: Ctx) -> str:
        return _name_sql(self.name)


def _source(t: Any) -> Any:
    if isinstance(t, str):
        return NamedTable(t)
    if hasattr(t, "_from_sql"):
        return t
    raise CompileError(f"cannot use {t!r} in FROM/JOIN (expected Table, table(), CTE, subquery or str)")


class JoinSpec(NamedTuple):
    kind: str                     # INNER, LEFT, RIGHT, FULL, CROSS
    strictness: Optional[str]     # ANY, ALL, ASOF, SEMI, ANTI or None
    target: Any
    on: Optional[Expr]
    using: Optional[List[str]]


def _output_names(cols: Sequence[Expr]) -> List[str]:
    return [c.name for c in cols if isinstance(c, (Alias, ColumnRef))]


class CTE:
    """``sel.cte("name")``. Use it in from_/join; the WITH clause is added automatically."""

    def __init__(self, query: Queryable, name: str):
        self.query, self.name = query, name
        self.c = ColumnNamespace({n: ColumnRef(n, name) for n in query._names()})

    def _from_sql(self, ctx: Ctx) -> str:
        return quote_ident(self.name)


class Subquery:
    """``sel.subquery("alias")``: a derived table."""

    def __init__(self, query: Queryable, alias: str):
        self.query, self.alias = query, alias
        self.c = ColumnNamespace({n: ColumnRef(n, alias) for n in query._names()})

    def _from_sql(self, ctx: Ctx) -> str:
        return f"({self.query._sql(ctx)}) AS {quote_ident(self.alias)}"


class _Composable(Queryable):
    def cte(self, name: str) -> CTE:
        return CTE(self, name)

    def subquery(self, alias: str) -> Subquery:
        return Subquery(self, alias)

    def as_expr(self) -> Expr:
        return wrap(self)

    def _names(self) -> List[str]:  # pragma: no cover - abstract
        return []

    @property
    def names(self) -> List[str]:
        """Output column names, in order (alias, column name, or the expression's SQL)."""
        return self._names()


class Select(_Composable):
    def __init__(self, *columns: Any):
        self._cols: List[Expr] = [as_expr(c) for c in columns]
        self._distinct = False
        self._from: Any = None
        self._final = False
        self._sample: Optional[str] = None
        self._joins: List[Tuple[str, Optional[str], Any, Optional[Expr], Optional[List[str]]]] = []
        self._array_joins: List[Tuple[bool, List[Expr]]] = []
        self._prewhere: List[Expr] = []
        self._where: List[Expr] = []
        self._group: List[Expr] = []
        self._group_mod: Optional[str] = None
        self._having: List[Expr] = []
        self._order: List[Expr] = []
        self._limit: Optional[int] = None
        self._offset: Optional[int] = None
        self._limit_by: Optional[Tuple[int, List[Expr]]] = None
        self._ctes: List[CTE] = []
        self._settings: Dict[str, Any] = {}
        self._comment: Optional[str] = None

    # ---- copy-on-write -------------------------------------------------
    def _clone(self) -> "Select":
        new = copy.copy(self)
        for k, v in vars(new).items():
            if isinstance(v, (list, dict)):
                setattr(new, k, type(v)(v))
        return new

    def _add_cte(self, cte: CTE) -> None:
        for inner in getattr(cte.query, "_ctes", []):  # hoist nested CTEs first
            self._add_cte(inner)
        if cte.name not in [c.name for c in self._ctes]:
            self._ctes.append(cte)

    # ---- introspection (read-only views, for policies/linters/tooling) --
    @property
    def source(self) -> Any:
        """The FROM target (Table class, TableRef, CTE, Subquery, NamedTable) or None."""
        return self._from

    @property
    def joins(self) -> List["JoinSpec"]:
        return [JoinSpec(*j) for j in self._joins]

    @property
    def table_attached(self) -> Dict[str, Any]:
        """Legacy view of the query's FROM and JOIN targets.

        ``source`` and ``joins`` are the preferred introspection API. This
        compatibility view keeps applications that use the older builder's
        ``table_attached[\"table\"]`` / ``[\"joined_tables\"]`` contract working.
        """
        return {"table": self._from, "joined_tables": [join[2] for join in self._joins]}

    @property
    def ctes(self) -> List[CTE]:
        return list(self._ctes)

    @property
    def conditions(self) -> List[Expr]:
        """WHERE conditions (AND-combined)."""
        return list(self._where)

    def sources(self) -> List[Any]:
        """FROM target followed by every JOIN target."""
        return ([self._from] if self._from is not None else []) + [j[2] for j in self._joins]

    def map_sources(self, fn: Any) -> "Select":
        """Return a copy where every FROM/JOIN target ``t`` is replaced by ``fn(t)``.

        The building block for row-level policies: wrap a table in a filtered subquery, swap a table
        for a CTE, redirect to a staging table... CTEs introduced by ``fn`` join the WITH clause and
        CTEs no longer referenced are dropped from it.
        """
        new = self._clone()
        replaced = []
        if new._from is not None:
            target = fn(new._from)
            if target is not new._from:
                replaced.append(new._from)
                new._from = _source(target)
        joins = []
        for kind, strict, target, on, using in new._joins:
            mapped = fn(target)
            if mapped is not target:
                replaced.append(target)
                target = _source(mapped)
            joins.append((kind, strict, target, on, using))
        new._joins = joins
        if replaced:
            still_used = {id(t) for t in new.sources()}
            new._ctes = [c for c in new._ctes if not any(c is r for r in replaced) or id(c) in still_used]
            for t in new.sources():
                if isinstance(t, CTE):
                    new._add_cte(t)
        return new

    # ---- clauses -------------------------------------------------------
    def select(self, *columns: Any) -> "Select":
        new = self._clone()
        new._cols += [as_expr(c) for c in columns]
        return new

    def clear_columns(self) -> "Select":
        new = self._clone()
        new._cols = []
        return new

    def distinct(self) -> "Select":
        new = self._clone()
        new._distinct = True
        return new

    def from_(self, source: Any) -> "Select":
        new = self._clone()
        new._from = _source(source)
        if isinstance(source, CTE):
            new._add_cte(source)
        return new

    def final(self) -> "Select":
        new = self._clone()
        new._final = True
        return new

    def sample(self, ratio: Any) -> "Select":
        new = self._clone()
        new._sample = str(ratio)
        return new

    def join(self, target: Any, on: Any = None, using: Optional[Sequence[str]] = None,
             kind: str = "INNER", strictness: Optional[str] = None) -> "Select":
        kind = kind.upper()
        if kind != "CROSS" and on is None and not using:
            raise CompileError("join needs `on=` or `using=` (except CROSS)")
        new = self._clone()
        new._joins.append((kind, strictness.upper() if strictness else None, _source(target),
                           wrap(on) if on is not None else None, list(using) if using else None))
        if isinstance(target, CTE):
            new._add_cte(target)
        return new

    def inner_join(self, target: Any, on: Any = None, using: Optional[Sequence[str]] = None, **kw: Any) -> "Select":
        return self.join(target, on, using, kind="INNER", **kw)

    def left_join(self, target: Any, on: Any = None, using: Optional[Sequence[str]] = None, **kw: Any) -> "Select":
        return self.join(target, on, using, kind="LEFT", **kw)

    def right_join(self, target: Any, on: Any = None, using: Optional[Sequence[str]] = None, **kw: Any) -> "Select":
        return self.join(target, on, using, kind="RIGHT", **kw)

    def full_join(self, target: Any, on: Any = None, using: Optional[Sequence[str]] = None, **kw: Any) -> "Select":
        return self.join(target, on, using, kind="FULL", **kw)

    def cross_join(self, target: Any) -> "Select":
        return self.join(target, kind="CROSS")

    def array_join(self, *columns: Any, left: bool = False) -> "Select":
        new = self._clone()
        new._array_joins.append((left, [as_expr(c) for c in columns]))
        return new

    def prewhere(self, *conditions: Any) -> "Select":
        new = self._clone()
        new._prewhere += [wrap(c) for c in conditions if c is not None]
        return new

    def where(self, *conditions: Any) -> "Select":
        """AND-combines conditions. ``None`` entries are skipped, so optional filters stay one-liners."""
        new = self._clone()
        new._where += [wrap(c) for c in conditions if c is not None]
        return new

    def group_by(self, *columns: Any) -> "Select":
        new = self._clone()
        new._group += [as_expr(c) for c in columns]
        return new

    def with_rollup(self) -> "Select":
        new = self._clone()
        new._group_mod = "WITH ROLLUP"
        return new

    def with_cube(self) -> "Select":
        new = self._clone()
        new._group_mod = "WITH CUBE"
        return new

    def with_totals(self) -> "Select":
        new = self._clone()
        new._group_mod = "WITH TOTALS"
        return new

    def having(self, *conditions: Any) -> "Select":
        new = self._clone()
        new._having += [wrap(c) for c in conditions if c is not None]
        return new

    def order_by(self, *columns: Any) -> "Select":
        new = self._clone()
        new._order += [as_expr(c) for c in columns]
        return new

    def limit(self, n: int, offset: Optional[int] = None) -> "Select":
        new = self._clone()
        new._limit = _int(n, "limit")
        if offset is not None:
            new._offset = _int(offset, "offset")
        return new

    def offset(self, n: int) -> "Select":
        new = self._clone()
        new._offset = _int(n, "offset")
        return new

    def limit_by(self, n: int, *columns: Any) -> "Select":
        new = self._clone()
        new._limit_by = (_int(n, "limit_by"), [as_expr(c) for c in columns])
        return new

    def settings(self, **settings: Any) -> "Select":
        new = self._clone()
        new._settings.update(settings)
        return new

    def with_(self, *ctes: CTE) -> "Select":
        new = self._clone()
        for c in ctes:
            new._add_cte(c)
        return new

    def comment(self, text: str) -> "Select":
        new = self._clone()
        new._comment = text
        return new

    def union_all(self, *others: Queryable) -> "SetQuery":
        return SetQuery([self, *others], "UNION ALL")

    def union_distinct(self, *others: Queryable) -> "SetQuery":
        return SetQuery([self, *others], "UNION DISTINCT")

    def count(self) -> "Select":
        """``SELECT count() FROM ... WHERE ...`` keeping FROM/JOIN/WHERE and dropping the rest."""
        from .functions import fn

        new = self._clone()
        new._cols, new._distinct = [fn.count().alias("count")], False
        new._order, new._limit, new._offset, new._limit_by = [], None, None, None
        return new

    @property
    def c(self) -> ColumnNamespace:
        """Output columns by name (aliases and plain columns)."""
        return ColumnNamespace({c.name: c for c in self._cols if isinstance(c, (Alias, ColumnRef))})

    def _names(self) -> List[str]:
        return _output_names(self._cols)

    # ---- compile -------------------------------------------------------
    def _sql(self, ctx: Ctx, with_ctes: bool = True) -> str:
        parts: List[str] = []
        if self._comment:
            parts.append("/* " + self._comment.replace("*/", "* /") + " */")
        if with_ctes and self._ctes:
            parts.append("WITH " + ", ".join(
                f"{quote_ident(c.name)} AS ({_sql_no_with(c.query, ctx)})" for c in self._ctes))
        items = self._cols
        if not items and hasattr(self._from, "_select_all_columns"):
            items = list(self._from._select_all_columns())  # the table decides what an empty SELECT means
        cols = ", ".join(c._sql(ctx) for c in items) or "*"
        parts.append(f"SELECT {'DISTINCT ' if self._distinct else ''}{cols}")
        if self._from is not None:
            parts.append("FROM " + self._from._from_sql(ctx) + (" FINAL" if self._final else ""))
            if self._sample:
                parts.append(f"SAMPLE {self._sample}")
        for kind, strict, target, on, using in self._joins:
            head = f"{kind} {strict} JOIN" if strict else f"{kind} JOIN"
            text = f"{head} {target._from_sql(ctx)}"
            if on is not None:
                text += f" ON {on._bare(ctx)}"
            elif using:
                text += " USING (" + ", ".join(quote_ident(u) for u in using) + ")"
            parts.append(text)
        for left, exprs in self._array_joins:
            parts.append(f"{'LEFT ' if left else ''}ARRAY JOIN " + ", ".join(e._sql(ctx) for e in exprs))
        if self._prewhere:
            parts.append("PREWHERE " + join_conditions(self._prewhere, ctx))
        if self._where:
            parts.append("WHERE " + join_conditions(self._where, ctx))
        if self._group:
            parts.append("GROUP BY " + ", ".join(e._sql(ctx) for e in self._group)
                         + (f" {self._group_mod}" if self._group_mod else ""))
        if self._having:
            parts.append("HAVING " + join_conditions(self._having, ctx))
        if self._order:
            parts.append("ORDER BY " + ", ".join(_order_sql(e, ctx) for e in self._order))
        if self._limit_by:
            n, exprs = self._limit_by
            parts.append(f"LIMIT {n} BY " + ", ".join(e._sql(ctx) for e in exprs))
        if self._limit is not None:
            parts.append(f"LIMIT {self._limit}" + (f" OFFSET {self._offset}" if self._offset is not None else ""))
        elif self._offset is not None:
            raise CompileError("offset() requires limit()")
        if self._settings:
            parts.append(_settings_sql(self._settings))
        return "\n".join(parts)


def _order_sql(e: Expr, ctx: Ctx) -> str:
    from .expr import Order

    return e._sql(ctx) if isinstance(e, Order) else f"{e._sql(ctx)} ASC"


def _sql_no_with(q: Queryable, ctx: Ctx) -> str:
    return q._sql(ctx, with_ctes=False) if isinstance(q, Select) else q._sql(ctx)


class SetQuery(_Composable):
    def __init__(self, parts: Sequence[Queryable], op: str):
        self._parts, self._op = list(parts), op
        self._ctes: List[CTE] = []

    def _names(self) -> List[str]:
        return self._parts[0]._names()

    def _sql(self, ctx: Ctx, with_ctes: bool = True) -> str:
        return f"\n{self._op}\n".join(p._sql(ctx) for p in self._parts)


def select(*columns: Any) -> Select:
    return Select(*columns)


# --------------------------------------------------------------------------- #
# Writes
# --------------------------------------------------------------------------- #

class Insert(Statement):
    """``Insert(Table).values({...}, {...})`` or ``.from_select(sel)``.

    Fine for small batches. For bulk loads use ``Client.insert()``, which streams JSONEachRow.
    """

    def __init__(self, table: Any, columns: Optional[Sequence[str]] = None):
        self._table = table
        self._columns = list(columns) if columns else None
        self._rows: List[Any] = []
        self._select: Optional[Queryable] = None
        self._settings: Dict[str, Any] = {}

    def _clone(self) -> "Insert":
        new = copy.copy(self)
        new._rows, new._settings = list(self._rows), dict(self._settings)
        return new

    def columns(self, *names: str) -> "Insert":
        new = self._clone()
        new._columns = list(names)
        return new

    def values(self, *rows: Any) -> "Insert":
        new = self._clone()
        for r in rows:
            # a list of rows (dicts/tuples) is flattened; a list of scalars is a single positional row
            if isinstance(r, list) and r and isinstance(r[0], (dict, tuple, list)):
                new._rows.extend(r)
            else:
                new._rows.append(r)
        return new

    def from_select(self, query: Queryable) -> "Insert":
        new = self._clone()
        new._select = query
        return new

    def settings(self, **settings: Any) -> "Insert":
        new = self._clone()
        new._settings.update(settings)
        return new

    def _resolve_columns(self) -> List[str]:
        spec = getattr(self._table, "__table__", None)
        if self._columns:
            cols = list(self._columns)
        elif self._rows and isinstance(self._rows[0], dict):
            cols = list(self._rows[0].keys())
        elif spec is not None:
            cols = spec.column_names
        else:
            raise CompileError("cannot infer columns; pass columns=... or dict rows")
        if spec is not None:
            by_attr = {a: c.name for a, c in spec.columns.items()}
            cols = [by_attr.get(c, c) for c in cols]
            unknown = [c for c in cols if c not in spec.column_names]
            if unknown:
                raise CompileError(f"unknown column(s) for {spec.name}: {', '.join(unknown)}")
        return cols

    def _sql(self, ctx: Ctx) -> str:
        cols = self._resolve_columns() if (self._rows or self._columns) else None
        head = f"INSERT INTO {_name_sql(self._table)}"
        if self._select is not None:
            if cols:
                head += " (" + ", ".join(quote_ident(c) for c in cols) + ")"
            sql = f"{head}\n{self._select._sql(ctx)}"
        else:
            if not self._rows:
                raise CompileError("INSERT has no rows; call .values(...) or .from_select(...)")
            spec = getattr(self._table, "__table__", None)
            attr_of = {c.name: a for a, c in spec.columns.items()} if spec else {}
            lines = []
            for row in self._rows:
                if isinstance(row, dict):
                    cells = []
                    for c in cols:
                        key = c if c in row else attr_of.get(c)
                        if key not in row:
                            raise CompileError(f"row is missing column {c!r}: {row!r}")
                        cells.append(wrap(row[key])._sql(ctx))
                else:
                    if len(row) != len(cols):
                        raise CompileError(f"row has {len(row)} values for {len(cols)} columns: {row!r}")
                    cells = [wrap(v)._sql(ctx) for v in row]
                lines.append("(" + ", ".join(cells) + ")")
            # SETTINGS must precede VALUES (after VALUES everything is data)
            settings = (" " + _settings_sql(self._settings)) if self._settings else ""
            return f"{head} (" + ", ".join(quote_ident(c) for c in cols) + f"){settings} VALUES\n" + ",\n".join(lines)
        if self._settings:
            sql += "\n" + _settings_sql(self._settings)
        return sql


class Update(Statement):
    """``ALTER TABLE t UPDATE a = 1 WHERE ...`` (a ClickHouse mutation: heavy, run it rarely)."""

    def __init__(self, table: Any):
        self._table = table
        self._set: List[Tuple[str, Expr]] = []
        self._where: List[Expr] = []
        self._all = False

    @property
    def table(self) -> Any:
        """The target table, as given."""
        return self._table

    def _clone(self) -> "Update":
        new = copy.copy(self)
        new._set, new._where = list(self._set), list(self._where)
        return new

    def set(self, _values: Optional[Dict[Any, Any]] = None, **assignments: Any) -> "Update":
        new = self._clone()
        for k, v in {**(_values or {}), **assignments}.items():
            name = k.name if isinstance(k, ColumnRef) else str(k)
            new._set.append((name, wrap(v)))
        return new

    def where(self, *conditions: Any) -> "Update":
        new = self._clone()
        new._where += [wrap(c) for c in conditions if c is not None]
        return new

    def all_rows(self) -> "Update":
        new = self._clone()
        new._all = True
        return new

    def _sql(self, ctx: Ctx) -> str:
        if not self._set:
            raise CompileError("UPDATE has nothing to set")
        if not self._where and not self._all:
            raise CompileError("UPDATE without WHERE refused; call .all_rows() if you really mean it")
        sets = ", ".join(f"{quote_ident(n)} = {v._sql(ctx)}" for n, v in self._set)
        cond = join_conditions(self._where, ctx) if self._where else "1"
        return f"ALTER TABLE {_name_sql(self._table)} UPDATE {sets} WHERE {cond}"


class Delete(Statement):
    """``ALTER TABLE t DELETE WHERE ...`` or, with ``lightweight=True``, ``DELETE FROM t WHERE ...``."""

    def __init__(self, table: Any, lightweight: bool = False):
        self._table, self._lightweight = table, lightweight
        self._where: List[Expr] = []
        self._all = False

    @property
    def table(self) -> Any:
        """The target table, as given."""
        return self._table

    def _clone(self) -> "Delete":
        new = copy.copy(self)
        new._where = list(self._where)
        return new

    def where(self, *conditions: Any) -> "Delete":
        new = self._clone()
        new._where += [wrap(c) for c in conditions if c is not None]
        return new

    def all_rows(self) -> "Delete":
        new = self._clone()
        new._all = True
        return new

    def _sql(self, ctx: Ctx) -> str:
        if not self._where and not self._all:
            raise CompileError("DELETE without WHERE refused; call .all_rows() if you really mean it")
        cond = join_conditions(self._where, ctx) if self._where else "1"
        name = _name_sql(self._table)
        return f"DELETE FROM {name} WHERE {cond}" if self._lightweight else f"ALTER TABLE {name} DELETE WHERE {cond}"


def insert(table: Any, columns: Optional[Sequence[str]] = None) -> Insert:
    return Insert(table, columns)


def update(table: Any) -> Update:
    return Update(table)


def delete(table: Any, lightweight: bool = False) -> Delete:
    return Delete(table, lightweight)
