"""DDL statements. Each is a small Statement; ``Client.execute`` accepts them directly."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from .engines import render_engine
from .errors import CompileError
from .expr import Ctx, Expr, Queryable, Statement, quote_ident, quote_str, wrap
from .select import _name_sql, _settings_sql


def _on_cluster(cluster: Optional[str]) -> str:
    return f" ON CLUSTER {quote_ident(cluster)}" if cluster else ""


def _expr_list(items: Any) -> str:
    """Render ORDER BY / PARTITION BY / PRIMARY KEY items. Strings are verbatim SQL expressions."""
    if items is None:
        return ""
    if isinstance(items, (str, Expr)):
        items = [items]
    out = []
    for i in items:
        out.append(i if isinstance(i, str) else i._sql(Ctx(inline=True, qualify=False)))
    return "(" + ", ".join(out) + ")"


class CreateTable(Statement):
    """Build CREATE TABLE from a Table class (or its spec). Options override the spec."""

    def __init__(self, table: Any, *, if_not_exists: bool = True, or_replace: bool = False,
                 cluster: Optional[str] = None, **overrides: Any):
        self.table = table
        self.spec = getattr(table, "__table__", None)
        if self.spec is None:
            raise CompileError("CreateTable expects a Table subclass")
        self.if_not_exists, self.or_replace = if_not_exists, or_replace
        self.cluster = cluster
        self.overrides = overrides

    def _opt(self, key: str) -> Any:
        return self.overrides[key] if key in self.overrides else getattr(self.spec, key)

    def _sql(self, ctx: Ctx) -> str:
        spec = self.spec
        engine = self._opt("engine")
        if engine is None:
            raise CompileError(f"table {spec.name!r} has no engine; pass engine=... in the class definition")
        engine_sql = render_engine(engine)
        verb = "CREATE OR REPLACE TABLE" if self.or_replace else "CREATE TABLE"
        if self.if_not_exists and not self.or_replace:
            verb += " IF NOT EXISTS"
        lines = [c.ddl() for c in spec.columns.values()]
        lines += [i.ddl() for i in (self._opt("indexes") or [])]
        lines += [p.ddl() for p in (self._opt("projections") or [])]
        sql = f"{verb} {self.table._name_sql()}{_on_cluster(self.cluster or self._opt('cluster'))} (\n  " \
              + ",\n  ".join(lines) + f"\n) ENGINE = {engine_sql}"
        order_by, primary_key = self._opt("order_by"), self._opt("primary_key")
        if self._opt("partition_by"):
            sql += f"\nPARTITION BY {_expr_list(self._opt('partition_by'))}"
        if primary_key:
            sql += f"\nPRIMARY KEY {_expr_list(primary_key)}"
        if order_by:
            sql += f"\nORDER BY {_expr_list(order_by)}"
        elif engine_sql.split("(")[0].endswith("MergeTree") and not primary_key:
            sql += "\nORDER BY tuple()"
        if self._opt("sample_by"):
            sql += f"\nSAMPLE BY {self._opt('sample_by')}"
        if self._opt("ttl"):
            sql += f"\nTTL {self._opt('ttl')}"
        if self._opt("settings"):
            sql += "\n" + _settings_sql(self._opt("settings"))
        if self._opt("comment"):
            sql += f"\nCOMMENT {quote_str(self._opt('comment'))}"
        return sql


class DropTable(Statement):
    def __init__(self, table: Any, *, if_exists: bool = True, sync: bool = False, cluster: Optional[str] = None):
        self.table, self.if_exists, self.sync, self.cluster = table, if_exists, sync, cluster

    def _sql(self, ctx: Ctx) -> str:
        return (f"DROP TABLE {'IF EXISTS ' if self.if_exists else ''}{_name_sql(self.table)}"
                f"{_on_cluster(self.cluster)}{' SYNC' if self.sync else ''}")


class TruncateTable(Statement):
    def __init__(self, table: Any, *, if_exists: bool = True, cluster: Optional[str] = None):
        self.table, self.if_exists, self.cluster = table, if_exists, cluster

    def _sql(self, ctx: Ctx) -> str:
        return f"TRUNCATE TABLE {'IF EXISTS ' if self.if_exists else ''}{_name_sql(self.table)}{_on_cluster(self.cluster)}"


class RenameTable(Statement):
    def __init__(self, old: Any, new: Any, cluster: Optional[str] = None):
        self.old, self.new, self.cluster = old, new, cluster

    def _sql(self, ctx: Ctx) -> str:
        return f"RENAME TABLE {_name_sql(self.old)} TO {_name_sql(self.new)}{_on_cluster(self.cluster)}"


class ExchangeTables(Statement):
    """Atomic swap of two tables (the building block for blue/green reloads)."""

    def __init__(self, a: Any, b: Any, cluster: Optional[str] = None):
        self.a, self.b, self.cluster = a, b, cluster

    def _sql(self, ctx: Ctx) -> str:
        return f"EXCHANGE TABLES {_name_sql(self.a)} AND {_name_sql(self.b)}{_on_cluster(self.cluster)}"


class CreateView(Statement):
    def __init__(self, name: Any, query: Queryable, *, if_not_exists: bool = True, or_replace: bool = False):
        self.name, self.query, self.if_not_exists, self.or_replace = name, query, if_not_exists, or_replace

    def _sql(self, ctx: Ctx) -> str:
        verb = "CREATE OR REPLACE VIEW" if self.or_replace else "CREATE VIEW" + (" IF NOT EXISTS" if self.if_not_exists else "")
        return f"{verb} {_name_sql(self.name)} AS\n{self.query._sql(ctx)}"


class CreateMaterializedView(Statement):
    """``CreateMaterializedView("mv", select, to="target")`` (or ``engine=`` for an inner table)."""

    def __init__(self, name: Any, query: Queryable, *, to: Any = None, engine: Any = None,
                 order_by: Any = None, populate: bool = False, if_not_exists: bool = True):
        if (to is None) == (engine is None):
            raise CompileError("pass exactly one of to= (target table) or engine= (inner table)")
        self.name, self.query, self.to, self.engine = name, query, to, engine
        self.order_by, self.populate, self.if_not_exists = order_by, populate, if_not_exists

    def _sql(self, ctx: Ctx) -> str:
        sql = f"CREATE MATERIALIZED VIEW {'IF NOT EXISTS ' if self.if_not_exists else ''}{_name_sql(self.name)}"
        if self.to is not None:
            sql += f" TO {_name_sql(self.to)}"
        else:
            sql += f" ENGINE = {render_engine(self.engine)}"
            if self.order_by:
                sql += f" ORDER BY {_expr_list(self.order_by)}"
            if self.populate:
                sql += " POPULATE"
        return sql + f" AS\n{self.query._sql(ctx)}"


class CreateDictionary(Statement):
    """Generic dictionary DDL. ``source`` is the verbatim body, e.g. ``"CLICKHOUSE(TABLE users)"``.

    Credentials are never invented here: put them in ``source`` yourself (or use a named collection).
    """

    def __init__(self, name: Any, columns: Sequence[str], primary_key: str, source: str,
                 layout: str = "FLAT()", lifetime: str = "MIN 300 MAX 600", *, or_replace: bool = False,
                 if_not_exists: bool = True):
        self.name, self.columns, self.primary_key = name, list(columns), primary_key
        self.source, self.layout, self.lifetime = source, layout, lifetime
        self.or_replace, self.if_not_exists = or_replace, if_not_exists

    def _sql(self, ctx: Ctx) -> str:
        verb = "CREATE OR REPLACE DICTIONARY" if self.or_replace else \
            "CREATE DICTIONARY" + (" IF NOT EXISTS" if self.if_not_exists else "")
        return (f"{verb} {_name_sql(self.name)} (\n  " + ",\n  ".join(self.columns) + f"\n)\n"
                f"PRIMARY KEY {self.primary_key}\nSOURCE({self.source})\nLAYOUT({self.layout})\nLIFETIME({self.lifetime})")


class AlterTable(Statement):
    """``AlterTable(T).add_column(Column(...))`` / ``.drop_column("x")`` / ``.modify_column(Column(...))``."""

    def __init__(self, table: Any, cluster: Optional[str] = None):
        self.table, self.cluster = table, cluster
        self._actions: List[str] = []

    def _with(self, action: str) -> "AlterTable":
        new = AlterTable(self.table, self.cluster)
        new._actions = self._actions + [action]
        return new

    def add_column(self, column: Any, *, if_not_exists: bool = True, after: Optional[str] = None) -> "AlterTable":
        text = f"ADD COLUMN {'IF NOT EXISTS ' if if_not_exists else ''}{column.ddl()}"
        return self._with(text + (f" AFTER {quote_ident(after)}" if after else ""))

    def drop_column(self, name: str, *, if_exists: bool = True) -> "AlterTable":
        return self._with(f"DROP COLUMN {'IF EXISTS ' if if_exists else ''}{quote_ident(name)}")

    def modify_column(self, column: Any) -> "AlterTable":
        return self._with(f"MODIFY COLUMN {column.ddl()}")

    def _sql(self, ctx: Ctx) -> str:
        if not self._actions:
            raise CompileError("ALTER TABLE has no actions")
        return f"ALTER TABLE {_name_sql(self.table)}{_on_cluster(self.cluster)} " + ", ".join(self._actions)
