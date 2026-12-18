"""Schema: an ordered, explicit collection of tables and extra DDL. This replaces global registries.

    schema = Schema()

    class User(Table, schema=schema, name="users", engine=MergeTree(), order_by=["id"]):
        id = Column(UInt64)

    schema.create_all(client)         # CREATE TABLE IF NOT EXISTS, in registration order
    schema.migrate(client)            # create missing tables, ADD missing columns (never drops/modifies)
    schema.migrate(client, dry_run=True)   # just return the statements

Order of registration is order of execution. Register source tables before views that read them.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from .ddl import AlterTable, DropTable
from .errors import QDKError
from .select import Select
from .tables import table as _table


class Schema:
    def __init__(self, name: str = "default"):
        self.name = name
        self._items: List[Tuple[str, Any]] = []  # ("table", cls) | ("sql", statement-or-str)
        self._hooks: List[Callable[[type], None]] = []

    # ---- registration -----------------------------------------------------
    def register(self, table: type) -> type:
        """Register a Table class (also usable as a decorator)."""
        spec = getattr(table, "__table__", None)
        if spec is None or spec.abstract:
            raise QDKError(f"{table!r} is not a concrete Table")
        if any(kind == "table" and t.__table__.name == spec.name and t.__table__.database == spec.database
               for kind, t in self._items):
            raise QDKError(f"table {spec.name!r} is already registered in schema {self.name!r}")
        self._items.append(("table", table))
        for hook in self._hooks:
            hook(table)
        return table

    def add(self, *statements: Any) -> "Schema":
        """Add idempotent extra DDL (views, dictionaries, ...). Executed on every create_all/migrate."""
        for s in statements:
            self._items.append(("sql", s))
        return self

    def on_register(self, hook: Callable[[type], None]) -> Callable[[type], None]:
        """Call ``hook(table_cls)`` for each table registered from now on (validation, tagging, ...)."""
        self._hooks.append(hook)
        return hook

    # ---- inspection ---------------------------------------------------------
    @property
    def tables(self) -> List[type]:
        return [t for kind, t in self._items if kind == "table"]

    def __iter__(self) -> Iterator[type]:
        return iter(self.tables)

    def __len__(self) -> int:
        return len(self.tables)

    def __getitem__(self, name: str) -> type:
        for t in self.tables:
            if t.__table__.name == name or t.__name__ == name:
                return t
        raise KeyError(name)

    def __contains__(self, name: str) -> bool:
        try:
            self[name]
            return True
        except KeyError:
            return False

    # ---- DDL ----------------------------------------------------------------
    @staticmethod
    def _sql(item: Any) -> str:
        return item if isinstance(item, str) else item.to_sql()

    def ddl(self) -> List[str]:
        out: List[str] = []
        for kind, item in self._items:
            out += item.ddl() if kind == "table" else [self._sql(item)]
        return out

    def create_all(self, client: Any) -> List[str]:
        statements = self.ddl()
        for sql in statements:
            client.execute(sql)
        return statements

    def drop_all(self, client: Any) -> List[str]:
        statements = [DropTable(t).to_sql() for t in reversed(self.tables)]
        for sql in statements:
            client.execute(sql)
        return statements

    # ---- migration ------------------------------------------------------------
    def _existing_columns(self, client: Any) -> Tuple[Dict[Tuple[str, str], List[str]], Optional[str]]:
        names = [t.__table__.name for t in self.tables]
        if not names:
            return {}, None
        current_db = client.scalar("SELECT currentDatabase()")
        cols = _table("columns", database="system")
        q = Select(cols.c.database, cols.c.table, cols.c.name).from_(cols).where(cols.c.table.in_(names))
        found: Dict[Tuple[str, str], List[str]] = {}
        for db, tbl, name in client.execute(q):
            found.setdefault((db, tbl), []).append(name)
        return found, current_db

    def plan(self, client: Any) -> List[str]:
        """Statements needed to converge the live database on this schema. Additive only."""
        existing, current_db = self._existing_columns(client)
        statements: List[str] = []
        for kind, item in self._items:
            if kind == "sql":
                statements.append(self._sql(item))
                continue
            spec = item.__table__
            have = existing.get((spec.database or current_db, spec.name))
            if have is None:
                statements += item.ddl()
                continue
            missing = [c for c in spec.columns.values() if c.name not in have]
            if missing:
                alter = AlterTable(item, cluster=spec.cluster)
                for c in missing:
                    alter = alter.add_column(c)
                statements.append(alter.to_sql())
        return statements

    def migrate(self, client: Any, dry_run: bool = False) -> List[str]:
        statements = self.plan(client)
        if not dry_run:
            for sql in statements:
                client.execute(sql)
        return statements
