"""Table definitions: a plain class with Column attributes. No dataclasses, no validation framework.

    users = Schema()

    class User(Table, schema=users, name="users", engine=ReplacingMergeTree("updated_at"),
               order_by=["id"], partition_by=["toYYYYMM(created_at)"]):
        id = Column(UInt64)
        email = Column(String, low_cardinality=True)
        updated_at = Column(DateTime, default=fn.now())

    User.id            # column expression
    User.c.email       # same thing, collision-proof
    User.alias("u")    # for self-joins
    User.variant("_staging", engine="MergeTree")   # sibling table with the same columns
"""
from __future__ import annotations

import copy
import re
import types as _pytypes
from typing import Any, Dict, Iterable, List, Optional, Sequence

from .errors import CompileError
from .expr import ColumnRef, Ctx, Expr, Queryable, quote_ident, wrap

_MISSING = object()


def snake_case(name: str) -> str:
    return re.sub(r"(?<=[a-z0-9])([A-Z])", r"_\1", name).lower()


class Column:
    """A column definition. ``type`` is a ClickHouse type string (see ``clickhouse_qdk.types``)."""

    def __init__(
        self,
        type: str,
        *,
        name: Optional[str] = None,
        nullable: bool = False,
        low_cardinality: bool = False,
        default: Any = _MISSING,
        materialized: Any = None,
        alias: Any = None,
        codec: Optional[str] = None,
        ttl: Optional[str] = None,
        comment: Optional[str] = None,
        **meta: Any,
    ):
        if not isinstance(type, str) or not type.strip():
            raise CompileError("Column type must be a non-empty string")
        if type.count("(") != type.count(")"):
            raise CompileError(f"unbalanced parentheses in column type {type!r}")
        self.type = type.strip()
        self.name = name
        self.attr: Optional[str] = None
        self.nullable = nullable
        self.low_cardinality = low_cardinality
        self.default = default
        self.materialized = materialized
        self.alias = alias
        self.codec = codec
        self.ttl = ttl
        self.comment = comment
        self.meta = meta  # free-form: your own tags (e.g. {"pii": True}); never interpreted here

    @property
    def full_type(self) -> str:
        t = self.type
        if self.nullable:
            t = f"Nullable({t})"
        if self.low_cardinality:
            t = f"LowCardinality({t})"
        return t

    def ddl(self) -> str:
        from .expr import quote_str

        def inline(v: Any) -> str:
            return wrap(v)._sql(Ctx(inline=True, qualify=False))

        parts = [quote_ident(self.name or self.attr or ""), self.full_type]
        if self.default is not _MISSING:
            parts.append("DEFAULT " + inline(self.default))
        if self.materialized is not None:
            parts.append("MATERIALIZED " + inline(self.materialized))
        if self.alias is not None:
            parts.append("ALIAS " + inline(self.alias))
        if self.comment:
            parts.append("COMMENT " + quote_str(self.comment))
        if self.codec:
            parts.append(f"CODEC({self.codec})")
        if self.ttl:
            parts.append(f"TTL {self.ttl}")
        return " ".join(parts)


class Index:
    """Data-skipping index. ``Index("idx_email", "email", "bloom_filter(0.01)", granularity=4)``."""

    def __init__(self, name: str, expression: str, type: str, granularity: int = 1):
        self.name, self.expression, self.type, self.granularity = name, expression, type, granularity

    def ddl(self) -> str:
        return f"INDEX {quote_ident(self.name)} {self.expression} TYPE {self.type} GRANULARITY {int(self.granularity)}"


class Projection:
    """``Projection("by_day", "SELECT day, count() GROUP BY day")`` (str or a Select)."""

    def __init__(self, name: str, select: Any):
        self.name, self.select = name, select

    def ddl(self) -> str:
        body = self.select if isinstance(self.select, str) else self.select._sql(Ctx(inline=True, qualify=False))
        return f"PROJECTION {quote_ident(self.name)} ({body})"


class ColumnNamespace:
    """``Table.c.name`` / ``Table.c["name"]``. With a factory it accepts any name (ad-hoc tables)."""

    def __init__(self, items: Optional[Dict[str, ColumnRef]] = None, factory=None):
        self._items: Dict[str, ColumnRef] = dict(items or {})
        self._factory = factory

    def __getitem__(self, name: str) -> ColumnRef:
        if name in self._items:
            return self._items[name]
        if self._factory is not None:
            return self._factory(name)
        raise KeyError(f"no column {name!r}; available: {', '.join(self._items)}")

    def __getattr__(self, name: str) -> ColumnRef:
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            return self[name]
        except KeyError as e:
            raise AttributeError(str(e)) from None

    def __iter__(self):
        return iter(self._items.values())

    def __contains__(self, name: str) -> bool:
        return name in self._items

    def __len__(self) -> int:
        return len(self._items)

    def keys(self):
        return self._items.keys()

    def values(self):
        return self._items.values()

    def items(self):
        return self._items.items()

    def get(self, name: str, default: Any = None) -> Any:
        return self._items.get(name, default)


class TableRef:
    """A table usable in FROM/JOIN, optionally aliased. ``table("events")`` makes an ad-hoc one."""

    def __init__(self, name: str, database: Optional[str] = None, alias: Optional[str] = None,
                 columns: Optional[Dict[str, Column]] = None):
        self.name, self.database, self.alias = name, database, alias
        qualifier = alias or name
        if columns is None:
            self.c = ColumnNamespace(factory=lambda n: ColumnRef(n, qualifier))
        else:
            self.c = ColumnNamespace({a: ColumnRef(c.name or a, qualifier, c) for a, c in columns.items()})

    def __getattr__(self, name: str) -> ColumnRef:
        if name.startswith("_") or name in ("c", "name", "database", "alias"):
            raise AttributeError(name)
        return getattr(self.c, name)

    def _name_sql(self) -> str:
        base = quote_ident(self.name)
        return f"{quote_ident(self.database)}.{base}" if self.database else base

    def _from_sql(self, ctx: Ctx) -> str:
        return f"{self._name_sql()} AS {quote_ident(self.alias)}" if self.alias else self._name_sql()


def table(name: str, *columns: str, database: Optional[str] = None, alias: Optional[str] = None) -> TableRef:
    """Ad-hoc table reference: ``t = table("db.events")``; ``t.c.user_id`` works for any column."""
    if "." in name and database is None:
        database, name = name.split(".", 1)
    ref = TableRef(name, database, alias)
    if columns:
        qualifier = alias or name
        ref.c = ColumnNamespace({c: ColumnRef(c, qualifier) for c in columns})
    return ref


class TableSpec:
    """Everything known about a table definition. Read it; do not mutate it."""

    OPTIONS = ("engine", "order_by", "partition_by", "primary_key", "sample_by", "ttl",
               "settings", "indexes", "projections", "comment", "cluster", "database")

    def __init__(self, name: str, columns: Dict[str, Column], abstract: bool, meta: Dict[str, Any], **options: Any):
        self.name = name
        self.columns = columns  # python attribute -> Column
        self.abstract = abstract
        self.meta = meta  # unknown class keywords land here: your own table-level tags
        for key in self.OPTIONS:
            setattr(self, key, options.get(key))

    @property
    def column_names(self) -> List[str]:
        return [c.name for c in self.columns.values()]


class Table:
    """Base class for table definitions. See module docstring."""

    __table__: TableSpec
    c: ColumnNamespace

    def __init_subclass__(cls, *, name: Optional[str] = None, abstract: bool = False, schema: Any = None,
                          **kwargs: Any) -> None:
        super().__init_subclass__()
        parent = next((b.__dict__["__table__"] for b in cls.__mro__[1:] if "__table__" in b.__dict__), None)

        options = {k: kwargs.pop(k) for k in list(kwargs) if k in TableSpec.OPTIONS}
        for key in TableSpec.OPTIONS:  # tables inherit options from their parent unless overridden
            if options.get(key) is None and parent is not None:
                options[key] = getattr(parent, key)
        meta = dict(parent.meta) if parent else {}
        meta.update(kwargs)  # anything else is a free-form tag

        # collect columns: parent's first, then this class's own
        defs: Dict[str, Column] = {a: copy.copy(c) for a, c in (parent.columns.items() if parent else [])}
        for attr, value in list(cls.__dict__.items()):
            if isinstance(value, Column):
                defs[attr] = copy.copy(value)
        reserved = {n for n in dir(Table) if not n.startswith("__")}
        seen: Dict[str, str] = {}
        for attr, column in defs.items():
            if attr in reserved:
                raise CompileError(
                    f"{cls.__name__}.{attr}: attribute name is reserved by Table; "
                    f"use another attribute and Column(..., name={attr!r})"
                )
            column.attr = attr
            column.name = column.name or attr
            if column.name in seen:
                raise CompileError(f"{cls.__name__}: columns {seen[column.name]!r} and {attr!r} both map to {column.name!r}")
            seen[column.name] = attr

        table_name = name or snake_case(cls.__name__)
        cls.__table__ = TableSpec(table_name, defs, abstract, meta, **options)
        refs = {a: ColumnRef(c.name, table_name, c) for a, c in defs.items()}
        for attr, ref in refs.items():
            setattr(cls, attr, ref)
        cls.c = ColumnNamespace(refs)

        if schema is not None and not abstract:
            schema.register(cls)

    # ---- references --------------------------------------------------
    @classmethod
    def _name_sql(cls) -> str:
        spec = cls.__table__
        base = quote_ident(spec.name)
        return f"{quote_ident(spec.database)}.{base}" if spec.database else base

    @classmethod
    def _from_sql(cls, ctx: Ctx) -> str:
        return cls._name_sql()

    @classmethod
    def alias(cls, alias: str) -> TableRef:
        spec = cls.__table__
        return TableRef(spec.name, spec.database, alias, spec.columns)

    @classmethod
    def variant(cls, suffix: str = "", *, name: Optional[str] = None, **overrides: Any) -> type:
        """A sibling table with the same columns: staging, swap, backup, per-tenant copies...

        ``User.variant("_staging", engine="MergeTree")`` -> table ``users_staging``.
        The variant is *not* registered in any schema unless you pass ``schema=``.
        """
        new_name = name or (cls.__table__.name + suffix)
        return _pytypes.new_class(
            f"{cls.__name__}_{new_name}", (cls,), {"name": new_name, **overrides},
            lambda ns: ns.update(__module__=cls.__module__),
        )

    # ---- statement shortcuts ----------------------------------------
    @classmethod
    def select(cls, *columns: Any):
        from .select import Select

        return Select(*(columns or list(cls.c))).from_(cls)

    @classmethod
    def insert(cls, *rows: Any):
        from .select import Insert

        return Insert(cls).values(*rows)

    @classmethod
    def update(cls, **assignments: Any):
        from .select import Update

        return Update(cls).set(**assignments)

    @classmethod
    def delete(cls, lightweight: bool = False):
        from .select import Delete

        return Delete(cls, lightweight=lightweight)

    # ---- DDL ---------------------------------------------------------
    @classmethod
    def create(cls, **kwargs: Any):
        from .ddl import CreateTable

        return CreateTable(cls, **kwargs)

    @classmethod
    def create_sql(cls, **kwargs: Any) -> str:
        return cls.create(**kwargs).to_sql()

    @classmethod
    def extra_ddl(cls) -> List[Any]:
        """Override to attach extra statements (materialized views, dictionaries, ...) to a table."""
        return []

    @classmethod
    def ddl(cls) -> List[str]:
        """Every statement needed to build this table, in order."""
        return [cls.create_sql()] + [s if isinstance(s, str) else s.to_sql() for s in cls.extra_ddl()]

