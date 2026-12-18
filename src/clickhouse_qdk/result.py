"""Query results: plain rows plus column metadata. No DataFrame dependency."""
from __future__ import annotations

import datetime as _dt
import re
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

_WRAPPERS = re.compile(r"^(?:Nullable|LowCardinality)\((.*)\)$")


def _base_type(t: str) -> str:
    while True:
        m = _WRAPPERS.match(t)
        if not m:
            return t
        t = m.group(1)


def _parse_datetime(v: str) -> _dt.datetime:
    # ClickHouse may emit up to 9 fractional digits; datetime holds 6.
    head, dot, frac = v.partition(".")
    return _dt.datetime.strptime(head + (dot + frac[:6] if dot else ""), "%Y-%m-%d %H:%M:%S" + (".%f" if dot else ""))


def _converter(type_: str) -> Optional[Callable[[Any], Any]]:
    base = _base_type(type_)
    if base in ("Date", "Date32"):
        return lambda v: _dt.date.fromisoformat(v) if isinstance(v, str) else v
    if base.startswith("DateTime"):
        return lambda v: _parse_datetime(v) if isinstance(v, str) else v
    return None


class Result:
    """Rows as tuples (``rows``) with helpers. ``Date``/``DateTime`` become Python objects.

    DateTime values are naive and expressed in the *column's* timezone (server default if none).
    """

    def __init__(self, columns: List[str], types: List[str], rows: List[Tuple[Any, ...]],
                 statistics: Optional[Dict[str, Any]] = None, query_id: Optional[str] = None,
                 raw: Optional[bytes] = None):
        self.columns, self.types, self.rows = columns, types, rows
        self.statistics = statistics or {}
        self.query_id = query_id
        self.raw = raw

    @classmethod
    def empty(cls, raw: Optional[bytes] = None) -> "Result":
        return cls([], [], [], raw=raw)

    @classmethod
    def from_json_compact(cls, payload: Dict[str, Any], convert: bool = True) -> "Result":
        meta = payload.get("meta", [])
        columns, types = [m["name"] for m in meta], [m["type"] for m in meta]
        rows = payload.get("data", [])
        if convert:
            convs = [_converter(t) for t in types]
            if any(convs):
                rows = [[c(v) if (c and v is not None) else v for c, v in zip(convs, r)] for r in rows]
        return cls(columns, types, [tuple(r) for r in rows], payload.get("statistics"))

    def __len__(self) -> int:
        return len(self.rows)

    def __iter__(self) -> Iterator[Tuple[Any, ...]]:
        return iter(self.rows)

    def __bool__(self) -> bool:
        return bool(self.rows)

    def dicts(self) -> List[Dict[str, Any]]:
        return [dict(zip(self.columns, r)) for r in self.rows]

    def first(self) -> Optional[Tuple[Any, ...]]:
        return self.rows[0] if self.rows else None

    def first_dict(self) -> Optional[Dict[str, Any]]:
        return dict(zip(self.columns, self.rows[0])) if self.rows else None

    def scalar(self, default: Any = None) -> Any:
        return self.rows[0][0] if self.rows and self.rows[0] else default

    def column(self, name_or_index: Any) -> List[Any]:
        i = self.columns.index(name_or_index) if isinstance(name_or_index, str) else name_or_index
        return [r[i] for r in self.rows]

    def __repr__(self) -> str:
        return f"<Result {len(self.rows)} rows x {len(self.columns)} cols {self.columns}>"
