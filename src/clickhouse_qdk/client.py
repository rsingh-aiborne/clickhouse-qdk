"""Client: render -> send -> parse, with retries and an observability hook. Nothing else."""
from __future__ import annotations

import asyncio
import datetime as _dt
import decimal
import enum
import json
import logging
import random
import re
import time
import urllib.parse
import uuid
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence

from .errors import ClickHouseError, CompileError, QDKError, ResultTooLarge, TransportError
from .expr import Statement, Expr, quote_ident, render_sql
from .result import Result
from .transport import HttpTransport

log = logging.getLogger("clickhouse_qdk")

RETRYABLE_CODES = {159, 202, 209, 210, 242, 285, 999}  # timeouts, too many queries, network, readonly, keeper
_READ_RE = re.compile(r"^\s*(?:(?:/\*.*?\*/|--[^\n]*\n)\s*)*\(?\s*(select|with|show|describe|desc|exists|explain|check)\b",
                      re.I | re.S)
_FORMAT_RE = re.compile(r"\bFORMAT\s+\w+\s*;?\s*$", re.I)


class QueryEvent(NamedTuple):
    """Passed to every ``Client.on_query`` hook once per execute() call."""
    sql: str
    duration_ms: float
    ok: bool
    attempts: int
    rows: int
    query_id: Optional[str]
    error: Optional[BaseException]


def is_read(sql: str) -> bool:
    return bool(_READ_RE.match(sql))


def _json_default(o: Any) -> Any:
    if isinstance(o, _dt.datetime):
        if o.tzinfo is not None:
            o = o.astimezone(_dt.timezone.utc).replace(tzinfo=None)
        return o.strftime("%Y-%m-%d %H:%M:%S") + (f".{o.microsecond:06d}" if o.microsecond else "")
    if isinstance(o, _dt.date):
        return o.isoformat()
    if isinstance(o, (decimal.Decimal, uuid.UUID)):
        return str(o)
    if isinstance(o, enum.Enum):
        return o.value
    if isinstance(o, (set, frozenset)):
        return list(o)
    raise CompileError(f"cannot JSON-encode {type(o).__name__} for insert")


class Client:
    def __init__(self, transport: Any, *, retries: int = 3, backoff: float = 0.2, max_backoff: float = 2.0,
                 retry_writes: bool = False, settings: Optional[Dict[str, Any]] = None,
                 slow_query_ms: Optional[float] = None, convert_types: bool = True):
        self.transport = transport
        self.retries, self.backoff, self.max_backoff = retries, backoff, max_backoff
        self.retry_writes = retry_writes  # writes are not idempotent: opt in knowingly
        self.settings: Dict[str, Any] = {"output_format_json_quote_64bit_integers": 0, **(settings or {})}
        self.slow_query_ms = slow_query_ms
        self.convert_types = convert_types
        self._hooks: List[Callable[[QueryEvent], None]] = []

    @classmethod
    def from_url(cls, url: str, **kwargs: Any) -> "Client":
        """``http[s]://user:pass@host:8123/db`` or ``grpc[s]://user:pass@host:9100/db`` (needs the grpc extra)."""
        u = urllib.parse.urlparse(url)
        common = dict(host=u.hostname or "localhost", user=urllib.parse.unquote(u.username or "default"),
                      password=urllib.parse.unquote(u.password or ""), database=u.path.lstrip("/") or None,
                      secure=u.scheme.endswith("s"))
        if u.scheme in ("http", "https"):
            transport: Any = HttpTransport(port=u.port or (8443 if common["secure"] else 8123), **common)
        elif u.scheme in ("grpc", "grpcs"):
            from .grpc_transport import GrpcTransport  # lazy: grpcio is an optional extra

            transport = GrpcTransport(port=u.port or 9100, **common)
        else:
            raise ValueError("url scheme must be http, https, grpc or grpcs")
        return cls(transport, **kwargs)

    # ---- observability ---------------------------------------------------
    def on_query(self, hook: Callable[[QueryEvent], None]) -> Callable[[QueryEvent], None]:
        """Register a callback for metrics/tracing/audit. Usable as a decorator."""
        self._hooks.append(hook)
        return hook

    def _emit(self, event: QueryEvent) -> None:
        if self.slow_query_ms and event.ok and event.duration_ms > self.slow_query_ms:
            log.warning("slow query (%.0f ms): %s", event.duration_ms, event.sql[:500].replace("\n", " "))
        for hook in self._hooks:
            try:
                hook(event)
            except Exception:  # a broken hook must never break a query
                log.exception("on_query hook failed")

    # ---- execution -------------------------------------------------------
    @staticmethod
    def _render(query: Any, params: Optional[Dict[str, Any]]) -> str:
        if isinstance(query, str):
            return render_sql(query, params)
        if isinstance(query, (Statement, Expr)):
            compiled = query.compile()
            return render_sql(compiled.sql, {**compiled.params, **(params or {})})
        raise TypeError(f"cannot execute {type(query).__name__}")

    def _retryable(self, e: QDKError) -> bool:
        if isinstance(e, ResultTooLarge):
            return False
        if isinstance(e, TransportError):
            return True
        return isinstance(e, ClickHouseError) and e.code in RETRYABLE_CODES

    def _send(self, sql: str, settings: Dict[str, Any], query_id: Optional[str], retry: bool) -> "tuple[bytes, int]":
        attempts = (self.retries + 1) if retry else 1
        for attempt in range(1, attempts + 1):
            try:
                return self.transport.send(sql, settings, query_id), attempt
            except (TransportError, ClickHouseError) as e:
                if attempt == attempts or not self._retryable(e):
                    e.attempts = attempt  # type: ignore[attr-defined]
                    raise
                delay = min(self.max_backoff, self.backoff * 2 ** (attempt - 1)) * (0.5 + random.random())
                log.warning("query failed (attempt %d/%d): %s; retrying in %.2fs", attempt, attempts, e, delay)
                time.sleep(delay)
        raise AssertionError("unreachable")

    def execute(self, query: Any, params: Optional[Dict[str, Any]] = None, *,
                settings: Optional[Dict[str, Any]] = None, query_id: Optional[str] = None,
                format: str = "JSONCompact") -> Result:
        """Run a str / Statement / Select. Reads return a Result; writes/DDL return an empty one.

        ``format`` other than JSONCompact skips parsing and returns the bytes in ``Result.raw``.
        """
        sql = self._render(query, params)
        read = is_read(sql)
        body = sql
        if read and not _FORMAT_RE.search(sql):
            body = sql.rstrip().rstrip(";") + f"\nFORMAT {format}"
        merged = {**self.settings, **(settings or {})}
        query_id = query_id or str(uuid.uuid4())
        start, attempts, ok, rows, error = time.perf_counter(), 1, False, 0, None
        try:
            raw, attempts = self._send(body, merged, query_id, retry=read or self.retry_writes)
            if read and format == "JSONCompact":
                result = Result.from_json_compact(json.loads(raw), self.convert_types)
            else:
                result = Result.empty(raw=raw)
            result.query_id = query_id
            ok, rows = True, len(result)
            return result
        except BaseException as e:
            error = e
            attempts = getattr(e, "attempts", attempts)
            raise
        finally:
            self._emit(QueryEvent(sql, (time.perf_counter() - start) * 1000, ok, attempts, rows, query_id, error))

    def scalar(self, query: Any, params: Optional[Dict[str, Any]] = None, **kw: Any) -> Any:
        return self.execute(query, params, **kw).scalar()

    def insert(self, table: Any, rows: Sequence[Any], columns: Optional[Sequence[str]] = None, *,
               chunk_size: int = 50_000, settings: Optional[Dict[str, Any]] = None) -> int:
        """Bulk insert via JSONEachRow. ``rows`` are dicts, or sequences matched to ``columns``."""
        from .select import _name_sql

        rows = list(rows)
        if not rows:
            return 0
        spec = getattr(table, "__table__", None)
        if isinstance(rows[0], dict):
            keys = list(columns) if columns else list(rows[0].keys())
        else:
            keys = list(columns) if columns else (spec.column_names if spec else None)
            if not keys:
                raise CompileError("sequence rows need columns=...")
        db_names = [{a: c.name for a, c in spec.columns.items()}.get(k, k) for k in keys] if spec else keys
        if spec:
            unknown = [n for n in db_names if n not in spec.column_names]
            if unknown:
                raise CompileError(f"unknown column(s) for {spec.name}: {', '.join(unknown)}")
        head = f"INSERT INTO {_name_sql(table)} ({', '.join(quote_ident(n) for n in db_names)}) FORMAT JSONEachRow\n"
        merged = {"date_time_input_format": "best_effort", **(settings or {})}
        for i in range(0, len(rows), chunk_size):
            lines = []
            for r in rows[i:i + chunk_size]:
                values = [r[k] for k in keys] if isinstance(r, dict) else list(r)
                lines.append(json.dumps(dict(zip(db_names, values)), default=_json_default, separators=(",", ":")))
            self.execute(head + "\n".join(lines), settings=merged)
        return len(rows)

    def ping(self) -> bool:
        try:
            return self.scalar("SELECT 1") == 1
        except QDKError:
            return False

    # ---- async facade (runs the blocking call in a worker thread) -------
    async def aexecute(self, *args: Any, **kwargs: Any) -> Result:
        return await asyncio.get_running_loop().run_in_executor(None, lambda: self.execute(*args, **kwargs))

    async def ainsert(self, *args: Any, **kwargs: Any) -> int:
        return await asyncio.get_running_loop().run_in_executor(None, lambda: self.insert(*args, **kwargs))

    def close(self) -> None:
        self.transport.close()

    def __enter__(self) -> "Client":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
