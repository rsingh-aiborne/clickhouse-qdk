"""Transports move SQL text to a server and bytes back. That is the whole contract.

    class Transport(Protocol):
        def send(self, sql: str, settings: dict, query_id: str | None) -> bytes: ...
        def close(self) -> None: ...

``HttpTransport`` (stdlib only) is included. gRPC / native / async transports are separate
packages or your own code: implement ``send`` and pass the object to ``Client``.
"""
from __future__ import annotations

import http.client
import re
import threading
import urllib.parse
from typing import Any, Dict, Optional

from .errors import ClickHouseError, ResultTooLarge, TransportError

_CODE_RE = re.compile(r"Code:\s*(\d+)")
TOO_LARGE_CODES = {396}
TOO_LARGE_NAMES = ("TOO_MANY_ROWS_OR_BYTES", "QUERY_IS_TOO_LARGE")


def parse_server_error(body: bytes, header_code: Optional[str], query_id: Optional[str]) -> ClickHouseError:
    text = body.decode("utf-8", "replace").strip()
    m = _CODE_RE.search(text)
    code = int(header_code) if header_code and header_code.isdigit() else (int(m.group(1)) if m else None)
    return error_from_server(code, text, query_id)


class HttpTransport:
    """ClickHouse HTTP interface (port 8123 / 8443) on ``http.client``. One connection per thread."""

    def __init__(self, host: str = "localhost", port: int = 8123, user: str = "default", password: str = "",
                 database: Optional[str] = None, secure: bool = False, timeout: float = 60.0):
        self.host, self.port, self.user, self.password = host, port, user, password
        self.database, self.secure, self.timeout = database, secure, timeout
        self._local = threading.local()

    def _conn(self) -> http.client.HTTPConnection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            cls = http.client.HTTPSConnection if self.secure else http.client.HTTPConnection
            conn = self._local.conn = cls(self.host, self.port, timeout=self.timeout)
        return conn

    def _drop(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            try:
                conn.close()
            finally:
                self._local.conn = None

    def send(self, sql: str, settings: Dict[str, Any], query_id: Optional[str] = None) -> bytes:
        query = dict(settings)
        if self.database:
            query["database"] = self.database
        if query_id:
            query["query_id"] = query_id
        path = "/?" + urllib.parse.urlencode({k: (int(v) if isinstance(v, bool) else v) for k, v in query.items()})
        headers = {"X-ClickHouse-User": self.user, "X-ClickHouse-Key": self.password,
                   "Content-Type": "text/plain; charset=utf-8"}
        for attempt in (1, 2):  # one transparent retry if a kept-alive connection went stale
            try:
                conn = self._conn()
                conn.request("POST", path, body=sql.encode("utf-8"), headers=headers)
                resp = conn.getresponse()
                body = resp.read()
                break
            except (OSError, http.client.HTTPException) as e:
                self._drop()
                if attempt == 2:
                    raise TransportError(f"{type(e).__name__}: {e}") from e
        if resp.status != 200:
            raise parse_server_error(body, resp.getheader("X-ClickHouse-Exception-Code"), query_id)
        return body

    def close(self) -> None:
        self._drop()


def error_from_server(code: Optional[int], text: str, query_id: Optional[str]) -> ClickHouseError:
    """Build the right exception from a code + message (shared by every transport)."""
    cls = ResultTooLarge if (code in TOO_LARGE_CODES or any(n in text for n in TOO_LARGE_NAMES)) else ClickHouseError
    return cls(text or "empty error body", code, query_id)
