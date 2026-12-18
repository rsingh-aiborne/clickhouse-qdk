"""Async HTTP transport (optional): ``pip install clickhouse-qdk[aiohttp]``.

    AsyncClient(AsyncHttpTransport("db-host", 8123, user="default", password=""))
    AsyncClient.from_url("http://user:pass@db-host:8123/mydb")
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from .errors import TransportError
from .transport import parse_server_error

try:
    import aiohttp
except ImportError as e:  # pragma: no cover
    raise ImportError("AsyncHttpTransport needs aiohttp: pip install 'clickhouse-qdk[aiohttp]'") from e


class AsyncHttpTransport:
    def __init__(self, host: str = "localhost", port: int = 8123, user: str = "default", password: str = "",
                 database: Optional[str] = None, secure: bool = False, timeout: float = 60.0,
                 session: Optional["aiohttp.ClientSession"] = None):
        self.url = f"{'https' if secure else 'http'}://{host}:{port}/"
        self.user, self.password, self.database, self.timeout = user, password, database, timeout
        self._session = session
        self._own_session = session is None

    def _get_session(self) -> "aiohttp.ClientSession":
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=self.timeout))
            self._own_session = True
        return self._session

    async def send(self, sql: str, settings: Dict[str, Any], query_id: Optional[str] = None) -> bytes:
        params = {k: (int(v) if isinstance(v, bool) else str(v)) for k, v in settings.items()}
        if self.database:
            params.setdefault("database", self.database)
        if query_id:
            params["query_id"] = query_id
        headers = {"X-ClickHouse-User": self.user, "X-ClickHouse-Key": self.password,
                   "Content-Type": "text/plain; charset=utf-8"}
        try:
            async with self._get_session().post(self.url, params=params, data=sql.encode("utf-8"),
                                                headers=headers) as resp:
                body = await resp.read()
                status, code = resp.status, resp.headers.get("X-ClickHouse-Exception-Code")
        except (aiohttp.ClientError, OSError, TimeoutError) as e:
            raise TransportError(f"{type(e).__name__}: {e}") from e
        if status != 200:
            raise parse_server_error(body, code, query_id)
        return body

    async def close(self) -> None:
        if self._session is not None and self._own_session and not self._session.closed:
            await self._session.close()
