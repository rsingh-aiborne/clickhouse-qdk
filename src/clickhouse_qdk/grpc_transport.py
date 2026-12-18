"""gRPC transports (optional): ``pip install clickhouse-qdk[grpc]``.

Needs ClickHouse's ``<grpc_port>`` enabled on the server (conventionally 9100).

    Client(GrpcTransport("db-host", 9100, user="default", password="", database="mydb"))
    AsyncClient(AsyncGrpcTransport("db-host", 9100, channels=4))
    Client.from_url("grpc://user:pass@db-host:9100/mydb")         # grpcs:// for TLS
    AsyncClient.from_url("grpc://user:pass@db-host:9100/mydb")

A gRPC channel multiplexes many concurrent calls, so one is usually enough. ``channels=N`` spreads
calls round-robin over N channels for very high concurrency or very large messages.

Two settings are lifted out of the settings map into their QueryInfo fields: ``database`` and
``session_id`` (the same knobs the HTTP interface takes as URL parameters).
"""
from __future__ import annotations

import itertools
import re
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .errors import TransportError
from .transport import error_from_server

try:
    import grpc
    import grpc.aio
except ImportError as e:  # pragma: no cover
    raise ImportError("gRPC transports need grpcio and protobuf: pip install 'clickhouse-qdk[grpc]'") from e

from ._proto import clickhouse_grpc_pb2 as pb

_SERVICE = "/clickhouse.grpc.ClickHouse/ExecuteQuery"
# "INSERT ... FORMAT X\n<data>": gRPC wants the data in `input_data`, not glued to the query text.
_INSERT_RE = re.compile(r"^(\s*INSERT\b[^\n]*?\bFORMAT\s+\w+)\n(.*)$", re.I | re.S)
_MAX_MESSAGE = 350 * 1024 * 1024
_BROKEN = ("UNAVAILABLE", "INTERNAL")


def _setting(v: Any) -> str:
    return ("1" if v else "0") if isinstance(v, bool) else str(v)


class _GrpcBase:
    def __init__(self, host: str = "localhost", port: int = 9100, user: str = "default", password: str = "",
                 database: Optional[str] = None, secure: bool = False, timeout: Optional[float] = 60.0,
                 max_message_bytes: int = _MAX_MESSAGE, credentials: Optional["grpc.ChannelCredentials"] = None,
                 options: Sequence[Tuple[str, Any]] = (), channels: int = 1):
        if channels < 1:
            raise ValueError("channels must be >= 1")
        self.target = f"{host}:{port}"
        self.user, self.password, self.database, self.timeout = user, password, database, timeout
        self.secure, self.credentials, self.channels = secure, credentials, channels
        self.options = [("grpc.max_send_message_length", max_message_bytes),
                        ("grpc.max_receive_message_length", max_message_bytes), *options]

    def _request(self, sql: str, settings: Dict[str, Any], query_id: Optional[str]) -> "pb.QueryInfo":
        query, data = sql, b""
        m = _INSERT_RE.match(sql)
        if m:
            query, data = m.group(1), m.group(2).encode("utf-8")
        settings = dict(settings)
        database = settings.pop("database", None) or self.database
        session_id = settings.pop("session_id", None)
        return pb.QueryInfo(query=query, query_id=query_id or "", user_name=self.user, password=self.password,
                            database=database or "", input_data=data, session_id=session_id or "",
                            settings={k: _setting(v) for k, v in settings.items()})

    @staticmethod
    def _output(result: "pb.Result", query_id: Optional[str]) -> bytes:
        if result.HasField("exception"):
            exc = result.exception
            raise error_from_server(exc.code, exc.display_text or exc.name, query_id)
        return bytes(result.output)

    def _credentials(self) -> Optional["grpc.ChannelCredentials"]:
        return (self.credentials or grpc.ssl_channel_credentials()) if (self.secure or self.credentials) else None


class GrpcTransport(_GrpcBase):
    """Synchronous gRPC transport (thread-safe)."""

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self._lock = threading.Lock()
        self._channels: List["grpc.Channel"] = []
        self._calls: List[Any] = []
        self._next = itertools.count()

    def _rpc(self) -> Any:
        with self._lock:
            if not self._calls:
                creds = self._credentials()
                for _ in range(self.channels):
                    ch = (grpc.secure_channel(self.target, creds, self.options) if creds
                          else grpc.insecure_channel(self.target, self.options))
                    self._channels.append(ch)
                    self._calls.append(ch.unary_unary(_SERVICE, request_serializer=pb.QueryInfo.SerializeToString,
                                                      response_deserializer=pb.Result.FromString))
            return self._calls[next(self._next) % len(self._calls)]

    def send(self, sql: str, settings: Dict[str, Any], query_id: Optional[str] = None) -> bytes:
        request = self._request(sql, settings, query_id)
        try:
            result = self._rpc()(request, timeout=self.timeout)
        except grpc.RpcError as e:
            if e.code().name in _BROKEN:
                self.close()  # next call builds fresh channels
            raise TransportError(f"{e.code().name}: {e.details()}") from e
        return self._output(result, query_id)

    def close(self) -> None:
        with self._lock:
            for ch in self._channels:
                ch.close()
            self._channels, self._calls = [], []


class AsyncGrpcTransport(_GrpcBase):
    """``grpc.aio`` transport for ``AsyncClient``. Create and use it inside one event loop."""

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self._channels: List["grpc.aio.Channel"] = []
        self._calls: List[Any] = []
        self._next = itertools.count()

    def _rpc(self) -> Any:
        if not self._calls:  # no await between check and fill: safe without a lock inside one event loop
            creds = self._credentials()
            for _ in range(self.channels):
                ch = (grpc.aio.secure_channel(self.target, creds, self.options) if creds
                      else grpc.aio.insecure_channel(self.target, self.options))
                self._channels.append(ch)
                self._calls.append(ch.unary_unary(_SERVICE, request_serializer=pb.QueryInfo.SerializeToString,
                                                  response_deserializer=pb.Result.FromString))
        return self._calls[next(self._next) % len(self._calls)]

    async def send(self, sql: str, settings: Dict[str, Any], query_id: Optional[str] = None) -> bytes:
        request = self._request(sql, settings, query_id)
        try:
            result = await self._rpc()(request, timeout=self.timeout)
        except grpc.aio.AioRpcError as e:
            if e.code().name in _BROKEN:
                await self.close()
            raise TransportError(f"{e.code().name}: {e.details()}") from e
        return self._output(result, query_id)

    async def close(self) -> None:
        channels, self._channels, self._calls = self._channels, [], []
        for ch in channels:
            await ch.close()
