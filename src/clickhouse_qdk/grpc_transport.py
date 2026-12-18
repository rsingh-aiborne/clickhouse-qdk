"""gRPC transport (optional): ``pip install clickhouse-qdk[grpc]``.

Needs ClickHouse's ``<grpc_port>`` enabled on the server (conventionally 9100).

    Client(GrpcTransport("db-host", 9100, user="default", password="", database="mydb"))
    Client.from_url("grpc://user:pass@db-host:9100/mydb")      # grpcs:// for TLS

One channel is shared by all threads (gRPC channels multiplex requests), so there is no pool to
size. The call is synchronous; use ``Client.aexecute`` from asyncio code.
"""
from __future__ import annotations

import re
import threading
from typing import Any, Dict, Optional, Sequence, Tuple

from .errors import TransportError
from .transport import error_from_server

try:
    import grpc
except ImportError as e:  # pragma: no cover
    raise ImportError("GrpcTransport needs grpcio and protobuf: pip install 'clickhouse-qdk[grpc]'") from e

from ._proto import clickhouse_grpc_pb2 as pb

_SERVICE = "/clickhouse.grpc.ClickHouse/ExecuteQuery"
# "INSERT ... FORMAT X\n<data>": gRPC wants the data in `input_data`, not glued to the query text.
_INSERT_RE = re.compile(r"^(\s*INSERT\b[^\n]*?\bFORMAT\s+\w+)\n(.*)$", re.I | re.S)
_MAX_MESSAGE = 350 * 1024 * 1024


def _setting(v: Any) -> str:
    return ("1" if v else "0") if isinstance(v, bool) else str(v)


class GrpcTransport:
    def __init__(self, host: str = "localhost", port: int = 9100, user: str = "default", password: str = "",
                 database: Optional[str] = None, secure: bool = False, timeout: Optional[float] = 60.0,
                 max_message_bytes: int = _MAX_MESSAGE, credentials: Optional["grpc.ChannelCredentials"] = None,
                 options: Sequence[Tuple[str, Any]] = ()):
        self.target = f"{host}:{port}"
        self.user, self.password, self.database, self.timeout = user, password, database, timeout
        self.secure, self.credentials = secure, credentials
        self.options = [("grpc.max_send_message_length", max_message_bytes),
                        ("grpc.max_receive_message_length", max_message_bytes), *options]
        self._lock = threading.Lock()
        self._channel: Optional["grpc.Channel"] = None
        self._call: Any = None

    def _rpc(self) -> Any:
        with self._lock:
            if self._call is None:
                if self.secure or self.credentials:
                    ch = grpc.secure_channel(self.target, self.credentials or grpc.ssl_channel_credentials(), self.options)
                else:
                    ch = grpc.insecure_channel(self.target, self.options)
                self._channel = ch
                self._call = ch.unary_unary(_SERVICE, request_serializer=pb.QueryInfo.SerializeToString,
                                            response_deserializer=pb.Result.FromString)
            return self._call

    def send(self, sql: str, settings: Dict[str, Any], query_id: Optional[str] = None) -> bytes:
        query, data = sql, b""
        m = _INSERT_RE.match(sql)
        if m:
            query, data = m.group(1), m.group(2).encode("utf-8")
        settings = dict(settings)
        database = settings.pop("database", None) or self.database  # same knob as the HTTP interface
        request = pb.QueryInfo(query=query, query_id=query_id or "", user_name=self.user, password=self.password,
                               database=database or "", input_data=data,
                               settings={k: _setting(v) for k, v in settings.items()})
        try:
            result = self._rpc()(request, timeout=self.timeout)
        except grpc.RpcError as e:
            self._reset_if_broken(e)
            raise TransportError(f"{e.code().name}: {e.details()}") from e
        if result.HasField("exception"):
            exc = result.exception
            raise error_from_server(exc.code, exc.display_text or exc.name, query_id)
        return bytes(result.output)

    def _reset_if_broken(self, e: "grpc.RpcError") -> None:
        if e.code() in (grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.INTERNAL):
            self.close()  # next call builds a fresh channel

    def close(self) -> None:
        with self._lock:
            if self._channel is not None:
                self._channel.close()
            self._channel = self._call = None
