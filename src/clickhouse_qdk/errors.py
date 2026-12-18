"""Exception hierarchy. Everything the library raises derives from QDKError."""
from __future__ import annotations

from typing import Optional


class QDKError(Exception):
    """Base class for all clickhouse-qdk errors."""


class CompileError(QDKError, ValueError):
    """The query/DDL could not be built (bad input, unsupported value, ...)."""


class TransportError(QDKError):
    """Network-level failure: connection refused, timeout, broken pipe."""


class ClickHouseError(QDKError):
    """The server answered with an error."""

    def __init__(self, message: str, code: Optional[int] = None, query_id: Optional[str] = None):
        self.code = code
        self.message = message
        self.query_id = query_id
        super().__init__(f"ClickHouse error (code {code}): {message}" if code is not None else message)


class ResultTooLarge(ClickHouseError):
    """Query or result exceeded a server-side size limit (never retried)."""
