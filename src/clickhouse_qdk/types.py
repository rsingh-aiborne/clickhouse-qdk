"""Type-string helpers. A ClickHouse type is just a string; these build the parametric ones.

There is no whitelist of "valid" types: ClickHouse is the only authority, and it rejects
bad ones at CREATE time with a clear message.
"""
from __future__ import annotations

from typing import Dict, Optional

String = "String"
Bool = "Bool"
UInt8, UInt16, UInt32, UInt64, UInt128, UInt256 = "UInt8", "UInt16", "UInt32", "UInt64", "UInt128", "UInt256"
Int8, Int16, Int32, Int64, Int128, Int256 = "Int8", "Int16", "Int32", "Int64", "Int128", "Int256"
Float32, Float64 = "Float32", "Float64"
Date, Date32, DateTime = "Date", "Date32", "DateTime"
UUID, IPv4, IPv6, JSON = "UUID", "IPv4", "IPv6", "JSON"


def Nullable(t: str) -> str:
    return f"Nullable({t})"


def LowCardinality(t: str) -> str:
    return f"LowCardinality({t})"


def Array(t: str) -> str:
    return f"Array({t})"


def Map(key: str, value: str) -> str:
    return f"Map({key}, {value})"


def Tuple(*types: str) -> str:
    return f"Tuple({', '.join(types)})"


def FixedString(n: int) -> str:
    return f"FixedString({int(n)})"


def Decimal(precision: int, scale: int) -> str:
    return f"Decimal({int(precision)}, {int(scale)})"


def DateTime64(precision: int = 3, tz: Optional[str] = None) -> str:
    return f"DateTime64({int(precision)}, '{tz}')" if tz else f"DateTime64({int(precision)})"


def _enum(kind: str, mapping: Dict[str, int]) -> str:
    items = ", ".join("'" + k.replace("\\", "\\\\").replace("'", "\\'") + f"' = {int(v)}" for k, v in mapping.items())
    return f"{kind}({items})"


def Enum8(mapping: Dict[str, int]) -> str:
    return _enum("Enum8", mapping)


def Enum16(mapping: Dict[str, int]) -> str:
    return _enum("Enum16", mapping)
