"""Table engines as tiny value objects. Anything unusual: pass a plain string instead."""
from __future__ import annotations

from typing import Any, Optional, Union

from .expr import quote_str


class Engine:
    """``Engine("Kafka", "'broker:9092'", "'topic'")`` renders ``Kafka('broker:9092', 'topic')``.

    Arguments are emitted verbatim (column names, quoted strings you pass already quoted, numbers).
    """

    def __init__(self, name: str, *args: Any):
        self.name = name
        self.args = [str(a) for a in args if a is not None]

    def render(self) -> str:
        return f"{self.name}({', '.join(self.args)})" if self.args else f"{self.name}()"

    def __str__(self) -> str:
        return self.render()


def MergeTree() -> Engine:
    return Engine("MergeTree")


def ReplacingMergeTree(version: Optional[str] = None, is_deleted: Optional[str] = None) -> Engine:
    return Engine("ReplacingMergeTree", version, is_deleted if version else None)


def SummingMergeTree(*columns: str) -> Engine:
    return Engine("SummingMergeTree", f"({', '.join(columns)})" if columns else None)


def AggregatingMergeTree() -> Engine:
    return Engine("AggregatingMergeTree")


def CollapsingMergeTree(sign: str) -> Engine:
    return Engine("CollapsingMergeTree", sign)


def VersionedCollapsingMergeTree(sign: str, version: str) -> Engine:
    return Engine("VersionedCollapsingMergeTree", sign, version)


def Memory() -> Engine:
    return Engine("Memory")


def Distributed(cluster: str, database: str, table: str, sharding_key: Optional[str] = None) -> Engine:
    return Engine("Distributed", quote_str(cluster), quote_str(database), quote_str(table), sharding_key)


class Replicated:
    """``Replicated(ReplacingMergeTree("v"), path="/ch/tables/{shard}/t", replica="{replica}")``."""

    def __init__(self, inner: Engine, path: str, replica: str = "{replica}"):
        self.inner, self.path, self.replica = inner, path, replica

    def render(self) -> str:
        args = [quote_str(self.path), quote_str(self.replica)] + self.inner.args
        return f"Replicated{self.inner.name}({', '.join(args)})"

    def __str__(self) -> str:
        return self.render()


EngineLike = Union[str, Engine, Replicated]


def render_engine(engine: EngineLike) -> str:
    return engine if isinstance(engine, str) else engine.render()
