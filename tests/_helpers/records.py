"""Canonical current-schema MemoryRecord builder for tests."""

from __future__ import annotations

from typing import Any

from daecore.memory.coordinates import Attention
from daecore.memory.schema import MemoryRecord, MemoryTier, memory_id


def make_record(
    content: str = "a durable observation",
    *,
    tier: MemoryTier = MemoryTier.SHORT,
    attention: Attention = Attention.ESTABLISHED,
    content_types: list[str] | None = None,
    **overrides: Any,
) -> MemoryRecord:
    """Build one valid current-schema record; ``overrides`` set any field."""

    record = MemoryRecord(
        id=overrides.pop("id", memory_id(content)),
        content=content,
        tier=tier,
        attention=attention,
        content_types=content_types if content_types is not None else ["observation"],
        **overrides,
    )
    return record


__all__ = ["make_record"]
