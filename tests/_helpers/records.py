"""Canonical current-schema MemoryRecord builder for tests."""

from __future__ import annotations

from typing import Any

from daecore.memory.lifecycle import TierMode
from daecore.memory.schema import MemoryRecord, memory_id


def make_record(
    content: str = "a durable observation",
    *,
    tier_mode: TierMode = TierMode.AUTO,
    content_types: list[str] | None = None,
    **overrides: Any,
) -> MemoryRecord:
    """Build one valid current-schema record; ``overrides`` set any field.

    Tier and attention are derived, so a record is described by its tier MODE
    and its construction stamps the deadlines the derivation would. A test
    that needs a dormant record sets ``dormant_at`` in the past through
    ``overrides``.
    """

    return MemoryRecord(
        id=overrides.pop("id", memory_id(content)),
        content=content,
        tier_mode=tier_mode,
        content_types=content_types if content_types is not None else ["observation"],
        **overrides,
    )


__all__ = ["make_record"]
