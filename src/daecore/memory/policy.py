"""Shared generated-memory visibility and durability policy helpers."""
from __future__ import annotations

from daecore.memory.coordinates import Attention
from daecore.memory.schema import MemoryRecord, MemoryTier

MAX_HALF_LIFE_MULTIPLIER = 4.0


def max_half_life_hours(tier: MemoryTier) -> float:
    from daecore.memory.schema import TIER_DEFAULT_HALF_LIFE_HOURS

    return TIER_DEFAULT_HALF_LIFE_HOURS[tier] * MAX_HALF_LIFE_MULTIPLIER


def clamp_half_life(tier: MemoryTier, value: float) -> float:
    return max(1.0, min(float(value), max_half_life_hours(tier)))


def is_activatable(record: MemoryRecord) -> bool:
    """Return whether ordinary lifecycle events may mutate ``record``."""

    return record.is_current and record.attention in {
        Attention.CANDIDATE,
        Attention.ESTABLISHED,
    }


def memory_context_filter_reason(
    record: MemoryRecord,
    *,
    include_candidates: bool = True,
    include_dormant: bool = True,
) -> str | None:
    """Revalidate one hydrated memory before reactive agent context.

    Candidate and dormant attention are visible by default; each explicit
    ``include_*=False`` is a caller-selected exclusion, and overload remains
    a durability signal that never acts as a second, implicit gate. Retired
    revisions stay hidden from current-state context unconditionally. This
    post-hydration check deliberately mirrors the index candidate predicate:
    canonical store state can advance before its projection does.
    """
    if not record.is_current:
        return 'retired_revision'
    if record.attention is Attention.DORMANT and not include_dormant:
        return 'dormant'
    if record.attention is Attention.CANDIDATE and not include_candidates:
        return 'candidate_filtered'
    return None
