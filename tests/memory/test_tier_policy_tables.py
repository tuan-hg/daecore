"""Completeness and ordering contracts for tier-keyed lifecycle policy."""
from __future__ import annotations

from daecore.memory.decay import DEMOTE_THRESHOLDS
from daecore.memory.schema import (
    TIER_DEFAULT_HALF_LIFE_HOURS,
    TIER_DEFAULT_STRENGTH,
    MemoryTier,
)


def test_every_tier_has_lifecycle_parameters() -> None:
    for table_name, table in (
        ('TIER_DEFAULT_STRENGTH', TIER_DEFAULT_STRENGTH),
        ('TIER_DEFAULT_HALF_LIFE_HOURS', TIER_DEFAULT_HALF_LIFE_HOURS),
        ('DEMOTE_THRESHOLDS', DEMOTE_THRESHOLDS),
    ):
        for tier in MemoryTier:
            assert tier in table, f'MemoryTier.{tier.name} missing from {table_name}'


def test_tier_durability_is_strictly_ordered_short_long() -> None:
    assert (
        TIER_DEFAULT_HALF_LIFE_HOURS[MemoryTier.SHORT]
        < TIER_DEFAULT_HALF_LIFE_HOURS[MemoryTier.LONG]
    )
    assert DEMOTE_THRESHOLDS[MemoryTier.SHORT] > DEMOTE_THRESHOLDS[MemoryTier.LONG]
