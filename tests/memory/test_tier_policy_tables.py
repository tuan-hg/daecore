"""Completeness and ordering contracts for tier-keyed lifecycle policy."""
from __future__ import annotations

import pytest

from daecore.memory.records.lifecycle import (
    LONG_DORMANCY,
    SHORT_DORMANCY,
    Attention,
    MemoryTier,
    TierMode,
    dormancy_deadline,
    tier_for_mode,
)


def test_every_tier_has_a_dormancy_deadline() -> None:
    for tier in MemoryTier:
        assert dormancy_deadline(tier).total_seconds() > 0, tier


def test_tier_durability_is_strictly_ordered_short_long() -> None:
    assert dormancy_deadline(MemoryTier.SHORT) < dormancy_deadline(MemoryTier.LONG)
    assert dormancy_deadline(MemoryTier.SHORT) == SHORT_DORMANCY
    assert dormancy_deadline(MemoryTier.LONG) == LONG_DORMANCY


def test_every_tier_mode_resolves_to_a_tier() -> None:
    """No mode may fall off the end of the table under either promotion state."""
    for mode in TierMode:
        for auto_long in (False, True):
            assert tier_for_mode(mode, auto_long=auto_long) in set(MemoryTier)


def test_promotion_alone_decides_the_tier() -> None:
    """Manual pins are gone: a retired stored mode is refused, never read as auto."""
    assert tier_for_mode(TierMode.AUTO, auto_long=False) is MemoryTier.SHORT
    assert tier_for_mode(TierMode.AUTO, auto_long=True) is MemoryTier.LONG
    with pytest.raises(ValueError):
        tier_for_mode('pinned_long', auto_long=True)


def test_attention_is_a_two_state_axis() -> None:
    """The retired third state (candidate/established) has no successor."""
    assert {member.value for member in Attention} == {'active', 'dormant'}
