"""Fail-closed contract for the current owned-memory vocabulary."""

from __future__ import annotations

from daecore.memory.records.lifecycle import LIFECYCLE_POLICY_ID, TierMode


def test_current_tier_modes_are_exact() -> None:
    assert {mode.value for mode in TierMode} == {'auto'}
    assert LIFECYCLE_POLICY_ID == 'owned-lifecycle'
