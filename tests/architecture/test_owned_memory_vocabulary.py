"""Fail-closed contract for the current owned-memory vocabulary."""

from __future__ import annotations

from daecore.cli.parser import build_parser
from daecore.memory.records.lifecycle import LIFECYCLE_POLICY_ID, TierMode
from tests._helpers.evidence_ids import mem_ref


def test_current_tier_modes_are_exact() -> None:
    assert {mode.value for mode in TierMode} == {'auto', 'pinned_long'}
    assert LIFECYCLE_POLICY_ID == 'owned-lifecycle'


def test_current_tier_actions_remain_invocable() -> None:
    for mode in ('auto', 'long'):
        parsed = build_parser().parse_args(['memory', 'tier', mem_ref('1'), mode])
        assert parsed.mode == mode
