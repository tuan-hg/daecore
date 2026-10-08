"""Tier provenance is the mode, and it round-trips as the mode."""
from __future__ import annotations

import pytest

from daecore.memory.canonical.record_holds import VALIDATOR_IDENTITY
from daecore.memory.records.contracts import memory_id
from daecore.memory.records.lifecycle import TierMode
from daecore.memory.records.schema import (
    MEMORY_RECORD_VALIDATOR_REVISION,
    MEMORY_SCHEMA_VERSION,
    MemoryRecord,
)


def test_the_pin_is_the_mode_and_survives_a_round_trip() -> None:
    """`tier_pinned`/`tier_derivation` are gone; the mode says both.

    They existed because tier was STORED and something had to record whether
    an operator or a derivation put it there. Tier is now derived from the
    mode plus the clock, so the mode itself carries the provenance: `auto`
    means derived and `pinned_long` means an operator chose.
    """
    content = "x"
    record = MemoryRecord(
        id=memory_id(content), content=content, tier_mode=TierMode.PINNED_LONG,
    )
    payload = record.to_dict()

    assert "tier_pinned" not in payload
    assert "tier_derivation" not in payload
    assert "tier" not in payload
    assert payload["tier_mode"] == "pinned_long"

    restored = MemoryRecord.from_dict(payload)
    assert restored.tier_mode is TierMode.PINNED_LONG


@pytest.mark.parametrize(
    ("mode", "operator_chosen"),
    [
        (TierMode.AUTO, False),
        (TierMode.PINNED_LONG, True),
    ],
)
def test_every_mode_states_whether_an_operator_chose_it(mode, operator_chosen) -> None:
    record = MemoryRecord(id=memory_id("x"), content="x", tier_mode=mode)
    assert (record.tier_mode is not TierMode.AUTO) is operator_chosen
    # A mode always resolves to a tier; there is no unresolvable state.
    assert record.effective_tier() is not None


def test_validator_identity_tracks_additive_record_semantics() -> None:
    assert VALIDATOR_IDENTITY == (
        f'memory-record-schema-{MEMORY_SCHEMA_VERSION}-'
        f'validator-{MEMORY_RECORD_VALIDATOR_REVISION}'
    )
