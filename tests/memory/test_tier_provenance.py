"""The stored tier mode is always automatic, and a retired pin is refused."""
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


def test_the_stored_mode_is_auto_and_survives_a_round_trip() -> None:
    """`tier_pinned`/`tier_derivation` are gone: tier derives from promotion
    evidence plus the clock, so no stored field records who chose it."""
    content = "x"
    record = MemoryRecord(id=memory_id(content), content=content)
    payload = record.to_dict()

    assert "tier_pinned" not in payload
    assert "tier_derivation" not in payload
    assert "tier" not in payload
    assert payload["tier_mode"] == "auto"
    assert MemoryRecord.from_dict(payload).tier_mode is TierMode.AUTO


def test_a_stored_pin_is_refused_rather_than_read_as_automatic() -> None:
    """Store format 16 still admits the retired value; this build cannot interpret it."""
    payload = MemoryRecord(id=memory_id("x"), content="x").to_dict()
    payload["tier_mode"] = "pinned_long"

    with pytest.raises(ValueError):
        MemoryRecord.from_dict(payload)


def test_validator_identity_tracks_additive_record_semantics() -> None:
    assert VALIDATOR_IDENTITY == (
        f'memory-record-schema-{MEMORY_SCHEMA_VERSION}-'
        f'validator-{MEMORY_RECORD_VALIDATOR_REVISION}'
    )
