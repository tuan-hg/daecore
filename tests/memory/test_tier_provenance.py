"""Compatibility contract for additive tier provenance fields."""
from __future__ import annotations

from daecore.memory import MemoryTier
from daecore.memory.record_holds import VALIDATOR_IDENTITY
from daecore.memory.schema import (
    MEMORY_RECORD_VALIDATOR_REVISION,
    MEMORY_SCHEMA_VERSION,
    MemoryRecord,
)


def test_pre_pin_payload_reads_as_unpinned_with_no_derivation_claim() -> None:
    payload = MemoryRecord(id="mem_legacy", content="x", tier=MemoryTier.SHORT).to_dict()
    del payload["tier_pinned"]
    del payload["tier_derivation"]

    record = MemoryRecord.from_dict(payload)

    assert record.tier_pinned is False
    assert record.tier_derivation is None
    assert record.to_dict()["tier_pinned"] is False


def test_validator_identity_tracks_additive_record_semantics() -> None:
    assert VALIDATOR_IDENTITY == (
        f'memory-record-v{MEMORY_SCHEMA_VERSION}-'
        f'{MEMORY_RECORD_VALIDATOR_REVISION}'
    )
