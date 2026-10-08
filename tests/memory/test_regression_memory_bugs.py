"""Regression tests for defects surfaced by the higher-tier memory pass.

``MemoryEvent.from_dict`` refuses a schema_version from the future, as its
``MemoryRecord`` sibling does, and a record whose stored content_type a later
schema retired still reads.
"""
from __future__ import annotations

import pytest

from daecore.memory.records.contracts import (
    MemoryEventType,
    memory_id,
)
from daecore.memory.records.schema import (
    MEMORY_SCHEMA_VERSION,
    MemoryEvent,
    MemoryRecord,
    TierMode,
)
from tests._helpers.evidence_ids import mem_ref


class MemoryEventFutureVersionGuardTests:
    """from_dict must reject a future schema_version, like its siblings."""

    def _payload(self, version: int) -> dict:
        from daecore.memory.records.contracts import memory_event_id
        return {
            'event_id': memory_event_id(),
            'record_id': mem_ref('rec-1'),
            'event_type': next(iter(MemoryEventType)).value,
            'created_at': '2026-01-01T00:00:00Z',
            'schema_version': version,
        }

    def test_current_version_accepted(self) -> None:
        ev = MemoryEvent.from_dict(self._payload(MEMORY_SCHEMA_VERSION))
        assert ev.schema_version == MEMORY_SCHEMA_VERSION

    def test_future_version_rejected(self) -> None:
        with pytest.raises(ValueError):
            MemoryEvent.from_dict(self._payload(MEMORY_SCHEMA_VERSION + 1))


class ContentTypeDerivationReadTests:
    """content_type is derived from content_types on every construction.

    A persisted stamp — retired ('design'), mismatched-but-valid
    ('decision' on an observation record), or junk — is ignored rather than
    trusted or raised on, so one divergent derived field can never poison
    ``read_records()`` (recall/reclassify/list all run ``from_dict`` on
    every row)."""

    def _payload(
        self,
        content_type: str,
        *,
        content_types: list[str] | None = None,
    ) -> dict:
        content = 'some design-doc knowledge'
        rec = MemoryRecord(
            id=memory_id(content), content=content,
            tier_mode=TierMode.PINNED_LONG, content_types=content_types or ['observation'],
        )
        data = rec.to_dict()
        data['content_type'] = content_type  # stamp a divergent value onto the row
        return data

    def test_persisted_stamp_is_ignored_in_favor_of_content_types(self) -> None:
        for stamp in ('design', 'decision', 'reference', 'totally-made-up'):
            rec = MemoryRecord.from_dict(self._payload(stamp))
            assert rec.content_type == 'observation'

    def test_content_types_drive_content_type(self) -> None:
        rec = MemoryRecord.from_dict(
            self._payload('observation', content_types=['decision'])
        )
        assert rec.content_type == 'decision'
