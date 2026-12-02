"""Memory events accept the current payload version and refuse a future one."""
from __future__ import annotations

import pytest

from daecore.memory.records.contracts import (
    MemoryEventType,
)
from daecore.memory.records.schema import (
    MEMORY_SCHEMA_VERSION,
    MemoryEvent,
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
