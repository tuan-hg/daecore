"""Regression tests for two defects surfaced by the higher-tier memory pass.

Bug 1: ``MemoryEvent.from_dict`` silently accepted a schema_version from the
future, unlike its ``MemoryRecord`` / ``MemoryEdge`` siblings (fail-open).
Bug 2: forget's ``_record_time`` read ``record.metadata[field]`` for the
``valid_at`` / ``observed_at`` selectors, but those are first-class record
fields never present in metadata — so ``forget --before --by valid_at``
silently matched nothing.
"""
from __future__ import annotations

import sys
import unittest
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.memory.forget import _record_time  # noqa: E402
from daecore.memory.schema import (  # noqa: E402
    MEMORY_SCHEMA_VERSION,
    MemoryEvent,
    MemoryEventType,
    MemoryRecord,
    MemoryTier,
)


class MemoryEventFutureVersionGuardTests(unittest.TestCase):
    """Bug 1: from_dict must reject a future schema_version, like its siblings."""

    def _payload(self, version: int) -> dict:
        return {
            'record_id': 'rec-1',
            'event_type': next(iter(MemoryEventType)).value,
            'schema_version': version,
        }

    def test_current_version_accepted(self) -> None:
        ev = MemoryEvent.from_dict(self._payload(MEMORY_SCHEMA_VERSION))
        self.assertEqual(ev.schema_version, MEMORY_SCHEMA_VERSION)

    def test_future_version_rejected(self) -> None:
        with self.assertRaises(ValueError):
            MemoryEvent.from_dict(self._payload(MEMORY_SCHEMA_VERSION + 1))


class RecordTimeFirstClassFieldTests(unittest.TestCase):
    """Bug 2: _record_time resolves first-class fields, metadata stays a fallback."""

    def _record(self, **kwargs) -> MemoryRecord:
        return MemoryRecord(id='r', content='c', tier=MemoryTier.LONG, **kwargs)

    def test_valid_at_resolves_from_first_class_field(self) -> None:
        dt = datetime(2026, 1, 1, tzinfo=UTC)
        self.assertEqual(_record_time(self._record(valid_at=dt), 'valid_at'), dt)

    def test_observed_at_resolves_from_first_class_field(self) -> None:
        dt = datetime(2026, 3, 3, tzinfo=UTC)
        self.assertEqual(_record_time(self._record(observed_at=dt), 'observed_at'), dt)

    def test_created_at_still_resolves(self) -> None:
        rec = self._record()
        self.assertEqual(_record_time(rec, 'created_at'), rec.created_at)

    def test_metadata_fallback_preserved_for_custom_field(self) -> None:
        # A field that is NOT a record attribute still resolves from metadata,
        # so the fix doesn't regress arbitrary custom date selectors.
        rec = self._record(metadata={'custom_ts': '2026-02-02T00:00:00Z'})
        resolved = _record_time(rec, 'custom_ts')
        self.assertEqual(resolved, datetime(2026, 2, 2, tzinfo=UTC))

    def test_unset_first_class_field_returns_none(self) -> None:
        # valid_at unset and absent from metadata → None (matches nothing).
        self.assertIsNone(_record_time(self._record(), 'valid_at'))


class RetiredContentTypeReadToleranceTests(unittest.TestCase):
    """A persisted record carrying a content_type retired by a later schema
    (the pre-5-facet 'design') must DESERIALIZE, not raise — one such record
    otherwise poisons the whole store, since read_records() runs from_dict on
    every row (recall/reclassify/list all crash). Coerce to the OBSERVATION
    residual; `reclassify --all` re-stamps it. Write-side enforcement
    (validate_record) is unaffected — see tests/memory/test_validation.py."""

    def _payload(self, content_type: str) -> dict:
        rec = MemoryRecord(
            id='mem_legacy', content='some legacy design-doc knowledge',
            tier=MemoryTier.LONG, types=['observation'], content_type='observation',
        )
        data = rec.to_dict()
        data['content_type'] = content_type  # stamp the retired value onto the row
        return data

    def test_retired_content_type_coerces_to_observation(self) -> None:
        rec = MemoryRecord.from_dict(self._payload('design'))
        self.assertEqual(rec.content_type, 'observation')

    def test_valid_content_type_is_preserved(self) -> None:
        # The coercion must be scoped to unknown values only.
        rec = MemoryRecord.from_dict(self._payload('decision'))
        self.assertEqual(rec.content_type, 'decision')

    def test_read_does_not_raise_on_any_unknown_content_type(self) -> None:
        for bogus in ('design', 'reference', 'note', 'totally-made-up'):
            MemoryRecord.from_dict(self._payload(bogus))  # no raise


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
