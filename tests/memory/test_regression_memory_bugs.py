"""Regression tests for defects surfaced by the higher-tier memory pass.

Bug 1: ``MemoryEvent.from_dict`` silently accepted a schema_version from the
future, unlike its ``MemoryRecord`` / ``MemoryEdge`` siblings (fail-open).
Also covers read-tolerance for a record whose content_type was retired by a
later schema.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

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
