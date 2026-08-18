"""Near-duplicate identity behavior for dormant and retired records."""
from __future__ import annotations

import pytest

from daecore.memory.coordinates import Attention
from tests.memory.test_near_dup_dedup import (
    INSIGHT_A,
    INSIGHT_B,
    _NearDupTestBase,
    _remember_typed,
)

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


class NearDuplicateLifecycleIdentityTests(_NearDupTestBase):
    def test_dormant_current_record_suppresses_without_revival(self):
        first = _remember_typed(self.store, INSIGHT_A, ['trap'])
        before_activation_count = first.activation_count
        with self.store._locked():
            records = self.store._engine._b._read_records()
            records[first.id].attention = Attention.DORMANT
            self.store._engine._b._write_records(records)
        self._arm(threshold=0.93, probe=self._stub_probe(first.id, 0.99))
        returned = _remember_typed(self.store, INSIGHT_B, ['trap'])

        self.assertEqual(returned.id, first.id)
        self.assertEqual(self._active_records(), [])
        all_records = self.store.list_records(include_inactive=True)
        self.assertEqual(len(all_records), 1)
        dormant = all_records[0]
        self.assertEqual(dormant.attention, Attention.DORMANT)
        self.assertEqual(dormant.activation_count, before_activation_count)
        self.assertIn(INSIGHT_B, dormant.metadata.get('alternate_phrasings', []))
        self.assertEqual(self.store.list_events()[-1].event_type.value, 'blocked')

    def test_retired_record_does_not_suppress_current_write(self):
        first = _remember_typed(self.store, INSIGHT_A, ['trap'])
        with self.store._locked():
            records = self.store._engine._b._read_records()
            records[first.id].invalid_at = records[first.id].updated_at
            self.store._engine._b._write_records(records)
        self._arm(threshold=0.93, probe=self._stub_probe(first.id, 0.99))
        inserted = _remember_typed(self.store, INSIGHT_B, ['trap'])

        self.assertNotEqual(inserted.id, first.id)
        self.assertEqual(len(self._active_records()), 1)
