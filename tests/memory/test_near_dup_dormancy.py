"""Near-duplicate identity behavior for dormant and retired records."""
from __future__ import annotations

from datetime import timedelta

import pytest

from daecore.memory.coordinates import Attention
from daecore.time_utils import utc_now as _utc_now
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
        with self.store._locked():
            records = self.store._engine._b._read_records()
            # Dormancy is a deadline in the past, not a flag.
            records[first.id].dormant_at = _utc_now() - timedelta(days=1)
            self.store._engine._b._write_records(records)
        before_dormant_at = self.store.get(first.id).dormant_at
        self._arm(threshold=0.93, probe=self._stub_probe(first.id, 0.99))
        returned = _remember_typed(self.store, INSIGHT_B, ['trap'])

        self.assertEqual(returned.id, first.id)
        # A dormant record is still CURRENT — dormancy bounds unsolicited
        # delivery, not existence — so it stays in the current listing.
        self.assertEqual([r.id for r in self._active_records()], [first.id])
        all_records = self.store.list_records(include_inactive=True)
        self.assertEqual(len(all_records), 1)
        dormant = all_records[0]
        # Suppression is not reaffirmation: a near-duplicate is a SIMILAR
        # phrasing, not proof the same insight was written again, so it must
        # not move the deadline and must not wake the record.
        self.assertIs(dormant.attention_state(), Attention.DORMANT)
        self.assertEqual(dormant.dormant_at, before_dormant_at)
        self.assertIn(INSIGHT_B, dormant.metadata.get('alternate_phrasings', []))
        # One event either way: `reinforced` is already non-qualifying, so a
        # dormant target needs no separate BLOCKED branch to stop it from
        # being revived — nothing on this path could revive it.
        self.assertEqual(self.store.list_events()[-1].event_type.value, 'reinforced')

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
