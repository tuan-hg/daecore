"""Pre-v3 stores keep tier-qualified record ids; the write path must
reinforce those records on identical content, never duplicate them."""
from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

from daecore.memory.schema import (
    MemoryTier,
    legacy_memory_ids,
    memory_id,
    normalize_content,
)
from daecore.memory.store import MemoryStore


def _legacy_id(content: str, tier: MemoryTier, scope: str | None = None) -> str:
    # The retired algorithm, reproduced byte-for-byte.
    key = f'{tier.value}\n{scope or ""}\n{normalize_content(content).lower()}'
    return 'mem_' + hashlib.sha256(key.encode('utf-8')).hexdigest()[:20]


class LegacyIdHelperTests(unittest.TestCase):
    def test_legacy_ids_match_the_retired_algorithm(self):
        content, scope = 'an old insight about retries', 'repo-a'
        self.assertEqual(
            legacy_memory_ids(content, scope),
            [_legacy_id(content, t, scope) for t in MemoryTier],
        )

    def test_legacy_ids_differ_from_the_tier_free_id(self):
        content = 'an old insight about retries'
        self.assertNotIn(memory_id(content), legacy_memory_ids(content))


class LegacyIdDedupTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.store = MemoryStore(Path(self._tmp.name))

    def tearDown(self):
        self._tmp.cleanup()

    def test_identical_content_reinforces_legacy_record(self):
        content = 'identical legacy insight body'
        # Seed a record, then rewrite its id on disk to the retired
        # tier-qualified form — the state of a store written before v3.
        seeded = self.store.remember(content, types=['trap'])
        old_id = _legacy_id(content, seeded.tier)
        records = self.store._engine._b._read_records()
        rec = records.pop(seeded.id)
        rec.id = old_id
        records[old_id] = rec
        self.store._engine._b._write_records(records)

        again = self.store.remember(content, types=['trap'])
        self.assertEqual(again.id, old_id)  # reinforced, not duplicated
        all_ids = [r.id for r in self.store.list_records()]
        self.assertEqual(len([i for i in all_ids if i in (old_id, memory_id(content))]), 1)


if __name__ == '__main__':
    unittest.main()
