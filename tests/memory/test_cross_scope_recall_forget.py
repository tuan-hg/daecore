"""Cross-workspace folded memories stay reachable under EITHER origin workspace.

The content-only memory_id collapses the same insight written from different
workspaces onto ONE record. Three writers fold such collisions:

  * the live exact-id-dup reinforce path (engine._reinforce_existing_locked),
  * the near-duplicate suppress-and-reinforce path (same method), and
  * the one-time content-rekey migration (content_rekey.content_rekey).

All three must record every contributing origin on the SINGLE key the
workspace-scoped forget selector consults -- metadata['corroboration_origins']
(forget._workspace_matches reads ONLY that key beyond record.workspace_id;
recall needs no origin help since generated memory is installation-global on
the read side). This file proves a folded memory answers a workspace-selected
forget under the loser origin for the near-dup path and the migration path.
(The exact-dup path is covered in
test_content_rekey.py::CrossWorkspaceReinforceTests.)

Fixture stores only -- never the live store. A FAKE near-dup probe is injected
(no embedder, no ONNX), so this file is safe to run alongside others without the
native-classifier crash.
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.memory import MemoryStore  # noqa: E402
from daecore.memory.forget import _matches_selector  # noqa: E402
from daecore.memory.migrations.content_rekey import content_rekey  # noqa: E402
from daecore.memory.schema import (  # noqa: E402
    MemoryRecord,
    MemoryState,
    MemoryTier,
)
from daecore.memory.search import search_memory  # noqa: E402

_TEST_FACETS = ('trap', 'decision', 'constraint', 'mechanism', 'procedure')

def _remember_typed(store, content, types, **kw):
    """Write a record with EXACTLY `types` as its facet set, deterministically."""
    posteriors = {f: (0.95 if f in types else 0.02) for f in _TEST_FACETS}
    return store.remember(
        content, types=list(types), facet_posteriors=posteriors,
        classifier_version='test-clf', tau_version='test-tau', **kw,
    )


def _workspace_selector(workspace_id: str) -> dict:
    return {'type': 'workspace', 'workspace_id': workspace_id}


class NearDupCrossWorkspaceTests(unittest.TestCase):
    """Near-dup suppress-reinforce funnels through the same reinforce method,
    so a near-variant written from a different workspace must also tag the
    survivor with the incoming origin on corroboration_origins."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.store = MemoryStore(Path(self._tmp.name))

    def tearDown(self):
        self._tmp.cleanup()

    def test_near_dup_cross_workspace_records_corroboration_origin(self):
        base = 'the retry budget must be bounded per provider call'
        survivor = _remember_typed(self.store, base, ['trap'], workspace_id='ws-a')

        # Wire a FAKE probe: any incoming content maps to the seeded survivor at
        # a cosine above threshold. No embedder / no index / no ONNX.
        eng = self.store._engine
        eng._near_dup_enabled = True
        eng._near_dup_threshold = 0.5
        eng._near_dup_probe = lambda content: (survivor.id, 0.99)

        # A near-variant (different wording -> exact-id MISS -> near-dup gate)
        # written from ws-b. The write is suppressed and folded onto survivor.
        variant = 'retry budgets should be bounded for each provider call'
        result = _remember_typed(self.store, variant, ['trap'], workspace_id='ws-b')

        recs = self.store.list_records(include_inactive=True)
        self.assertEqual(len(recs), 1, 'near-dup must suppress the second write')
        self.assertEqual(result.id, survivor.id)
        self.assertEqual(result.workspace_id, 'ws-a')
        self.assertIn(
            'ws-b', result.metadata.get('corroboration_origins', []),
        )
        # Recall is installation-global; corroboration origins remain useful
        # attribution for the operator-only forget selector.
        hits = search_memory(self.store, 'retry budget provider')
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].record.id, survivor.id)
        # And by workspace forget selection under the loser origin.
        self.assertTrue(_matches_selector(result, _workspace_selector('ws-b')))
        self.assertTrue(_matches_selector(result, _workspace_selector('ws-a')))


def _seed_record(content, *, rid, workspace_id, idx):
    created = datetime(2026, 5, 1, 12, 0, 0, tzinfo=UTC) + timedelta(minutes=idx)
    rec = MemoryRecord(
        id=rid,
        content=content,
        tier=MemoryTier.LONG,
        state=MemoryState.ACTIVE,
        source='test',
        types=['trap'],
        workspace_id=workspace_id,
        created_at=created,
        updated_at=created,
        observed_at=created,
        last_activated_at=created,
        content_type='trap',
        epistemic_class='agent_authored',
        validation_status='unverified',
    )
    return rec


class ContentRekeyCrossWorkspaceRecallForgetTests(unittest.TestCase):
    """The migration writer must fold loser origins onto the canonical key so
    global recall + attributed forget reach the survivor after collapse."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.store = MemoryStore(Path(self._tmp.name))

    def tearDown(self):
        self._tmp.cleanup()

    def _seed(self, records):
        with self.store._locked():
            existing = self.store._backend._read_records()
            for r in records:
                existing[r.id] = r
            self.store._backend._write_records(existing)

    def test_migration_folds_loser_origin_onto_canonical_key(self):
        content = 'the ledger posting must net to zero across both legs'
        a = _seed_record(content, rid='mem_old_a', workspace_id='ws-a', idx=0)
        b = _seed_record(content, rid='mem_old_b', workspace_id='ws-b', idx=5)
        self._seed([a, b])

        result = content_rekey(self.store, apply=True)
        self.assertTrue(result['applied'])
        recs = self.store.list_records(include_inactive=True)
        self.assertEqual(len(recs), 1)
        survivor = recs[0]
        # Canonical key carries the loser origin; the retired fold key is absent.
        self.assertIn(
            'ws-b', survivor.metadata.get('corroboration_origins', []),
        )
        self.assertNotIn('migration_alternate_scopes', survivor.metadata)
        # Global recall reaches the survivor regardless of its origin.
        hits = search_memory(self.store, 'ledger posting net zero')
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].record.id, survivor.id)
        # Workspace forget selection under either origin targets it.
        self.assertTrue(_matches_selector(survivor, _workspace_selector('ws-b')))
        self.assertTrue(_matches_selector(survivor, _workspace_selector('ws-a')))


if __name__ == '__main__':
    unittest.main()


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _ambient_operation_authority(offline_store_replacement_authority):
    """Run every test in this module under the registered production
    capability for the surfaces it drives; direct backend and protocol
    writes are guarded and refuse without an admitted operation."""
    yield
