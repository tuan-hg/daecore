"""Cross-scope folded memories stay reachable under EITHER origin scope.

The content-only memory_id collapses the same insight written under different
scopes onto ONE record. Three writers fold such collisions:

  * the live exact-id-dup reinforce path (engine._reinforce_existing_locked),
  * the near-duplicate suppress-and-reinforce path (same method), and
  * the one-time content-rekey migration (content_rekey.content_rekey).

All three must record every contributing scope on the SINGLE key both scope
readers consult -- metadata['migration_alternate_scopes'] (search._scope_matches
and forget._scope_matches read ONLY that key). This file proves a folded memory
is reachable by scoped recall AND scoped forget under the loser scope for the
near-dup path and the migration path. (The exact-dup path is covered in
test_content_rekey.py::CrossScopeReinforceTests.)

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


def _scope_selector(scope: str) -> dict:
    return {'type': 'scope', 'scope': scope}


class NearDupCrossScopeTests(unittest.TestCase):
    """Near-dup suppress-reinforce funnels through the same reinforce method,
    so a near-variant written under a different scope must also tag the survivor
    with the incoming scope on migration_alternate_scopes."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.store = MemoryStore(Path(self._tmp.name))
        # Suppress the active-workspace lookup so the origin axis is inert and
        # only the scope axis under test moves.
        import daecore.workspace.registry as reg
        self._orig = reg.resolve_active_workspace
        reg.resolve_active_workspace = lambda: None
        self.addCleanup(lambda: setattr(reg, 'resolve_active_workspace', self._orig))

    def tearDown(self):
        self._tmp.cleanup()

    def test_near_dup_cross_scope_records_alternate_scope(self):
        base = 'the retry budget must be bounded per provider call'
        survivor = _remember_typed(self.store, base, ['trap'], scope='repo-a')

        # Wire a FAKE probe: any incoming content maps to the seeded survivor at
        # a cosine above threshold. No embedder / no index / no ONNX.
        eng = self.store._engine
        eng._near_dup_enabled = True
        eng._near_dup_threshold = 0.5
        eng._near_dup_probe = lambda content: (survivor.id, 0.99)

        # A near-variant (different wording -> exact-id MISS -> near-dup gate)
        # written under repo-b. The write is suppressed and folded onto survivor.
        variant = 'retry budgets should be bounded for each provider call'
        result = _remember_typed(self.store, variant, ['trap'], scope='repo-b')

        recs = self.store.list_records(include_inactive=True)
        self.assertEqual(len(recs), 1, 'near-dup must suppress the second write')
        self.assertEqual(result.id, survivor.id)
        self.assertEqual(result.scope, 'repo-a')
        self.assertIn(
            'repo-b', result.metadata.get('migration_alternate_scopes', []),
        )
        # Reachable by scoped recall under the loser scope (query with words from
        # the stored content so there is token overlap).
        hits = search_memory(self.store, 'retry budget provider', scope='repo-b')
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].record.id, survivor.id)
        # And by scoped forget under the loser scope.
        self.assertTrue(_matches_selector(result, _scope_selector('repo-b')))
        self.assertTrue(_matches_selector(result, _scope_selector('repo-a')))


def _seed_record(content, *, rid, scope, idx):
    created = datetime(2026, 5, 1, 12, 0, 0, tzinfo=UTC) + timedelta(minutes=idx)
    rec = MemoryRecord(
        id=rid,
        content=content,
        tier=MemoryTier.LONG,
        state=MemoryState.ACTIVE,
        source='test',
        types=['trap'],
        scope=scope,
        created_at=created,
        updated_at=created,
        observed_at=created,
        last_activated_at=created,
        content_type='trap',
        epistemic_class='agent_authored',
        validation_status='unverified',
    )
    return rec


class ContentRekeyCrossScopeRecallForgetTests(unittest.TestCase):
    """The migration writer must fold loser scopes onto the canonical key, not a
    dead 'rekey_alternate_scopes' key, so scoped recall + scoped forget reach the
    survivor under either origin scope after the one-time collapse."""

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

    def test_migration_folds_loser_scope_onto_canonical_key(self):
        content = 'the ledger posting must net to zero across both legs'
        a = _seed_record(content, rid='mem_old_a', scope='repo-a', idx=0)
        b = _seed_record(content, rid='mem_old_b', scope='repo-b', idx=5)
        self._seed([a, b])

        result = content_rekey(self.store, apply=True)
        self.assertTrue(result['applied'])
        recs = self.store.list_records(include_inactive=True)
        self.assertEqual(len(recs), 1)
        survivor = recs[0]
        # Canonical key carries the loser scope; the dead keys are absent.
        self.assertIn(
            'repo-b', survivor.metadata.get('migration_alternate_scopes', []),
        )
        self.assertNotIn('rekey_alternate_scopes', survivor.metadata)
        # Scoped recall under the loser scope reaches the survivor.
        hits = search_memory(self.store, 'ledger posting net zero', scope='repo-b')
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].record.id, survivor.id)
        # Scoped forget under either scope targets it.
        self.assertTrue(_matches_selector(survivor, _scope_selector('repo-b')))
        self.assertTrue(_matches_selector(survivor, _scope_selector('repo-a')))


if __name__ == '__main__':
    unittest.main()
