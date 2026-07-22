"""Content-only memory identity: scope drops from `memory_id`, the same insight
across workspaces is ONE corroborated record, and a one-time backend-mediated
migration folds pre-existing same-content dups onto a survivor.

Fixture stores only — never the live store.
"""
from __future__ import annotations

import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.fixture(autouse=True)
def _isolate_daemon_endpoint(monkeypatch):
    from daecore.scripts import mcp_launcher

    monkeypatch.setattr(
        mcp_launcher,
        'daemon_endpoint_alive',
        lambda *_args, **_kwargs: False,
    )

from daecore.memory import MemoryStore  # noqa: E402
from daecore.memory import schema as _schema  # noqa: E402
from daecore.memory.schema import (  # noqa: E402
    MemoryRecord,
    MemoryState,
    MemoryTier,
    memory_id,
)

_TEST_FACETS = ('trap', 'decision', 'constraint', 'mechanism', 'procedure')

def _remember_typed(store, content, types, **kw):
    """Write a record with EXACTLY `types` as its facet set, deterministically."""
    test_facet_confidence = kw.pop('confidence', None)
    posteriors = {f: (0.95 if f in types else 0.02) for f in _TEST_FACETS}
    if test_facet_confidence is not None:
        posteriors[types[0]] = test_facet_confidence
    return store.remember(
        content, types=list(types), facet_posteriors=posteriors,
        classifier_version='test-clf', tau_version='test-tau', **kw,
    )


def _record(content, *, workspace_id=None, idx=0, **kw):
    created = datetime(2026, 5, 1, 12, 0, 0, tzinfo=UTC) + timedelta(minutes=idx)
    return MemoryRecord(
        id=f'mem_seed_{idx:04d}',
        content=content,
        tier=MemoryTier.LONG,
        state=MemoryState.ACTIVE,
        source='test',
        types=kw.pop('types', ['trap']),
        workspace_id=workspace_id,
        created_at=created,
        updated_at=created,
        observed_at=created,
        last_activated_at=created,
        content_type='trap',
        epistemic_class=kw.pop('epistemic_class', 'agent_authored'),
        validation_status=kw.pop('validation_status', 'unverified'),
        **kw,
    )


class MemoryIdContentOnlyTests(unittest.TestCase):
    def test_memory_id_is_content_only(self):
        # Single-arg signature: the id is content-addressed over NORMALIZED
        # content alone (whitespace-collapsed, lowercased) — no other axis
        # participates in identity.
        c = 'an insight about retry budgets'
        self.assertEqual(memory_id(c), memory_id('  An  insight about retry budgets '))
        self.assertNotEqual(memory_id(c), memory_id('a different insight'))

    def test_legacy_memory_ids_symbol_removed(self):
        # The standing legacy dual-read probe must be gone (clean break).
        self.assertFalse(hasattr(_schema, 'legacy_memory_ids'))


class CrossWorkspaceReinforceTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.store = MemoryStore(Path(self._tmp.name))

    def tearDown(self):
        self._tmp.cleanup()

    def _patch_origin(self, value):
        # The reinforce branch resolves the incoming origin via a late import of
        # resolve_active_workspace; patch it on the registry module.
        import daecore.workspace.registry as reg
        self._orig = reg.resolve_active_workspace
        reg.resolve_active_workspace = lambda: value
        self.addCleanup(lambda: setattr(reg, 'resolve_active_workspace', self._orig))

    def test_cross_workspace_writes_collapse_to_one_record(self):
        c = 'same content from two workspaces reinforces one record'
        _remember_typed(self.store, c, ['trap'], workspace_id='ws-a')
        _remember_typed(self.store, c, ['trap'], workspace_id='ws-b')
        recs = self.store.list_records(include_inactive=True)
        self.assertEqual(len(recs), 1)

    def test_cross_origin_remember_keeps_classifier_score_stable(self):
        c = 'cross-origin corroboration body'
        self._patch_origin('ws-aaaa')
        first = _remember_typed(self.store, c, ['trap'], confidence=0.8)
        self.assertEqual(first.corroboration_count, 1)
        base_conf = first.facet_confidence
        # New origin -> corroboration_count climbs; the first stamp stays fixed.
        import daecore.workspace.registry as reg
        reg.resolve_active_workspace = lambda: 'ws-bbbb'
        again = _remember_typed(self.store, c, ['trap'], confidence=0.99)
        self.assertEqual(again.corroboration_count, 2)
        self.assertAlmostEqual(again.facet_confidence, base_conf, places=6)

    def test_same_origin_re_remember_does_not_bump_corroboration(self):
        c = 'same-origin re-remember body'
        self._patch_origin('ws-aaaa')
        _remember_typed(self.store, c, ['trap'])
        again = _remember_typed(self.store, c, ['trap'])  # identical origin
        self.assertEqual(again.corroboration_count, 1)

    def test_exact_dup_cross_workspace_records_corroboration_origin(self):
        # The exact-id-dup reinforce path records the incoming origin on the
        # canonical key for attribution and operator-side forget selection.
        from daecore.memory.forget import _matches_selector
        from daecore.memory.search import search_memory
        c = 'exact-dup cross-workspace insight body'
        _remember_typed(self.store, c, ['trap'], workspace_id='ws-a')
        survivor = _remember_typed(self.store, c, ['trap'], workspace_id='ws-b')
        recs = self.store.list_records(include_inactive=True)
        self.assertEqual(len(recs), 1)
        self.assertEqual(survivor.workspace_id, 'ws-a')  # first write owns attribution
        self.assertIn('ws-b', survivor.metadata.get('corroboration_origins', []))
        # Recall is installation-global, independent of attribution.
        hits = search_memory(self.store, c)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].record.id, survivor.id)
        # Workspace forget selector under the LOSER origin targets it.
        self.assertTrue(_matches_selector(survivor, {'type': 'workspace', 'workspace_id': 'ws-b'}))
        # And still under the primary origin.
        self.assertTrue(_matches_selector(survivor, {'type': 'workspace', 'workspace_id': 'ws-a'}))


class CorroborationRoundTripTests(unittest.TestCase):
    def test_corroboration_count_round_trips(self):
        rec = _record('round-trip body', idx=1)
        rec.corroboration_count = 4
        rec.metadata['corroboration_origins'] = ['ws-a', 'ws-b', 'ws-c', 'repo-x']
        again = MemoryRecord.from_dict(rec.to_dict())
        self.assertEqual(again.corroboration_count, 4)
        self.assertEqual(
            again.metadata['corroboration_origins'], ['ws-a', 'ws-b', 'ws-c', 'repo-x'],
        )

    def test_legacy_record_defaults_corroboration_to_one(self):
        rec = _record('legacy body', idx=2)
        d = rec.to_dict()
        del d['corroboration_count']
        again = MemoryRecord.from_dict(d)
        self.assertEqual(again.corroboration_count, 1)


@pytest.mark.usefixtures('offline_store_replacement_authority')
class ContentRekeyMigrationTests(unittest.TestCase):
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

    def _two_workspace_dups(self, content='dup content body'):
        a = _record(content, workspace_id='ws-a', idx=0)
        a.id = 'mem_old_a'
        a.recall_count = 2
        a.facet_posteriors = {'trap': 0.6}
        a.classifier_version = 'test-classifier-v1'
        a.tau_version = 'test-tau-v1'
        a.facet_confidence = 0.6
        b = _record(content, workspace_id='ws-b', idx=5)
        b.id = 'mem_old_b'
        b.recall_count = 3
        b.facet_posteriors = {'trap': 0.9}
        b.classifier_version = 'test-classifier-v1'
        b.tau_version = 'test-tau-v1'
        b.facet_confidence = 0.9
        return a, b

    def test_dry_run_reports_group_and_does_not_mutate(self):
        a, b = self._two_workspace_dups()
        self._seed([a, b])
        from daecore.memory.migrations.content_rekey import content_rekey
        result = content_rekey(self.store, apply=False)
        self.assertEqual(result['merge_groups'], 1)
        self.assertEqual(result['records_removed'], 1)
        self.assertFalse(result['applied'])
        # Unchanged: both seeded ids still present.
        ids = {r.id for r in self.store.list_records(include_inactive=True)}
        self.assertEqual(ids, {'mem_old_a', 'mem_old_b'})

    def test_dry_run_does_not_acquire_mutation_locks(self):
        a, b = self._two_workspace_dups('read-only census body')
        records = {a.id: a, b.id: b}

        class ReadOnlyBackend:
            @staticmethod
            def _read_records():
                return records

        class ReadOnlyStore:
            _backend = ReadOnlyBackend()

            @staticmethod
            def _locked():
                raise AssertionError('dry-run census acquired the mutation lock')

        from daecore.memory.migrations.content_rekey import content_rekey

        result = content_rekey(ReadOnlyStore(), apply=False)

        self.assertEqual(result['merge_groups'], 1)
        self.assertFalse(result['applied'])

    def test_apply_merges_dups_and_folds_counters(self):
        a, b = self._two_workspace_dups('merge-fold body')
        a.successful_use_count = 1
        b.successful_use_count = 4
        self._seed([a, b])
        from daecore.memory.migrations.content_rekey import content_rekey
        result = content_rekey(self.store, apply=True)
        self.assertTrue(result['applied'])
        recs = self.store.list_records(include_inactive=True)
        self.assertEqual(len(recs), 1)
        s = recs[0]
        self.assertEqual(s.id, memory_id('merge-fold body'))
        self.assertEqual(s.recall_count, 5)          # 2 + 3 summed
        self.assertEqual(s.successful_use_count, 5)   # 1 + 4 summed
        # Rekey preserves the selected survivor's own classifier stamp; it no
        # longer max-merges an unrelated record's posterior.
        self.assertAlmostEqual(s.facet_confidence, 0.6)
        self.assertEqual(s.corroboration_count, 2)    # ws-a + ws-b
        self.assertIn('ws-a', s.metadata['corroboration_origins'])
        self.assertIn('ws-b', s.metadata['corroboration_origins'])
        # Survivor = lowest created_at = mem_old_a (idx 0 < idx 5); the loser
        # mem_old_b is recorded as merged-from + alternate provenance.
        self.assertIn('mem_old_b', s.metadata['rekey_merged_from'])
        # Loser origins land on 'corroboration_origins' (asserted above) — the
        # ONE key both workspace readers (search/forget _workspace_matches)
        # consult. No retired fold key is written.
        self.assertNotIn('migration_alternate_scopes', s.metadata)

    def test_apply_keeps_highest_trust_epistemic_class(self):
        # IMPORTED (low trust, outside floor) vs EXPERTISE_CANONICAL (canonical-
        # grade). Survivor must keep the canonical-grade class, never downgrade.
        a, b = self._two_workspace_dups('trust body')
        a.epistemic_class = 'imported'
        b.epistemic_class = 'expertise_canonical'
        self._seed([a, b])
        from daecore.memory.migrations.content_rekey import content_rekey
        content_rekey(self.store, apply=True)
        s = self.store.list_records(include_inactive=True)[0]
        self.assertEqual(s.epistemic_class, 'expertise_canonical')

    def test_type_union_rederives_score_from_survivor_stamp(self):
        a, b = self._two_workspace_dups('primary-facet-change body')
        a.types = ['mechanism']
        a.facet_posteriors = {'mechanism': 0.6}
        a.facet_confidence = 0.6
        b.types = ['constraint']
        b.facet_posteriors = {'constraint': 0.9}
        b.facet_confidence = 0.9
        self._seed([a, b])

        from daecore.memory.migrations.content_rekey import content_rekey

        content_rekey(self.store, apply=True)
        survivor = self.store.list_records(include_inactive=True)[0]
        self.assertEqual(survivor.types, ['mechanism', 'constraint'])
        # Constraint becomes primary, but it is not present in the selected
        # survivor's stamp.  The record must be marked for re-stamping rather
        # than borrowing the loser's posterior or retaining 0.6.
        self.assertIsNone(survivor.facet_confidence)

    def test_apply_remaps_event_and_link_fk_ids(self):
        a, b = self._two_workspace_dups('fk body')
        b.linked_memory_ids = ['mem_old_a']  # link onto the to-be-merged dup
        self._seed([a, b])
        from daecore.memory.schema import MemoryEvent, MemoryEventType
        with self.store._locked():
            self.store._backend._append_event_unlocked(MemoryEvent(
                record_id='mem_old_b',
                event_type=MemoryEventType.RECALLED,
                created_at=datetime(2026, 5, 1, 14, 0, 0, tzinfo=UTC),
                reason='pre-merge event on a loser id',
            ))
        from daecore.memory.migrations.content_rekey import content_rekey
        content_rekey(self.store, apply=True)
        survivor_id = memory_id('fk body')
        live_ids = {r.id for r in self.store.list_records(include_inactive=True)}
        self.assertEqual(live_ids, {survivor_id})
        # No event points at a vanished loser id.
        ev_record_ids = {e.record_id for e in self.store.list_events()}
        self.assertNotIn('mem_old_b', ev_record_ids)
        self.assertIn(survivor_id, ev_record_ids)
        # The survivor's own self-link is dropped (no dangling / self ref).
        survivor = self.store.get(survivor_id)
        self.assertNotIn(survivor_id, survivor.linked_memory_ids)

    def test_apply_is_idempotent(self):
        a, b = self._two_workspace_dups('idempotent body')
        self._seed([a, b])
        from daecore.memory.migrations.content_rekey import content_rekey
        content_rekey(self.store, apply=True)
        second = content_rekey(self.store, apply=True)
        self.assertEqual(second['merge_groups'], 0)
        self.assertEqual(second['records_removed'], 0)
        self.assertEqual(second['records_rekeyed'], 0)

    def test_apply_rekeys_stranded_singleton_no_merge_group(self):
        # The modal operator case: a normal single-repo store with legacy records
        # but NO cross-workspace dups. Every legacy id differs from the content-only id,
        # so a stranded singleton must still be re-keyed -- else a re-remember of
        # the same content creates a DUPLICATE instead of reinforcing.
        rec = _record('stranded singleton body', idx=0)
        rec.id = 'mem_stale_preR2_id'  # legacy qualified id (predates content-only)
        self._seed([rec])
        from daecore.memory.migrations.content_rekey import content_rekey
        # Dry run must NOT read as a no-op: records_rekeyed surfaces the work.
        dry = content_rekey(self.store, apply=False)
        self.assertEqual(dry['merge_groups'], 0)
        self.assertEqual(dry['records_rekeyed'], 1)
        result = content_rekey(self.store, apply=True)
        self.assertTrue(result['applied'])
        self.assertEqual(result['merge_groups'], 0)
        self.assertEqual(result['records_rekeyed'], 1)
        cid = memory_id('stranded singleton body')
        ids = {r.id for r in self.store.list_records(include_inactive=True)}
        self.assertEqual(ids, {cid})
        # A re-remember of the same content now REINFORCES (finds the survivor),
        # rather than fragmenting into a second record.
        import daecore.workspace.registry as reg
        _orig = reg.resolve_active_workspace
        reg.resolve_active_workspace = lambda: None
        try:
            _remember_typed(self.store, 'stranded singleton body', ['trap'])
        finally:
            reg.resolve_active_workspace = _orig
        self.assertEqual(len(self.store.list_records(include_inactive=True)), 1)

    def test_apply_rekeys_stranded_singleton_remaps_events(self):
        # A re-keyed singleton's events must be repointed onto the new id, not
        # left dangling on the stale legacy id.
        rec = _record('event remap singleton', idx=0)
        rec.id = 'mem_stale_with_event'
        self._seed([rec])
        from daecore.memory.schema import MemoryEvent, MemoryEventType
        with self.store._locked():
            self.store._backend._append_event_unlocked(MemoryEvent(
                record_id='mem_stale_with_event',
                event_type=MemoryEventType.RECALLED,
                created_at=datetime(2026, 5, 1, 14, 0, 0, tzinfo=UTC),
                reason='event on a stranded singleton',
            ))
        from daecore.memory.migrations.content_rekey import content_rekey
        content_rekey(self.store, apply=True)
        cid = memory_id('event remap singleton')
        ev_record_ids = {e.record_id for e in self.store.list_events()}
        self.assertNotIn('mem_stale_with_event', ev_record_ids)
        self.assertIn(cid, ev_record_ids)

    def test_apply_idempotent_after_pure_rekey(self):
        # After a pure-rekey pass (no merge groups), a second apply is a clean
        # no-op: zero groups AND zero needs-rekey.
        rec = _record('pure rekey idempotent body', idx=0)
        rec.id = 'mem_stale_pure'
        self._seed([rec])
        from daecore.memory.migrations.content_rekey import content_rekey
        content_rekey(self.store, apply=True)
        second = content_rekey(self.store, apply=True)
        self.assertEqual(second['merge_groups'], 0)
        self.assertEqual(second['records_rekeyed'], 0)
        self.assertEqual(second['records_removed'], 0)

    def test_merge_buries_live_under_quarantined_oldest(self):
        # Burial: oldest member is QUARANTINED (terminal), newer is ACTIVE. The
        # survivor must NOT silently resurface as ACTIVE -- most-restrictive wins,
        # and the mixed group is surfaced for manual review. The ACTIVE dup's
        # counters are preserved (folded) so the operator can reactivate.
        a, b = self._two_workspace_dups('bury-live body')
        a.state = MemoryState.QUARANTINED  # oldest (idx 0)
        b.state = MemoryState.ACTIVE       # newer (idx 5)
        self._seed([a, b])
        from daecore.memory.migrations.content_rekey import content_rekey
        result = content_rekey(self.store, apply=True)
        s = self.store.list_records(include_inactive=True)[0]
        self.assertEqual(s.state, MemoryState.QUARANTINED)
        self.assertEqual(len(result['manual_review']), 1)
        self.assertIn('rekey_mixed_liveness', s.metadata)

    def test_merge_does_not_resurrect_quarantined_newer(self):
        # Resurrection guard: oldest member is ACTIVE, a NEWER QUARANTINED dup
        # must NOT be silently discarded leaving an active survivor -- the
        # most-restrictive (quarantined) state is sticky regardless of which
        # member is oldest.
        a, b = self._two_workspace_dups('no-resurrect body')
        a.state = MemoryState.ACTIVE       # oldest (idx 0)
        b.state = MemoryState.QUARANTINED  # newer (idx 5)
        self._seed([a, b])
        from daecore.memory.migrations.content_rekey import content_rekey
        result = content_rekey(self.store, apply=True)
        s = self.store.list_records(include_inactive=True)[0]
        self.assertEqual(s.state, MemoryState.QUARANTINED)
        self.assertEqual(len(result['manual_review']), 1)

    def test_merge_suppressed_lifecycle_state_is_sticky(self):
        # lifecycle_state axis: a refuted member makes the survivor refuted even
        # if the survivor's own first-write lifecycle was active.
        a, b = self._two_workspace_dups('refuted-lifecycle body')
        a.lifecycle_state = 'active'    # oldest -> would-be survivor
        b.lifecycle_state = 'refuted'   # newer dead member
        self._seed([a, b])
        from daecore.memory.migrations.content_rekey import content_rekey
        result = content_rekey(self.store, apply=True)
        s = self.store.list_records(include_inactive=True)[0]
        self.assertEqual(s.lifecycle_state, 'refuted')
        self.assertEqual(len(result['manual_review']), 1)

    def test_merge_all_live_no_manual_review(self):
        # A group where every member is live produces no manual-review entry and
        # the survivor stays ACTIVE/active.
        a, b = self._two_workspace_dups('all-live body')
        self._seed([a, b])
        from daecore.memory.migrations.content_rekey import content_rekey
        result = content_rekey(self.store, apply=True)
        s = self.store.list_records(include_inactive=True)[0]
        self.assertEqual(s.state, MemoryState.ACTIVE)
        self.assertEqual(s.lifecycle_state, 'active')
        self.assertEqual(result['manual_review'], [])
        self.assertNotIn('rekey_mixed_liveness', s.metadata)


@pytest.mark.usefixtures('offline_store_replacement_authority')
class ContentRekeyDeferredMergeTests(unittest.TestCase):
    """``merge_collisions=False``: the automated-drain apply mode. Stranded
    singletons re-key; multi-record collision groups pass through untouched —
    a merge can bury a live record or fold cross-workspace metadata, so the
    automated path defers every collision to the operator's explicit apply."""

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

    def _two_workspace_dups(self, content='dup content body'):
        a = _record(content, workspace_id='ws-a', idx=0)
        a.id = 'mem_old_a'
        b = _record(content, workspace_id='ws-b', idx=5)
        b.id = 'mem_old_b'
        return a, b

    def test_census_reports_singleton_rekeys_separately_from_collisions(self):
        a, b = self._two_workspace_dups('collision body')
        single = _record('stranded singleton body', idx=9)
        single.id = 'mem_stranded_single'
        self._seed([a, b, single])
        from daecore.memory.migrations.content_rekey import content_rekey
        census = content_rekey(self.store, apply=False)
        self.assertEqual(census['merge_groups'], 1)
        self.assertEqual(census['records_rekeyed'], 3)   # every stale id
        self.assertEqual(census['singleton_rekeys'], 1)  # the safe subset

    def test_deferred_apply_rekeys_singletons_and_leaves_collisions_untouched(self):
        a, b = self._two_workspace_dups('deferred collision body')
        a.recall_count = 2
        b.recall_count = 3
        single = _record('deferred singleton body', idx=9)
        single.id = 'mem_stranded_single'
        self._seed([a, b, single])
        from daecore.memory.migrations.content_rekey import content_rekey
        result = content_rekey(self.store, apply=True, merge_collisions=False)
        self.assertTrue(result['applied'])
        self.assertEqual(result['merge_groups_deferred'], 1)
        self.assertEqual(result['records_removed'], 0)   # nothing merged
        self.assertEqual(result['records_rekeyed'], 1)   # the singleton only
        ids = {r.id for r in self.store.list_records(include_inactive=True)}
        self.assertEqual(
            ids,
            {'mem_old_a', 'mem_old_b', memory_id('deferred singleton body')},
        )
        # The deferred members are byte-untouched: counters not folded.
        by_id = {
            r.id: r for r in self.store.list_records(include_inactive=True)
        }
        self.assertEqual(by_id['mem_old_a'].recall_count, 2)
        self.assertEqual(by_id['mem_old_b'].recall_count, 3)

    def test_deferred_apply_previews_mixed_group_without_burying_live(self):
        a, b = self._two_workspace_dups('mixed deferred body')
        a.state = MemoryState.QUARANTINED  # dead member
        b.state = MemoryState.ACTIVE       # live member
        single = _record('companion singleton body', idx=9)
        single.id = 'mem_stranded_companion'
        self._seed([a, b, single])
        from daecore.memory.migrations.content_rekey import content_rekey
        result = content_rekey(self.store, apply=True, merge_collisions=False)
        self.assertEqual(len(result['manual_review']), 1)
        by_id = {
            r.id: r for r in self.store.list_records(include_inactive=True)
        }
        # The live member was NOT buried under the dead sibling's state.
        self.assertEqual(by_id['mem_old_b'].state, MemoryState.ACTIVE)
        self.assertNotIn('rekey_mixed_liveness', by_id['mem_old_b'].metadata)

    def test_deferred_apply_collision_only_store_writes_nothing(self):
        a, b = self._two_workspace_dups('collision-only body')
        self._seed([a, b])
        from daecore.memory.migrations.content_rekey import content_rekey
        before = self.store._backend.records_path.read_bytes()
        result = content_rekey(self.store, apply=True, merge_collisions=False)
        self.assertEqual(result['records_rekeyed'], 0)
        self.assertEqual(result['merge_groups_deferred'], 1)
        # No safe work existed, so the store was not rewritten at all.
        self.assertEqual(self.store._backend.records_path.read_bytes(), before)
        # The debt stays visible: a rerun censuses the same deferred group.
        census = content_rekey(self.store, apply=False)
        self.assertEqual(census['merge_groups'], 1)

    def test_explicit_full_apply_still_merges_after_a_deferral(self):
        a, b = self._two_workspace_dups('later merged body')
        self._seed([a, b])
        from daecore.memory.migrations.content_rekey import content_rekey
        content_rekey(self.store, apply=True, merge_collisions=False)
        result = content_rekey(self.store, apply=True)  # operator's explicit apply
        self.assertEqual(result['merge_groups'], 1)
        recs = self.store.list_records(include_inactive=True)
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0].id, memory_id('later merged body'))


@pytest.mark.usefixtures('offline_store_replacement_authority')
class ContentRekeyCrashRecoveryTests(unittest.TestCase):
    """Fault injection: kill the JSONL migration AFTER the records file is
    replaced but BEFORE events/edges, then prove a rerun replays the journal and
    fully repairs ALL reference types -- not the old half-migrated orphan + rerun
    no-op. Asserts the crash-safe-rerun invariant the lens requires."""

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

    def _seed_dups_with_event(self, content='crash body'):
        a = _record(content, workspace_id='ws-a', idx=0)
        a.id = 'mem_crash_a'
        b = _record(content, workspace_id='ws-b', idx=5)
        b.id = 'mem_crash_b'
        self._seed([a, b])
        from daecore.memory.schema import MemoryEvent, MemoryEventType
        with self.store._locked():
            self.store._backend._append_event_unlocked(MemoryEvent(
                record_id='mem_crash_b',
                event_type=MemoryEventType.RECALLED,
                created_at=datetime(2026, 5, 1, 14, 0, 0, tzinfo=UTC),
                reason='pre-crash event on a loser id',
            ))
        return content

    def test_crash_after_records_replace_leaves_journal_and_rerun_repairs(self):
        content = self._seed_dups_with_event()
        backend = self.store._backend
        survivor_id = memory_id(content)

        # Inject a crash: let the records file be replaced (first _apply_journal
        # step), then raise before events/edges land. The journal is already
        # durable at this point, so recovery has a full target to replay.
        real_atomic = backend._atomic_write_text
        state = {'writes': 0}

        def crashing_atomic(path, text):
            real_atomic(path, text)
            state['writes'] += 1
            if state['writes'] == 1:  # records.jsonl written; die before events
                raise RuntimeError('injected crash mid-rekey')

        backend._atomic_write_text = crashing_atomic
        from daecore.memory.migrations.content_rekey import content_rekey
        with self.assertRaises(RuntimeError):
            content_rekey(self.store, apply=True)
        backend._atomic_write_text = real_atomic

        # Crash signature: records are content-keyed, the journal still exists,
        # and the event still dangles on the vanished loser id (orphan window).
        self.assertTrue(backend.rekey_journal_path.exists())
        live_ids = {r.id for r in self.store.list_records(include_inactive=True)}
        self.assertEqual(live_ids, {survivor_id})
        ev_ids = {e.record_id for e in self.store.list_events()}
        self.assertIn('mem_crash_b', ev_ids)  # still orphaned pre-recovery

        # Rerun: recover_pending_rekey replays the journal BEFORE the census, so
        # the events are repaired and the journal cleared -- NOT a no-op.
        result = content_rekey(self.store, apply=True)
        self.assertTrue(result['applied'])
        self.assertFalse(backend.rekey_journal_path.exists())
        ev_ids = {e.record_id for e in self.store.list_events()}
        self.assertNotIn('mem_crash_b', ev_ids)
        self.assertIn(survivor_id, ev_ids)
        # Records still exactly the one survivor, no duplication on rerun.
        live_ids = {r.id for r in self.store.list_records(include_inactive=True)}
        self.assertEqual(live_ids, {survivor_id})

    def test_recover_pending_rekey_is_noop_with_no_journal(self):
        a, b = (
            _record('no-journal body', idx=0),
            _record('no-journal body', idx=5),
        )
        a.id, b.id = 'mem_nj_a', 'mem_nj_b'
        self._seed([a, b])
        backend = self.store._backend
        self.assertFalse(backend.rekey_journal_path.exists())
        with self.store._locked():
            self.assertFalse(backend.recover_pending_rekey())

    def test_corrupt_journal_is_cleared_not_crashed(self):
        # A torn/garbage journal must not wedge every future migration: recovery
        # drops it (the pre-apply backup is the recovery floor for a torn write)
        # and the migration proceeds.
        self._seed([_record('torn-journal body', idx=0)])
        backend = self.store._backend
        with self.store._locked():
            backend._ensure_dir()
        backend.rekey_journal_path.write_text('{ not valid json', encoding='utf-8')
        from daecore.memory.migrations.content_rekey import content_rekey
        result = content_rekey(self.store, apply=True)
        self.assertTrue(result['applied'])
        self.assertFalse(backend.rekey_journal_path.exists())


class ContentRekeyCliDispatchTests(unittest.TestCase):
    def setUp(self):
        import os
        # ignore_cleanup_errors: the config-resolved store may be the encrypted
        # SqlcipherBackend, whose store.enc handle can linger on Windows past the
        # test; the migration logic itself is verified by the assertions.
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self._prev_home = os.environ.get('DAECORE_HOME')
        os.environ['DAECORE_HOME'] = self._tmp.name

    def tearDown(self):
        import os
        if self._prev_home is None:
            os.environ.pop('DAECORE_HOME', None)
        else:
            os.environ['DAECORE_HOME'] = self._prev_home
        self._tmp.cleanup()

    def _args(self, apply):
        import types as _t
        return _t.SimpleNamespace(config=None, apply=apply)

    def _store(self):
        # Build the store the SAME way the handler does, so seed + handler agree
        # on backend + path (DAECORE_HOME-scoped, never the live store).
        from daecore.cli.common import _load_config
        return MemoryStore(_load_config(self._args(apply=False)))

    def test_dispatch_dry_run_then_apply(self):
        store = self._store()
        a = _record('cli dispatch body', workspace_id='ws-a', idx=0)
        a.id = 'mem_cli_a'
        b = _record('cli dispatch body', workspace_id='ws-b', idx=5)
        b.id = 'mem_cli_b'
        from daecore.operations.contract import Authority, Effect
        from daecore.operations.registry import INTERNAL_OPERATION_TYPES
        from daecore.operations.runtime import domain_authority_scope

        with domain_authority_scope(
            internal_operation_type=(
                INTERNAL_OPERATION_TYPES['canonical-store-mutation']
            ),
            authority=Authority.CANONICAL_STORE,
            effect=Effect.MUTATE,
        ):
            with store._locked():
                existing = store._backend._read_records()
                existing[a.id] = a
                existing[b.id] = b
                store._backend._write_records(existing)
        try:
            store.backend.close()
        except Exception:
            pass
        from daecore.cli.migration_v2_commands import cmd_migrate_content_rekey
        output = io.StringIO()
        with redirect_stdout(output):
            rc = cmd_migrate_content_rekey(self._args(apply=False))
        self.assertEqual(rc, 0)
        with redirect_stdout(output):
            rc = cmd_migrate_content_rekey(self._args(apply=True))
        self.assertEqual(rc, 0)
        rendered = output.getvalue()
        self.assertEqual(rendered.count('lifecycle: daecore store rekey'), 2)
        self.assertEqual(rendered.count('  Success! --'), 2)
        final = self._store()
        self.assertEqual(len(final.list_records(include_inactive=True)), 1)
        try:
            final.backend.close()
        except Exception:
            pass


if __name__ == '__main__':
    unittest.main()
