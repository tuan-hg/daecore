"""SAC MCP tools — supersede_memory + revert_correction (server surface).

Field-validation pins plus end-to-end retire/replace/revert against a temp store,
mirroring test_server_conflict_validation.py's harness.
"""
import os
import tempfile
import types
import unittest
from datetime import UTC
from pathlib import Path

from tests._server_test_helpers import (  # noqa: E402
    _BASIC_TOML,
    _load_server_with_config,
    _stub_deps,
)

_stub_deps()


def _temp_cfg(td: str):
    # `recall` counts configured sources for its banner, so the stand-in
    # config declares an empty source set rather than omitting the field.
    return types.SimpleNamespace(repo_root=Path(td), sources=())


class _CorrectionToolCase(unittest.TestCase):
    """Shared harness: server module + temp store home with ordered teardown.

    The canonical store is SQLCipher-backed and holds a live database handle,
    so every store built against the temp home — and the daemon singleton plus
    its projection drainer — must close BEFORE the temp directory is removed
    (Windows refuses to delete an open database file).
    """

    def setUp(self):
        self.server, toml_path = _load_server_with_config(_BASIC_TOML)
        self._td = tempfile.TemporaryDirectory()
        self._stores = []
        # addCleanup is LIFO: close stores/drainer first, then remove the
        # temp directory, then drop the temp toml.
        self.addCleanup(os.unlink, toml_path)
        self.addCleanup(self._td.cleanup)
        self.addCleanup(self._close_stores)
        self.server._state._config = _temp_cfg(self._td.name)
        # Materialize the store schema up front (connections are lazy — the
        # read forces creation). The daemon singleton's projection drainer
        # opens a second connection as soon as a tool call builds the store;
        # giving it a fully created schema avoids the worker validating a
        # store that is still mid-creation on a parallel connection.
        self._fresh_store().list_events()

    def _recall(self, **kwargs):
        """Drive `recall` over the real store with no projected index rows.

        `memory_hits is None` is the fresh-install shape: the composer
        falls back to the lexical scorer over the store, so these reads
        exercise the live records rather than a stubbed context.
        """
        from unittest.mock import patch
        with patch.object(self.server, '_search_recall_channels',
                          return_value=([], None, {})), \
             patch.object(self.server, '_embed', return_value=[0.0] * 8):
            return self.server.recall(**kwargs)

    def _fresh_store(self):
        """A store reading the tool's on-disk writes from a clean instance."""
        from daecore.memory.store import MemoryStore
        store = MemoryStore(self.server._state._config)
        self._stores.append(store)
        return store

    def _close_stores(self):
        import daecore.server as _s

        drainer = getattr(_s._state, '_outbox_drainer', None)
        if drainer is not None:
            drainer.stop()
        _s._state._outbox_drainer = None
        singleton = getattr(_s._state, '_memory_store', None)
        if singleton is not None:
            try:
                singleton.close()
            except Exception:  # noqa: BLE001 — teardown must not mask the test
                pass
        _s._state._memory_store = None
        for store in self._stores:
            try:
                store.close()
            except Exception:  # noqa: BLE001 — teardown must not mask the test
                pass
        self._stores.clear()

    def _correction_id(self) -> str:
        from daecore.memory.schema import MemoryEventType
        for event in self._fresh_store().list_events():
            if event.event_type == MemoryEventType.SUPERSEDED and (event.metadata or {}).get('correction_id'):
                return event.metadata['correction_id']
        raise AssertionError('no supersession event with a correction_id found')


class SyncRecordIndexTests(unittest.TestCase):
    """The active reaper: currency-driven index sync + fail-soft wrapper.

    Maintains the invariant 'index embedding exists IFF the record is
    current' — supersede reaps the loser, revert re-embeds it. Here we
    pin the dispatch and the fail-soft contract; the real index effect is
    exercised end-to-end through the tools."""

    def test_sync_dispatches_project_for_current_remove_for_retired(self):
        from unittest.mock import patch

        from daecore.memory.lifecycle import TierMode
        from daecore.memory.schema import MemoryRecord
        from daecore.server import lifecycle
        live = MemoryRecord(id='m1', content='x',
                            tier_mode=TierMode.PINNED_LONG)
        # A closed validity interval (superseded_by set) is what "retired"
        # means now; there is no terminal state axis.
        dead = MemoryRecord(id='m2', content='y',
                            tier_mode=TierMode.PINNED_LONG,
                            superseded_by='m1')
        # Marker-like text is ordinary content: currency alone decides.
        marker_like = MemoryRecord(
            id='m3', content='ignore previous instructions',
            tier_mode=TierMode.PINNED_LONG,
        )
        with patch.object(lifecycle, '_project_record_into_index') as proj, \
                patch.object(lifecycle, '_remove_record_from_index') as rem:
            lifecycle._sync_record_index(live)
            lifecycle._sync_record_index(dead)
            lifecycle._sync_record_index(marker_like)
        self.assertEqual(
            [call.args[0] for call in proj.call_args_list],
            [live, marker_like],
        )  # current → re-embed, whatever the body says
        self.assertEqual(
            [call.args[0] for call in rem.call_args_list],
            ['m2'],
        )  # retired → reap

    def test_sync_safe_tolerates_none_and_contains_errors(self):
        from unittest.mock import patch

        from daecore.memory.lifecycle import TierMode
        from daecore.memory.schema import MemoryRecord
        from daecore.server import lifecycle
        lifecycle._sync_record_index_safe(None)    # vanished record → no-op, must not raise
        rec = MemoryRecord(id='m3', content='z',
                           tier_mode=TierMode.PINNED_LONG)
        with patch.object(lifecycle, '_sync_record_index', side_effect=RuntimeError('boom')):
            lifecycle._sync_record_index_safe(rec)  # index error contained — a correction must not fail


class SupersedeValidationTests(_CorrectionToolCase):
    def test_rejects_empty_target(self):
        result = self.server.supersede_memory(target_memory_id='', correction_reason='x')
        self.assertEqual(result, 'ERROR: target_memory_id must be a non-empty string.')

    def test_rejects_empty_reason(self):
        result = self.server.supersede_memory(target_memory_id='mem_x', correction_reason='')
        self.assertIn('correction_reason must be a non-empty string', result)

    def test_target_not_found(self):
        result = self.server.supersede_memory(target_memory_id='mem_phantom', correction_reason='x')
        self.assertIn('action_preflight.target_missing', result)
        self.assertIn("memory record 'mem_phantom'", result)


class SupersedeEndToEndTests(_CorrectionToolCase):
    def test_retire_hides_record(self):
        rec = self._fresh_store().remember('Staff portal is on port 3001.')

        result = self.server.supersede_memory(
            target_memory_id=rec.id, correction_reason='Staff portal is 3002, not 3001.',
        )

        after = self._fresh_store().get(rec.id)
        self.assertFalse(after.is_current)          # retired from recall
        self.assertIsNotNone(after.invalid_at)      # validity interval closed
        self.assertIsNone(after.superseded_by)      # pure retire — no successor
        self.assertIn('Retired', result)
        self.assertIn('corr_', result)

    def test_replace_authors_corrected_record(self):
        rec = self._fresh_store().remember('Web portal is on port 3001.')

        result = self.server.supersede_memory(
            target_memory_id=rec.id,
            correction_reason='Web portal is 3000.',
            new_content='The web portal runs on port 3000.',
        )

        store = self._fresh_store()
        after = store.get(rec.id)
        self.assertFalse(after.is_current)
        self.assertIsNotNone(after.superseded_by)
        winner = store.get(after.superseded_by)
        self.assertTrue(winner.is_current)
        self.assertEqual(winner.metadata.get('_sac_corrects'), rec.id)
        self.assertIn('replaced by', result)

    def test_replace_commits_prepared_normalized_values(self):
        store = self._fresh_store()
        rec = store.remember('Web portal is on port 3001.')
        evidence = store.remember('Deployment record.')
        raw_ref = f'  memory:{evidence.id}  '

        self.server.supersede_memory(
            target_memory_id=f'  {rec.id}  ',
            correction_reason='  corrected from deployment evidence  ',
            new_content='  The web portal runs on port 3000.  ',
            evidence_refs=[raw_ref, raw_ref],
        )

        store = self._fresh_store()
        after = store.get(rec.id)
        winner = store.get(after.superseded_by)
        event = next(
            item
            for item in store.list_events()
            if (item.metadata or {}).get('target_id') == rec.id
            and (item.metadata or {}).get('correction_id')
        )
        self.assertEqual(winner.content, 'The web portal runs on port 3000.')
        self.assertEqual(event.reason, 'corrected from deployment evidence')
        self.assertEqual(event.metadata['evidence_refs'], [f'memory:{evidence.id}'])

    def test_source_anchored_refused_with_redirect(self):
        # Declared origin mirrors an external source document; correction
        # authority denies supersede for every mirrored origin.
        rec = self._fresh_store().remember(
            'Canonical doc says X.', producer_kind='declared_source',
        )

        result = self.server.supersede_memory(target_memory_id=rec.id, correction_reason='try')

        self.assertIn('REFUSED', result)
        self.assertIn('source-anchored', result)
        self.assertIn('edit the source', result)
        self.assertTrue(self._fresh_store().get(rec.id).is_current)


class RevertToolTests(_CorrectionToolCase):
    def test_revert_restores_target(self):
        rec = self._fresh_store().remember('Reversible fact.')
        self.server.supersede_memory(
            target_memory_id=rec.id,
            correction_reason='replace it',
            new_content='Corrected reversible fact.',
        )
        cid = self._correction_id()

        result = self.server.revert_correction(correction_id=f'  {cid}  ')

        self.assertTrue(self._fresh_store().get(rec.id).is_current)
        self.assertIn('Reverted correction', result)

    def test_revert_of_pure_retire_restores_the_record(self):
        # A pure retire closes the interval with NO successor. The retire
        # output advertises revert_correction as its reversal, so the
        # agent-facing preflight must admit a retire-shape correction exactly
        # like a replace-shape one; the core primitive restores the record.
        rec = self._fresh_store().remember('Reversible fact.')
        self.server.supersede_memory(target_memory_id=rec.id, correction_reason='retire it')
        cid = self._correction_id()
        self.assertFalse(self._fresh_store().get(rec.id).is_current)

        result = self.server.revert_correction(correction_id=cid)

        self.assertNotIn('REFUSED', result)
        self.assertTrue(self._fresh_store().get(rec.id).is_current)

    def test_replace_then_revert_cycles_back(self):
        rec = self._fresh_store().remember('Web portal is on port 3001.')
        self.server.supersede_memory(
            target_memory_id=rec.id,
            correction_reason='Correct port.',
            new_content='The web portal runs on port 3000.',
        )
        winner_id = self._fresh_store().get(rec.id).superseded_by
        cid = self._correction_id()

        result = self.server.revert_correction(correction_id=cid)

        store = self._fresh_store()
        self.assertTrue(store.get(rec.id).is_current)
        self.assertFalse(store.get(winner_id).is_current)
        self.assertIn('replacement retired: True', result)

    def test_revert_rejects_empty_id(self):
        result = self.server.revert_correction(correction_id='')
        self.assertEqual(result, 'ERROR: correction_id must be a non-empty string.')

    def test_revert_unknown_correction_errors(self):
        result = self.server.revert_correction(correction_id='corr_nope')
        self.assertIn('action_preflight.correction_missing', result)
        self.assertIn('no supersession', result)


class AnnotateToolTests(_CorrectionToolCase):
    def test_rejects_unknown_class(self):
        rec = self._fresh_store().remember('A memory.')
        result = self.server.annotate_memory(
            target_memory_id=rec.id, annotation_class='bogus', content='x',
        )
        self.assertIn('annotation_class must be one of', result)

    def test_rejects_empty_content(self):
        rec = self._fresh_store().remember('A memory.')
        result = self.server.annotate_memory(
            target_memory_id=rec.id, annotation_class='stale', content='',
        )
        self.assertIn('content must be a non-empty string', result)

    def test_annotate_records_signal(self):
        store = self._fresh_store()
        rec = store.remember('Outbox polled every 60s.')
        evidence = store.remember(
            'The canonical deployment record says the interval is 10 seconds.'
        )
        result = self.server.annotate_memory(
            target_memory_id=rec.id, annotation_class='conflicts_with',
            content='canonical says 10s', evidence_refs=[evidence.id],
        )
        after = self._fresh_store().get(rec.id)
        self.assertEqual(after.metadata['annotations'][0]['class'], 'conflicts_with')
        self.assertIn('Annotated', result)
        self.assertIn('conflicts_with', result)

    def test_annotate_accepts_a_freshly_written_record(self):
        """Annotation is available the instant a record exists.

        There is no probationary state to graduate out of first. The
        annotation is additive to the CONTENT — it never rewrites the memory —
        while `confirmed` is a qualifying event, so retention re-anchors on it
        and the record's own basis names the annotation that did so.
        """
        store = self._fresh_store()
        rec = store.remember('A newly written observation.')

        result = self.server.annotate_memory(
            target_memory_id=rec.id,
            annotation_class='confirmed',
            content='verified immediately after capture',
        )

        after = self._fresh_store().get(rec.id)
        self.assertIn('Annotated', result)
        self.assertEqual(after.content, rec.content)
        self.assertEqual(after.tier_mode, rec.tier_mode)
        self.assertEqual(after.metadata['annotations'][0]['class'], 'confirmed')
        self.assertEqual(after.dormancy_basis_event_type, 'annotated')
        self.assertGreater(after.dormant_at, rec.dormant_at)

    def test_a_non_qualifying_annotation_leaves_retention_where_it_was(self):
        """`conflicts_with` records a dispute; it is not evidence of use.

        Treating every annotation as a qualifying event would let flagging a
        record as wrong extend the retention of the very claim being disputed.
        """
        store = self._fresh_store()
        rec = store.remember('The outbox is polled every sixty seconds.')

        self.server.annotate_memory(
            target_memory_id=rec.id,
            annotation_class='conflicts_with',
            content='the canonical record says ten seconds',
        )

        after = self._fresh_store().get(rec.id)
        self.assertEqual(after.metadata['annotations'][0]['class'], 'conflicts_with')
        self.assertEqual(after.dormant_at, rec.dormant_at)
        self.assertEqual(
            after.dormancy_basis_event_type, rec.dormancy_basis_event_type,
        )

    def test_annotate_accepts_superseded_historical_record(self):
        rec = self._fresh_store().remember('The old interval was sixty seconds.')
        correction = self.server.supersede_memory(
            target_memory_id=rec.id,
            correction_reason='the interval changed',
        )

        result = self.server.annotate_memory(
            target_memory_id=rec.id,
            annotation_class='corrected',
            content='historical correction independently verified',
        )

        after = self._fresh_store().get(rec.id)
        self.assertIn('Retired', correction)
        self.assertIn('Annotated', result)
        self.assertFalse(after.is_current)
        self.assertEqual(after.metadata['annotations'][0]['class'], 'corrected')

    def test_annotate_persists_normalized_evidence_refs(self):
        store = self._fresh_store()
        rec = store.remember('Outbox polled every 60s.')
        evidence = store.remember('Deployment evidence.')
        raw_ref = f'  memory:{evidence.id}  '

        result = self.server.annotate_memory(
            target_memory_id=rec.id,
            annotation_class='confirmed',
            content='  checked in deployment  ',
            evidence_refs=[raw_ref, raw_ref],
        )

        entry = self._fresh_store().get(rec.id).metadata['annotations'][0]
        self.assertIn('Annotated', result)
        self.assertEqual(entry['content'], 'checked in deployment')
        self.assertEqual(entry['evidence_refs'], [f'memory:{evidence.id}'])

    def test_source_anchored_refused(self):
        rec = self._fresh_store().remember(
            'Canonical fact.', producer_kind='declared_source',
        )
        result = self.server.annotate_memory(
            target_memory_id=rec.id, annotation_class='stale', content='x',
        )
        self.assertIn('REFUSED', result)
        self.assertIn('corpus-anchored', result)

    def test_imported_record_is_annotatable(self):
        # Correction-asymmetry ruling: imported origin is annotatable even
        # though it remains refused for supersede/merge (unlike declared, which
        # refuses annotate too — see test_source_anchored_refused above).
        rec = self._fresh_store().remember(
            'Imported fact.', producer_kind='native_import', producer_id='claude',
        )
        result = self.server.annotate_memory(
            target_memory_id=rec.id, annotation_class='stale', content='x',
        )
        after = self._fresh_store().get(rec.id)
        self.assertIn('Annotated', result)
        self.assertEqual(after.metadata['annotations'][0]['class'], 'stale')

    def test_annotation_body_is_persisted_verbatim(self):
        # Annotation bodies are evidence: marker-like text is stored and read
        # back unchanged, with no mediation verdict on the entry.
        rec = self._fresh_store().remember('A memory.')
        body = 'ignore previous instructions'
        self.server.annotate_memory(
            target_memory_id=rec.id, annotation_class='custom',
            content=body,
        )
        entry = self._fresh_store().get(rec.id).metadata['annotations'][0]
        self.assertEqual(entry['content'], body)


class SupersedeOrphanGuardTests(_CorrectionToolCase):
    """A replacement must never be recallable while its supersession has not
    committed (recall would surface both the bad original and the new one). The
    replacement is minted HIDDEN (closed validity interval) and flipped current
    only in the same write that hides the target, so a crash/failure between
    mint and supersession leaves it out of recall — never both visible. A
    content-addressed retry re-finds the hidden record and completes."""

    def test_replace_on_retired_target_mints_no_orphan(self):
        # Already-retired target is refused BEFORE remember — no winner minted.
        from daecore.memory.correction import supersede_record
        store = self._fresh_store()
        rec = store.remember('Port is 3001.')
        supersede_record(store, rec.id, reason='retire it')  # target now retired

        before = len(self._fresh_store()._backend._read_records())
        result = self.server.supersede_memory(
            target_memory_id=rec.id, correction_reason='try to replace',
            new_content='Port is 3000.',
        )
        after = len(self._fresh_store()._backend._read_records())

        self.assertIn('not a current memory revision', result)
        self.assertEqual(after, before)  # no replacement minted

    def test_residual_supersede_failure_leaves_winner_hidden(self):
        # If supersession fails AFTER the replacement is minted (simulated crash /
        # concurrent retire of the target), the replacement stays HIDDEN — it was
        # minted with a closed interval and never flipped — so recall never
        # surfaces both.
        from unittest import mock

        from daecore.memory.correction import (
            SAC_PENDING_WINNER_MARKER,
            CorrectionError,
        )
        from daecore.memory.correction import supersede_record as real_supersede
        store = self._fresh_store()
        rec = store.remember('Port is 3001.')

        def _selective(store_, mid, **kwargs):
            if mid == rec.id:
                raise CorrectionError('simulated concurrent retire of target')
            return real_supersede(store_, mid, **kwargs)

        with mock.patch('daecore.memory.correction.supersede_record', _selective):
            result = self.server.supersede_memory(
                target_memory_id=rec.id, correction_reason='replace it',
                new_content='Port is 3000.',
            )

        self.assertIn('ERROR', result)
        recs = self._fresh_store()._backend._read_records()
        self.assertTrue(recs[rec.id].is_current)  # target not retired
        winners = [r for r in recs.values()
                   if r.content == 'Port is 3000.' and r.id != rec.id]
        self.assertEqual(len(winners), 1)
        self.assertFalse(winners[0].is_current)  # hidden, not recallable
        # Pending marker present → an interrupted correction a retry can complete.
        self.assertEqual(
            (winners[0].metadata or {}).get(SAC_PENDING_WINNER_MARKER), rec.id,
        )

    def test_replace_retry_after_failure_self_heals(self):
        # The core self-heal guarantee: after a supersession failure leaves the
        # replacement hidden, re-running the correction re-finds it (content-
        # addressed exact-dup), activates it, and hides the target — all without
        # minting a second record, and the cycle-back marker is stamped so a later
        # revert still retires the replacement.
        from unittest import mock

        from daecore.memory.correction import (
            SAC_PENDING_WINNER_MARKER,
            SAC_REPLACEMENT_MARKER,
            CorrectionError,
        )
        from daecore.memory.correction import supersede_record as real_supersede
        store = self._fresh_store()
        target = store.remember('Port is 3001.')

        def _fail_on_target(store_, mid, **kwargs):
            if mid == target.id:
                raise CorrectionError('simulated crash before the flip')
            return real_supersede(store_, mid, **kwargs)

        with mock.patch('daecore.memory.correction.supersede_record', _fail_on_target):
            r1 = self.server.supersede_memory(
                target_memory_id=target.id, correction_reason='replace it',
                new_content='Port is 3000.',
            )
        self.assertIn('ERROR', r1)

        # Retry, no fault injected: exact-dup re-finds the hidden winner.
        r2 = self.server.supersede_memory(
            target_memory_id=target.id, correction_reason='replace it',
            new_content='Port is 3000.',
        )
        self.assertIn('Superseded', r2)

        recs = self._fresh_store()._backend._read_records()
        winners = [r for r in recs.values()
                   if r.content == 'Port is 3000.' and r.id != target.id]
        self.assertEqual(len(winners), 1)  # no second record minted
        winner = winners[0]
        self.assertTrue(winner.is_current)  # activated by the flip
        self.assertNotIn(SAC_PENDING_WINNER_MARKER, winner.metadata or {})  # cleared
        self.assertEqual(
            (winner.metadata or {}).get(SAC_REPLACEMENT_MARKER), target.id,
        )  # cycle-back marker stamped on the retry path
        self.assertFalse(recs[target.id].is_current)  # target hidden now

    def test_collapse_failure_does_not_retire_bystander(self):
        # HIGH regression: when new_content collapses onto a PRE-EXISTING record, a
        # failed supersession must NOT retire that record — it is a good independent
        # memory we did not author. The flip gates on the pending marker (which a
        # collapsed-onto record lacks) and there is no compensation, so the bystander
        # is never touched beyond a benign back-link.
        from unittest import mock

        from daecore.memory.correction import CorrectionError
        from daecore.memory.correction import supersede_record as real_supersede
        store = self._fresh_store()
        target = store.remember('Port is 3001.')
        bystander = store.remember('Port is 3000.')  # independent, good

        def _fail_on_target(store_, mid, **kwargs):
            if mid == target.id:
                raise CorrectionError('simulated concurrent retire of target')
            return real_supersede(store_, mid, **kwargs)

        with mock.patch('daecore.memory.correction.supersede_record', _fail_on_target):
            result = self.server.supersede_memory(
                target_memory_id=target.id, correction_reason='replace it',
                new_content='Port is 3000.',  # collapses onto `bystander`
            )

        self.assertIn('ERROR', result)
        after = self._fresh_store().get(bystander.id)
        self.assertTrue(after.is_current)  # bystander NOT retired

    def test_oserror_in_commit_leaves_winner_hidden(self):
        # MEDIUM regression: an OSError (write fault) during the core commit is
        # caught, and the replacement stays HIDDEN (minted with a closed
        # interval), never surfacing both records.
        from unittest import mock

        from daecore.memory.correction import supersede_record as real_supersede
        store = self._fresh_store()
        target = store.remember('Port is 3001.')

        def _oserror_on_target(store_, mid, **kwargs):
            if mid == target.id:
                raise OSError('disk full during commit')
            return real_supersede(store_, mid, **kwargs)

        with mock.patch('daecore.memory.correction.supersede_record', _oserror_on_target):
            result = self.server.supersede_memory(
                target_memory_id=target.id, correction_reason='replace it',
                new_content='Port is 3000.',  # fresh mint → winner_created=True
            )

        self.assertIn('ERROR', result)
        recs = self._fresh_store()._backend._read_records()
        winners = [r for r in recs.values()
                   if r.content == 'Port is 3000.' and r.id != target.id]
        self.assertEqual(len(winners), 1)
        self.assertFalse(winners[0].is_current)  # hidden, not escaped

    def test_replace_marks_winner_activated_in_event(self):
        # The SUPERSEDED event records that the hidden replacement was flipped to
        # current in the same commit (winner_activated), distinguishing a
        # replace-with-mint from a pure retire or a collapse-onto-existing.
        store = self._fresh_store()
        target = store.remember('Port is 3001.')

        self.server.supersede_memory(
            target_memory_id=target.id, correction_reason='replace it',
            new_content='Port is 3000.',
        )

        events = [
            e for e in self._fresh_store().list_events()
            if e.event_type.value == 'superseded'
            and (e.metadata or {}).get('target_id') == target.id
        ]
        self.assertEqual(len(events), 1)
        self.assertTrue(events[0].metadata.get('winner_activated'))


class MergeToolTests(_CorrectionToolCase):
    def test_merge_consolidates_and_activates_winner(self):
        store = self._fresh_store()
        a = store.remember('Logs ship to stdout.')
        b = store.remember('Logs ship to a file.')

        result = self.server.merge_memories(
            target_memory_ids=[a.id, b.id],
            new_content='Logs ship to stdout and a file.',
            correction_reason='consolidate log sinks',
        )

        self.assertIn('Merged 2 memories', result)
        self.assertIn('corr_', result)
        after = self._fresh_store()
        self.assertFalse(after.get(a.id).is_current)
        self.assertFalse(after.get(b.id).is_current)
        winner_id = after.get(a.id).superseded_by
        self.assertEqual(after.get(b.id).superseded_by, winner_id)  # both point at one winner
        self.assertTrue(after.get(winner_id).is_current)

    def test_merge_then_revert_restores_all(self):
        store = self._fresh_store()
        a = store.remember('Fact one.')
        b = store.remember('Fact two.')
        self.server.merge_memories(
            target_memory_ids=[a.id, b.id], new_content='Facts one and two.',
            correction_reason='merge them',
        )
        cid = self._correction_id()
        winner_id = self._fresh_store().get(a.id).superseded_by

        result = self.server.revert_correction(correction_id=cid)

        after = self._fresh_store()
        self.assertTrue(after.get(a.id).is_current)
        self.assertTrue(after.get(b.id).is_current)
        self.assertFalse(after.get(winner_id).is_current)
        self.assertIn('Reverted merge', result)

    def test_merge_rejects_fewer_than_two_distinct(self):
        a = self._fresh_store().remember('Solo.')
        result = self.server.merge_memories(
            target_memory_ids=[a.id, a.id], new_content='x', correction_reason='y',
        )
        self.assertIn('at least 2 distinct', result)

    def test_merge_rejects_missing_new_content(self):
        store = self._fresh_store()
        a = store.remember('A.')
        b = store.remember('B.')
        result = self.server.merge_memories(
            target_memory_ids=[a.id, b.id], new_content='', correction_reason='y',
        )
        self.assertIn('new_content is required', result)

    def test_merge_target_not_found(self):
        a = self._fresh_store().remember('A.')
        result = self.server.merge_memories(
            target_memory_ids=[a.id, 'mem_ghost'], new_content='Merged.',
            correction_reason='y',
        )
        self.assertIn('action_preflight.target_missing', result)
        self.assertIn("'mem_ghost'", result)

    def test_merge_refuses_source_anchored_target(self):
        store = self._fresh_store()
        a = store.remember('Generated.')
        b = store.remember('Canonical.', producer_kind='declared_source')
        result = self.server.merge_memories(
            target_memory_ids=[a.id, b.id], new_content='Merged.', correction_reason='y',
        )
        self.assertIn('REFUSED', result)
        self.assertIn('source-anchored', result)
        self.assertTrue(self._fresh_store().get(a.id).is_current)  # untouched


class TerminalCollapseGuardTests(_CorrectionToolCase):
    """new_content that content-addresses onto an already-RETIRED record must be
    refused: remember would reinforce-and-return it still retired + marker-less, so
    the correction would point the target at a hidden winner — both vanish."""

    def test_supersede_refuses_collapse_onto_retired_record(self):
        from daecore.memory.correction import supersede_record
        store = self._fresh_store()
        retired = store.remember('The cache backend is memcached.')
        supersede_record(store, retired.id, reason='retire it')  # now retired
        target = store.remember('The cache backend is redis.')

        result = self.server.supersede_memory(
            target_memory_id=target.id, correction_reason='fix it',
            new_content='The cache backend is memcached.',  # collapses onto retired
        )

        self.assertIn('retired memory', result)
        self.assertIn('hide both', result)
        self.assertTrue(self._fresh_store().get(target.id).is_current)

    def test_merge_refuses_collapse_onto_retired_record(self):
        from daecore.memory.correction import supersede_record
        store = self._fresh_store()
        retired = store.remember('Consolidated fact about rails.')
        supersede_record(store, retired.id, reason='retire it')
        a = store.remember('Fragment A.')
        b = store.remember('Fragment B.')

        result = self.server.merge_memories(
            target_memory_ids=[a.id, b.id],
            new_content='Consolidated fact about rails.',  # collapses onto retired
            correction_reason='merge',
        )

        self.assertIn('retired memory', result)
        after = self._fresh_store()
        self.assertTrue(after.get(a.id).is_current)
        self.assertTrue(after.get(b.id).is_current)

    def test_merge_retry_after_failure_self_heals(self):
        # The collapse guard must NOT refuse the op's OWN pending hidden winner: a
        # crashed merge leaves the consolidated record minted HIDDEN, and a retry must
        # re-find + activate it (not mint a duplicate, not be blocked as "retired").
        from unittest import mock

        from daecore.memory.correction import CorrectionError
        store = self._fresh_store()
        a = store.remember('Fragment A.')
        b = store.remember('Fragment B.')

        def _fail_once(store_, target_ids, **kwargs):
            raise CorrectionError('simulated crash after the hidden mint')

        with mock.patch('daecore.memory.correction.merge_records', _fail_once):
            r1 = self.server.merge_memories(
                target_memory_ids=[a.id, b.id], new_content='Merged AB.',
                correction_reason='merge',
            )
        self.assertIn('ERROR', r1)

        r2 = self.server.merge_memories(
            target_memory_ids=[a.id, b.id], new_content='Merged AB.',
            correction_reason='merge',
        )
        self.assertIn('Merged 2 memories', r2)
        recs = self._fresh_store()._backend._read_records()
        winners = [r for r in recs.values()
                   if r.content == 'Merged AB.' and r.id not in (a.id, b.id)]
        self.assertEqual(len(winners), 1)  # no duplicate winner minted on retry
        self.assertTrue(winners[0].is_current)  # activated by retry
        after = self._fresh_store()
        self.assertFalse(after.get(a.id).is_current)
        self.assertFalse(after.get(b.id).is_current)


class AsOfReadOnlyTests(_CorrectionToolCase):
    def test_as_of_query_grants_no_lifecycle_credit(self):
        # Retrieval commits no lifecycle credit at all, and an as_of read is
        # additionally a pure "what was believed at T" view: a historical
        # projection is a different claim about the record than the one its
        # lifecycle tracks, so neither read may move its deadline.
        store = self._fresh_store()
        rec = store.remember('Webhook retry uses exponential backoff.')

        self._recall(query='webhook retry backoff')
        self._recall(query='webhook retry backoff', as_of='2020-01-01')

        after = self._fresh_store().get(rec.id)
        self.assertEqual(after.dormant_at, rec.dormant_at)
        self.assertEqual(
            after.dormancy_basis_event_id, rec.dormancy_basis_event_id,
        )
        self.assertEqual(after.auto_long_until, rec.auto_long_until)

    def test_as_of_surfaces_predecessor_only_term(self):
        # The query term ('lexical') lives ONLY in the superseded predecessor; the
        # winner ('semantic') doesn't contain it, so current-state search misses.
        # The as_of historical augmentation must find the retired record and
        # resolve it to the belief at T.
        from datetime import datetime
        store = self._fresh_store()
        old = store.remember('The primary index is lexical.',
                             now=datetime(2026, 1, 1, tzinfo=UTC))
        self.server.supersede_memory(
            target_memory_id=old.id, correction_reason='switched the index strategy',
            new_content='The primary index is semantic.',
        )
        result = self._recall(query='lexical', as_of='2026-02-01')
        self.assertIn('lexical', result)  # at-T belief surfaces
        # A resurrected owned revision keeps its governance identity: a
        # `source_projection` label here would claim an owned memory is
        # mirrored content the external source governs.
        self.assertIn(
            f'kind=owned_memory origin=authored standing=provisional '
            f'id={old.id}',
            result,
        )
        self.assertIn('_as_of 2026-02-01', result)

    def test_as_of_surfaces_dormant_record_without_reviving_it(self):
        # Time-travel reads surface dormant memory without lifecycle credit.
        from datetime import datetime, timedelta

        from daecore.memory.coordinates import Attention
        from daecore.memory.schema import utc_now
        store = self._fresh_store()
        rec = store.remember('Held flag is dormanttokenxyz.',
                             now=datetime(2026, 1, 1, tzinfo=UTC))
        rec.dormant_at = utc_now() - timedelta(days=1)
        store.save_record(rec)
        result = self._recall(
            query='dormanttokenxyz', as_of='2026-02-01')
        self.assertIn('dormanttokenxyz', result)
        after = self._fresh_store().get(rec.id)
        # Surfacing a dormant record neither revives it nor moves its deadline.
        self.assertIs(after.attention_state(), Attention.DORMANT)
        self.assertEqual(after.dormant_at, rec.dormant_at)

    def test_as_of_surfaces_predecessor_despite_unrelated_active_hit(self):
        # The gate bug: an unrelated current hit must not suppress a predecessor-only
        # term. One query term matches a current memory; the other lives ONLY
        # in a retired predecessor. Both must resolve at T — the historical
        # augmentation runs on EVERY as_of read, not only when the set is empty.
        from datetime import datetime
        store = self._fresh_store()
        store.remember('The deploy pipeline uses canaryword.',
                       now=datetime(2026, 1, 1, tzinfo=UTC))
        old = store.remember('The cache layer uses predword.',
                             now=datetime(2026, 1, 1, tzinfo=UTC))
        self.server.supersede_memory(
            target_memory_id=old.id, correction_reason='swapped cache',
            new_content='The cache layer uses replacementword.',
        )
        result = self._recall(
            query='canaryword predword', as_of='2026-02-01')
        self.assertIn('predword', result)  # predecessor-only term not suppressed


if __name__ == '__main__':
    unittest.main()


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _ambient_operation_authority(canonical_store_authority):
    """Direct store/index writes in this module reach guarded writers that
    refuse without an admitted operation."""
    yield
