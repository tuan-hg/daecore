"""Supersession-as-Correction (SAC) core tests — supersede + revert + authorship."""
from __future__ import annotations

import tempfile
import types
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path

from daecore.memory import MemoryStore, MemoryTier
from daecore.memory.correction import (
    SAC_MERGE_MARKER,
    SAC_PENDING_WINNER_MARKER,
    CorrectionError,
    annotate_record,
    annotations_for,
    author_chain,
    correction_summary,
    merge_records,
    revert_correction,
    supersede_record,
)
from daecore.memory.policy import TERMINAL_STATES
from daecore.memory.schema import MemoryEventType, MemoryState
from daecore.memory.search import score_memory

NOW = datetime(2026, 6, 24, tzinfo=UTC)


def _config(root: Path):
    return types.SimpleNamespace(repo_root=root)


def _store(td: str) -> MemoryStore:
    return MemoryStore(_config(Path(td)))


def _remember(store, content, **kw):
    kw.setdefault('tier', MemoryTier.LONG)
    kw.setdefault('now', NOW)
    test_facet_confidence = kw.pop('confidence', None)
    if test_facet_confidence is not None:
        kw['types'] = ['trap']
        kw['facet_posteriors'] = {'trap': test_facet_confidence}
        kw['classifier_version'] = 'test-classifier-v1'
        kw['tau_version'] = 'test-tau-v1'
    return store.remember(content, **kw)


def _mint_hidden_winner(store, content, pending_target_id, *, now=NOW):
    """Mirror the merge_memories tool's winner mint: a HIDDEN record
    (state=superseded, lifecycle 'active') carrying the pending marker so
    merge_records flips it ACTIVE in the same write that hides the targets."""
    return store.remember(
        content, tier=MemoryTier.LONG,
        state=MemoryState.SUPERSEDED, lifecycle_state='active',
        metadata={SAC_PENDING_WINNER_MARKER: pending_target_id}, now=now,
    )


class SupersedeRetireTests(unittest.TestCase):
    def test_retire_hides_from_recall_and_preserves_record(self):
        with tempfile.TemporaryDirectory() as td:
            store = _store(td)
            rec = _remember(store, 'The staff portal runs on port 3001.')

            result = supersede_record(
                store, rec.id, reason='Wrong — staff portal is 3002, not 3001.',
                runtime='claude', session='s1', now=NOW,
            )

            after = store.get(rec.id)
            # Both axes set coherently; recall hidden; content preserved on disk.
            self.assertEqual(after.state, MemoryState.SUPERSEDED)
            self.assertIn(after.state, TERMINAL_STATES)
            self.assertEqual(after.lifecycle_state, 'superseded')
            self.assertEqual(after.superseded_at, NOW)
            self.assertIsNone(after.superseded_by)  # pure retire — no winner
            self.assertIsNotNone(after.content)
            self.assertIsNone(score_memory(after, 'staff portal port', now=NOW))
            self.assertEqual(result['mode'], 'retire')

    def test_retire_emits_rich_event_with_snapshot(self):
        with tempfile.TemporaryDirectory() as td:
            store = _store(td)
            rec = _remember(store, 'Decimal precision is 2 places.', confidence=0.8)

            result = supersede_record(store, rec.id, reason='Precision is 4.', now=NOW)

            events = [
                e for e in store.list_events()
                if e.event_type == MemoryEventType.SUPERSEDED
                and (e.metadata or {}).get('correction_id') == result['correction_id']
            ]
            self.assertEqual(len(events), 1)
            meta = events[0].metadata
            self.assertEqual(meta['target_id'], rec.id)
            self.assertIsNone(meta['winner_id'])
            self.assertFalse(meta['replacement_created'])
            # Snapshot captures the pre-supersession state for revert.
            self.assertEqual(meta['snapshot']['state'], 'active')
            self.assertEqual(meta['snapshot']['lifecycle_state'], 'active')
            self.assertAlmostEqual(
                meta['snapshot']['facet_confidence'], 0.8, places=5
            )

    def test_retire_records_authorship_entry(self):
        with tempfile.TemporaryDirectory() as td:
            store = _store(td)
            rec = _remember(store, 'Outbox is polled every 60s.')
            result = supersede_record(
                store, rec.id, reason='Polled every 10s.',
                runtime='codex', session='abc', now=NOW,
            )
            chain = author_chain(store.get(rec.id))
            self.assertEqual(chain[-1]['action'], 'superseded')
            self.assertEqual(chain[-1]['runtime'], 'codex')
            self.assertEqual(chain[-1]['correction_id'], result['correction_id'])


class SupersedeReplaceTests(unittest.TestCase):
    def test_replace_links_winner_and_marks_replacement(self):
        with tempfile.TemporaryDirectory() as td:
            store = _store(td)
            old = _remember(store, 'Web portal port is 3001.')
            new = _remember(store, 'Web portal port is 3000.')

            result = supersede_record(
                store, old.id, reason='Correct port is 3000.',
                winner=new, winner_created=True, now=NOW,
            )

            old_after = store.get(old.id)
            new_after = store.get(new.id)
            self.assertEqual(old_after.state, MemoryState.SUPERSEDED)
            self.assertEqual(old_after.superseded_by, new.id)
            self.assertIn(old.id, new_after.linked_memory_ids)
            self.assertEqual(new_after.state, MemoryState.ACTIVE)
            self.assertEqual(result['mode'], 'replace')
            self.assertEqual(result['winner_id'], new.id)

    def test_replace_stamps_winner_correction_provenance(self):
        # Winner-side provenance (recall surfaces "corrected mem_X: <reason>" O(1)):
        # the reason + loser id are denormalized onto the winner at supersede time;
        # the superseded loser carries none.
        from daecore.memory.correction import correction_summary
        with tempfile.TemporaryDirectory() as td:
            store = _store(td)
            old = _remember(store, 'Web portal port is 3001.')
            new = _remember(store, 'Web portal port is 3000.')
            result = supersede_record(
                store, old.id, reason='Correct port is 3000.',
                winner=new, winner_created=True, now=NOW,
            )
            summary = correction_summary(store.get(new.id))
            self.assertIsNotNone(summary)
            self.assertEqual(summary['corrected_memory_id'], old.id)
            self.assertEqual(summary['reason'], 'Correct port is 3000.')
            self.assertEqual(summary['correction_id'], result['correction_id'])
            self.assertIsNone(correction_summary(store.get(old.id)))

    def test_cannot_supersede_self(self):
        with tempfile.TemporaryDirectory() as td:
            store = _store(td)
            rec = _remember(store, 'Self-referential record.')
            with self.assertRaises(CorrectionError):
                supersede_record(store, rec.id, reason='x', winner=rec, now=NOW)


class SupersedeRefusalTests(unittest.TestCase):
    def test_refuses_source_anchored_classes(self):
        for klass in ('canonical', 'imported', 'expertise_canonical'):
            with tempfile.TemporaryDirectory() as td:
                store = _store(td)
                rec = _remember(store, f'Source-anchored {klass} record.', epistemic_class=klass)
                with self.assertRaises(CorrectionError):
                    supersede_record(store, rec.id, reason='try to correct', now=NOW)
                self.assertEqual(store.get(rec.id).state, MemoryState.ACTIVE)

    def test_allows_generated_classes(self):
        for klass in ('agent_authored', 'generated_synth', 'observed_runtime'):
            with tempfile.TemporaryDirectory() as td:
                store = _store(td)
                rec = _remember(store, f'Generated {klass} record.', epistemic_class=klass)
                supersede_record(store, rec.id, reason='correct it', now=NOW)
                self.assertEqual(store.get(rec.id).state, MemoryState.SUPERSEDED)

    def test_refuses_missing_target(self):
        with tempfile.TemporaryDirectory() as td:
            store = _store(td)
            with self.assertRaises(CorrectionError):
                supersede_record(store, 'mem_does_not_exist', reason='x', now=NOW)

    def test_refuses_already_superseded(self):
        with tempfile.TemporaryDirectory() as td:
            store = _store(td)
            rec = _remember(store, 'Will be superseded twice.')
            supersede_record(store, rec.id, reason='first', now=NOW)
            with self.assertRaises(CorrectionError):
                supersede_record(store, rec.id, reason='second', now=NOW)

    def test_refuses_empty_reason(self):
        with tempfile.TemporaryDirectory() as td:
            store = _store(td)
            rec = _remember(store, 'Needs a reason.')
            with self.assertRaises(CorrectionError):
                supersede_record(store, rec.id, reason='   ', now=NOW)


class RevertTests(unittest.TestCase):
    def test_revert_restores_retired_record(self):
        with tempfile.TemporaryDirectory() as td:
            store = _store(td)
            rec = _remember(store, 'Restorable record.', confidence=0.75)
            result = supersede_record(store, rec.id, reason='retire it', now=NOW)

            revert_correction(store, result['correction_id'], now=NOW + timedelta(days=1))

            after = store.get(rec.id)
            self.assertEqual(after.state, MemoryState.ACTIVE)
            self.assertEqual(after.lifecycle_state, 'active')
            self.assertIsNone(after.superseded_by)
            self.assertIsNone(after.superseded_at)
            self.assertAlmostEqual(after.facet_confidence, 0.75, places=5)
            self.assertEqual(author_chain(after)[-1]['action'], 'reverted')

    def test_revert_preserves_a_newer_classifier_stamp(self):
        with tempfile.TemporaryDirectory() as td:
            store = _store(td)
            rec = _remember(store, 'Restamp while corrected.', confidence=0.75)
            result = supersede_record(store, rec.id, reason='retire it', now=NOW)

            superseded = store.get(rec.id)
            superseded.types = ['constraint']
            superseded.facet_posteriors = {'constraint': 0.43}
            superseded.classifier_version = 'test-classifier-v2'
            superseded.tau_version = 'test-tau-v2'
            superseded.facet_confidence = 0.43
            store.save_record(superseded)

            revert_correction(
                store,
                result['correction_id'],
                now=NOW + timedelta(days=1),
            )

            after = store.get(rec.id)
            self.assertEqual(after.classifier_version, 'test-classifier-v2')
            self.assertAlmostEqual(after.facet_confidence, 0.43, places=5)

    def test_revert_cycles_back_authored_replacement(self):
        with tempfile.TemporaryDirectory() as td:
            store = _store(td)
            old = _remember(store, 'Port is 3001.')
            new = _remember(store, 'Port is 3000.')
            result = supersede_record(
                store, old.id, reason='fix port', winner=new,
                winner_created=True, now=NOW,
            )

            out = revert_correction(store, result['correction_id'], now=NOW + timedelta(days=1))

            self.assertEqual(store.get(old.id).state, MemoryState.ACTIVE)
            self.assertEqual(store.get(new.id).state, MemoryState.SUPERSEDED)
            self.assertEqual(store.get(new.id).superseded_by, old.id)
            self.assertTrue(out['replacement_retired'])

    def test_revert_is_idempotent(self):
        with tempfile.TemporaryDirectory() as td:
            store = _store(td)
            rec = _remember(store, 'Revert me once.')
            result = supersede_record(store, rec.id, reason='retire', now=NOW)
            revert_correction(store, result['correction_id'], now=NOW + timedelta(days=1))
            with self.assertRaises(CorrectionError):
                revert_correction(store, result['correction_id'], now=NOW + timedelta(days=2))

    def test_revert_succeeds_any_time_after_supersede(self):
        # No revert window: a correction is reversible at any time. The loser record
        # and the SUPERSEDED snapshot persist losslessly, so a revert a year later
        # restores the target exactly (revert re-embeds it on the daemon path).
        with tempfile.TemporaryDirectory() as td:
            store = _store(td)
            rec = _remember(store, 'Reverted long after the supersede.')
            result = supersede_record(store, rec.id, reason='retire', now=NOW)
            revert_correction(store, result['correction_id'], now=NOW + timedelta(days=365))
            self.assertEqual(store.get(rec.id).state, MemoryState.ACTIVE)

    def test_revert_unknown_correction(self):
        with tempfile.TemporaryDirectory() as td:
            store = _store(td)
            with self.assertRaises(CorrectionError):
                revert_correction(store, 'corr_unknown', now=NOW)


class AnnotateTests(unittest.TestCase):
    def test_annotate_appends_and_is_non_mutating(self):
        with tempfile.TemporaryDirectory() as td:
            store = _store(td)
            rec = _remember(store, 'Webhook retry uses exponential backoff.', confidence=0.8)
            before = store.get(rec.id)
            before_state = before.state
            before_lifecycle = before.lifecycle_state

            result = annotate_record(
                store, rec.id, annotation_class='stale',
                content='superseded by newer guidance', runtime='claude', now=NOW,
            )

            after = store.get(rec.id)
            # Non-mutating: all four protected fields untouched.
            self.assertEqual(after.state, before_state)
            self.assertEqual(after.lifecycle_state, before_lifecycle)
            self.assertAlmostEqual(after.facet_confidence, 0.8, places=5)
            self.assertEqual(after.conflict_count, 0)
            anns = annotations_for(after)
            self.assertEqual(len(anns), 1)
            self.assertEqual(anns[0]['class'], 'stale')
            self.assertEqual(result['annotation_count'], 1)
            self.assertTrue(any(
                e.event_type == MemoryEventType.ANNOTATED for e in store.list_events()
            ))

    def test_annotate_rejects_unknown_class(self):
        with tempfile.TemporaryDirectory() as td:
            store = _store(td)
            rec = _remember(store, 'A memory.')
            with self.assertRaises(CorrectionError):
                annotate_record(store, rec.id, annotation_class='bogus', content='x', now=NOW)

    def test_annotate_rejects_empty_content(self):
        with tempfile.TemporaryDirectory() as td:
            store = _store(td)
            rec = _remember(store, 'A memory.')
            with self.assertRaises(CorrectionError):
                annotate_record(store, rec.id, annotation_class='custom', content='  ', now=NOW)

    def test_annotate_refuses_source_anchored(self):
        with tempfile.TemporaryDirectory() as td:
            store = _store(td)
            rec = _remember(store, 'Canonical fact.', epistemic_class='canonical')
            with self.assertRaises(CorrectionError):
                annotate_record(store, rec.id, annotation_class='stale', content='x', now=NOW)

    def test_annotate_allows_imported(self):
        # Correction-asymmetry ruling: imported is annotatable despite being
        # refused for supersede/merge (test_refuses_source_anchored_classes above
        # covers imported's supersede refusal; that stays unchanged).
        with tempfile.TemporaryDirectory() as td:
            store = _store(td)
            rec = _remember(store, 'Imported fact.', epistemic_class='imported')
            result = annotate_record(
                store, rec.id, annotation_class='stale', content='x', now=NOW,
            )
            anns = annotations_for(store.get(rec.id))
        self.assertEqual(result['annotation_count'], 1)
        self.assertEqual(anns[0]['class'], 'stale')

    def test_annotate_fifo_caps_at_16(self):
        with tempfile.TemporaryDirectory() as td:
            store = _store(td)
            rec = _remember(store, 'Heavily annotated memory.')
            for i in range(18):
                annotate_record(store, rec.id, annotation_class='custom', content=f'note {i}', now=NOW)
            anns = annotations_for(store.get(rec.id))
            self.assertEqual(len(anns), 16)
            self.assertEqual(anns[0]['content'], 'note 2')   # oldest two dropped
            self.assertEqual(anns[-1]['content'], 'note 17')

    def test_scanner_unavailable_marks_entry_provenance(self):
        # When the membrane is down, the annotation's content surfaces in recall
        # with no scan verdict, so it carries an unscanned-provenance marker.
        with tempfile.TemporaryDirectory() as td:
            store = _store(td)
            rec = _remember(store, 'A memory needing a signal.')
            annotate_record(
                store, rec.id, annotation_class='custom', content='unscanned note',
                scanner_unavailable=True, now=NOW,
            )
            entry = annotations_for(store.get(rec.id))[0]
            self.assertTrue(entry['scanner_unavailable'])
            self.assertNotIn('scanner_flagged', entry)  # only the unavailable axis set

    def test_annotation_surfaces_in_recall(self):
        from daecore.retrieval.context_composer import retrieve_memory_context
        with tempfile.TemporaryDirectory() as td:
            store = _store(td)
            rec = _remember(store, 'Webhook retry uses exponential backoff.', confidence=0.8)
            annotate_record(
                store, rec.id, annotation_class='conflicts_with',
                content='canonical doc says linear backoff', now=NOW,
            )

            ctx = retrieve_memory_context(store, 'webhook retry backoff', limit=5)
            item = next(it for it in ctx['items'] if it['memory_id'] == rec.id)

            self.assertTrue(item['annotations_summary'])
            self.assertEqual(item['annotations_summary'][0]['class'], 'conflicts_with')


class SupersedeAtomicityTests(unittest.TestCase):
    """A correction can never retire a record without its durable revert handle,
    even if a write fails mid-commit (records.jsonl and events.jsonl are separate
    files, so one lock hold is not a single atomic write — ordering is the guard)."""

    def test_event_write_failure_leaves_target_recallable(self):
        # Event-before-record: the SUPERSEDED event write is first, so a failure
        # there aborts before the record is hidden — target stays active, no event.
        with tempfile.TemporaryDirectory() as td:
            store = _store(td)
            rec = _remember(store, 'Staff portal port is 3001.')

            def _boom(_event):
                raise OSError('disk full')
            store._backend._append_event_unlocked = _boom

            with self.assertRaises(OSError):
                supersede_record(store, rec.id, reason='wrong port', now=NOW)

            after = _store(td).get(rec.id)
            self.assertEqual(after.state, MemoryState.ACTIVE)  # never hidden
            self.assertIsNotNone(score_memory(after, 'staff portal port', now=NOW))
            self.assertEqual(
                [e for e in _store(td).list_events()
                 if e.event_type == MemoryEventType.SUPERSEDED],
                [],  # the failed write left no dangling event
            )

    def test_record_write_failure_never_hides_without_handle(self):
        # If the record write (the hide) fails AFTER the event is durable, the
        # target is still NOT hidden — there is never a hidden record lacking its
        # SUPERSEDED recovery event. The dangling event is benign: revert refuses
        # on the state check, and recall is unaffected.
        with tempfile.TemporaryDirectory() as td:
            store = _store(td)
            rec = _remember(store, 'Staff portal port is 3001.')

            def _boom(_records):
                raise OSError('disk full')
            store._backend._write_records = _boom

            with self.assertRaises(OSError):
                supersede_record(store, rec.id, reason='wrong port', now=NOW)

            fresh = _store(td)
            after = fresh.get(rec.id)
            self.assertEqual(after.state, MemoryState.ACTIVE)  # still recallable
            self.assertIsNotNone(score_memory(after, 'staff portal port', now=NOW))
            # Any dangling SUPERSEDED event is unrevertable-safe: revert refuses
            # because the target is not actually superseded.
            sup = [e for e in fresh.list_events()
                   if e.event_type == MemoryEventType.SUPERSEDED]
            if sup:
                cid = sup[0].metadata['correction_id']
                with self.assertRaises(CorrectionError):
                    revert_correction(fresh, cid, now=NOW)

    def test_double_supersede_refused_under_lock_precondition(self):
        # The precondition is re-checked INSIDE the commit lock, so a second
        # supersede of an already-retired target refuses — no double-supersede,
        # no clobber of the first correction.
        with tempfile.TemporaryDirectory() as td:
            store = _store(td)
            rec = _remember(store, 'Outbox polled every 60s.')
            supersede_record(store, rec.id, reason='first', now=NOW)
            with self.assertRaises(CorrectionError):
                supersede_record(store, rec.id, reason='second', now=NOW)

    def test_concurrent_annotate_and_supersede_no_lost_update(self):
        # Finding 3: both writers go through the store lock and re-read fresh, so
        # the final state holds BOTH effects regardless of interleaving — the
        # stale whole-record overwrite that update_many would have done is gone.
        import threading
        with tempfile.TemporaryDirectory() as td:
            store = _store(td)
            rec = _remember(store, 'Webhook backoff is exponential.')
            start = threading.Barrier(2)
            errors: list[Exception] = []

            def _annotate():
                start.wait()
                try:
                    annotate_record(
                        store, rec.id, annotation_class='confirmed',
                        content='seen in prod', now=NOW,
                    )
                except Exception as exc:  # noqa: BLE001
                    errors.append(exc)

            def _supersede():
                start.wait()
                try:
                    supersede_record(store, rec.id, reason='now linear', now=NOW)
                except CorrectionError:
                    pass  # acceptable in any interleaving
                except Exception as exc:  # noqa: BLE001
                    errors.append(exc)

            # Fresh threads start with empty contextvars; carry the ambient
            # operation authority into each worker via a context copy.
            import contextvars
            threads = [
                threading.Thread(
                    target=contextvars.copy_context().run, args=(_annotate,),
                ),
                threading.Thread(
                    target=contextvars.copy_context().run, args=(_supersede,),
                ),
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            self.assertEqual(errors, [])
            after = _store(td).get(rec.id)
            self.assertEqual(after.state, MemoryState.SUPERSEDED)  # supersede applied
            self.assertIn('confirmed', [a['class'] for a in annotations_for(after)])  # not clobbered


class RevertAtomicityTests(unittest.TestCase):
    def test_revert_event_write_failure_still_restores_target(self):
        # Record-before-event for revert: the restore is durable before the
        # REVERTED event, so a failure writing that event still leaves the target
        # RESTORED — never stuck superseded behind a REVERTED marker that would
        # block a retry.
        with tempfile.TemporaryDirectory() as td:
            store = _store(td)
            rec = _remember(store, 'Port is 3001.')
            res = supersede_record(store, rec.id, reason='wrong', now=NOW)
            cid = res['correction_id']

            real = store._backend._append_event_unlocked

            def _boom(event):
                if event.event_type == MemoryEventType.CORRECTION_REVERTED:
                    raise OSError('disk full')
                return real(event)
            store._backend._append_event_unlocked = _boom

            with self.assertRaises(OSError):
                revert_correction(store, cid, now=NOW + timedelta(days=1))

            after = _store(td).get(rec.id)
            self.assertEqual(after.state, MemoryState.ACTIVE)  # restored despite event failure

    def test_revert_record_write_failure_leaves_target_superseded(self):
        # Symmetric boundary: if the RESTORE record-write fails (before the event),
        # the target stays SUPERSEDED unchanged and no REVERTED event leaks — a
        # retry cleanly re-attempts the revert.
        with tempfile.TemporaryDirectory() as td:
            store = _store(td)
            rec = _remember(store, 'Port is 3001.')
            res = supersede_record(store, rec.id, reason='wrong', now=NOW)
            cid = res['correction_id']

            def _boom(_records):
                raise OSError('disk full')
            store._backend._write_records = _boom

            with self.assertRaises(OSError):
                revert_correction(store, cid, now=NOW + timedelta(days=1))

            fresh = _store(td)
            after = fresh.get(rec.id)
            self.assertEqual(after.state, MemoryState.SUPERSEDED)  # unchanged; retry-safe
            self.assertEqual(
                [e for e in fresh.list_events()
                 if e.event_type == MemoryEventType.CORRECTION_REVERTED],
                [],  # record-first: write failed before the event, none leaked
            )


class MergeTests(unittest.TestCase):
    """N->1 merge core: hide every target, activate the consolidated winner,
    multi-valued provenance, and a single reversible correction id."""

    def _setup(self, store):
        a = _remember(store, 'Stripe handles debit cards.')
        b = _remember(store, 'Stripe handles ACH transfers.')
        targets = sorted([a.id, b.id])
        winner = _mint_hidden_winner(store, 'Stripe handles debit and ACH.', targets[0])
        return a, b, targets, winner

    def test_merge_hides_all_targets_activates_winner_and_links(self):
        with tempfile.TemporaryDirectory() as td:
            store = _store(td)
            a, b, targets, winner = self._setup(store)
            result = merge_records(
                store, [a.id, b.id], reason='consolidate payment rails',
                winner=winner, winner_created=True, activate_winner=True, now=NOW,
            )
            self.assertEqual(result['mode'], 'merge')
            self.assertEqual(result['target_ids'], targets)
            self.assertEqual(result['winner_id'], winner.id)

            after = _store(td)
            for tid in targets:
                rec = after.get(tid)
                self.assertEqual(rec.state, MemoryState.SUPERSEDED)
                self.assertEqual(rec.superseded_by, winner.id)
                self.assertEqual(rec.superseded_at, NOW)
            win = after.get(winner.id)
            self.assertEqual(win.state, MemoryState.ACTIVE)
            self.assertEqual(win.metadata.get(SAC_MERGE_MARKER), targets)
            self.assertEqual(sorted(win.linked_memory_ids), targets)  # both linked

    def test_merge_stamps_multi_valued_provenance(self):
        with tempfile.TemporaryDirectory() as td:
            store = _store(td)
            a, b, targets, winner = self._setup(store)
            merge_records(store, [a.id, b.id], reason='consolidate', winner=winner,
                          winner_created=True, activate_winner=True, now=NOW)
            summary = correction_summary(_store(td).get(winner.id))
            self.assertIsNotNone(summary)
            self.assertEqual(summary['corrected_memory_ids'], targets)
            self.assertEqual(summary['corrected_memory_id'], targets[0])  # scalar = first

    def test_merge_emits_one_superseded_event_per_target(self):
        with tempfile.TemporaryDirectory() as td:
            store = _store(td)
            a, b, targets, winner = self._setup(store)
            result = merge_records(store, [a.id, b.id], reason='consolidate', winner=winner,
                                   winner_created=True, activate_winner=True, now=NOW)
            evs = [e for e in _store(td).list_events()
                   if e.event_type == MemoryEventType.SUPERSEDED
                   and (e.metadata or {}).get('correction_id') == result['correction_id']]
            self.assertEqual({e.metadata['target_id'] for e in evs}, set(targets))
            self.assertTrue(all(e.metadata.get('merge') for e in evs))
            self.assertTrue(all(e.metadata.get('merge_targets') == targets for e in evs))

    def test_revert_merge_restores_all_targets_and_retires_winner(self):
        with tempfile.TemporaryDirectory() as td:
            store = _store(td)
            a, b, targets, winner = self._setup(store)
            result = merge_records(store, [a.id, b.id], reason='consolidate', winner=winner,
                                   winner_created=True, activate_winner=True, now=NOW)

            out = revert_correction(store, result['correction_id'], now=NOW + timedelta(days=1))

            after = _store(td)
            for tid in targets:
                rec = after.get(tid)
                self.assertEqual(rec.state, MemoryState.ACTIVE)
                self.assertIsNone(rec.superseded_by)
                self.assertIsNone(rec.superseded_at)
            win = after.get(winner.id)
            self.assertEqual(win.state, MemoryState.SUPERSEDED)
            self.assertIsNone(win.superseded_by)  # pure retire — no single predecessor
            self.assertEqual(out['mode'], 'merge')
            self.assertEqual(sorted(out['target_ids']), targets)
            self.assertTrue(out['replacement_retired'])

    def test_revert_merge_is_idempotent(self):
        with tempfile.TemporaryDirectory() as td:
            store = _store(td)
            a, b, _, winner = self._setup(store)
            result = merge_records(store, [a.id, b.id], reason='c', winner=winner,
                                   winner_created=True, activate_winner=True, now=NOW)
            revert_correction(store, result['correction_id'], now=NOW + timedelta(days=1))
            with self.assertRaises(CorrectionError):
                revert_correction(store, result['correction_id'], now=NOW + timedelta(days=2))


class MergeRefusalTests(unittest.TestCase):
    def test_refuses_fewer_than_two_distinct_targets(self):
        with tempfile.TemporaryDirectory() as td:
            store = _store(td)
            a = _remember(store, 'Only one.')
            winner = _remember(store, 'Winner.')
            with self.assertRaises(CorrectionError):
                merge_records(store, [a.id, a.id], reason='x', winner=winner, now=NOW)

    def test_refuses_winner_among_targets(self):
        with tempfile.TemporaryDirectory() as td:
            store = _store(td)
            a = _remember(store, 'A.')
            b = _remember(store, 'B.')
            with self.assertRaises(CorrectionError):
                merge_records(store, [a.id, b.id], reason='x', winner=store.get(a.id), now=NOW)

    def test_refuses_missing_winner(self):
        with tempfile.TemporaryDirectory() as td:
            store = _store(td)
            a = _remember(store, 'A.')
            b = _remember(store, 'B.')
            with self.assertRaises(CorrectionError):
                merge_records(store, [a.id, b.id], reason='x', winner=None, now=NOW)

    def test_refuses_empty_reason(self):
        with tempfile.TemporaryDirectory() as td:
            store = _store(td)
            a = _remember(store, 'A.')
            b = _remember(store, 'B.')
            with self.assertRaises(CorrectionError):
                merge_records(store, [a.id, b.id], reason='   ', winner=_remember(store, 'W.'), now=NOW)

    def test_refuses_terminal_target_all_or_nothing(self):
        with tempfile.TemporaryDirectory() as td:
            store = _store(td)
            a = _remember(store, 'A.')
            b = _remember(store, 'B.')
            supersede_record(store, b.id, reason='retire b', now=NOW)  # b terminal
            winner = _mint_hidden_winner(store, 'Merged AB.', sorted([a.id, b.id])[0])
            with self.assertRaises(CorrectionError):
                merge_records(store, [a.id, b.id], reason='x', winner=winner,
                              winner_created=True, activate_winner=True, now=NOW)
            self.assertEqual(_store(td).get(a.id).state, MemoryState.ACTIVE)  # untouched

    def test_refuses_source_anchored_target(self):
        with tempfile.TemporaryDirectory() as td:
            store = _store(td)
            a = _remember(store, 'A.', epistemic_class='canonical')
            b = _remember(store, 'B.')
            winner = _mint_hidden_winner(store, 'Merged AB.', sorted([a.id, b.id])[0])
            with self.assertRaises(CorrectionError):
                merge_records(store, [a.id, b.id], reason='x', winner=winner,
                              winner_created=True, activate_winner=True, now=NOW)


class MergeAtomicityTests(unittest.TestCase):
    def test_event_write_failure_leaves_all_targets_recallable(self):
        # Event-before-record: the SUPERSEDED events write first, so a failure there
        # aborts before ANY target is hidden — all targets stay active, no dangling
        # event. The same ordering guard the single supersede uses, over N targets.
        with tempfile.TemporaryDirectory() as td:
            store = _store(td)
            a = _remember(store, 'A fact.')
            b = _remember(store, 'B fact.')
            winner = _mint_hidden_winner(store, 'Merged AB fact.', sorted([a.id, b.id])[0])

            def _boom(_event):
                raise OSError('disk full')
            store._backend._append_event_unlocked = _boom

            with self.assertRaises(OSError):
                merge_records(store, [a.id, b.id], reason='merge', winner=winner,
                              winner_created=True, activate_winner=True, now=NOW)

            after = _store(td)
            self.assertEqual(after.get(a.id).state, MemoryState.ACTIVE)
            self.assertEqual(after.get(b.id).state, MemoryState.ACTIVE)
            self.assertEqual(
                [e for e in after.list_events() if e.event_type == MemoryEventType.SUPERSEDED], [],
            )


class RevertForkGuardTests(unittest.TestCase):
    """Reverting a correction whose winner was ITSELF later superseded would restore
    the predecessor(s) alongside the winner's live successor — a fork. Both the 1→1
    and N→1 revert paths must refuse (revert the newer correction first)."""

    def test_single_revert_refuses_when_winner_further_superseded(self):
        with tempfile.TemporaryDirectory() as td:
            store = _store(td)
            target = _remember(store, 'Port is 3001.')
            winner = _remember(store, 'Port is 3000.')
            c1 = supersede_record(store, target.id, reason='fix port', winner=winner,
                                  winner_created=True, now=NOW)
            # The winner is itself corrected by a further supersede.
            w2 = _remember(store, 'Port is 8080.')
            supersede_record(store, winner.id, reason='fix again', winner=w2,
                             winner_created=True, now=NOW)

            # Assert the FORK guard fired (not some other refusal) — a bare
            # assertRaises would pass even if revert refused for an unrelated reason.
            with self.assertRaisesRegex(CorrectionError, 'forking the chain'):
                revert_correction(store, c1['correction_id'], now=NOW + timedelta(days=1))
            # Nothing restored — the target stays superseded.
            self.assertEqual(_store(td).get(target.id).state, MemoryState.SUPERSEDED)

    def test_merge_revert_refuses_when_winner_further_superseded(self):
        with tempfile.TemporaryDirectory() as td:
            store = _store(td)
            a = _remember(store, 'Fragment A.')
            b = _remember(store, 'Fragment B.')
            targets = sorted([a.id, b.id])
            winner = _mint_hidden_winner(store, 'Consolidated AB.', targets[0])
            result = merge_records(store, [a.id, b.id], reason='consolidate', winner=winner,
                                   winner_created=True, activate_winner=True, now=NOW)
            # The consolidated winner is itself corrected by a further supersede.
            w2 = _remember(store, 'Newer consolidated truth.')
            supersede_record(store, winner.id, reason='correct the merge', winner=w2,
                             winner_created=True, now=NOW)

            with self.assertRaisesRegex(CorrectionError, 'forking the chain'):
                revert_correction(store, result['correction_id'], now=NOW + timedelta(days=1))
            after = _store(td)
            self.assertEqual(after.get(a.id).state, MemoryState.SUPERSEDED)  # not restored
            self.assertEqual(after.get(b.id).state, MemoryState.SUPERSEDED)

    def test_revert_still_succeeds_when_winner_pure_retired(self):
        # A winner RETIRED with no successor (superseded_by None) is not a live fork —
        # revert still proceeds and restores the target.
        with tempfile.TemporaryDirectory() as td:
            store = _store(td)
            target = _remember(store, 'Port is 3001.')
            winner = _remember(store, 'Port is 3000.')
            c1 = supersede_record(store, target.id, reason='fix port', winner=winner,
                                  winner_created=True, now=NOW)
            supersede_record(store, winner.id, reason='retire the winner', now=NOW)  # pure retire

            revert_correction(store, c1['correction_id'], now=NOW + timedelta(days=1))
            self.assertEqual(_store(td).get(target.id).state, MemoryState.ACTIVE)  # restored


class MergeAsOfIntegrationTests(unittest.TestCase):
    """End-to-end tie between the write-side merge and read-side as_of: two
    separately-active memories merged into one; an as_of BEFORE the merge expands
    the winner back into BOTH (they coexisted then), while as_of after sees only
    the winner. Proves the as_of chain walk reads the real supersession edges a
    merge writes."""

    def test_as_of_before_merge_expands_winner_into_all_merged(self):
        from daecore.memory.as_of import apply_as_of
        t0 = datetime(2026, 1, 1, tzinfo=UTC)
        t1 = datetime(2026, 2, 1, tzinfo=UTC)
        t2 = datetime(2026, 3, 1, tzinfo=UTC)
        with tempfile.TemporaryDirectory() as td:
            store = _store(td)
            a = _remember(store, 'Stripe for debit.', now=t0)
            b = _remember(store, 'Stripe for ACH.', now=t0)
            targets = sorted([a.id, b.id])
            winner = _mint_hidden_winner(store, 'Stripe for all rails.', targets[0], now=t2)
            merge_records(store, [a.id, b.id], reason='consolidate', winner=winner,
                          winner_created=True, activate_winner=True, now=t2)

            item = {'memory_id': winner.id, 'text': 'Stripe for all rails.', 'score': 0.9}
            out_before, sub, drop, exp = apply_as_of([dict(item)], t1, store)
            self.assertEqual({r['memory_id'] for r in out_before}, set(targets))  # both surface
            self.assertEqual((sub, drop, exp), (1, 0, 1))

            out_now, *_ = apply_as_of([dict(item)], NOW, store)
            self.assertEqual([r['memory_id'] for r in out_now], [winner.id])  # winner only


class RevertRetryPathTests(unittest.TestCase):
    """Self-heal retry: a crashed replace leaves the winner minted HIDDEN, so the
    retry re-finds it (winner_created=False) and ACTIVATES it (winner_activated=True).
    The SUPERSEDED event then records replacement_created=False — but the winner WAS
    authored by this correction, so revert must still retire it. Keying the cycle-back
    off replacement_created alone forked (target restored + winner left active)."""

    def test_revert_retires_winner_authored_via_retry_activation(self):
        with tempfile.TemporaryDirectory() as td:
            store = _store(td)
            target = _remember(store, 'Port is 3001.')
            # Mint the hidden winner exactly as the tool does on a crashed attempt 1.
            winner = _mint_hidden_winner(store, 'Port is 3000.', target.id)
            # Retry: winner already exists (winner_created=False), activate it.
            result = supersede_record(
                store, target.id, reason='replace', winner=winner,
                winner_created=False, activate_winner=True, now=NOW,
            )
            evs = [e for e in _store(td).list_events()
                   if e.event_type == MemoryEventType.SUPERSEDED
                   and (e.metadata or {}).get('correction_id') == result['correction_id']]
            self.assertEqual(len(evs), 1)
            self.assertFalse(evs[0].metadata['replacement_created'])  # winner_created=False
            self.assertTrue(evs[0].metadata['winner_activated'])      # activated on retry
            self.assertEqual(_store(td).get(winner.id).state, MemoryState.ACTIVE)

            out = revert_correction(store, result['correction_id'], now=NOW + timedelta(days=1))

            after = _store(td)
            self.assertEqual(after.get(target.id).state, MemoryState.ACTIVE)       # restored
            self.assertEqual(after.get(winner.id).state, MemoryState.SUPERSEDED)   # winner retired (no fork)
            self.assertEqual(after.get(winner.id).superseded_by, target.id)        # cycled back
            self.assertTrue(out['replacement_retired'])


if __name__ == '__main__':
    unittest.main()


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _ambient_operation_authority(canonical_store_authority):
    """Run every test in this module under the registered production
    capability for the surfaces it drives; direct backend and protocol
    writes are guarded and refuse without an admitted operation."""
    yield
