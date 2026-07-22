"""SAC MCP tools — supersede_memory + revert_correction (server surface).

Field-validation pins plus end-to-end retire/replace/revert against a temp store,
mirroring test_server_conflict_validation.py's harness.
"""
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
    return types.SimpleNamespace(repo_root=Path(td))


def _fresh_store(server):
    """A store reading the tool's on-disk writes from a clean instance."""
    from daecore.memory import MemoryStore
    return MemoryStore(server._state._config)


def _correction_id(server) -> str:
    from daecore.memory.schema import MemoryEventType
    for event in _fresh_store(server).list_events():
        if event.event_type == MemoryEventType.SUPERSEDED and (event.metadata or {}).get('correction_id'):
            return event.metadata['correction_id']
    raise AssertionError('no supersession event with a correction_id found')


class SyncRecordIndexTests(unittest.TestCase):
    """The active reaper: state-driven index sync + fail-soft wrapper.

    Maintains the invariant 'index embedding exists IFF the record is in a
    retrieval state' — supersede reaps the loser, revert re-embeds it. Here we pin
    the dispatch and the fail-soft contract; the real index effect is exercised
    end-to-end through the tools."""

    def test_sync_dispatches_project_for_live_remove_for_terminal(self):
        from unittest.mock import patch

        from daecore.memory.schema import MemoryRecord, MemoryState, MemoryTier
        from daecore.server import lifecycle
        live = MemoryRecord(id='m1', content='x', tier=MemoryTier.LONG, state=MemoryState.ACTIVE)
        dead = MemoryRecord(id='m2', content='y', tier=MemoryTier.LONG, state=MemoryState.SUPERSEDED)
        with patch.object(lifecycle, '_project_record_into_index') as proj, \
                patch.object(lifecycle, '_remove_record_from_index') as rem:
            lifecycle._sync_record_index(live)
            lifecycle._sync_record_index(dead)
        proj.assert_called_once_with(live)        # non-terminal → re-embed
        rem.assert_called_once_with('m2')          # terminal → reap

    def test_sync_safe_tolerates_none_and_contains_errors(self):
        from unittest.mock import patch

        from daecore.memory.schema import MemoryRecord, MemoryState, MemoryTier
        from daecore.server import lifecycle
        lifecycle._sync_record_index_safe(None)    # vanished record → no-op, must not raise
        rec = MemoryRecord(id='m3', content='z', tier=MemoryTier.LONG, state=MemoryState.ACTIVE)
        with patch.object(lifecycle, '_sync_record_index', side_effect=RuntimeError('boom')):
            lifecycle._sync_record_index_safe(rec)  # index error contained — a correction must not fail


class SupersedeValidationTests(unittest.TestCase):
    def test_rejects_empty_target(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = _temp_cfg(td)
            result = server.supersede_memory(target_memory_id='', correction_reason='x')
        self.assertEqual(result, 'ERROR: target_memory_id must be a non-empty string.')

    def test_rejects_empty_reason(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = _temp_cfg(td)
            result = server.supersede_memory(target_memory_id='mem_x', correction_reason='')
        self.assertIn('correction_reason must be a non-empty string', result)

    def test_target_not_found(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = _temp_cfg(td)
            result = server.supersede_memory(target_memory_id='mem_phantom', correction_reason='x')
        self.assertIn('action_preflight.target_missing', result)
        self.assertIn("memory record 'mem_phantom'", result)


class SupersedeEndToEndTests(unittest.TestCase):
    def test_retire_hides_record(self):
        from daecore.memory.schema import MemoryState
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = _temp_cfg(td)
            rec = _fresh_store(server).remember('Staff portal is on port 3001.')

            result = server.supersede_memory(
                target_memory_id=rec.id, correction_reason='Staff portal is 3002, not 3001.',
            )

            after = _fresh_store(server).get(rec.id)
            self.assertEqual(after.state, MemoryState.SUPERSEDED)
            self.assertEqual(after.lifecycle_state, 'superseded')
            self.assertIn('Retired', result)
            self.assertIn('corr_', result)

    def test_replace_authors_corrected_record(self):
        from daecore.memory.schema import MemoryState
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = _temp_cfg(td)
            rec = _fresh_store(server).remember('Web portal is on port 3001.')

            result = server.supersede_memory(
                target_memory_id=rec.id,
                correction_reason='Web portal is 3000.',
                new_content='The web portal runs on port 3000.',
            )

            store = _fresh_store(server)
            after = store.get(rec.id)
            self.assertEqual(after.state, MemoryState.SUPERSEDED)
            self.assertIsNotNone(after.superseded_by)
            winner = store.get(after.superseded_by)
            self.assertEqual(winner.state, MemoryState.ACTIVE)
            self.assertEqual(winner.metadata.get('_sac_corrects'), rec.id)
            self.assertIn('replaced by', result)

    def test_replace_commits_prepared_normalized_values(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = _temp_cfg(td)
            rec = _fresh_store(server).remember('Web portal is on port 3001.')
            evidence = _fresh_store(server).remember('Deployment record.')
            raw_ref = f'  memory:{evidence.id}  '

            server.supersede_memory(
                target_memory_id=f'  {rec.id}  ',
                correction_reason='  corrected from deployment evidence  ',
                new_content='  The web portal runs on port 3000.  ',
                evidence_refs=[raw_ref, raw_ref],
            )

            store = _fresh_store(server)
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
        from daecore.memory.schema import MemoryState
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = _temp_cfg(td)
            rec = _fresh_store(server).remember(
                'Canonical doc says X.', epistemic_class='canonical',
            )

            result = server.supersede_memory(target_memory_id=rec.id, correction_reason='try')

            self.assertIn('REFUSED', result)
            self.assertIn('source-anchored', result)
            self.assertIn('edit the source', result)
            self.assertEqual(_fresh_store(server).get(rec.id).state, MemoryState.ACTIVE)


class RevertToolTests(unittest.TestCase):
    def test_revert_restores_target(self):
        from daecore.memory.schema import MemoryState
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = _temp_cfg(td)
            rec = _fresh_store(server).remember('Reversible fact.')
            server.supersede_memory(target_memory_id=rec.id, correction_reason='retire it')
            cid = _correction_id(server)

            result = server.revert_correction(correction_id=f'  {cid}  ')

            self.assertEqual(_fresh_store(server).get(rec.id).state, MemoryState.ACTIVE)
            self.assertIn('Reverted correction', result)

    def test_replace_then_revert_cycles_back(self):
        from daecore.memory.schema import MemoryState
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = _temp_cfg(td)
            rec = _fresh_store(server).remember('Web portal is on port 3001.')
            server.supersede_memory(
                target_memory_id=rec.id,
                correction_reason='Correct port.',
                new_content='The web portal runs on port 3000.',
            )
            winner_id = _fresh_store(server).get(rec.id).superseded_by
            cid = _correction_id(server)

            result = server.revert_correction(correction_id=cid)

            store = _fresh_store(server)
            self.assertEqual(store.get(rec.id).state, MemoryState.ACTIVE)
            self.assertEqual(store.get(winner_id).state, MemoryState.SUPERSEDED)
            self.assertIn('replacement retired: True', result)

    def test_revert_rejects_empty_id(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = _temp_cfg(td)
            result = server.revert_correction(correction_id='')
        self.assertEqual(result, 'ERROR: correction_id must be a non-empty string.')

    def test_revert_unknown_correction_errors(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = _temp_cfg(td)
            result = server.revert_correction(correction_id='corr_nope')
        self.assertIn('action_preflight.correction_missing', result)
        self.assertIn('no supersession', result)


class AnnotateToolTests(unittest.TestCase):
    def test_rejects_unknown_class(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = _temp_cfg(td)
            rec = _fresh_store(server).remember('A memory.')
            result = server.annotate_memory(
                target_memory_id=rec.id, annotation_class='bogus', content='x',
            )
        self.assertIn('annotation_class must be one of', result)

    def test_rejects_empty_content(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = _temp_cfg(td)
            rec = _fresh_store(server).remember('A memory.')
            result = server.annotate_memory(
                target_memory_id=rec.id, annotation_class='stale', content='',
            )
        self.assertIn('content must be a non-empty string', result)

    def test_annotate_records_signal(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = _temp_cfg(td)
            rec = _fresh_store(server).remember('Outbox polled every 60s.')
            evidence = _fresh_store(server).remember(
                'The canonical deployment record says the interval is 10 seconds.'
            )
            result = server.annotate_memory(
                target_memory_id=rec.id, annotation_class='conflicts_with',
                content='canonical says 10s', evidence_refs=[evidence.id],
            )
            after = _fresh_store(server).get(rec.id)
            self.assertEqual(after.metadata['annotations'][0]['class'], 'conflicts_with')
            self.assertIn('Annotated', result)
            self.assertIn('conflicts_with', result)

    def test_annotate_accepts_immediate_candidate(self):
        from daecore.memory.schema import MemoryState

        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = _temp_cfg(td)
            rec = _fresh_store(server).remember(
                'A newly written candidate.',
                state=MemoryState.CANDIDATE,
            )

            result = server.annotate_memory(
                target_memory_id=rec.id,
                annotation_class='confirmed',
                content='verified immediately after capture',
            )

            after = _fresh_store(server).get(rec.id)
        self.assertIn('Annotated', result)
        self.assertEqual(after.state, MemoryState.CANDIDATE)
        self.assertEqual(after.metadata['annotations'][0]['class'], 'confirmed')

    def test_annotate_accepts_superseded_historical_record(self):
        from daecore.memory.schema import MemoryState

        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = _temp_cfg(td)
            rec = _fresh_store(server).remember('The old interval was sixty seconds.')
            correction = server.supersede_memory(
                target_memory_id=rec.id,
                correction_reason='the interval changed',
            )

            result = server.annotate_memory(
                target_memory_id=rec.id,
                annotation_class='corrected',
                content='historical correction independently verified',
            )

            after = _fresh_store(server).get(rec.id)
        self.assertIn('Retired', correction)
        self.assertIn('Annotated', result)
        self.assertEqual(after.state, MemoryState.SUPERSEDED)
        self.assertEqual(after.metadata['annotations'][0]['class'], 'corrected')

    def test_annotate_persists_normalized_evidence_refs(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = _temp_cfg(td)
            rec = _fresh_store(server).remember('Outbox polled every 60s.')
            evidence = _fresh_store(server).remember('Deployment evidence.')
            raw_ref = f'  memory:{evidence.id}  '

            result = server.annotate_memory(
                target_memory_id=rec.id,
                annotation_class='confirmed',
                content='  checked in deployment  ',
                evidence_refs=[raw_ref, raw_ref],
            )

            entry = _fresh_store(server).get(rec.id).metadata['annotations'][0]
        self.assertIn('Annotated', result)
        self.assertEqual(entry['content'], 'checked in deployment')
        self.assertEqual(entry['evidence_refs'], [f'memory:{evidence.id}'])

    def test_source_anchored_refused(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = _temp_cfg(td)
            rec = _fresh_store(server).remember(
                'Canonical fact.', epistemic_class='canonical',
            )
            result = server.annotate_memory(
                target_memory_id=rec.id, annotation_class='stale', content='x',
            )
        self.assertIn('REFUSED', result)
        self.assertIn('corpus-anchored', result)

    def test_imported_record_is_annotatable(self):
        # Correction-asymmetry ruling: imported is annotatable even though it
        # remains refused for supersede/merge (unlike canonical/expertise_canonical,
        # which refuse annotate too — see test_source_anchored_refused above).
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = _temp_cfg(td)
            rec = _fresh_store(server).remember(
                'Imported fact.', epistemic_class='imported',
            )
            result = server.annotate_memory(
                target_memory_id=rec.id, annotation_class='stale', content='x',
            )
            after = _fresh_store(server).get(rec.id)
        self.assertIn('Annotated', result)
        self.assertEqual(after.metadata['annotations'][0]['class'], 'stale')

    def test_membrane_unavailable_verdict_is_threaded(self):
        # The tool must thread the membrane's scanner-unavailable verdict into
        # the persisted entry — content surfaces in recall, so absence of a scan
        # must be recorded as provenance (the L1 wiring).
        from unittest import mock
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = _temp_cfg(td)
            rec = _fresh_store(server).remember('A memory.')
            with mock.patch(
                'daecore.server.tools.correction._scan_new_content',
                return_value=(False, True),
            ):
                server.annotate_memory(
                    target_memory_id=rec.id, annotation_class='custom',
                    content='minted while membrane down',
                )
            entry = _fresh_store(server).get(rec.id).metadata['annotations'][0]
            self.assertTrue(entry['scanner_unavailable'])
            self.assertNotIn('scanner_flagged', entry)


class SupersedeOrphanGuardTests(unittest.TestCase):
    """A replacement must never be recallable while its supersession has not
    committed (recall would surface both the bad original and the new one). The
    replacement is minted HIDDEN (state=superseded) and flipped ACTIVE only in the
    same write that hides the target, so a crash/failure between mint and
    supersession leaves it out of recall — never both visible. A content-addressed
    retry re-finds the hidden record and completes."""

    def tearDown(self):
        # The correction tools build the daemon's store, which wires the
        # projection drainer. Its poll reads the store files, so it must stop
        # before the temporary home is removed or the read races the delete.
        import daecore.server as _s

        drainer = getattr(_s._state, '_outbox_drainer', None)
        if drainer is not None:
            drainer.stop()
        _s._state._outbox_drainer = None
        _s._state._memory_store = None

    def test_replace_on_retired_target_mints_no_orphan(self):
        # Already-retired target is refused BEFORE remember — no winner minted.
        from daecore.memory.correction import supersede_record
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = _temp_cfg(td)
            store = _fresh_store(server)
            rec = store.remember('Port is 3001.')
            supersede_record(store, rec.id, reason='retire it')  # target now retired

            before = len(_fresh_store(server)._backend._read_records())
            result = server.supersede_memory(
                target_memory_id=rec.id, correction_reason='try to replace',
                new_content='Port is 3000.',
            )
            after = len(_fresh_store(server)._backend._read_records())

            self.assertIn('already retired', result)
            self.assertEqual(after, before)  # no replacement minted

    def test_residual_supersede_failure_leaves_winner_hidden(self):
        # If supersession fails AFTER the replacement is minted (simulated crash /
        # concurrent retire of the target), the replacement stays HIDDEN — it was
        # minted state=superseded and never flipped — so recall never surfaces both.
        from unittest import mock

        from daecore.memory.correction import (
            SAC_PENDING_WINNER_MARKER,
            CorrectionError,
        )
        from daecore.memory.correction import supersede_record as real_supersede
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = _temp_cfg(td)
            store = _fresh_store(server)
            rec = store.remember('Port is 3001.')

            def _selective(store_, mid, **kwargs):
                if mid == rec.id:
                    raise CorrectionError('simulated concurrent retire of target')
                return real_supersede(store_, mid, **kwargs)

            with mock.patch('daecore.memory.correction.supersede_record', _selective):
                result = server.supersede_memory(
                    target_memory_id=rec.id, correction_reason='replace it',
                    new_content='Port is 3000.',
                )

            self.assertIn('ERROR', result)
            recs = _fresh_store(server)._backend._read_records()
            self.assertEqual(recs[rec.id].state.value, 'active')  # target not retired
            winners = [r for r in recs.values()
                       if r.content == 'Port is 3000.' and r.id != rec.id]
            self.assertEqual(len(winners), 1)
            self.assertEqual(winners[0].state.value, 'superseded')  # hidden, not recallable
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
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = _temp_cfg(td)
            store = _fresh_store(server)
            target = store.remember('Port is 3001.')

            def _fail_on_target(store_, mid, **kwargs):
                if mid == target.id:
                    raise CorrectionError('simulated crash before the flip')
                return real_supersede(store_, mid, **kwargs)

            with mock.patch('daecore.memory.correction.supersede_record', _fail_on_target):
                r1 = server.supersede_memory(
                    target_memory_id=target.id, correction_reason='replace it',
                    new_content='Port is 3000.',
                )
            self.assertIn('ERROR', r1)

            # Retry, no fault injected: exact-dup re-finds the hidden winner.
            r2 = server.supersede_memory(
                target_memory_id=target.id, correction_reason='replace it',
                new_content='Port is 3000.',
            )
            self.assertIn('Superseded', r2)

            recs = _fresh_store(server)._backend._read_records()
            winners = [r for r in recs.values()
                       if r.content == 'Port is 3000.' and r.id != target.id]
            self.assertEqual(len(winners), 1)  # no second record minted
            winner = winners[0]
            self.assertEqual(winner.state.value, 'active')  # activated by the flip
            self.assertNotIn(SAC_PENDING_WINNER_MARKER, winner.metadata or {})  # cleared
            self.assertEqual(
                (winner.metadata or {}).get(SAC_REPLACEMENT_MARKER), target.id,
            )  # cycle-back marker stamped on the retry path
            self.assertEqual(recs[target.id].state.value, 'superseded')  # target hidden now

    def test_collapse_failure_does_not_retire_bystander(self):
        # HIGH regression: when new_content collapses onto a PRE-EXISTING record, a
        # failed supersession must NOT retire that record — it is a good independent
        # memory we did not author. The flip gates on the pending marker (which a
        # collapsed-onto record lacks) and there is no compensation, so the bystander
        # is never touched beyond a benign back-link.
        from unittest import mock

        from daecore.memory.correction import CorrectionError
        from daecore.memory.correction import supersede_record as real_supersede
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = _temp_cfg(td)
            store = _fresh_store(server)
            target = store.remember('Port is 3001.')
            bystander = store.remember('Port is 3000.')  # independent, good

            def _fail_on_target(store_, mid, **kwargs):
                if mid == target.id:
                    raise CorrectionError('simulated concurrent retire of target')
                return real_supersede(store_, mid, **kwargs)

            with mock.patch('daecore.memory.correction.supersede_record', _fail_on_target):
                result = server.supersede_memory(
                    target_memory_id=target.id, correction_reason='replace it',
                    new_content='Port is 3000.',  # collapses onto `bystander`
                )

            self.assertIn('ERROR', result)
            after = _fresh_store(server).get(bystander.id)
            self.assertEqual(after.state.value, 'active')  # bystander NOT retired

    def test_oserror_in_commit_leaves_winner_hidden(self):
        # MEDIUM regression: an OSError (write fault) during the core commit is
        # caught, and the replacement stays HIDDEN (minted state=superseded), never
        # surfacing both records.
        from unittest import mock

        from daecore.memory.correction import supersede_record as real_supersede
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = _temp_cfg(td)
            store = _fresh_store(server)
            target = store.remember('Port is 3001.')

            def _oserror_on_target(store_, mid, **kwargs):
                if mid == target.id:
                    raise OSError('disk full during commit')
                return real_supersede(store_, mid, **kwargs)

            with mock.patch('daecore.memory.correction.supersede_record', _oserror_on_target):
                result = server.supersede_memory(
                    target_memory_id=target.id, correction_reason='replace it',
                    new_content='Port is 3000.',  # fresh mint → winner_created=True
                )

            self.assertIn('ERROR', result)
            recs = _fresh_store(server)._backend._read_records()
            winners = [r for r in recs.values()
                       if r.content == 'Port is 3000.' and r.id != target.id]
            self.assertEqual(len(winners), 1)
            self.assertEqual(winners[0].state.value, 'superseded')  # hidden, not escaped

    def test_replace_marks_winner_activated_in_event(self):
        # The SUPERSEDED event records that the hidden replacement was flipped to
        # ACTIVE in the same commit (winner_activated), distinguishing a
        # replace-with-mint from a pure retire or a collapse-onto-existing.
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = _temp_cfg(td)
            store = _fresh_store(server)
            target = store.remember('Port is 3001.')

            server.supersede_memory(
                target_memory_id=target.id, correction_reason='replace it',
                new_content='Port is 3000.',
            )

            events = [
                e for e in _fresh_store(server).list_events()
                if e.event_type.value == 'superseded'
                and (e.metadata or {}).get('target_id') == target.id
            ]
            self.assertEqual(len(events), 1)
            self.assertTrue(events[0].metadata.get('winner_activated'))
            # Windows: collect cycles so any store handle pending GC closes
            # before TemporaryDirectory removes the files it points at.
            import gc

            gc.collect()


class MergeToolTests(unittest.TestCase):
    def test_merge_consolidates_and_activates_winner(self):
        from daecore.memory.schema import MemoryState
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = _temp_cfg(td)
            store = _fresh_store(server)
            a = store.remember('Logs ship to stdout.')
            b = store.remember('Logs ship to a file.')

            result = server.merge_memories(
                target_memory_ids=[a.id, b.id],
                new_content='Logs ship to stdout and a file.',
                correction_reason='consolidate log sinks',
            )

            self.assertIn('Merged 2 memories', result)
            self.assertIn('corr_', result)
            after = _fresh_store(server)
            self.assertEqual(after.get(a.id).state, MemoryState.SUPERSEDED)
            self.assertEqual(after.get(b.id).state, MemoryState.SUPERSEDED)
            winner_id = after.get(a.id).superseded_by
            self.assertEqual(after.get(b.id).superseded_by, winner_id)  # both point at one winner
            self.assertEqual(after.get(winner_id).state, MemoryState.ACTIVE)

    def test_merge_then_revert_restores_all(self):
        from daecore.memory.schema import MemoryState
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = _temp_cfg(td)
            store = _fresh_store(server)
            a = store.remember('Fact one.')
            b = store.remember('Fact two.')
            server.merge_memories(
                target_memory_ids=[a.id, b.id], new_content='Facts one and two.',
                correction_reason='merge them',
            )
            cid = _correction_id(server)
            winner_id = _fresh_store(server).get(a.id).superseded_by

            result = server.revert_correction(correction_id=cid)

            after = _fresh_store(server)
            self.assertEqual(after.get(a.id).state, MemoryState.ACTIVE)
            self.assertEqual(after.get(b.id).state, MemoryState.ACTIVE)
            self.assertEqual(after.get(winner_id).state, MemoryState.SUPERSEDED)
            self.assertIn('Reverted merge', result)

    def test_merge_rejects_fewer_than_two_distinct(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = _temp_cfg(td)
            a = _fresh_store(server).remember('Solo.')
            result = server.merge_memories(
                target_memory_ids=[a.id, a.id], new_content='x', correction_reason='y',
            )
        self.assertIn('at least 2 distinct', result)

    def test_merge_rejects_missing_new_content(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = _temp_cfg(td)
            store = _fresh_store(server)
            a = store.remember('A.')
            b = store.remember('B.')
            result = server.merge_memories(
                target_memory_ids=[a.id, b.id], new_content='', correction_reason='y',
            )
        self.assertIn('new_content is required', result)

    def test_merge_target_not_found(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = _temp_cfg(td)
            a = _fresh_store(server).remember('A.')
            result = server.merge_memories(
                target_memory_ids=[a.id, 'mem_ghost'], new_content='Merged.',
                correction_reason='y',
            )
        self.assertIn('action_preflight.target_missing', result)
        self.assertIn("'mem_ghost'", result)

    def test_merge_refuses_source_anchored_target(self):
        from daecore.memory.schema import MemoryState
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = _temp_cfg(td)
            store = _fresh_store(server)
            a = store.remember('Generated.')
            b = store.remember('Canonical.', epistemic_class='canonical')
            result = server.merge_memories(
                target_memory_ids=[a.id, b.id], new_content='Merged.', correction_reason='y',
            )
            self.assertIn('REFUSED', result)
            self.assertIn('source-anchored', result)
            self.assertEqual(_fresh_store(server).get(a.id).state, MemoryState.ACTIVE)  # untouched


class TerminalCollapseGuardTests(unittest.TestCase):
    """new_content that content-addresses onto an already-RETIRED record must be
    refused: remember would reinforce-and-return it still terminal + marker-less, so
    the correction would point the target at a hidden winner — both vanish."""

    def test_supersede_refuses_collapse_onto_retired_record(self):
        from daecore.memory.correction import supersede_record
        from daecore.memory.schema import MemoryState
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = _temp_cfg(td)
            store = _fresh_store(server)
            retired = store.remember('The cache backend is memcached.')
            supersede_record(store, retired.id, reason='retire it')  # now terminal
            target = store.remember('The cache backend is redis.')

            result = server.supersede_memory(
                target_memory_id=target.id, correction_reason='fix it',
                new_content='The cache backend is memcached.',  # collapses onto retired
            )

            self.assertIn('retired memory', result)
            self.assertIn('hide both', result)
            self.assertEqual(_fresh_store(server).get(target.id).state, MemoryState.ACTIVE)

    def test_merge_refuses_collapse_onto_retired_record(self):
        from daecore.memory.correction import supersede_record
        from daecore.memory.schema import MemoryState
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = _temp_cfg(td)
            store = _fresh_store(server)
            retired = store.remember('Consolidated fact about rails.')
            supersede_record(store, retired.id, reason='retire it')
            a = store.remember('Fragment A.')
            b = store.remember('Fragment B.')

            result = server.merge_memories(
                target_memory_ids=[a.id, b.id],
                new_content='Consolidated fact about rails.',  # collapses onto retired
                correction_reason='merge',
            )

            self.assertIn('retired memory', result)
            after = _fresh_store(server)
            self.assertEqual(after.get(a.id).state, MemoryState.ACTIVE)
            self.assertEqual(after.get(b.id).state, MemoryState.ACTIVE)

    def test_merge_retry_after_failure_self_heals(self):
        # The collapse guard must NOT refuse the op's OWN pending hidden winner: a
        # crashed merge leaves the consolidated record minted HIDDEN, and a retry must
        # re-find + activate it (not mint a duplicate, not be blocked as "retired").
        from unittest import mock

        from daecore.memory.correction import CorrectionError
        from daecore.memory.schema import MemoryState
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = _temp_cfg(td)
            store = _fresh_store(server)
            a = store.remember('Fragment A.')
            b = store.remember('Fragment B.')

            def _fail_once(store_, target_ids, **kwargs):
                raise CorrectionError('simulated crash after the hidden mint')

            with mock.patch('daecore.memory.correction.merge_records', _fail_once):
                r1 = server.merge_memories(
                    target_memory_ids=[a.id, b.id], new_content='Merged AB.',
                    correction_reason='merge',
                )
            self.assertIn('ERROR', r1)

            r2 = server.merge_memories(
                target_memory_ids=[a.id, b.id], new_content='Merged AB.',
                correction_reason='merge',
            )
            self.assertIn('Merged 2 memories', r2)
            recs = _fresh_store(server)._backend._read_records()
            winners = [r for r in recs.values()
                       if r.content == 'Merged AB.' and r.id not in (a.id, b.id)]
            self.assertEqual(len(winners), 1)  # no duplicate winner minted on retry
            self.assertEqual(winners[0].state, MemoryState.ACTIVE)  # activated by retry
            after = _fresh_store(server)
            self.assertEqual(after.get(a.id).state, MemoryState.SUPERSEDED)
            self.assertEqual(after.get(b.id).state, MemoryState.SUPERSEDED)


class AsOfReadOnlyTests(unittest.TestCase):
    def test_as_of_query_does_not_activate_current_head(self):
        # A normal recall activates the head (control); an as_of historical read of
        # the same query must NOT — it is a read-only "what was believed at T" view.
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = _temp_cfg(td)
            store = _fresh_store(server)
            rec = store.remember('Webhook retry uses exponential backoff.')

            server.recall_memory(query='webhook retry backoff')  # control: activates
            activated = _fresh_store(server).get(rec.id)
            self.assertGreater(activated.recall_count, rec.recall_count)
            baseline_recall = activated.recall_count
            baseline_activation = activated.activation_count

            server.recall_memory(query='webhook retry backoff', as_of='2020-01-01')
            after = _fresh_store(server).get(rec.id)
            self.assertEqual(after.recall_count, baseline_recall)        # unchanged
            self.assertEqual(after.activation_count, baseline_activation)

    def test_as_of_surfaces_predecessor_only_term(self):
        # The query term ('lexical') lives ONLY in the superseded predecessor; the
        # winner ('semantic') doesn't contain it, so current-state search misses.
        # The as_of historical augmentation must find the retired record and
        # resolve it to the belief at T.
        from datetime import datetime
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = _temp_cfg(td)
            store = _fresh_store(server)
            old = store.remember('The primary index is lexical.',
                                 now=datetime(2026, 1, 1, tzinfo=UTC))
            server.supersede_memory(
                target_memory_id=old.id, correction_reason='switched the index strategy',
                new_content='The primary index is semantic.',
            )
            result = server.recall_memory(query='lexical', as_of='2026-02-01')
            self.assertIn('lexical', result)                          # at-T belief surfaces
            self.assertIn('supersession predecessors included', result)

    def test_as_of_does_not_resurface_quarantined_record(self):
        # A quarantined record is lifecycle-hidden for SECURITY, not a correction;
        # a time-travel read must keep it hidden. Only SUPERSEDED predecessors are
        # historically resurrectable — re-admitting QUARANTINED/ARCHIVED/EXPIRED
        # would bypass the lifecycle gate.
        from datetime import datetime

        from daecore.memory.schema import MemoryState
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = _temp_cfg(td)
            store = _fresh_store(server)
            rec = store.remember('Held flag is quarantinedtokenxyz.',
                                 now=datetime(2026, 1, 1, tzinfo=UTC))
            # QUARANTINED is the runtime (MemoryState) axis the resolve_history
            # filter keys on; lifecycle_state is a separate axis, left valid.
            rec.state = MemoryState.QUARANTINED
            store.save_record(rec)
            result = server.recall_memory(
                query='quarantinedtokenxyz', as_of='2026-02-01')
            self.assertNotIn('quarantinedtokenxyz', result)

    def test_as_of_surfaces_predecessor_despite_unrelated_active_hit(self):
        # The gate bug: an unrelated active hit must not suppress a predecessor-only
        # term. One query term matches a current ACTIVE memory; the other lives ONLY
        # in a retired predecessor. Both must resolve at T — the historical
        # augmentation runs on EVERY as_of read, not only when the set is empty.
        from datetime import datetime
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = _temp_cfg(td)
            store = _fresh_store(server)
            store.remember('The deploy pipeline uses canaryword.',
                           now=datetime(2026, 1, 1, tzinfo=UTC))
            old = store.remember('The cache layer uses predword.',
                                 now=datetime(2026, 1, 1, tzinfo=UTC))
            server.supersede_memory(
                target_memory_id=old.id, correction_reason='swapped cache',
                new_content='The cache layer uses replacementword.',
            )
            result = server.recall_memory(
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
