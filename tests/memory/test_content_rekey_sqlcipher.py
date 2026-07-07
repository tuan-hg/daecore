"""Content-rekey against the ENCRYPTED SqlcipherBackend — isolated in its own
file because the native crypto backend cannot share a whole-directory pytest
run with the ONNX classifier. Proves the migration is backend-mediated (a raw
records.jsonl rewrite would silently corrupt store.enc).
"""
from __future__ import annotations

import sys
import tempfile
import types
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.memory import MemoryStore  # noqa: E402
from daecore.memory.schema import (  # noqa: E402
    MemoryRecord,
    MemoryState,
    MemoryTier,
    memory_id,
)


def _record(content, *, scope, workspace_id, idx, rid):
    created = datetime(2026, 5, 1, 12, 0, 0, tzinfo=UTC) + timedelta(minutes=idx)
    return MemoryRecord(
        id=rid,
        content=content,
        tier=MemoryTier.LONG,
        state=MemoryState.ACTIVE,
        source='test',
        types=['trap'],
        scope=scope,
        workspace_id=workspace_id,
        created_at=created,
        updated_at=created,
        observed_at=created,
        last_activated_at=created,
        content_type='trap',
        epistemic_class='agent_authored',
        validation_status='unverified',
    )


class ContentRekeyEncryptedBackendTests(unittest.TestCase):
    def setUp(self):
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-rekey-enc-'))
        self.addCleanup(self._cleanup)
        config = types.SimpleNamespace(memory_root=self._tmp / 'memory')
        self.store = MemoryStore(config, backend='sqlcipher', encryption_key=b'k' * 32)
        self.addCleanup(self.store.backend.close)

    def _cleanup(self):
        import shutil
        shutil.rmtree(self._tmp, ignore_errors=True)

    def test_apply_merges_on_encrypted_backend(self):
        a = _record('encrypted dup body', scope='repo-a', workspace_id='ws-a',
                    idx=0, rid='mem_enc_a')
        a.recall_count = 2
        b = _record('encrypted dup body', scope='repo-b', workspace_id='ws-b',
                    idx=5, rid='mem_enc_b')
        b.recall_count = 3
        with self.store._locked():
            existing = self.store._backend._read_records()
            existing[a.id] = a
            existing[b.id] = b
            self.store._backend._write_records(existing)

        from daecore.memory.migrations.content_rekey import content_rekey
        result = content_rekey(self.store, apply=True)
        self.assertTrue(result['applied'])
        self.assertEqual(result['merge_groups'], 1)

        recs = self.store.list_records(include_inactive=True)
        self.assertEqual(len(recs), 1)
        s = recs[0]
        self.assertEqual(s.id, memory_id('encrypted dup body'))
        self.assertEqual(s.recall_count, 5)
        self.assertEqual(s.corroboration_count, 2)

        # Re-run is a no-op (idempotent on the encrypted store too).
        second = content_rekey(self.store, apply=True)
        self.assertEqual(second['merge_groups'], 0)

    def test_apply_rekeys_stranded_singleton_on_encrypted_backend(self):
        # The modal operator case (a normal single-repo store: legacy records, no
        # two-scope dups) must re-key the stranded singleton onto its content-only
        # id on the ENCRYPTED backend too, so a later remember reinforces rather
        # than fragments.
        rec = _record('enc stranded body', scope='repo-a', workspace_id='ws-a',
                      idx=0, rid='mem_enc_stale_preR2')
        with self.store._locked():
            existing = self.store._backend._read_records()
            existing[rec.id] = rec
            self.store._backend._write_records(existing)

        from daecore.memory.migrations.content_rekey import content_rekey
        result = content_rekey(self.store, apply=True)
        self.assertTrue(result['applied'])
        self.assertEqual(result['merge_groups'], 0)
        self.assertEqual(result['records_rekeyed'], 1)
        ids = {r.id for r in self.store.list_records(include_inactive=True)}
        self.assertEqual(ids, {memory_id('enc stranded body')})
        # Idempotent: second apply finds nothing to do.
        second = content_rekey(self.store, apply=True)
        self.assertEqual(second['records_rekeyed'], 0)

    def test_apply_remaps_binding_record_id_off_deleted_old_id(self):
        # memory_source_bindings carry a record_id FK onto record ids. The rekey
        # changes EVERY record id, so a binding written against a legacy
        # id would point at a now-deleted record (orphaned anchor) unless the
        # migration remaps it. No `daecore refresh` heals this -- refresh rebuilds
        # the corpus/retrieval index, never bindings. Assert the FK follows the
        # survivor id after a merge.
        content = 'anchored insight body'
        a = _record(content, scope='repo-a', workspace_id='ws-a',
                    idx=0, rid='mem_enc_anchor_a')
        b = _record(content, scope='repo-b', workspace_id='ws-b',
                    idx=5, rid='mem_enc_anchor_b')
        with self.store._locked():
            existing = self.store._backend._read_records()
            existing[a.id] = a
            existing[b.id] = b
            self.store._backend._write_records(existing)
            # A binding pinned to the LOSER's legacy id (b folds into a). After
            # the rekey both old ids are gone; survivor id == memory_id(content).
            self.store._backend.write_bindings([{
                'binding_id': 'bind_0001',
                'record_id': 'mem_enc_anchor_b',
                'source_path': 'src/foo.py',
                'provider': 'test',
                'schema_version': 1,
            }])

        survivor_id = memory_id(content)
        # Sanity: the seeded binding points at a soon-to-be-deleted id.
        before = self.store._backend.read_bindings()
        self.assertEqual(before[0]['record_id'], 'mem_enc_anchor_b')

        from daecore.memory.migrations.content_rekey import content_rekey
        result = content_rekey(self.store, apply=True)
        self.assertTrue(result['applied'])
        self.assertEqual(result['merge_groups'], 1)

        recs = self.store.list_records(include_inactive=True)
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0].id, survivor_id)

        bindings = self.store._backend.read_bindings()
        self.assertEqual(len(bindings), 1)
        self.assertEqual(bindings[0]['record_id'], survivor_id)
        # No binding points at a deleted id.
        live_ids = {r.id for r in recs}
        self.assertIn(bindings[0]['record_id'], live_ids)

    def test_apply_remaps_binding_on_stranded_singleton(self):
        # The modal single-repo case: one legacy singleton re-keyed (no merge).
        # A binding on its old id must follow to the content-only id.
        content = 'singleton anchored body'
        rec = _record(content, scope='repo-a', workspace_id='ws-a',
                      idx=0, rid='mem_enc_single_old')
        with self.store._locked():
            existing = self.store._backend._read_records()
            existing[rec.id] = rec
            self.store._backend._write_records(existing)
            self.store._backend.write_bindings([{
                'binding_id': 'bind_single',
                'record_id': 'mem_enc_single_old',
                'source_path': 'src/bar.py',
                'schema_version': 1,
            }])

        from daecore.memory.migrations.content_rekey import content_rekey
        content_rekey(self.store, apply=True)

        survivor_id = memory_id(content)
        bindings = self.store._backend.read_bindings()
        self.assertEqual(bindings[0]['record_id'], survivor_id)

    def test_apply_leaves_preexisting_dangling_binding_unchanged(self):
        # A binding whose record_id has NO record (a pre-existing dangler, absent
        # from id_map) is out of scope for the rekey -- left unchanged, not
        # rewritten to some surviving id.
        content = 'dangler-coexist body'
        rec = _record(content, scope='repo-a', workspace_id='ws-a',
                      idx=0, rid='mem_enc_coexist_old')
        with self.store._locked():
            existing = self.store._backend._read_records()
            existing[rec.id] = rec
            self.store._backend._write_records(existing)
            self.store._backend.write_bindings([{
                'binding_id': 'bind_dangle',
                'record_id': 'mem_never_existed',
                'source_path': 'src/baz.py',
                'schema_version': 1,
            }])

        from daecore.memory.migrations.content_rekey import content_rekey
        content_rekey(self.store, apply=True)

        bindings = self.store._backend.read_bindings()
        self.assertEqual(bindings[0]['record_id'], 'mem_never_existed')


class ContentRekeyEncryptedCrashRecoveryTests(unittest.TestCase):
    """Fault injection on the ENCRYPTED backend: kill inside commit_rekey's
    spanning transaction (before COMMIT) and prove the store ROLLS BACK to its
    pre-rekey state -- records keep their OLD ids, no orphaned events/edges/
    bindings -- then a clean rerun fully migrates. The atomic-transaction
    invariant differs from the JSONL journal-replay invariant; assert it
    directly."""

    def setUp(self):
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-rekey-enc-crash-'))
        self.addCleanup(self._cleanup)
        config = types.SimpleNamespace(memory_root=self._tmp / 'memory')
        self.store = MemoryStore(config, backend='sqlcipher', encryption_key=b'k' * 32)
        self.addCleanup(self.store.backend.close)

    def _cleanup(self):
        import shutil
        shutil.rmtree(self._tmp, ignore_errors=True)

    def test_crash_inside_transaction_rolls_back_then_rerun_repairs(self):
        content = 'enc crash body'
        a = _record(content, scope='repo-a', workspace_id='ws-a',
                    idx=0, rid='mem_enc_crash_a')
        a.recall_count = 2
        b = _record(content, scope='repo-b', workspace_id='ws-b',
                    idx=5, rid='mem_enc_crash_b')
        b.recall_count = 3
        with self.store._locked():
            existing = self.store._backend._read_records()
            existing[a.id] = a
            existing[b.id] = b
            self.store._backend._write_records(existing)
            from daecore.memory.schema import MemoryEvent, MemoryEventType
            self.store._backend._append_event_unlocked(MemoryEvent(
                record_id='mem_enc_crash_b',
                event_type=MemoryEventType.RECALLED,
                created_at=datetime(2026, 5, 1, 14, 0, 0, tzinfo=UTC),
                reason='pre-crash event on a loser id',
            ))

        backend = self.store._backend
        # Inject a crash AFTER records+events are written but BEFORE commit, so
        # the rollback path is exercised (records must revert to old ids).
        real_edges_core = backend._write_edges_core

        def boom(conn, edges):
            raise RuntimeError('injected crash inside commit_rekey txn')

        backend._write_edges_core = boom
        from daecore.memory.migrations.content_rekey import content_rekey
        with self.assertRaises(RuntimeError):
            content_rekey(self.store, apply=True)
        backend._write_edges_core = real_edges_core

        # Rolled back: BOTH old ids still present, no survivor, event still on
        # its original loser id (consistent old state, not a half-migration).
        ids = {r.id for r in self.store.list_records(include_inactive=True)}
        self.assertEqual(ids, {'mem_enc_crash_a', 'mem_enc_crash_b'})
        ev_ids = {e.record_id for e in self.store.list_events()}
        self.assertIn('mem_enc_crash_b', ev_ids)

        # Clean rerun fully migrates from the recovered old state.
        result = content_rekey(self.store, apply=True)
        self.assertTrue(result['applied'])
        self.assertEqual(result['merge_groups'], 1)
        survivor_id = memory_id(content)
        recs = self.store.list_records(include_inactive=True)
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0].id, survivor_id)
        self.assertEqual(recs[0].recall_count, 5)  # 2 + 3 folded
        ev_ids = {e.record_id for e in self.store.list_events()}
        self.assertNotIn('mem_enc_crash_b', ev_ids)
        self.assertIn(survivor_id, ev_ids)


if __name__ == '__main__':
    unittest.main()
