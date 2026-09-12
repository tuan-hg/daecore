"""SqlcipherBackend round-trip and lock-semantics tests."""
from __future__ import annotations

import contextvars
import os
import sys
import tempfile
import threading
import types
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path

from tests._helpers.evidence_ids import mem_ref

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tests._helpers.records import commit_test_records  # noqa: E402


def _record_content(idx: int) -> str:
    return f'sqlcipher backend round-trip content {idx}'


def _record_id(idx: int) -> str:
    from daecore.memory.schema import memory_id

    return memory_id(_record_content(idx))


def _make_record(idx: int):
    from daecore.memory.coordinates import Origin
    from daecore.memory.schema import MemoryRecord, TierMode
    created = datetime(2026, 5, 26, 12, 0, 0, tzinfo=UTC) + timedelta(minutes=idx)
    return MemoryRecord(
        id=_record_id(idx),
        content=_record_content(idx),
        tier_mode=TierMode.PINNED_LONG,
        origin=Origin.AUTHORED,
        origin_subtype='test',
        content_types=['procedure', 'trap'],
        facet_posteriors={'procedure': 0.75, 'trap': 0.85},
        classifier_version='test-classifier-v1',
        tau_version='test-tau-v1',
        workspace_id='ws-unit-test',
        created_at=created,
        updated_at=created,
        observed_at=created,
        zone='unanchored',
    )


def _make_event(record_id: str, idx: int):
    from daecore.memory.schema import MemoryEvent, MemoryEventType
    return MemoryEvent(
        record_id=record_id,
        event_type=MemoryEventType.REINFORCED,
        created_at=datetime(2026, 5, 26, 13, 0, 0, tzinfo=UTC) + timedelta(seconds=idx),
        reason=f'roundtrip-{idx}',
        metadata={'idx': idx},
    )


class SqlcipherBackendTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-ecs-test-'))
        self.addCleanup(self._cleanup)
        from unittest.mock import patch

        control_env = {
            'DAECORE_HOME': str(self._tmp / 'system-home'),
            'DAECORE_MEMORY_HOME': str(self._tmp / 'memory-home'),
        }
        self._control_root = self._tmp.with_name(f'{self._tmp.name}-control')
        self.addCleanup(
            __import__('shutil').rmtree,
            self._control_root,
            True,
        )
        if os.name == 'nt':
            control_env['LOCALAPPDATA'] = str(self._control_root)
        else:
            control_env['XDG_STATE_HOME'] = str(self._control_root)
        self._env_patch = patch.dict(os.environ, control_env)
        self._env_patch.start()
        self.addCleanup(self._env_patch.stop)

        from daecore.operations.contract import Initiator
        from daecore.operations.registry import INTERNAL_OPERATION_TYPES
        from daecore.operations.runtime import operation_scope

        self._operation_scope = operation_scope(
            INTERNAL_OPERATION_TYPES['canonical-store-mutation'],
            initiator=Initiator.INTERNAL,
        )
        self._operation_scope.__enter__()
        self.addCleanup(self._operation_scope.__exit__, None, None, None)

    def _cleanup(self) -> None:
        import shutil
        shutil.rmtree(self._tmp, ignore_errors=True)

    def _backend(self):
        from daecore.memory.sqlcipher_backend import SqlcipherBackend
        return SqlcipherBackend(self._tmp / 'memory', b'k' * 32)

    def test_round_trip_records_preserves_all_fields(self) -> None:
        backend = self._backend()
        try:
            recs = {_record_id(i): _make_record(i) for i in range(5)}
            commit_test_records(backend, recs)
            loaded = backend.read_records()
            self.assertEqual(set(loaded.keys()), set(recs.keys()))
            for rid, orig in recs.items():
                got = loaded[rid]
                self.assertEqual(got.content, orig.content)
                # Tier and attention derive from the stored mode and
                # deadlines; those are what a round trip must preserve.
                self.assertEqual(got.tier_mode, orig.tier_mode)
                self.assertEqual(got.dormant_at, orig.dormant_at)
                self.assertEqual(got.auto_long_until, orig.auto_long_until)
                self.assertEqual(got.content_types, orig.content_types)
                self.assertEqual(got.zone, orig.zone)
                self.assertAlmostEqual(
                    got.facet_confidence, orig.facet_confidence, places=4
                )
                # observed_at survives the JSON serialization boundary.
                self.assertEqual(got.observed_at, orig.observed_at)
                # multi-axis fields preserved
                self.assertEqual(got.content_type, orig.content_type)
                self.assertEqual(got.origin, orig.origin)
                self.assertEqual(
                    got.attention_state(), orig.attention_state(),
                )
                # origin-workspace attribution survives the round trip
                self.assertEqual(got.workspace_id, orig.workspace_id)
        finally:
            backend.close()

    def test_health_counts_currency_backlog_and_holds_without_decoding(self):
        from dataclasses import replace
        from unittest.mock import patch

        from daecore.memory.projection_outbox import MAX_PROJECTION_ATTEMPTS
        from daecore.memory.record_holds import PayloadFailure, create_hold

        backend = self._backend()
        try:
            active, dormant, retired = [_make_record(i) for i in range(3)]
            dormant = replace(dormant, dormant_at=dormant.updated_at)
            retired = replace(retired, invalid_at=retired.updated_at)
            commit_test_records(backend, [active, dormant, retired])
            conn = backend._connection()
            conn.execute("UPDATE records SET payload = '{' WHERE id = ?", (active.id,))
            create_hold(conn, record_id=active.id, raw_payload='{',
                        failure=PayloadFailure('payload_json_invalid', None), current_runtime_identity='test')
            backend._enqueue_projection_core(conn, active.id, 'delete')
            conn.execute("UPDATE projection_outbox SET attempts = ?, enqueued_at = '2026-01-01T00:00:00Z' WHERE record_id = ?",
                         (MAX_PROJECTION_ATTEMPTS, active.id))
            conn.commit()
            before = conn.total_changes
            with patch.object(type(backend), '_decode_or_hold', side_effect=AssertionError('health decoded content')), \
                 patch.object(type(backend), 'list_events', side_effect=AssertionError('health decoded events')):
                counts = backend.health_counts()
            self.assertEqual(counts['current_memories'], 2)  # dormant is current; retired is not
            self.assertEqual(counts['held_records'], 1)
            self.assertEqual(counts['pending_updates'], 3)
            self.assertEqual(counts['failed_updates'], 1)
            self.assertGreater(counts['oldest_pending_seconds'], 0)
            self.assertEqual(conn.total_changes, before)
            conn.execute('DELETE FROM projection_outbox')
            conn.commit()
            empty = backend.health_counts()
            self.assertEqual(empty['pending_updates'], 0)
            self.assertEqual(empty['failed_updates'], 0)
            self.assertIsNone(empty['oldest_pending_seconds'])
        finally:
            backend.close()

    def test_health_reads_committed_counts_even_when_every_recall_reader_is_busy(self):
        from contextlib import ExitStack

        from daecore.storage.read_pool import READ_POOL_CAPACITY, ReadPoolUnavailable

        backend = self._backend()
        try:
            commit_test_records(backend, [_make_record(0)])
            with ExitStack() as stack:
                for _ in range(READ_POOL_CAPACITY):
                    stack.enter_context(backend._query_readers.acquire())
                with self.assertRaises(ReadPoolUnavailable):
                    stack.enter_context(backend._query_readers.acquire())
                conn = backend._connection()
                conn.execute('BEGIN')
                conn.execute('DELETE FROM records')
                try:
                    self.assertEqual(backend.health_counts()['current_memories'], 1)
                    self.assertTrue(conn.in_transaction)
                finally:
                    conn.rollback()
        finally:
            backend.close()

    def test_health_reuses_connection_but_observes_new_commits_and_reopens_after_close(self):
        from unittest.mock import patch

        backend = self._backend()
        commit_test_records(backend, [_make_record(0)])
        opened = []
        original = type(backend)._open_validated

        def track(reader, existed):
            opened.append(reader)
            return original(reader, existed)

        try:
            with patch.object(type(backend), '_open_validated', track):
                self.assertEqual(backend.health_counts()['current_memories'], 1)
                self.assertEqual(backend.health_counts()['current_memories'], 1)
                self.assertEqual(len(opened), 1)
                commit_test_records(backend, [_make_record(1)])
                self.assertEqual(backend.health_counts()['current_memories'], 2)
                self.assertEqual(len(opened), 1)
                backend.close()
                self.assertIsNone(opened[0]._conn)
                self.assertEqual(backend.health_counts()['current_memories'], 2)
                self.assertEqual(len(opened), 2)
        finally:
            backend.close()

    def test_record_batches_release_each_read_before_yield(self) -> None:
        backend = self._backend()
        try:
            records = {_record_id(i): _make_record(i) for i in range(3)}
            commit_test_records(backend, records)
            batches = backend.iter_record_batches(batch_size=1)

            # Pages are keyset-ordered by id, so the first one holds the
            # least reference rather than the earliest-written record.
            first = next(batches)
            self.assertEqual([record.id for record in first], [min(records)])

            # A write between yielded pages must not collide with a read
            # transaction held across model inference. The later key is
            # visible because every page is an independent bounded SELECT.
            # The inserted reference must sort past the cursor for that to be
            # the property under test, so pick one that does and say so.
            latecomer = next(
                index for index in range(9000, 9100)
                if _record_id(index) > max(records)
            )
            late_id = _record_id(latecomer)
            self.assertGreater(late_id, max(records))
            records[late_id] = _make_record(latecomer)
            commit_test_records(backend, [records[late_id]])
            remaining = [record.id for batch in batches for record in batch]
            self.assertIn(late_id, remaining)
        finally:
            backend.close()

    def test_round_trip_events_preserves_chain_hashes(self) -> None:
        backend = self._backend()
        try:
            backend.read_records()  # ensure schema initialized
            events = [_make_event(_record_id(1), i) for i in range(4)]
            backend.commit_correction([], events, enqueue_projection=False)
            loaded = backend.list_events()
            self.assertEqual(len(loaded), len(events))
            for orig, got in zip(events, loaded, strict=False):
                self.assertEqual(got.record_id, orig.record_id)
                self.assertEqual(got.event_type, orig.event_type)
                self.assertEqual(got.reason, orig.reason)
                self.assertEqual(got.metadata, orig.metadata)
        finally:
            backend.close()

    def test_lock_semantics_block_concurrent_write(self) -> None:
        """Two writers racing on the same rows serialize without corruption."""
        from daecore.memory.sqlcipher_backend import SqlcipherBackend
        memory_dir = self._tmp / 'memory'
        # Pre-create the shared schema before racing both writers.
        primer = SqlcipherBackend(memory_dir, b'k' * 32)
        primer.read_records()
        primer.close()
        results: list[str] = []

        def writer(label: str) -> None:
            try:
                back = SqlcipherBackend(memory_dir, b'k' * 32)
                racers = [_make_record(i) for i in range(10)]
                commit_test_records(back, racers)
                back.close()
                results.append(f'{label}:ok')
            except Exception as exc:  # noqa: BLE001
                results.append(f'{label}:err:{type(exc).__name__}')

        context_a = contextvars.copy_context()
        context_b = contextvars.copy_context()
        t1 = threading.Thread(target=context_a.run, args=(writer, 'A'))
        t2 = threading.Thread(target=context_b.run, args=(writer, 'B'))
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        # SQLite either serializes both or returns a lock error to one.
        self.assertEqual(len(results), 2)
        self.assertTrue(
            any(r.endswith(':ok') for r in results),
            f'expected at least one writer to succeed, got {results!r}',
        )
        check = SqlcipherBackend(memory_dir, b'k' * 32)
        self.assertEqual(len(check.read_records()), 10)
        check.close()

    def test_backend_kind_reports_sqlcipher(self) -> None:
        # Backend exposes its identity via the MemoryStore wrapper, but
        # the bare backend object also carries a discoverable attribute
        # for diagnostics. Confirm the class name + path.
        backend = self._backend()
        try:
            self.assertTrue(backend.store_path.name.endswith('.enc'))
            self.assertEqual(backend.__class__.__name__, 'SqlcipherBackend')
        finally:
            backend.close()

    # ------------------------------------------------------------------
    # mode='recovery-ro' plumbing (F5: recovery-read-only wiring)
    # ------------------------------------------------------------------

    def test_mode_defaults_to_active(self) -> None:
        backend = self._backend()
        try:
            self.assertEqual(backend._mode, 'active')
        finally:
            backend.close()

    def test_constructor_does_not_create_directory_before_guarded_open(self) -> None:
        from daecore.memory.sqlcipher_backend import SqlcipherBackend

        memory_dir = self._tmp / 'not-opened'
        backend = SqlcipherBackend(memory_dir, b'k' * 32)
        try:
            self.assertFalse(memory_dir.exists())
        finally:
            backend.close()

    def test_mode_recovery_ro_reads_existing_store_and_rejects_writes(self) -> None:
        from daecore.memory.sqlcipher_backend import SqlcipherBackend
        from daecore.storage import encrypted as _encrypted

        memory_dir = self._tmp / 'memory'
        primer = SqlcipherBackend(memory_dir, b'k' * 32)
        try:
            commit_test_records(primer, [_make_record(i) for i in range(3)])
        finally:
            primer.close()

        backend = SqlcipherBackend(memory_dir, b'k' * 32, mode='recovery-ro')
        try:
            self.assertEqual(backend._mode, 'recovery-ro')
            loaded = backend.read_records()
            self.assertEqual(len(loaded), 3, 'recovery-ro must still read existing data')
            with self.assertRaises(_encrypted._sqlcipher.DatabaseError):
                commit_test_records(backend, [_make_record(0)])
        finally:
            backend.close()

    def test_mode_recovery_ro_never_creates_a_missing_store(self) -> None:
        from daecore.memory.sqlcipher_backend import SqlcipherBackend
        from daecore.storage.encrypted import EncryptedDbUnavailable

        memory_dir = self._tmp / 'never-created'
        backend = SqlcipherBackend(memory_dir, b'k' * 32, mode='recovery-ro')
        try:
            with self.assertRaises(EncryptedDbUnavailable):
                backend.read_records()
        finally:
            backend.close()
        self.assertFalse(
            backend.store_path.exists(),
            'recovery-ro must never create the store file it did not find',
        )
        self.assertFalse(
            memory_dir.exists(),
            'recovery-ro must not create the missing parent directory',
        )

    def _patch_store_key(self):
        """Pin the store master key for MemoryStore-level tests."""
        from unittest.mock import patch

        from daecore.security.key_material import (
            MasterKey,
            ProviderId,
        )

        patcher = patch(
            'daecore.security.key_material.resolve_master',
            lambda **_kwargs: MasterKey(b'k' * 32, ProviderId.OS_KEYCHAIN),
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        bootstrap_patcher = patch(
            'daecore.security.key_material.bootstrap_master',
            lambda **_kwargs: MasterKey(b'k' * 32, ProviderId.OS_KEYCHAIN),
        )
        bootstrap_patcher.start()
        self.addCleanup(bootstrap_patcher.stop)

    def test_memory_store_dispatches_to_sqlcipher_backend(self) -> None:
        """End-to-end smoke: MemoryStore round-trips through the encrypted store.

        Verifies the dispatch path: ``MemoryStore.__init__`` constructs
        a SqlcipherBackend, ``remember()`` flows through the engine into
        ``backend.commit_remember()``, and ``list_records()`` reads back
        from the encrypted store. This is the only test that exercises
        the path at the public API surface; bare-backend tests above
        cover the persistence primitive in isolation.
        """
        from daecore.memory.store import MemoryStore
        self._patch_store_key()
        config = types.SimpleNamespace(memory_root=self._tmp / 'memory')
        store = MemoryStore(config)
        rec = store.remember(
            'sqlcipher dispatch round-trip',
            content_types=['trap'],
        ).record
        loaded = store.list_records(include_inactive=True)
        ids = {r.id for r in loaded}
        self.assertIn(rec.id, ids)
        # Round-trip the encrypted store: close + reopen + read; record
        # must survive. Drop the in-process backend handle by losing the
        # reference; SQLite WAL ensures durability.
        store.backend.close()
        store2 = MemoryStore(config)
        survived = store2.list_records(include_inactive=True)
        self.assertIn(rec.id, {r.id for r in survived})
        store2.backend.close()

    # ------------------------------------------------------------------
    # Store-wide meta k/v — the reclassify/update reconcile anchor
    # ------------------------------------------------------------------

    def test_meta_absent_key_reads_none(self) -> None:
        backend = self._backend()
        try:
            self.assertIsNone(backend.get_meta('classifier_version'))
        finally:
            backend.close()

    def test_meta_set_get_upsert_is_last_writer_wins(self) -> None:
        # The anchor is a classifier-bundle STRING tag, so the upsert must be
        # plain last-writer-wins -- NOT the monotonic-integer guard
        # init_encrypted_schema uses for encrypted_schema_version, which would
        # CAST a non-numeric tag to 0 and drop every write. A downgrade-shaped
        # rewrite must still land.
        backend = self._backend()
        try:
            backend.set_meta('classifier_version', 'clf-v1')
            self.assertEqual(backend.get_meta('classifier_version'), 'clf-v1')
            backend.set_meta('classifier_version', 'clf-v2')
            self.assertEqual(backend.get_meta('classifier_version'), 'clf-v2')
            backend.set_meta('classifier_version', 'clf-v0')
            self.assertEqual(backend.get_meta('classifier_version'), 'clf-v0')
            # The anchor write shares the table with the schema-version stamp
            # init writes; it must not disturb that pre-existing key.
            self.assertIsNotNone(backend.get_meta('encrypted_schema_version'))
        finally:
            backend.close()

    def test_meta_persists_across_reopen(self) -> None:
        # The reconcile registry's idempotency hinges on this: a LATER `daecore update` constructs a fresh store
        # and reads the anchor a prior `memory reclassify` wrote into store.enc.
        backend = self._backend()
        try:
            backend.set_meta('classifier_version', 'clf-v1')
        finally:
            backend.close()
        reopened = self._backend()
        try:
            self.assertEqual(reopened.get_meta('classifier_version'), 'clf-v1')
        finally:
            reopened.close()

    def test_store_meta_helpers_route_through_encrypted_backend(self) -> None:
        # facet_restamp.{read,write}_store_meta must persist the anchor
        # INSIDE store.enc for a sqlcipher-backed MemoryStore (no plaintext
        # meta.json sidecar) -- the wiring the reconcile registry's
        # idempotency depends on on the DEFAULT (encrypted) install.
        from daecore.memory.facet_restamp import read_store_meta, write_store_meta
        from daecore.memory.store import MemoryStore
        self._patch_store_key()
        config = types.SimpleNamespace(memory_root=self._tmp / 'memory')
        store = MemoryStore(config)
        try:
            self.assertEqual(read_store_meta(store), {})
            write_store_meta(store, 'classifier_version', 'clf-v9')
            self.assertEqual(read_store_meta(store), {'classifier_version': 'clf-v9'})
            # Landed in the encrypted table, not a plaintext sidecar.
            self.assertEqual(store.backend.get_meta('classifier_version'), 'clf-v9')
            self.assertFalse(
                (Path(store.memory_dir) / 'meta.json').exists(),
                'an encrypted store must not drop a plaintext meta.json',
            )
        finally:
            store.backend.close()

    def test_corrupt_store_raises_clear_error(self) -> None:
        from daecore.memory.sqlcipher_backend import SqlcipherBackend
        from daecore.storage.encrypted import EncryptedDbUnavailable
        backend = SqlcipherBackend(self._tmp / 'memory', b'g' * 32)
        commit_test_records(
            backend, {_record_id(i): _make_record(i) for i in range(5)},
        )
        path = backend.store_path
        backend.close()
        # Re-open with wrong key → EncryptedDbUnavailable.
        with self.assertRaises(EncryptedDbUnavailable):
            bad = SqlcipherBackend(path.parent, b'b' * 32)
            bad.read_records()

    def test_unsupported_schema_version_is_refused_without_mutation(self) -> None:
        """A non-current store refuses rather than silently self-healing."""
        from daecore.memory.sqlcipher_backend import SqlcipherBackend
        from daecore.storage.encrypted import open_encrypted_db
        from daecore.storage.encrypted_schema import EncryptedSchemaMismatchError

        backend = self._backend()
        backend.read_records()
        path = backend.store_path
        backend.close()

        conn = open_encrypted_db(path, b'k' * 32, durability='full')
        conn.execute(
            "UPDATE daecore_meta SET value = '2' "
            "WHERE key = 'encrypted_schema_version'"
        )
        conn.commit()
        conn.close()

        reopened = SqlcipherBackend(path.parent, b'k' * 32)
        with self.assertRaises(EncryptedSchemaMismatchError):
            reopened.read_records()
        reopened.close()

        verify = open_encrypted_db(path, b'k' * 32, mode='recovery-ro')
        try:
            row = verify.execute(
                "SELECT value FROM daecore_meta "
                "WHERE key = 'encrypted_schema_version'"
            ).fetchone()
            self.assertEqual(row[0], '2')
        finally:
            verify.close()

    def test_newer_schema_version_is_not_downgraded(self) -> None:
        """A store written by a NEWER runtime stays refused — the stamp guard
        never downgrades, so forward-compat detection holds."""
        from daecore.memory.sqlcipher_backend import SqlcipherBackend
        from daecore.storage.encrypted import open_encrypted_db
        from daecore.storage.encrypted_schema import EncryptedSchemaMismatchError

        backend = self._backend()
        backend.read_records()
        path = backend.store_path
        backend.close()

        conn = open_encrypted_db(path, b'k' * 32, durability='full')
        conn.execute(
            "UPDATE daecore_meta SET value = '99' "
            "WHERE key = 'encrypted_schema_version'"
        )
        conn.commit()
        conn.close()

        reopened = SqlcipherBackend(path.parent, b'k' * 32)
        with self.assertRaises(EncryptedSchemaMismatchError):
            reopened.read_records()
        reopened.close()

        verify = open_encrypted_db(path, b'k' * 32, mode='recovery-ro')
        try:
            row = verify.execute(
                "SELECT value FROM daecore_meta "
                "WHERE key = 'encrypted_schema_version'"
            ).fetchone()
            self.assertEqual(row[0], '99')
        finally:
            verify.close()

    def test_current_schema_open_does_not_run_schema_initializer(self) -> None:
        from unittest.mock import patch

        backend = self._backend()
        backend.read_records()
        path = backend.store_path
        backend.close()

        with patch(
            'daecore.memory.sqlcipher_backend.init_encrypted_schema',
            side_effect=AssertionError('existing stores must be validated, not initialized'),
        ):
            reopened = type(backend)(path.parent, b'k' * 32)
            try:
                self.assertEqual(reopened.read_records(), {})
            finally:
                reopened.close()


    def test_recent_events_honors_max_bytes(self) -> None:
        """_recent_events stops accumulating once max_bytes is crossed.

        Write 5 events with controlled payload sizes.  Measure the actual
        LENGTH(payload) of a single row from the DB (avoids hard-coding a
        byte count that drifts with schema changes), then set max_bytes to
        fit exactly 2 events plus a 1-byte margin.  Assert that exactly 2
        events are returned — the row-count limit is not crossed and the
        byte budget is respected.
        """
        backend = self._backend()
        try:
            events = [_make_event(_record_id(0), i) for i in range(5)]
            backend.commit_correction([], events, enqueue_projection=False)

            # Measure the ACTUAL newest-first payload sizes rather than
            # assuming every row is the same width: the walk is newest-first,
            # and a fixture whose rows differ by even one byte would make a
            # single-row estimate select a different count than the budget
            # actually admits.
            conn = backend._connection()
            sizes = [
                int(row['pl'])
                for row in conn.execute(
                    'SELECT LENGTH(payload) AS pl FROM events ORDER BY rowid DESC'
                )
            ]

            # Budget stops on the row that first crosses it, so a budget one
            # byte under the first two rows' total admits exactly those two.
            max_bytes = sizes[0] + sizes[1] - 1

            result = backend._recent_events(max_bytes=max_bytes)
            self.assertEqual(
                len(result),
                2,
                f'expected 2 events within {max_bytes}-byte budget '
                f'(newest-first payload sizes={sizes}); got {len(result)}',
            )
        finally:
            backend.close()

    def test_transfer_emptiness_includes_every_memory_bound_residue(self) -> None:
        backend = self._backend()
        try:
            conn = backend._connection()
            self.assertTrue(backend.transfer_population_is_empty())
            conn.execute(
                'INSERT INTO conversations('
                'conversation_id, created_at, updated_at, schema_version, payload'
                ') VALUES (?,?,?,?,?)',
                ('conversation-1', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z', 1, '{}'),
            )
            conn.commit()
            self.assertFalse(backend.transfer_population_is_empty())
            conn.execute('DELETE FROM conversations')
            conn.execute(
                'INSERT INTO memory_source_bindings('
                'binding_id, record_id, source_path, provider, created_at, '
                'updated_at, schema_version, payload) VALUES (?,?,?,?,?,?,?,?)',
                (
                    'binding-1', mem_ref('transfer-binding'), 'source.md', 'test',
                    '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z', 1, '{}',
                ),
            )
            conn.commit()
            self.assertFalse(backend.transfer_population_is_empty())
            conn.execute('DELETE FROM memory_source_bindings')
            record_id = mem_ref('transfer-residue')
            conn.execute(
                'INSERT INTO stamp_ledger(ts, record_id, payload) VALUES (?,?,?)',
                ('2026-01-01T00:00:00Z', record_id, '{}'),
            )
            conn.commit()
            self.assertFalse(backend.transfer_population_is_empty())
            conn.execute('DELETE FROM stamp_ledger')
            conn.execute(
                'INSERT INTO mirror_reconcile_state(record_id) VALUES (?)',
                (record_id,),
            )
            conn.commit()
            self.assertFalse(backend.transfer_population_is_empty())
            conn.execute('DELETE FROM mirror_reconcile_state')
            conn.execute(
                'INSERT INTO query_result_links('
                'occurrence_id, memory_id, kind, final_rank, lifecycle_credit'
                ') VALUES (?,?,?,?,?)',
                ('occ-transfer-residue', record_id, 'owned_memory', 1, 0),
            )
            conn.commit()
            self.assertFalse(backend.transfer_population_is_empty())
            conn.execute('DELETE FROM query_result_links')
            conn.commit()
            self.assertTrue(backend.transfer_population_is_empty())
        finally:
            backend.close()

    def test_transfer_snapshot_refuses_event_column_payload_mismatch(self) -> None:
        from daecore.memory.backend_errors import MemoryStoreIntegrityError

        records = [_make_record(0), _make_record(1)]
        backend = self._backend()
        try:
            commit_test_records(backend, records)
            conn = backend._connection()
            conn.execute(
                'UPDATE events SET event_id = ? WHERE rowid = '
                '(SELECT MIN(rowid) FROM events)',
                ('evt_' + 'a' * 64,),
            )
            conn.commit()
            with self.assertRaisesRegex(MemoryStoreIntegrityError, 'payload disagrees with its indexed identity'):
                list(backend.iter_transfer_snapshot())
            conn.execute(
                "UPDATE events SET event_id = json_extract(payload, '$.event_id')"
            )
            conn.execute(
                'UPDATE events SET record_id = ?',
                (records[1].id,),
            )
            conn.commit()
            with self.assertRaisesRegex(MemoryStoreIntegrityError, 'payload disagrees with its indexed identity'):
                list(backend.iter_transfer_snapshot())
        finally:
            backend.close()


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
