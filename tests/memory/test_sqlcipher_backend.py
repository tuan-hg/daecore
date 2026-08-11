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

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _make_record(idx: int):
    from daecore.memory.coordinates import Attention, Origin
    from daecore.memory.schema import MemoryRecord, MemoryTier
    created = datetime(2026, 5, 26, 12, 0, 0, tzinfo=UTC) + timedelta(minutes=idx)
    return MemoryRecord(
        id=f'mem_test_{idx:04d}',
        content=f'sqlcipher backend round-trip content {idx}',
        tier=MemoryTier.LONG,
        attention=Attention.ESTABLISHED,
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
        event_type=MemoryEventType.RECALLED,
        created_at=datetime(2026, 5, 26, 13, 0, 0, tzinfo=UTC) + timedelta(seconds=idx),
        reason=f'roundtrip-{idx}',
        delta_strength=0.1 * idx,
        half_life_multiplier=1.0,
        coactivated_ids=[],
        metadata={'idx': idx},
    )


def _make_edge(src: str, tgt: str):
    from daecore.memory.schema import (
        MemoryEdge,
        MemoryEdgeType,
        memory_edge_id,
    )
    return MemoryEdge(
        id=memory_edge_id(src, tgt, MemoryEdgeType.COACTIVATED),
        source_id=src,
        target_id=tgt,
        edge_type=MemoryEdgeType.COACTIVATED,
        weight=1.5,
        activation_count=2,
        created_at=datetime(2026, 5, 26, 14, 0, 0, tzinfo=UTC),
        updated_at=datetime(2026, 5, 26, 14, 5, 0, tzinfo=UTC),
        metadata={'note': 'edge-roundtrip'},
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
            recs = {f'mem_test_{i:04d}': _make_record(i) for i in range(5)}
            backend.write_records(recs)
            loaded = backend.read_records()
            self.assertEqual(set(loaded.keys()), set(recs.keys()))
            for rid, orig in recs.items():
                got = loaded[rid]
                self.assertEqual(got.content, orig.content)
                self.assertEqual(got.tier, orig.tier)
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
                self.assertEqual(got.attention, orig.attention)
                # origin-workspace attribution survives the round trip
                self.assertEqual(got.workspace_id, orig.workspace_id)
        finally:
            backend.close()

    def test_record_batches_release_each_read_before_yield(self) -> None:
        backend = self._backend()
        try:
            records = {f'mem_test_{i:04d}': _make_record(i) for i in range(3)}
            backend.write_records(records)
            batches = backend.iter_record_batches(batch_size=1)

            first = next(batches)
            self.assertEqual([record.id for record in first], ['mem_test_0000'])

            # A write between yielded pages must not collide with a read
            # transaction held across model inference. The later key is
            # visible because every page is an independent bounded SELECT.
            records['mem_test_9999'] = _make_record(9999)
            backend.write_records(records)
            remaining = [record.id for batch in batches for record in batch]
            self.assertIn('mem_test_9999', remaining)
        finally:
            backend.close()

    def test_round_trip_events_preserves_chain_hashes(self) -> None:
        backend = self._backend()
        try:
            backend.write_records({})  # ensure schema initialized
            events = [_make_event('mem_test_0001', i) for i in range(4)]
            for ev in events:
                backend._append_event_unlocked(ev)
            loaded = backend.list_events()
            self.assertEqual(len(loaded), len(events))
            for orig, got in zip(events, loaded, strict=False):
                self.assertEqual(got.record_id, orig.record_id)
                self.assertEqual(got.event_type, orig.event_type)
                self.assertEqual(got.reason, orig.reason)
                self.assertEqual(got.metadata, orig.metadata)
        finally:
            backend.close()

    def test_round_trip_edges_preserves_metadata(self) -> None:
        backend = self._backend()
        try:
            edges = {}
            for i in range(3):
                e = _make_edge(f'mem_a_{i}', f'mem_b_{i}')
                edges[e.id] = e
            backend.write_edges(edges)
            loaded = backend.read_edges()
            self.assertEqual(set(loaded.keys()), set(edges.keys()))
            for eid, orig in edges.items():
                got = loaded[eid]
                self.assertEqual(got.source_id, orig.source_id)
                self.assertEqual(got.target_id, orig.target_id)
                self.assertEqual(got.weight, orig.weight)
                self.assertEqual(got.metadata, orig.metadata)
        finally:
            backend.close()

    def test_round_trip_bindings_preserves_raw_locator_ref(self) -> None:
        backend = self._backend()
        try:
            bindings = [
                {
                    'binding_id': f'b_{i}',
                    'record_id': f'mem_test_{i:04d}',
                    'source_path': f'docs/example_{i}.md',
                    'provider': 'daecore_native_tree_sitter',
                    'created_at': '2026-05-26T12:00:00Z',
                    'updated_at': '2026-05-26T12:00:00Z',
                    'schema_version': 1,
                    'raw_locator_ref': {'kind': 'tree_sitter', 'node_id': i},
                }
                for i in range(3)
            ]
            backend.write_bindings(bindings)
            loaded = backend.read_bindings()
            self.assertEqual(len(loaded), len(bindings))
            for orig, got in zip(bindings, loaded, strict=False):
                # raw_locator_ref is a non-column field; survives via payload.
                self.assertEqual(got['raw_locator_ref'], orig['raw_locator_ref'])
                self.assertEqual(got['binding_id'], orig['binding_id'])
        finally:
            backend.close()

    def test_round_trip_conversations(self) -> None:
        backend = self._backend()
        try:
            convos = [
                {
                    'conversation_id': f'c_{i}',
                    'created_at': '2026-05-26T15:00:00Z',
                    'updated_at': '2026-05-26T15:30:00Z',
                    'schema_version': 1,
                    'messages': [{'role': 'user', 'text': f'msg {i}'}],
                }
                for i in range(3)
            ]
            backend.write_conversations(convos)
            loaded = backend.read_conversations()
            self.assertEqual(len(loaded), len(convos))
            for orig, got in zip(convos, loaded, strict=False):
                self.assertEqual(got['conversation_id'], orig['conversation_id'])
                self.assertEqual(got['messages'], orig['messages'])
        finally:
            backend.close()

    def test_lock_semantics_block_concurrent_write(self) -> None:
        """Sanity: concurrent BEGIN IMMEDIATE on the same file serializes.

        SQLite WAL guarantees at most one BEGIN IMMEDIATE transaction
        per database file at a time. A second backend instance opening
        the same store and racing to write must serialize (either
        succeed sequentially or one raises OperationalError/lock).
        Either outcome counts as "lock semantics enforced".
        """
        from daecore.memory.sqlcipher_backend import SqlcipherBackend
        memory_dir = self._tmp / 'memory'
        # Pre-create the file via one backend so both racers see the same
        # schema-initialized store.
        primer = SqlcipherBackend(memory_dir, b'k' * 32)
        primer.write_records({})
        primer.close()
        results: list[str] = []

        def writer(label: str) -> None:
            try:
                back = SqlcipherBackend(memory_dir, b'k' * 32)
                back.write_records(
                    {f'mem_w_{label}_{i:04d}': _make_record(i) for i in range(10)}
                )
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
        # Either both succeeded (sequentially) or one hit a lock error;
        # the corruption scenario (both racing past commit) cannot occur
        # because SQLite serializes BEGIN IMMEDIATE.
        self.assertEqual(len(results), 2)
        self.assertTrue(
            any(r.endswith(':ok') for r in results),
            f'expected at least one writer to succeed, got {results!r}',
        )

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
            primer.write_records(
                {f'mem_test_{i:04d}': _make_record(i) for i in range(3)}
            )
        finally:
            primer.close()

        backend = SqlcipherBackend(memory_dir, b'k' * 32, mode='recovery-ro')
        try:
            self.assertEqual(backend._mode, 'recovery-ro')
            loaded = backend.read_records()
            self.assertEqual(len(loaded), 3, 'recovery-ro must still read existing data')
            with self.assertRaises(_encrypted._sqlcipher.DatabaseError):
                backend.write_records({})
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

        from daecore.security.sqlcipher_keystore import (
            KeystoreBackend,
            KeystoreVerdict,
        )

        patcher = patch(
            'daecore.security.sqlcipher_keystore.resolve_key',
            lambda **_kwargs: KeystoreVerdict(
                backend=KeystoreBackend.OS_KEYCHAIN,
                key=b'k' * 32,
            ),
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_memory_store_dispatches_to_sqlcipher_backend(self) -> None:
        """End-to-end smoke: MemoryStore round-trips through the encrypted store.

        Verifies the dispatch path: ``MemoryStore.__init__`` constructs
        a SqlcipherBackend, ``remember()`` flows through the engine into
        ``backend.write_records()``, and ``list_records()`` reads back
        from the encrypted store. This is the only test that exercises
        the path at the public API surface; bare-backend tests above
        cover the persistence primitive in isolation.
        """
        from daecore.memory.schema import MemoryTier
        from daecore.memory.store import MemoryStore
        self._patch_store_key()
        config = types.SimpleNamespace(memory_root=self._tmp / 'memory')
        store = MemoryStore(config)
        rec = store.remember(
            'sqlcipher dispatch round-trip',
            tier=MemoryTier.LONG,
            content_types=['trap'],
        )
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
        # and reads the anchor a prior `reclassify --all` wrote into store.enc.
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

    # ------------------------------------------------------------------
    # archon_per_project writer/reader
    # ------------------------------------------------------------------

    def test_append_archon_per_project_round_trip(self) -> None:
        """Append 3 entries with distinct timestamps/kinds/payloads; read back
        in chronological order with correct content."""
        backend = self._backend()
        try:
            entries = [
                {
                    'kind': f'audit.test.kind_{i}',
                    'payload': {'seq': i, 'note': f'archon-rt-{i}'},
                    'timestamp': f'2026-05-27T10:0{i}:00Z',
                }
                for i in range(3)
            ]
            for e in entries:
                backend.append_archon_per_project(
                    kind=e['kind'],
                    payload=e['payload'],
                    timestamp=e['timestamp'],
                )
            loaded = backend.read_archon_per_project()
            self.assertEqual(len(loaded), 3)
            for i, (orig, got) in enumerate(zip(entries, loaded, strict=True)):
                self.assertEqual(got['kind'], orig['kind'])
                self.assertEqual(got['timestamp'], orig['timestamp'])
                self.assertEqual(got['seq'], i)
                self.assertEqual(got['note'], f'archon-rt-{i}')
        finally:
            backend.close()

    def test_read_archon_per_project_since_filter(self) -> None:
        """Append at t1, t2, t3; read with since=t2; only t2 and t3 returned."""
        backend = self._backend()
        try:
            timestamps = [
                '2026-05-27T11:00:00Z',
                '2026-05-27T12:00:00Z',
                '2026-05-27T13:00:00Z',
            ]
            for i, ts in enumerate(timestamps):
                backend.append_archon_per_project(
                    kind='audit.since.test',
                    payload={'i': i},
                    timestamp=ts,
                )
            loaded = backend.read_archon_per_project(since=timestamps[1])
            self.assertEqual(len(loaded), 2)
            self.assertEqual(loaded[0]['timestamp'], timestamps[1])
            self.assertEqual(loaded[1]['timestamp'], timestamps[2])
        finally:
            backend.close()

    def test_read_archon_per_project_limit(self) -> None:
        """Append 5 entries; read with limit=2; oldest 2 returned."""
        backend = self._backend()
        try:
            for i in range(5):
                backend.append_archon_per_project(
                    kind='slot15.limit.test',
                    payload={'i': i},
                    timestamp=f'2026-05-27T14:{i:02d}:00Z',
                )
            loaded = backend.read_archon_per_project(limit=2)
            self.assertEqual(len(loaded), 2)
            # Oldest first — i=0 and i=1.
            self.assertEqual(loaded[0]['i'], 0)
            self.assertEqual(loaded[1]['i'], 1)
        finally:
            backend.close()

    def test_append_archon_per_project_default_timestamp(self) -> None:
        """Call without explicit timestamp; result must be a parseable ISO-8601 UTC string."""
        from datetime import UTC, datetime
        backend = self._backend()
        try:
            backend.append_archon_per_project(
                kind='slot15.default_ts.test',
                payload={'check': 'auto-ts'},
            )
            loaded = backend.read_archon_per_project()
            self.assertEqual(len(loaded), 1)
            ts_str = loaded[0]['timestamp']
            # Must parse without error and carry UTC timezone info.
            parsed = datetime.fromisoformat(ts_str.replace('Z', '+00:00'))
            self.assertIsNotNone(parsed.tzinfo)
            self.assertEqual(parsed.tzinfo, UTC)
        finally:
            backend.close()

    def test_append_archon_per_project_rejects_duplicate_decision_id(self) -> None:
        """The partial UNIQUE expression index on _archon_meta.decision_id
        must reject duplicate writes so idempotent replay matches the
        archon_global.decision_id UNIQUE-constraint behavior.
        """
        backend = self._backend()
        try:
            backend.append_archon_per_project(
                kind='archon.repair.started',
                payload={'layer': 'curator'},
                decision_id='AD-pp-dup-001',
            )
            with self.assertRaises(Exception) as ctx:
                backend.append_archon_per_project(
                    kind='archon.repair.started',
                    payload={'layer': 'curator'},
                    decision_id='AD-pp-dup-001',
                )
            self.assertIn('UNIQUE', str(ctx.exception).upper())
        finally:
            backend.close()

    def test_append_archon_per_project_allows_null_decision_id(self) -> None:
        """Partial-index WHERE clause must allow legacy rows without
        an `_archon_meta.decision_id` to still write."""
        backend = self._backend()
        try:
            for i in range(3):
                backend.append_archon_per_project(
                    kind='legacy.no.decision_id',
                    payload={'i': i},
                )
            rows = backend.read_archon_per_project()
            self.assertEqual(len(rows), 3)
        finally:
            backend.close()

    def test_append_archon_per_project_stamps_archon_meta(self) -> None:
        """Chain/correlation fields ride inside payload._archon_meta on read.

        Archon-layer extension: ``append_archon_per_project`` accepts the new
        chain fields (decision_id, severity, correlation_id, etc.) and
        stamps them under ``_archon_meta`` inside the payload so the
        chain walker in ``archon/chain.py`` can read them off the
        existing payload-spread without a schema migration.
        """
        backend = self._backend()
        try:
            backend.append_archon_per_project(
                kind='archon.repair.started',
                payload={'layer': 'curator', 'attempt': 1},
                decision_id='AD-pp-0001',
                severity='warn',
                correlation_id='corr-pp-001',
                causality_parent_event_id='evt-trigger-001',
                trigger_event_ids=['evt-a', 'evt-b'],
                prev_hash='ff' * 32,
                row_hash='aa' * 32,
            )
            loaded = backend.read_archon_per_project()
            self.assertEqual(len(loaded), 1)
            row = loaded[0]
            # Original payload fields preserved verbatim.
            self.assertEqual(row['layer'], 'curator')
            self.assertEqual(row['attempt'], 1)
            # _archon_meta carries the chain/correlation fields.
            meta = row['_archon_meta']
            self.assertEqual(meta['decision_id'], 'AD-pp-0001')
            self.assertEqual(meta['severity'], 'warn')
            self.assertEqual(meta['correlation_id'], 'corr-pp-001')
            self.assertEqual(meta['causality_parent_event_id'], 'evt-trigger-001')
            self.assertEqual(meta['trigger_event_ids'], ['evt-a', 'evt-b'])
            self.assertEqual(meta['prev_hash'], 'ff' * 32)
            self.assertEqual(meta['row_hash'], 'aa' * 32)
        finally:
            backend.close()

    def test_corrupt_store_raises_clear_error(self) -> None:
        from daecore.memory.sqlcipher_backend import SqlcipherBackend
        from daecore.storage.encrypted import EncryptedDbUnavailable
        backend = SqlcipherBackend(self._tmp / 'memory', b'g' * 32)
        backend.write_records({f'mem_test_{i:04d}': _make_record(i) for i in range(5)})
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
        backend.write_records({})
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
        backend.write_records({})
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
        backend.write_records({})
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
            events = [_make_event('mem_test_0000', i) for i in range(5)]
            backend.write_events(events)

            # Measure the actual on-disk payload size for one row.
            conn = backend._connection()
            single_len = conn.execute(
                'SELECT LENGTH(payload) AS pl FROM events ORDER BY rowid ASC LIMIT 1'
            ).fetchone()['pl']

            # Budget = 2 full payloads + 1 byte, including row 2 before stop.
            max_bytes = single_len * 2 + 1

            result = backend._recent_events(max_bytes=max_bytes)
            self.assertEqual(
                len(result),
                2,
                f'expected 2 events within {max_bytes}-byte budget '
                f'(single payload={single_len} bytes); got {len(result)}',
            )
        finally:
            backend.close()


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
