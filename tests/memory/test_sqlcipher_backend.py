"""SqlcipherBackend round-trip and lock-semantics tests."""
from __future__ import annotations

import contextvars
import os
import threading
import types
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from tests._helpers.evidence_ids import mem_ref
from tests._helpers.records import commit_test_records


def _record_content(idx: int) -> str:
    return f'sqlcipher backend round-trip content {idx}'


def _record_id(idx: int) -> str:
    from daecore.memory.records.contracts import memory_id

    return memory_id(_record_content(idx))


def _make_record(idx: int):
    from daecore.memory.records.coordinates import Origin
    from daecore.memory.records.schema import MemoryRecord
    created = datetime(2026, 5, 26, 12, 0, 0, tzinfo=UTC) + timedelta(minutes=idx)
    return MemoryRecord(
        id=_record_id(idx),
        content=_record_content(idx),
        origin=Origin.AUTHORED,
        origin_subtype='test',
        content_types=['procedure', 'trap'],
        facet_posteriors={'procedure': 0.75, 'trap': 0.85},
        classifier_version='test-classifier-v1',
        tau_version='test-tau-v1',
        workspace_id='ws-unit-test',
        created_at=created,
        updated_at=created,
    )


def _make_event(record_id: str, idx: int):
    from daecore.memory.records.contracts import MemoryEventType
    from daecore.memory.records.schema import MemoryEvent
    return MemoryEvent(
        record_id=record_id,
        event_type=MemoryEventType.REINFORCED,
        created_at=datetime(2026, 5, 26, 13, 0, 0, tzinfo=UTC) + timedelta(seconds=idx),
        reason=f'roundtrip-{idx}',
        metadata={'idx': idx},
    )


class SqlcipherBackendTests:
    @pytest.fixture(autouse=True)
    def _isolated_home(self, tmp_path, monkeypatch, canonical_store_authority):
        self._tmp = tmp_path
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'system-home'))
        monkeypatch.setenv('DAECORE_MEMORY_HOME', str(tmp_path / 'memory-home'))
        control_root = tmp_path.with_name(f'{tmp_path.name}-control')
        monkeypatch.setenv('LOCALAPPDATA' if os.name == 'nt' else 'XDG_STATE_HOME', str(control_root))

    def _backend(self):
        from daecore.memory.canonical.backend import SqlcipherBackend
        return SqlcipherBackend(self._tmp / 'memory', b'k' * 32)

    def test_round_trip_records_preserves_all_fields(self) -> None:
        backend = self._backend()
        try:
            recs = {_record_id(i): _make_record(i) for i in range(5)}
            commit_test_records(backend, recs)
            loaded = backend.read_records()
            assert set(loaded.keys()) == set(recs.keys())
            for rid, orig in recs.items():
                got = loaded[rid]
                assert got.content == orig.content
                # Tier and attention derive from the stored mode and
                # deadlines; those are what a round trip must preserve.
                assert got.tier_mode == orig.tier_mode
                assert got.dormant_at == orig.dormant_at
                assert got.auto_long_until == orig.auto_long_until
                assert got.content_types == orig.content_types
                assert got.facet_confidence == pytest.approx(orig.facet_confidence, abs=5e-5)
                # Creation time survives the JSON serialization boundary.
                assert got.created_at == orig.created_at
                # multi-axis fields preserved
                assert got.content_type == orig.content_type
                assert got.origin == orig.origin
                assert got.attention_state() == orig.attention_state()
                # origin-workspace attribution survives the round trip
                assert got.workspace_id == orig.workspace_id
        finally:
            backend.close()

    def test_health_counts_currency_backlog_and_holds_without_decoding(self):
        from dataclasses import replace
        from unittest.mock import patch

        from daecore.memory.canonical.errors import MAX_PROJECTION_ATTEMPTS
        from daecore.memory.canonical.record_holds import PayloadFailure, create_hold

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
            conn.commit()
            backend.enqueue_projection(active.id, 'delete')
            conn.execute("UPDATE projection_outbox SET attempts = ?, enqueued_at = '2026-01-01T00:00:00Z' WHERE record_id = ?",
                         (MAX_PROJECTION_ATTEMPTS, active.id))
            conn.commit()
            before = conn.total_changes
            with patch.object(type(backend), '_decode_or_hold', side_effect=AssertionError('health decoded content')), \
                 patch.object(type(backend), 'list_events', side_effect=AssertionError('health decoded events')):
                counts = backend.health_counts()
            assert counts['current_memories'] == 2  # dormant is current; retired is not
            assert counts['held_records'] == 1
            assert counts['pending_updates'] == 3
            assert counts['failed_updates'] == 1
            assert counts['oldest_pending_seconds'] > 0
            assert conn.total_changes == before
            conn.execute('DELETE FROM projection_outbox')
            conn.commit()
            empty = backend.health_counts()
            assert empty['pending_updates'] == 0
            assert empty['failed_updates'] == 0
            assert empty['oldest_pending_seconds'] is None
        finally:
            backend.close()

    def test_health_reads_committed_counts_even_when_every_recall_reader_is_busy(self):
        from contextlib import ExitStack

        from daecore.storage.database import READ_POOL_CAPACITY, ReadPoolUnavailable

        backend = self._backend()
        try:
            commit_test_records(backend, [_make_record(0)])
            with ExitStack() as stack:
                for _ in range(READ_POOL_CAPACITY):
                    stack.enter_context(backend._query_readers.acquire())
                with pytest.raises(ReadPoolUnavailable):
                    stack.enter_context(backend._query_readers.acquire())
                conn = backend._connection()
                conn.execute('BEGIN')
                conn.execute('DELETE FROM records')
                try:
                    assert backend.health_counts()['current_memories'] == 1
                    assert conn.in_transaction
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
                assert backend.health_counts()['current_memories'] == 1
                assert backend.health_counts()['current_memories'] == 1
                assert len(opened) == 1
                commit_test_records(backend, [_make_record(1)])
                assert backend.health_counts()['current_memories'] == 2
                assert len(opened) == 1
                backend.close()
                assert opened[0]._conn is None
                assert backend.health_counts()['current_memories'] == 2
                assert len(opened) == 2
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
            assert [record.id for record in first] == [min(records)]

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
            assert late_id > max(records)
            records[late_id] = _make_record(latecomer)
            commit_test_records(backend, [records[late_id]])
            remaining = [record.id for batch in batches for record in batch]
            assert late_id in remaining
        finally:
            backend.close()

    def test_round_trip_events_preserves_chain_hashes(self) -> None:
        backend = self._backend()
        try:
            backend.read_records()  # ensure schema initialized
            events = [_make_event(_record_id(1), i) for i in range(4)]
            backend.commit_correction([], events, enqueue_projection=False)
            loaded = backend.list_events()
            assert len(loaded) == len(events)
            for orig, got in zip(events, loaded, strict=False):
                assert got.record_id == orig.record_id
                assert got.event_type == orig.event_type
                assert got.reason == orig.reason
                assert got.metadata == orig.metadata
        finally:
            backend.close()

    def test_lock_semantics_block_concurrent_write(self) -> None:
        """Two writers racing on the same rows serialize without corruption."""
        from daecore.memory.canonical.backend import SqlcipherBackend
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
            except Exception as exc:  # noqa: BLE001 - each racer reports its outcome; the test requires one success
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
        assert len(results) == 2
        assert any(r.endswith(':ok') for r in results), f'expected at least one writer to succeed, got {results!r}'
        check = SqlcipherBackend(memory_dir, b'k' * 32)
        assert len(check.read_records()) == 10
        check.close()

    def test_backend_kind_reports_sqlcipher(self) -> None:
        # Backend exposes its identity via the MemoryStore wrapper, but
        # the bare backend object also carries a discoverable attribute
        # for diagnostics. Confirm the class name + path.
        backend = self._backend()
        try:
            assert backend.store_path.name.endswith('.enc')
            assert backend.__class__.__name__ == 'SqlcipherBackend'
        finally:
            backend.close()

    # ------------------------------------------------------------------
    # mode='recovery-ro' plumbing (F5: recovery-read-only wiring)
    # ------------------------------------------------------------------

    def test_mode_defaults_to_active(self) -> None:
        backend = self._backend()
        try:
            assert backend._mode == 'active'
        finally:
            backend.close()

    def test_constructor_does_not_create_directory_before_guarded_open(self) -> None:
        from daecore.memory.canonical.backend import SqlcipherBackend

        memory_dir = self._tmp / 'not-opened'
        backend = SqlcipherBackend(memory_dir, b'k' * 32)
        try:
            assert not memory_dir.exists()
        finally:
            backend.close()

    def test_mode_recovery_ro_reads_existing_store_and_rejects_writes(self) -> None:
        from daecore_core import sqlcipher

        from daecore.memory.canonical.backend import SqlcipherBackend

        memory_dir = self._tmp / 'memory'
        primer = SqlcipherBackend(memory_dir, b'k' * 32)
        try:
            commit_test_records(primer, [_make_record(i) for i in range(3)])
        finally:
            primer.close()

        backend = SqlcipherBackend(memory_dir, b'k' * 32, mode='recovery-ro')
        try:
            assert backend._mode == 'recovery-ro'
            loaded = backend.read_records()
            assert len(loaded) == 3, 'recovery-ro must still read existing data'
            with pytest.raises(sqlcipher.DatabaseError):
                commit_test_records(backend, [_make_record(0)])
        finally:
            backend.close()

    def test_mode_recovery_ro_never_creates_a_missing_store(self) -> None:
        from daecore.memory.canonical.backend import SqlcipherBackend
        from daecore.storage.database import EncryptedDbUnavailable

        memory_dir = self._tmp / 'never-created'
        backend = SqlcipherBackend(memory_dir, b'k' * 32, mode='recovery-ro')
        try:
            with pytest.raises(EncryptedDbUnavailable):
                backend.read_records()
        finally:
            backend.close()
        assert not backend.store_path.exists(), 'recovery-ro must never create the store file it did not find'
        assert not memory_dir.exists(), 'recovery-ro must not create the missing parent directory'

    @pytest.fixture
    def pinned_store_key(self, monkeypatch):
        """Pin the store master key for MemoryStore-level tests."""
        from daecore.security.key_material import MasterKey, ProviderId

        for name in ('resolve_master', 'bootstrap_master'):
            monkeypatch.setattr(
                f'daecore.security.key_material.{name}',
                lambda **_kwargs: MasterKey(b'k' * 32, ProviderId.OS_KEYCHAIN),
            )

    def test_memory_store_dispatches_to_sqlcipher_backend(self, pinned_store_key) -> None:
        """End-to-end smoke: MemoryStore round-trips through the encrypted store.

        Verifies the dispatch path: ``MemoryStore.__init__`` constructs
        a SqlcipherBackend, ``remember()`` flows through the engine into
        ``backend.commit_remember()``, and ``list_records()`` reads back
        from the encrypted store. This is the only test that exercises
        the path at the public API surface; bare-backend tests above
        cover the persistence primitive in isolation.
        """
        from daecore.memory.store import MemoryStore
        config = types.SimpleNamespace(memory_root=self._tmp / 'memory')
        store = MemoryStore(config)
        rec = store.remember(
            'sqlcipher dispatch round-trip',
            content_types=['trap'],
        ).record
        loaded = store.list_records(include_inactive=True)
        ids = {r.id for r in loaded}
        assert rec.id in ids
        # Round-trip the encrypted store: close + reopen + read; record
        # must survive. Drop the in-process backend handle by losing the
        # reference; SQLite WAL ensures durability.
        store.backend.close()
        store2 = MemoryStore(config)
        survived = store2.list_records(include_inactive=True)
        assert rec.id in {r.id for r in survived}
        store2.backend.close()

    # ------------------------------------------------------------------
    # Store-wide meta k/v — the reclassify/update reconcile anchor
    # ------------------------------------------------------------------

    def test_meta_absent_key_reads_none(self) -> None:
        backend = self._backend()
        try:
            assert backend.get_meta('classifier_version') is None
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
            assert backend.get_meta('classifier_version') == 'clf-v1'
            backend.set_meta('classifier_version', 'clf-v2')
            assert backend.get_meta('classifier_version') == 'clf-v2'
            backend.set_meta('classifier_version', 'clf-v0')
            assert backend.get_meta('classifier_version') == 'clf-v0'
            # The anchor write shares the table with the schema-version stamp
            # init writes; it must not disturb that pre-existing key.
            assert backend.get_meta('encrypted_schema_version') is not None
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
            assert reopened.get_meta('classifier_version') == 'clf-v1'
        finally:
            reopened.close()

    def test_store_meta_helpers_route_through_encrypted_backend(self, pinned_store_key) -> None:
        # facet_restamp.{read,write}_store_meta must persist the anchor
        # INSIDE store.enc for a sqlcipher-backed MemoryStore (no plaintext
        # meta.json sidecar) -- the wiring the reconcile registry's
        # idempotency depends on on the DEFAULT (encrypted) install.
        from daecore.memory.facet_restamp import read_store_meta, write_store_meta
        from daecore.memory.store import MemoryStore
        config = types.SimpleNamespace(memory_root=self._tmp / 'memory')
        store = MemoryStore(config)
        try:
            assert read_store_meta(store) == {}
            write_store_meta(store, 'classifier_version', 'clf-v9')
            assert read_store_meta(store) == {'classifier_version': 'clf-v9'}
            # Landed in the encrypted table, not a plaintext sidecar.
            assert store.backend.get_meta('classifier_version') == 'clf-v9'
            assert not (Path(store.memory_dir) / 'meta.json').exists(), 'an encrypted store must not drop a plaintext meta.json'
        finally:
            store.backend.close()

    def test_corrupt_store_raises_clear_error(self) -> None:
        from daecore.memory.canonical.backend import SqlcipherBackend
        from daecore.storage.database import EncryptedDbUnavailable
        backend = SqlcipherBackend(self._tmp / 'memory', b'g' * 32)
        commit_test_records(
            backend, {_record_id(i): _make_record(i) for i in range(5)},
        )
        path = backend.store_path
        backend.close()
        # Re-open with wrong key → EncryptedDbUnavailable.
        with pytest.raises(EncryptedDbUnavailable):
            bad = SqlcipherBackend(path.parent, b'b' * 32)
            bad.read_records()

    def test_unsupported_schema_version_is_refused_without_mutation(self) -> None:
        """A non-current store refuses rather than silently self-healing."""
        from daecore.memory.canonical.backend import SqlcipherBackend
        from daecore.memory.canonical.store_schema import EncryptedSchemaMismatchError
        from daecore.storage.database import open_encrypted_db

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
        with pytest.raises(EncryptedSchemaMismatchError):
            reopened.read_records()
        reopened.close()

        verify = open_encrypted_db(path, b'k' * 32, mode='recovery-ro')
        try:
            row = verify.execute(
                "SELECT value FROM daecore_meta "
                "WHERE key = 'encrypted_schema_version'"
            ).fetchone()
            assert row[0] == '2'
        finally:
            verify.close()

    def test_newer_schema_version_is_not_downgraded(self) -> None:
        """A store written by a NEWER runtime stays refused — the stamp guard
        never downgrades, so forward-compat detection holds."""
        from daecore.memory.canonical.backend import SqlcipherBackend
        from daecore.memory.canonical.store_schema import EncryptedSchemaMismatchError
        from daecore.storage.database import open_encrypted_db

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
        with pytest.raises(EncryptedSchemaMismatchError):
            reopened.read_records()
        reopened.close()

        verify = open_encrypted_db(path, b'k' * 32, mode='recovery-ro')
        try:
            row = verify.execute(
                "SELECT value FROM daecore_meta "
                "WHERE key = 'encrypted_schema_version'"
            ).fetchone()
            assert row[0] == '99'
        finally:
            verify.close()

    def test_current_schema_open_does_not_run_schema_initializer(self) -> None:
        from unittest.mock import patch

        backend = self._backend()
        backend.read_records()
        path = backend.store_path
        backend.close()

        with patch(
            'daecore.memory.canonical.backend.init_encrypted_schema',
            side_effect=AssertionError('existing stores must be validated, not initialized'),
        ):
            reopened = type(backend)(path.parent, b'k' * 32)
            try:
                assert reopened.read_records() == {}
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
            assert len(result) == 2, f'expected 2 events within {max_bytes}-byte budget ' f'(newest-first payload sizes={sizes}); got {len(result)}'
        finally:
            backend.close()

    def test_transfer_emptiness_includes_every_memory_bound_residue(self) -> None:
        backend = self._backend()
        try:
            conn = backend._connection()
            assert backend.transfer_population_is_empty()
            record_id = mem_ref('transfer-residue')
            conn.execute(
                'INSERT INTO stamp_ledger(ts, record_id, payload) VALUES (?,?,?)',
                ('2026-01-01T00:00:00Z', record_id, '{}'),
            )
            conn.commit()
            assert not backend.transfer_population_is_empty()
            conn.execute('DELETE FROM stamp_ledger')
            conn.execute(
                'INSERT INTO mirror_reconcile_state(record_id) VALUES (?)',
                (record_id,),
            )
            conn.commit()
            assert not backend.transfer_population_is_empty()
            conn.execute('DELETE FROM mirror_reconcile_state')
            conn.execute(
                'INSERT INTO query_result_links('
                'occurrence_id, memory_id, kind, final_rank, lifecycle_credit'
                ') VALUES (?,?,?,?,?)',
                ('occ-transfer-residue', record_id, 'owned_memory', 1, 0),
            )
            conn.commit()
            assert not backend.transfer_population_is_empty()
            conn.execute('DELETE FROM query_result_links')
            conn.commit()
            assert backend.transfer_population_is_empty()
        finally:
            backend.close()

    def test_transfer_snapshot_names_a_malformed_record_without_its_contents(self) -> None:
        from daecore.memory.canonical.errors import MemoryStoreIntegrityError

        record = _make_record(0)
        backend = self._backend()
        try:
            commit_test_records(backend, [record])
            conn = backend._connection()
            conn.execute(
                "UPDATE records SET payload = json_set(payload, '$.origin', ?) WHERE id = ?",
                ('private origin text', record.id),
            )
            conn.commit()
            with pytest.raises(MemoryStoreIntegrityError, match='payload is malformed') as caught:
                list(backend.iter_transfer_snapshot())
            assert 'private origin text' not in str(caught.value)
        finally:
            backend.close()

    def test_transfer_snapshot_refuses_event_column_payload_mismatch(self) -> None:
        from daecore.memory.canonical.errors import MemoryStoreIntegrityError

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
            with pytest.raises(MemoryStoreIntegrityError, match='payload disagrees with its indexed identity'):
                list(backend.iter_transfer_snapshot())
            conn.execute(
                "UPDATE events SET event_id = json_extract(payload, '$.event_id')"
            )
            conn.execute(
                'UPDATE events SET record_id = ?',
                (records[1].id,),
            )
            conn.commit()
            with pytest.raises(MemoryStoreIntegrityError, match='payload disagrees with its indexed identity'):
                list(backend.iter_transfer_snapshot())
        finally:
            backend.close()
