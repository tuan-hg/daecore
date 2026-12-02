from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from unittest.mock import patch

import pytest

from daecore.memory.canonical.database import CanonicalDatabase
from daecore.memory.canonical.errors import MemoryStoreIntegrityError
from daecore.memory.canonical.record_holds import (
    PayloadFailure,
    create_hold,
    payload_sha256,
    release_hold,
)
from daecore.memory.correction_request import CorrectionRequest
from daecore.memory.records.contracts import memory_id
from daecore.memory.records.coordinates import Origin
from daecore.memory.records.schema import (
    MemoryEvent,
    MemoryRecord,
)
from daecore.operations.contract import Initiator
from daecore.operations.registry import INTERNAL_OPERATION_TYPES
from daecore.operations.runtime import operation_scope
from tests._helpers.evidence_ids import mem_ref
from tests._helpers.records import make_created_event, make_record


def _record() -> MemoryRecord:
    content = "Use a transaction when updating the ledger."
    return MemoryRecord(
        id=memory_id(content),
        content=content,
        origin=Origin.AUTHORED,
        origin_subtype="pytest",
    )


def _scope():
    return operation_scope(
        INTERNAL_OPERATION_TYPES["canonical-store-mutation"],
        initiator=Initiator.INTERNAL,
    )


def _damage(store):
    row = store.remember('Keep these exact bytes.').record
    conn = store.database._connection()
    raw = conn.execute('SELECT payload FROM records WHERE id=?', (row.id,)).fetchone()[0]
    damaged = json.dumps({**json.loads(raw), 'created_at': 'not a time'})
    with store._locked(), conn:
        conn.execute('UPDATE records SET payload=? WHERE id=?', (damaged, row.id))
    return row.id, damaged


def _assert_isolated(store, identity, damaged):
    conn = store.database._connection()
    assert tuple(conn.execute('SELECT r.payload,h.payload_sha256 FROM records r JOIN record_holds h '
                              'ON h.record_id=r.id WHERE r.id=?', (identity,)).fetchone()) == (
        damaged, hashlib.sha256(damaged.encode()).hexdigest())
    assert store.get(identity) is None and identity not in {r.id for r in store.list_records()}
    assert [(e.record_id, e.event_type.value) for e in store.subject_events_for_record(identity)
            if e.event_type.value == 'hold_created'] == [(identity, 'hold_created')]
    assert [(o.record_id, o.op) for o in store.database.pending_projection()
            if o.record_id == identity] == [(identity, 'delete')]


def test_damaged_read_preserves_another_threads_uncommitted_insert(store, monkeypatch, canonical_store_authority):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event, get_ident

    from daecore.memory.canonical import access_lock

    damaged_id, damaged = _damage(store)
    conn = store.database._connection()
    writer = get_ident()
    waiting = Event()
    original_access = access_lock.store_access
    encode = MemoryEvent.to_dict

    def access(*args, **kwargs):
        if get_ident() != writer:
            waiting.set()
        return original_access(*args, **kwargs)

    def read():
        try:
            with _scope():
                return store.get(damaged_id)
        finally:
            waiting.set()

    with ThreadPoolExecutor(max_workers=1) as pool:
        def during_insert(event):
            nonlocal reading
            if event.event_type.value == 'created' and conn.in_transaction and reading is None:
                assert conn.execute('SELECT 1 FROM records WHERE id=?', (event.record_id,)).fetchone()
                reading = pool.submit(read)
                assert waiting.wait(10), 'reader neither completed nor requested writer admission'
            return encode(event)

        reading = None
        monkeypatch.setattr(access_lock, 'store_access', access)
        monkeypatch.setattr(MemoryEvent, 'to_dict', during_insert)
        saved = store.remember('The concurrent save survives.').record
        assert reading.result(timeout=10) is None
    store.close()
    assert store.get(saved.id).content == saved.content
    _assert_isolated(store, damaged_id, damaged)


@pytest.mark.parametrize('abort', [False, True], ids=['commit', 'rollback'])
def test_writer_read_isolates_damaged_bytes_across_its_own_transaction(store, monkeypatch, canonical_store_authority, abort):
    damaged_id, damaged = _damage(store)
    conn = store.database._connection()
    encode = MemoryEvent.to_dict
    content = 'Save and audit these together.'

    def during_insert(event):
        if event.event_type.value == 'created' and conn.in_transaction:
            assert store.get(damaged_id) is None
            assert conn.in_transaction and store.database.is_record_held(damaged_id)
            if abort:
                raise ValueError('refused after reading')
        return encode(event)

    monkeypatch.setattr(MemoryEvent, 'to_dict', during_insert)
    if abort:
        with pytest.raises(ValueError, match='refused after reading'):
            store.remember(content)
    else:
        store.remember(content)
    store.close()
    assert (store.get(memory_id(content)) is None) == abort
    _assert_isolated(store, damaged_id, damaged)


def test_abandoned_invocation_keeps_the_hold_seen_by_its_domain_write(store, monkeypatch, canonical_store_authority):
    from daecore.memory.canonical.retry_outcomes import MutationInvocation

    damaged_id, damaged = _damage(store)
    encode = MemoryEvent.to_dict

    def during_insert(event):
        if event.event_type.value == 'created':
            assert store.get(damaged_id) is None
        return encode(event)

    content = 'This invocation returns without completing its receipt.'
    monkeypatch.setattr(MemoryEvent, 'to_dict', during_insert)
    with MutationInvocation(store, 'remember', {'content': content}):
        saved = store.remember(content).record
        assert store.database.is_record_held(damaged_id)
    assert store.get(saved.id) is None
    _assert_isolated(store, damaged_id, damaged)


@pytest.mark.parametrize('snapshot', ['identity', 'transfer'])
def test_snapshot_on_a_writable_store_reads_only_committed_state(store, canonical_store_authority, snapshot):
    saved = store.remember('One committed record.').record
    conn = store.database._connection()
    with store._locked():
        conn.execute('BEGIN IMMEDIATE')
        try:
            conn.execute('DELETE FROM projection_outbox')
            if snapshot == 'identity':
                assert store.read_identity_snapshot()['projection_outbox_count'] == 1
            else:
                assert [item.id for kind, item in store.database.iter_transfer_snapshot()
                        if kind == 'record'] == [saved.id]
            assert conn.in_transaction
        finally:
            conn.rollback()


def test_rollback_of_the_damage_keeps_the_original_record_eligible(store, canonical_store_authority):
    saved = store.remember('Original valid claim.').record
    conn = store.database._connection()
    with store._locked():
        conn.execute('BEGIN IMMEDIATE')
        try:
            conn.execute("UPDATE records SET payload=json_set(payload,'$.created_at','not a time') WHERE id=?",
                         (saved.id,))
            assert store.get(saved.id) is None and store.database.is_record_held(saved.id)
        finally:
            conn.rollback()
    assert store.get(saved.id).content == saved.content
    assert not store.database.is_record_held(saved.id)
    assert [(o.record_id, o.op) for o in store.database.pending_projection()] == [(saved.id, 'upsert')]


def test_readers_take_no_transaction_on_the_shared_handle(store, canonical_store_authority):
    import sqlite3

    damaged_id, damaged = _damage(store)
    shared = store.database._connection()
    boundaries = []

    def authorize(action, command, *unused):
        if action == sqlite3.SQLITE_TRANSACTION:
            boundaries.append(command)
            if not store._thread_lock._is_owned():
                return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    shared.set_authorizer(authorize)
    try:
        cursor = shared.execute('SELECT 1 UNION ALL SELECT 2 UNION ALL SELECT 3')
        assert cursor.fetchone()[0] == 1
        assert store.get(damaged_id) is None
        assert store.read_identity_snapshot()['record_count'] == 1
        with pytest.raises(MemoryStoreIntegrityError, match='held record'):
            list(store.database.iter_transfer_snapshot())
        assert boundaries == []
        assert [row[0] for row in cursor] == [2, 3]
    finally:
        shared.set_authorizer(None)
    _assert_isolated(store, damaged_id, damaged)


@pytest.mark.parametrize('fault', ['unreadable_time', 'imported_header'])
def test_malformed_current_row_is_hash_held_and_withdrawn(tmp_path, fault) -> None:
    key = hashlib.sha256(b"record-hold-test-key").digest()
    database = CanonicalDatabase(tmp_path, key)
    record = _record() if fault == 'unreadable_time' else make_record(origin=Origin.IMPORTED, origin_subtype='codex')
    scopes = () if record.is_owned else (record.metadata['_daecore_source_id'],)
    with _scope():
        database.commit_remember(record, make_created_event(record.id, at=record.created_at))
        conn = database._connection()
        raw = json.loads(
            conn.execute("SELECT payload FROM records WHERE id=?", (record.id,)).fetchone()[0]
        )
        if fault == 'unreadable_time':
            raw['created_at'] = 'not a time'
        else:
            raw['metadata']['_daecore_header_length'] = len(record.content) + 1
        malformed = json.dumps(raw, sort_keys=True)
        conn.execute("UPDATE records SET payload=? WHERE id=?", (malformed, record.id))
        conn.commit()

        links_before = database.links_revision(scopes)
        assert database.read_records() == {}
        assert database.links_revision(scopes) > links_before
        with pytest.raises(MemoryStoreIntegrityError, match="complete memory read"):
            list(database.iter_transfer_snapshot())

        hold = conn.execute(
            "SELECT payload_sha256, reason_code FROM record_holds WHERE record_id=?",
            (record.id,),
        ).fetchone()
        assert tuple(hold) == (payload_sha256(malformed), "payload_schema_invalid")
        assert conn.execute('SELECT payload FROM records WHERE id=?', (record.id,)).fetchone()[0] == malformed
        obligation = conn.execute(
            "SELECT op FROM projection_outbox WHERE record_id=?", (record.id,)
        ).fetchone()
        assert obligation[0] == "delete"
        assert any(
            event.event_type.value == "hold_created"
            and event.record_id == record.id
            for event in database.list_events()
        )


def test_recovery_read_only_reports_invalid_payload_without_writing_a_hold(
    tmp_path,
) -> None:
    key = hashlib.sha256(b"record-hold-read-only-key").digest()
    database = CanonicalDatabase(tmp_path, key)
    record = _record()
    with _scope():
        database.commit_remember(
            record,
            make_created_event(record.id, at=record.created_at),
        )
        conn = database._connection()
        payload = json.loads(
            conn.execute(
                "SELECT payload FROM records WHERE id = ?", (record.id,)
            ).fetchone()[0]
        )
        payload["content"] = "tampered content under the stored identity"
        conn.execute(
            "UPDATE records SET payload = ? WHERE id = ?",
            (json.dumps(payload, sort_keys=True), record.id),
        )
        conn.commit()
    database.close()

    recovery = CanonicalDatabase(tmp_path, key, mode="recovery-ro")
    try:
        with pytest.raises(MemoryStoreIntegrityError, match="read-only recovery"):
            recovery.read_records()
        assert recovery._connection().execute(
            "SELECT COUNT(*) FROM record_holds"
        ).fetchone()[0] == 0
    finally:
        recovery.close()


def test_stale_exact_bytes_hold_releases_after_current_validation(tmp_path) -> None:
    key = hashlib.sha256(b"record-hold-release-key").digest()
    record = _record()
    database = CanonicalDatabase(tmp_path, key)
    with _scope():
        database.commit_remember(record, make_created_event(record.id, at=record.created_at))
        conn = database._connection()
        raw_payload = conn.execute(
            "SELECT payload FROM records WHERE id=?", (record.id,)
        ).fetchone()[0]
        conn.execute(
            "INSERT INTO record_holds (record_id, payload_sha256, hold_type, "
            "reason_code, runtime_identity, "
            "record_schema_version, created_at, last_checked_at) "
            "VALUES (?, ?, 'quarantined', 'prior_validator', "
            "'prior-runtime', 5, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')",
            (record.id, payload_sha256(raw_payload)),
        )
        conn.commit()
        links_before = database.links_revision(())
        database.close()

        reopened = CanonicalDatabase(tmp_path, key)
        try:
            restored = reopened.get_record(record.id)
            assert reopened.links_revision(()) > links_before
            assert restored is not None
            assert restored.content == record.content
            conn = reopened._connection()
            assert conn.execute(
                "SELECT 1 FROM record_holds WHERE record_id=?", (record.id,)
            ).fetchone() is None
            assert conn.execute(
                "SELECT op FROM projection_outbox WHERE record_id=?", (record.id,)
            ).fetchone()[0] == "upsert"
            assert any(
                event.event_type.value == "hold_released"
                and event.record_id == record.id
                for event in reopened.list_events()
            )
        finally:
            reopened.close()


def test_only_a_changed_runtime_rechecks_an_existing_hold(tmp_path, monkeypatch):
    from daecore.memory.canonical import record_holds

    monkeypatch.setattr(record_holds, 'runtime_identity', lambda: 'runtime-a')
    key = b'h' * 32
    database = CanonicalDatabase(tmp_path, key)
    record = _record()
    with _scope():
        database.commit_remember(record, make_created_event(record.id, at=record.created_at))
        conn = database._connection()
        raw = conn.execute('SELECT payload FROM records WHERE id=?', (record.id,)).fetchone()[0]
        create_hold(conn, record_id=record.id, raw_payload=raw, failure=PayloadFailure('prior_check', record.schema_version),
                    current_runtime_identity='runtime-a')
        conn.commit()
        database.close()
        same_runtime = CanonicalDatabase(tmp_path, key)
        try:
            assert same_runtime.get_record(record.id) is None
            assert same_runtime._connection().execute('SELECT COUNT(*) FROM record_holds').fetchone()[0] == 1
        finally:
            same_runtime.close()
        monkeypatch.setattr(record_holds, 'runtime_identity', lambda: 'runtime-b')
        changed_runtime = CanonicalDatabase(tmp_path, key)
        try:
            assert changed_runtime.get_record(record.id).to_dict() == record.to_dict()
            assert changed_runtime._connection().execute('SELECT COUNT(*) FROM record_holds').fetchone()[0] == 0
        finally:
            changed_runtime.close()


def test_repeat_hold_episode_in_one_clock_tick_has_unique_audit_ids(tmp_path) -> None:
    """Windows clock granularity must not collapse distinct hold episodes."""
    key = hashlib.sha256(b"record-hold-repeat-key").digest()
    database = CanonicalDatabase(tmp_path, key)
    conn = database._connection()
    at = datetime(2026, 7, 24, 12, 0, tzinfo=UTC)
    record_id = mem_ref("repeat_hold")
    raw_payload = json.dumps({"id": record_id})
    failure = PayloadFailure("payload_schema_invalid", 5)

    try:
        with patch("daecore.memory.canonical.record_holds.utc_now", return_value=at):
            assert create_hold(
                conn,
                record_id=record_id,
                raw_payload=raw_payload,
                failure=failure,
                current_runtime_identity="runtime-a",
            )
            release_hold(
                conn,
                record_id=record_id,
                raw_hash=payload_sha256(raw_payload),
                current_runtime_identity="runtime-a",
            )
            assert create_hold(
                conn,
                record_id=record_id,
                raw_payload=raw_payload,
                failure=failure,
                current_runtime_identity="runtime-a",
            )

        # One event stream records every hold episode without id collisions.
        rows = conn.execute(
            "SELECT event_id, event_type FROM events "
            "WHERE record_id=? ORDER BY rowid",
            (record_id,),
        ).fetchall()
        assert [row["event_type"] for row in rows] == [
            "hold_created",
            "hold_released",
            "hold_created",
        ]
        assert len({row["event_id"] for row in rows}) == 3
    finally:
        database.close()


def _hold_from_a_prior_runtime(conn, record_id: str, *, held_hash: str | None = None) -> None:
    """Hold one row as an earlier runtime would have, so the next open rechecks it."""
    raw = conn.execute('SELECT payload FROM records WHERE id=?', (record_id,)).fetchone()[0]
    conn.execute(
        "INSERT INTO record_holds (record_id, payload_sha256, hold_type, reason_code, runtime_identity, "
        "record_schema_version, created_at, last_checked_at) "
        "VALUES (?, ?, 'quarantined', 'prior_validator', 'prior-runtime', 5, "
        "'2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')",
        (record_id, held_hash or payload_sha256(raw)),
    )


def _failed_reasons(database) -> list[str]:
    return [event.reason for event in database.list_events() if event.event_type.value == 'hold_revalidation_failed']


def test_a_held_row_whose_bytes_changed_stays_held(tmp_path) -> None:
    """Only the exact bytes that were held may come back into use."""
    key = hashlib.sha256(b"record-hold-changed-key").digest()
    record = _record()
    database = CanonicalDatabase(tmp_path, key)
    with _scope():
        database.commit_remember(record, make_created_event(record.id, at=record.created_at))
        conn = database._connection()
        _hold_from_a_prior_runtime(conn, record.id, held_hash='0' * 64)
        conn.commit()
        database.close()
        reopened = CanonicalDatabase(tmp_path, key)
        try:
            assert reopened.get_record(record.id) is None
            assert _failed_reasons(reopened) == ['held_payload_hash_changed']
            assert reopened._connection().execute('SELECT COUNT(*) FROM record_holds').fetchone()[0] == 1
        finally:
            reopened.close()


def test_a_failed_recheck_records_the_version_the_held_bytes_carry(tmp_path) -> None:
    key = hashlib.sha256(b"record-hold-version-key").digest()
    record = _record()
    database = CanonicalDatabase(tmp_path, key)
    with _scope():
        database.commit_remember(record, make_created_event(record.id, at=record.created_at))
        conn = database._connection()
        raw = json.loads(conn.execute('SELECT payload FROM records WHERE id=?', (record.id,)).fetchone()[0])
        raw['created_at'] = 'not a time'
        raw['schema_version'] = 9
        conn.execute('UPDATE records SET payload=? WHERE id=?', (json.dumps(raw), record.id))
        _hold_from_a_prior_runtime(conn, record.id)
        conn.commit()
        database.close()
        reopened = CanonicalDatabase(tmp_path, key)
        try:
            assert _failed_reasons(reopened) == ['payload_schema_invalid']
            held = reopened._connection().execute('SELECT record_schema_version FROM record_holds').fetchone()[0]
            assert held == 9
        finally:
            reopened.close()


def test_a_released_hold_restores_the_rows_derived_from_its_record(tmp_path) -> None:
    """A release is the record's return to service: its query row and citations come back with it."""
    from daecore.memory.records.citations import CitationInput
    from daecore.memory.store import MemoryStore
    from tests._helpers.memory_store import store_config

    with _scope():
        store = MemoryStore(store_config(tmp_path))
        target = store.remember('Evidence for the claim.').record
        record = store.remember('A claim resting on the evidence.', citations=(CitationInput(target.id),)).record
        conn = store.database._connection()
        with store._locked():
            _hold_from_a_prior_runtime(conn, record.id)
            conn.execute('DELETE FROM record_queries WHERE id=?', (record.id,))
            conn.execute("DELETE FROM canonical_citations WHERE holder_id=?", (record.id,))
            conn.commit()
        store.close()
        reopened = MemoryStore(store_config(tmp_path))
        try:
            conn = reopened.database._connection()
            assert conn.execute('SELECT COUNT(*) FROM record_queries WHERE id=?', (record.id,)).fetchone()[0] == 1
            assert [row[0] for row in conn.execute(
                "SELECT target_id FROM canonical_citations WHERE holder_id=?", (record.id,),
            )] == [target.id]
        finally:
            reopened.close()


def test_a_released_retired_record_is_not_projected_as_current(tmp_path) -> None:
    from daecore.memory.correction import supersede_record
    from daecore.memory.store import MemoryStore
    from tests._helpers.memory_revisions import reviewed_revisions
    from tests._helpers.memory_store import store_config

    with _scope():
        store = MemoryStore(store_config(tmp_path))
        record = store.remember('A claim later retired.').record
        supersede_record(store, record.id, CorrectionRequest(
            reason='It no longer holds.', expected_revisions=reviewed_revisions(store, record.id),
        ))
        conn = store.database._connection()
        with store._locked():
            _hold_from_a_prior_runtime(conn, record.id)
            conn.execute('DELETE FROM projection_outbox WHERE record_id=?', (record.id,))
            conn.commit()
        store.close()
        reopened = MemoryStore(store_config(tmp_path))
        try:
            conn = reopened.database._connection()
            assert conn.execute('SELECT op FROM projection_outbox WHERE record_id=?', (record.id,)).fetchone()[0] == 'delete'
        finally:
            reopened.close()


class _WatchedConnection:
    """A connection that records its statements and can refuse the write transaction."""

    def __init__(self, conn, *, refuses_write=None):
        self._conn, self._refuses_write = conn, refuses_write
        self.statements = []

    def execute(self, sql, *parameters):
        self.statements.append(sql)
        if sql == 'BEGIN IMMEDIATE' and self._refuses_write is not None:
            raise self._refuses_write
        return self._conn.execute(sql, *parameters)


def test_a_busy_store_leaves_stale_holds_for_the_next_open(tmp_path) -> None:
    """Rechecking is opportunistic: a concurrent writer must not fail this open."""
    from daecore.memory.canonical.record_holds import revalidate_stale_holds

    key = hashlib.sha256(b"record-hold-busy-key").digest()
    record = _record()
    database = CanonicalDatabase(tmp_path, key)
    try:
        with _scope():
            database.commit_remember(record, make_created_event(record.id, at=record.created_at))
            conn = database._connection()
            _hold_from_a_prior_runtime(conn, record.id)
            conn.commit()
            revalidate_stale_holds(_WatchedConnection(conn, refuses_write=RuntimeError('database is locked')))
            assert conn.execute('SELECT runtime_identity FROM record_holds').fetchone()[0] == 'prior-runtime'
            with pytest.raises(RuntimeError, match='disk'):
                revalidate_stale_holds(_WatchedConnection(conn, refuses_write=RuntimeError('disk I/O error')))
    finally:
        database.close()


def test_an_open_with_nothing_stale_starts_no_write(tmp_path) -> None:
    """Reads must not queue for the writer just to learn that no hold needs a recheck."""
    from daecore.memory.canonical.record_holds import revalidate_stale_holds

    database = CanonicalDatabase(tmp_path, hashlib.sha256(b"record-hold-quiet-key").digest())
    try:
        with _scope():
            watched = _WatchedConnection(database._connection())
            revalidate_stale_holds(watched)
            assert 'BEGIN IMMEDIATE' not in watched.statements
    finally:
        database.close()
