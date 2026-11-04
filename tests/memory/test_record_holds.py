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
from daecore.memory.records.contracts import memory_id
from daecore.memory.records.coordinates import Origin
from daecore.memory.records.schema import (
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


@pytest.mark.parametrize('fault', ['tier_mode', 'imported_header'])
def test_malformed_current_row_is_hash_held_and_withdrawn(tmp_path, fault) -> None:
    key = hashlib.sha256(b"record-hold-test-key").digest()
    database = CanonicalDatabase(tmp_path, key)
    record = _record() if fault == 'tier_mode' else make_record(origin=Origin.IMPORTED, origin_subtype='codex')
    scopes = () if record.is_owned else (record.metadata['_daecore_source_id'],)
    with _scope():
        database.commit_remember(record, make_created_event(record.id, at=record.created_at))
        conn = database._connection()
        raw = json.loads(
            conn.execute("SELECT payload FROM records WHERE id=?", (record.id,)).fetchone()[0]
        )
        if fault == 'tier_mode':
            raw["tier_mode"] = "unknown-mode"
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
