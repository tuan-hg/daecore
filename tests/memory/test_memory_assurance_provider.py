from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime

from daecore.memory.schema import memory_id
from tests._helpers.evidence_ids import evt_ref

_ASSURANCE_CONTENT = "memory lifecycle assurance"
_ASSURANCE_ID = memory_id(_ASSURANCE_CONTENT)


def _connection_with_record(
    *, metadata: dict | None = None, with_annotation: bool = False,
):
    from daecore.memory.coordinates import Origin
    from daecore.memory.schema import (
        MemoryEvent,
        MemoryEventType,
        MemoryRecord,
        TierMode,
    )
    from daecore.memory.sqlcipher_backend import (
        _EVENT_INSERT_SQL,
        _event_row,
        _record_row,
    )
    from daecore.storage.encrypted_schema import (
        CURRENT_DDL,
        RECORD_COLUMNS,
        records_ddl,
    )

    connection = sqlite3.connect(":memory:")
    connection.row_factory = sqlite3.Row
    connection.execute(records_ddl())
    for statement in CURRENT_DDL:
        connection.execute(statement)
    now = datetime(2026, 8, 14, 12, tzinfo=UTC)
    annotation_event = None
    if with_annotation:
        annotation_event = MemoryEvent(
            record_id=_ASSURANCE_ID,
            event_type=MemoryEventType.ANNOTATED,
            created_at=now,
            metadata={
                'content': 'Additional assurance context.',
                'evidence_refs': [],
                'runtime': 'test',
                'session': None,
            },
        )
        metadata = {
            **(metadata or {}),
            'annotations': [{
                'event_id': annotation_event.event_id,
                'content': 'Additional assurance context.',
                'evidence_refs': [],
                'runtime': 'test',
                'at': '2026-08-14T12:00:00Z',
            }],
        }
    record = MemoryRecord(
        id=_ASSURANCE_ID,
        content=_ASSURANCE_CONTENT,
        tier_mode=TierMode.PINNED_LONG,
        origin=Origin.AUTHORED,
        origin_subtype="test",
        content_types=["mechanism"],
        created_at=now,
        updated_at=now,
        observed_at=now,
        zone="unanchored",
        metadata=metadata or {},
    )
    connection.execute(
        "INSERT INTO records ("
        + ", ".join(RECORD_COLUMNS)
        + ") VALUES ("
        + ", ".join("?" for _ in RECORD_COLUMNS)
        + ")",
        _record_row(record),
    )
    event = MemoryEvent(
        record_id=record.id,
        event_type=MemoryEventType.CREATED,
        created_at=now,
    )
    # Use the store's own INSERT rather than a hand-written column list: two
    # writers against one table is exactly how the ledger drifted before.
    connection.execute(_EVENT_INSERT_SQL, _event_row(event))
    if annotation_event is not None:
        connection.execute(_EVENT_INSERT_SQL, _event_row(annotation_event))
    return connection


def test_memory_deep_identity_ignores_empty_sqlite_wal_creation(tmp_path) -> None:
    from daecore.assurance.builtin import build_builtin_catalog
    from daecore.memory.assurance_provider import MemoryLifecycleProvider

    home = tmp_path / "home"
    store = home / "projects" / "default" / "store.enc"
    store.parent.mkdir(parents=True)
    store.write_bytes(b"encrypted-store")
    provider = MemoryLifecycleProvider(home, b"k" * 32)
    health = build_builtin_catalog().health_contracts["memory.lifecycle.health"]
    before = provider.deep_estimate(health).identity_digest

    store.with_name("store.enc-wal").touch()

    assert provider.deep_estimate(health).identity_digest == before


def test_memory_lifecycle_deep_validator_accepts_coherent_rows() -> None:
    from daecore.memory.assurance_provider import inspect_memory_connection

    connection = _connection_with_record()
    inspection = inspect_memory_connection(
        connection,
        record_count=1,
        projection_outbox_count=0,
    )

    assert inspection.consistency_faults == 0
    assert inspection.event_count == 1
    connection.close()


def test_memory_lifecycle_deep_validator_matches_annotation_by_event_id() -> None:
    from daecore.memory.assurance_provider import inspect_memory_connection

    connection = _connection_with_record(with_annotation=True)
    inspection = inspect_memory_connection(
        connection,
        record_count=1,
        projection_outbox_count=0,
    )

    assert inspection.consistency_faults == 0
    assert inspection.event_count == 2
    connection.close()


def test_memory_lifecycle_deep_validator_detects_dangling_annotation_event() -> None:
    from daecore.memory.assurance_provider import inspect_memory_connection

    connection = _connection_with_record(with_annotation=True)
    row = connection.execute(
        'SELECT payload FROM records WHERE id=?', (_ASSURANCE_ID,),
    ).fetchone()
    payload = json.loads(row['payload'])
    payload['metadata']['annotations'][0]['event_id'] = evt_ref('missing')
    connection.execute(
        'UPDATE records SET payload=? WHERE id=?',
        (json.dumps(payload, sort_keys=True), _ASSURANCE_ID),
    )

    inspection = inspect_memory_connection(
        connection,
        record_count=1,
        projection_outbox_count=0,
    )

    assert inspection.payload_faults == 0
    assert inspection.correction_faults == 1
    connection.close()


def test_memory_lifecycle_deep_validator_detects_event_and_projection_drift() -> None:
    from daecore.memory.assurance_provider import inspect_memory_connection

    connection = _connection_with_record()
    # Production writes cannot create this row now that the events table owns
    # the exact vocabulary. Bypass CHECKs only in this corruption fixture so
    # the independent deep validator still proves it detects damaged bytes.
    connection.execute('PRAGMA ignore_check_constraints = ON')
    connection.execute("UPDATE events SET event_type='not_current'")
    connection.execute('PRAGMA ignore_check_constraints = OFF')
    connection.execute(
        "INSERT INTO projection_outbox(record_id, op, enqueued_at) "
        "VALUES (?, 'delete', '2026-08-14T12:00:00Z')",
        (_ASSURANCE_ID,),
    )

    inspection = inspect_memory_connection(
        connection,
        record_count=1,
        projection_outbox_count=1,
    )

    assert inspection.event_faults == 1
    assert inspection.projection_faults == 1
    assert inspection.consistency_faults == 2
    connection.close()


def test_memory_lifecycle_validator_allows_extension_metadata() -> None:
    from daecore.memory.assurance_provider import inspect_memory_connection

    connection = _connection_with_record(
        metadata={"future_extension": {"enabled": True}},
    )

    inspection = inspect_memory_connection(
        connection,
        record_count=1,
        projection_outbox_count=0,
    )

    assert inspection.consistency_faults == 0
    assert inspection.record_count == 1
    connection.close()


def test_memory_lifecycle_validator_recomputes_the_reverse_reference_index() -> None:
    from daecore.memory.assurance_provider import inspect_memory_connection

    connection = _connection_with_record(
        metadata={'related_memory': _ASSURANCE_ID},
    )

    inspection = inspect_memory_connection(
        connection,
        record_count=1,
        projection_outbox_count=0,
    )

    assert inspection.reference_index_faults == 1
    assert inspection.consistency_faults == 1
    connection.close()


def _memory_health():
    from daecore.memory.assurance import assurance_declarations

    return assurance_declarations().health_contracts[0]


def test_memory_provider_reports_verified_lifecycle_as_pass() -> None:
    from daecore.memory.assurance_provider import (
        MemoryInspection,
        MemoryLifecycleProvider,
    )

    provider = MemoryLifecycleProvider(
        ".",
        b"m" * 32,
        inspector=lambda: MemoryInspection(present=True, record_count=3),
    )

    result = provider.observe(_memory_health())

    assert result.verdict.value == "pass"
    assert result.reason_code == "memory_lifecycle_verified"
    assert result.counts["records"] == 3
    assert result.counts["receipts_issued"] == 0


def _write_mcp_events(home, rows) -> None:
    import json

    home.mkdir(parents=True, exist_ok=True)
    (home / "mcp_events.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8",
    )


def _issued(at, disposition="issued"):
    return {
        "timestamp": at.isoformat(), "kind": "delivery_receipt", "level": "info",
        "tool": "recall", "disposition": disposition, "delivered_rows": 5,
        "requester": "mcp",
    }


def _settled(at, outcome="committed"):
    return {
        "timestamp": at.isoformat(), "kind": "delivery_receipt_settlement",
        "level": "info", "outcome": outcome, "credited": 1,
    }


def test_delivery_settlement_inspection_detects_receipts_that_never_settle(tmp_path) -> None:
    """The live defect: issued receipts, no settlement of any kind."""
    from datetime import UTC, datetime, timedelta

    from daecore.memory.assurance_provider import inspect_delivery_settlement

    now = datetime(2026, 9, 3, 12, 0, tzinfo=UTC)
    _write_mcp_events(tmp_path, [
        _issued(now - timedelta(hours=20)),
        _issued(now - timedelta(minutes=10)),
        _issued(now - timedelta(seconds=30)),  # still inside its lifetime
        _issued(now - timedelta(minutes=5), disposition="no_attested_episode"),
        _issued(now - timedelta(days=2)),  # outside the window
        {"timestamp": (now - timedelta(minutes=9)).isoformat(),
         "kind": "delivery_receipt_ack", "level": "warn",
         "outcome": "protocol_failure", "attempt": 1},
        {"timestamp": "not-a-time", "kind": "delivery_receipt", "disposition": "issued"},
    ])

    inspection = inspect_delivery_settlement(tmp_path, now=now)

    assert inspection.issued == 3
    assert inspection.issued_settleable == 2
    assert inspection.settled == 0
    assert inspection.forfeited == 0
    assert inspection.protocol_failures == 1
    assert inspection.stalled is True


def test_delivery_settlement_clears_on_any_terminal_outcome(tmp_path) -> None:
    from datetime import UTC, datetime, timedelta

    from daecore.memory.assurance_provider import inspect_delivery_settlement

    now = datetime(2026, 9, 3, 12, 0, tzinfo=UTC)
    _write_mcp_events(tmp_path, [
        _issued(now - timedelta(minutes=10)),
        _settled(now - timedelta(minutes=10), outcome="invalid"),
    ])
    assert inspect_delivery_settlement(tmp_path, now=now).stalled is False

    _write_mcp_events(tmp_path, [
        _issued(now - timedelta(minutes=10)),
        {"timestamp": (now - timedelta(minutes=8)).isoformat(),
         "kind": "delivery_receipt_forfeit", "level": "warn", "drain": "maintenance",
         "outstanding_before": 1, "forfeited": 1, "waited_ms": 5000.0, "epoch": 2},
    ])
    inspection = inspect_delivery_settlement(tmp_path, now=now)
    assert inspection.forfeited == 1
    assert inspection.stalled is False

    _write_mcp_events(tmp_path, [_issued(now - timedelta(seconds=30))])
    young = inspect_delivery_settlement(tmp_path, now=now)
    assert (young.issued, young.issued_settleable, young.stalled) == (1, 0, False)

    assert inspect_delivery_settlement(tmp_path / "absent", now=now).stalled is False


def test_memory_provider_reports_a_settlement_stall_as_attention() -> None:
    from daecore.memory.assurance_provider import (
        DeliverySettlementInspection,
        MemoryInspection,
        MemoryLifecycleProvider,
    )

    stalled = DeliverySettlementInspection(issued=51, issued_settleable=51)
    provider = MemoryLifecycleProvider(
        ".",
        b"m" * 32,
        inspector=lambda: MemoryInspection(
            present=True, record_count=3, projection_outbox_count=2,
        ),
        settlement_inspector=lambda: stalled,
    )

    result = provider.observe(_memory_health())

    assert result.verdict.value == "warn"
    assert result.reason_code == "delivery_settlement_stalled"
    assert result.counts["receipts_issued"] == 51
    assert result.counts["receipts_settled"] == 0

    faulty = MemoryLifecycleProvider(
        ".",
        b"m" * 32,
        inspector=lambda: MemoryInspection(present=True, consistency_faults=1),
        settlement_inspector=lambda: stalled,
    )
    assert faulty.observe(_memory_health()).reason_code == "memory_consistency_failed"

    from daecore.doctor.guidance import action_for_reason
    from daecore.doctor.rendering import _REASON_MESSAGES

    assert "Reconnect each MCP host" in action_for_reason("delivery_settlement_stalled")
    assert "delivery_settlement_stalled" in _REASON_MESSAGES
