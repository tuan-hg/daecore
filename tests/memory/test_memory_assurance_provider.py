from __future__ import annotations

import sqlite3
from datetime import UTC, datetime


def _connection_with_record(*, metadata: dict | None = None):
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
    record = MemoryRecord(
        id="mem_assurance_1",
        content="memory lifecycle assurance",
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
    return connection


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


def test_memory_lifecycle_deep_validator_detects_event_and_projection_drift() -> None:
    from daecore.memory.assurance_provider import inspect_memory_connection

    connection = _connection_with_record()
    connection.execute("UPDATE events SET event_type='used'")
    connection.execute(
        "INSERT INTO projection_outbox(record_id, op, enqueued_at) "
        "VALUES ('mem_assurance_1', 'delete', '2026-08-14T12:00:00Z')"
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


def test_a_retained_store_wide_audit_event_is_not_an_integrity_fault() -> None:
    """Store-upgrade audits name the STORE, not a memory record.

    Their `record_id` is a synthetic store-wide identifier that resolves to no
    row in `records`. A referential check that treats every event as pointing
    at a record would report a permanent fault on every inspection of a
    correctly migrated store — one no operator action could ever clear.
    """
    from daecore.memory.assurance_provider import inspect_memory_connection
    from daecore.memory.schema import (
        STORE_WIDE_AUDIT_EVENT_TYPES,
        MemoryEvent,
        MemoryEventType,
    )
    from daecore.memory.sqlcipher_backend import _EVENT_INSERT_SQL, _event_row

    connection = _connection_with_record()
    for event_type in sorted(STORE_WIDE_AUDIT_EVENT_TYPES, key=lambda e: e.value):
        connection.execute(_EVENT_INSERT_SQL, _event_row(MemoryEvent(
            record_id="store_wide_migration",
            event_type=event_type,
            created_at=datetime(2026, 8, 14, 12, tzinfo=UTC),
        )))

    inspection = inspect_memory_connection(
        connection,
        record_count=1,
        projection_outbox_count=0,
    )

    assert inspection.event_faults == 0
    assert inspection.consistency_faults == 0
    assert inspection.event_count == 1 + len(STORE_WIDE_AUDIT_EVENT_TYPES)

    # The exemption is narrow: an ordinary event naming a missing record is
    # still a fault, so the referential check has not simply been disarmed.
    connection.execute(_EVENT_INSERT_SQL, _event_row(MemoryEvent(
        record_id="mem_does_not_exist",
        event_type=MemoryEventType.VALIDATED,
        created_at=datetime(2026, 8, 14, 12, tzinfo=UTC),
    )))
    assert inspect_memory_connection(
        connection, record_count=1, projection_outbox_count=0,
    ).event_faults == 1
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
