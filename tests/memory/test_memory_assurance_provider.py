from __future__ import annotations

import sqlite3
from datetime import UTC, datetime

import pytest


def _connection_with_record(*, metadata: dict | None = None):
    from daecore.memory.coordinates import Attention, Origin
    from daecore.memory.schema import (
        MemoryEvent,
        MemoryEventType,
        MemoryRecord,
        MemoryTier,
    )
    from daecore.memory.sqlcipher_backend import _event_row, _record_row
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
        tier=MemoryTier.LONG,
        attention=Attention.ESTABLISHED,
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
    connection.execute(
        "INSERT INTO events (record_id, event_type, created_at, reason, "
        "delta_strength, half_life_multiplier, schema_version, payload) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        _event_row(event),
    )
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


def test_memory_lifecycle_validator_counts_flagged_and_unscanned_records() -> None:
    from daecore.memory.assurance_provider import inspect_memory_connection

    connection = _connection_with_record(
        metadata={"scanner_flagged": True, "scanner_unavailable": True},
    )

    inspection = inspect_memory_connection(
        connection,
        record_count=1,
        projection_outbox_count=0,
    )

    assert inspection.flagged_count == 1
    assert inspection.unscanned_count == 1
    connection.close()


def test_shallow_memory_lifecycle_counts_only_exact_scanner_flags() -> None:
    from daecore.memory.assurance_provider import _record_content_safety_counts

    connection = _connection_with_record(
        metadata={"scanner_flagged": True, "scanner_unavailable": False},
    )
    flagged, unscanned = _record_content_safety_counts(connection)

    assert flagged == 1
    assert unscanned == 0
    connection.close()


def _memory_health():
    from daecore.memory.assurance import assurance_declarations

    return assurance_declarations().health_contracts[0]


def test_memory_provider_surfaces_content_safety_populations_as_attention() -> None:
    from daecore.memory.assurance_provider import (
        ContentSafetyInspection,
        MemoryInspection,
        MemoryLifecycleProvider,
    )

    provider = MemoryLifecycleProvider(
        ".",
        b"m" * 32,
        inspector=lambda: MemoryInspection(
            present=True,
            record_count=3,
            flagged_count=1,
            unscanned_count=2,
        ),
        content_safety_inspector=lambda: ContentSafetyInspection(
            quarantine_count=4,
        ),
    )

    result = provider.observe(_memory_health())

    assert result.verdict.value == "warn"
    assert result.reason_code == "memory_content_review_required"
    assert result.counts["flagged_records"] == 1
    assert result.counts["unscanned_records"] == 2
    assert result.counts["quarantine_items"] == 4


@pytest.mark.parametrize(
    "safety",
    (
        pytest.param({"scanner_available": False}, id="scanner-unavailable"),
        pytest.param({"state_faults": 1}, id="quarantine-state-unreadable"),
    ),
)
def test_memory_provider_never_reports_unverified_scanner_state_as_green(safety) -> None:
    from daecore.memory.assurance_provider import (
        ContentSafetyInspection,
        MemoryInspection,
        MemoryLifecycleProvider,
    )

    provider = MemoryLifecycleProvider(
        ".",
        b"m" * 32,
        inspector=lambda: MemoryInspection(present=True),
        content_safety_inspector=lambda: ContentSafetyInspection(**safety),
    )

    result = provider.observe(_memory_health())

    assert result.verdict.value == "warn"
    assert result.reason_code == "memory_scanner_state_unverified"
