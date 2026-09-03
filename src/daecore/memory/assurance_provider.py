"""Feature-owned assurance provider for canonical memory lifecycle state."""
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from daecore.assurance.contracts import HealthContract
from daecore.assurance.deep import (
    DeepEstimate,
    digest_identity,
    path_identity,
    sqlite_wal_identity,
)
from daecore.assurance.providers import (
    ObservationVerdict,
    ProviderResult,
    digest_evidence,
)
from daecore.memory.lifecycle import (
    RECEIPT_CLOCK_SKEW_SECONDS,
    RECEIPT_TTL_SECONDS,
)
from daecore.time_utils import utc_now

# Delivery settlement is compared over a bounded recent window of the
# content-free MCP event log: a receipt issued more than its lifetime ago
# must by now have produced a terminal settlement or a forfeit, and a window
# with issuances but no terminal outcome means deliveries are earning no
# lifecycle credit at all. The finding clears as soon as one lands.
SETTLEMENT_WINDOW = timedelta(hours=24)
_SETTLEMENT_LOG_TAIL = 5000
_SETTLEMENT_TERMINAL_OUTCOMES = frozenset({
    'committed', 'duplicate', 'expired', 'invalid',
})


@dataclass(frozen=True, slots=True)
class DeliverySettlementInspection:
    """Issued receipts against terminal outcomes inside the window."""

    issued: int = 0
    issued_settleable: int = 0
    settled: int = 0
    forfeited: int = 0
    protocol_failures: int = 0
    # The log could not be read within the telemetry lock's wait: "no
    # settlement data" and "could not look" are different findings.
    unreadable: bool = False

    @property
    def stalled(self) -> bool:
        return self.issued_settleable > 0 and (self.settled + self.forfeited) == 0


def _event_time(record: dict[str, Any]) -> datetime | None:
    raw = record.get('timestamp')
    if not isinstance(raw, str):
        return None
    try:
        parsed = datetime.fromisoformat(raw.replace('Z', '+00:00'))
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else None


def inspect_delivery_settlement(
    home: Path,
    *,
    now: datetime | None = None,
    window: timedelta = SETTLEMENT_WINDOW,
) -> DeliverySettlementInspection:
    """Count issued receipts and their terminal outcomes in the window.

    Reads only the bounded tail of the rotation-capped MCP event log and
    only closed-vocabulary fields; no content is examined. An issuance
    younger than the receipt lifetime plus skew is counted as issued but not
    yet settleable, so an acknowledgement still in flight is not a stall.
    """
    from daecore.observability.event_log import _MCP_EVENTS
    from daecore.observability.rotate import read_rotated_lines

    at = now or utc_now()
    since = at - window
    settleable_before = at - timedelta(
        seconds=RECEIPT_TTL_SECONDS + RECEIPT_CLOCK_SKEW_SECONDS,
    )
    try:
        rows = read_rotated_lines(
            Path(home) / _MCP_EVENTS, tail=_SETTLEMENT_LOG_TAIL, errors='replace',
        )
    except OSError:
        # A read that waited out the cross-process telemetry lock, or could
        # not open the log at all, is not evidence that nothing was issued
        # or settled.
        return DeliverySettlementInspection(unreadable=True)
    issued = settleable = settled = forfeited = protocol_failures = 0
    for _segment, _line_number, line in rows:
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(record, dict):
            continue
        at_event = _event_time(record)
        if at_event is None or at_event < since:
            continue
        kind = record.get('kind')
        if kind == 'delivery_receipt':
            if record.get('disposition') == 'issued':
                issued += 1
                if at_event <= settleable_before:
                    settleable += 1
        elif kind == 'delivery_receipt_settlement':
            if record.get('outcome') in _SETTLEMENT_TERMINAL_OUTCOMES:
                settled += 1
        elif kind == 'delivery_receipt_forfeit':
            value = record.get('forfeited')
            if isinstance(value, int) and not isinstance(value, bool):
                forfeited += max(0, value)
        elif kind == 'delivery_receipt_ack':
            if record.get('outcome') == 'protocol_failure':
                protocol_failures += 1
    return DeliverySettlementInspection(
        issued=issued,
        issued_settleable=settleable,
        settled=settled,
        forfeited=forfeited,
        protocol_failures=protocol_failures,
    )


@dataclass(frozen=True, slots=True)
class MemoryInspection:
    present: bool
    record_count: int = 0
    projection_outbox_count: int = 0
    consistency_faults: int = 0
    event_count: int = 0
    hold_count: int = 0
    payload_faults: int = 0
    event_faults: int = 0
    projection_faults: int = 0
    hold_faults: int = 0
    correction_faults: int = 0
    reference_index_faults: int = 0


def inspect_memory_connection(
    connection: Any,
    *,
    record_count: int,
    projection_outbox_count: int,
) -> MemoryInspection:
    """Fully validate lifecycle links on an already read-only connection."""
    from daecore.memory.correction import (
        SAC_CORRECTION_PROVENANCE_KEY,
        SAC_PENDING_WINNER_MARKER,
    )
    from daecore.memory.record_holds import decode_record, payload_sha256
    from daecore.memory.schema import (
        ANNOTATIONS_KEY,
        ANNOTATIONS_STALE_KEY,
        MemoryEvent,
        MemoryEventType,
        format_time,
    )

    holds = {
        str(row["record_id"]): row
        for row in connection.execute("SELECT * FROM record_holds").fetchall()
    }
    record_rows = connection.execute("SELECT * FROM records ORDER BY id").fetchall()
    records: dict[str, Any] = {}
    payload_faults = 0
    for row in record_rows:
        record_id = str(row["id"])
        record, failure = decode_record(record_id, row["payload"])
        if failure is not None:
            hold = holds.get(record_id)
            if (
                hold is None
                or str(hold["payload_sha256"]) != payload_sha256(row["payload"])
            ):
                payload_faults += 1
            continue
        assert record is not None
        records[record_id] = record
        if (
            str(row["content"]) != record.content
            or str(row["incarnation_id"]) != record.incarnation_id
            or row["superseded_by"] != record.superseded_by
            or str(row["correction_revision_identity"])
            != record.correction_revision_identity
            or row["invalid_at"]
            != (format_time(record.invalid_at) if record.invalid_at else None)
        ):
            payload_faults += 1

    parsed_events: list[tuple[int, Any]] = []
    event_faults = 0
    for row in connection.execute("SELECT * FROM events ORDER BY rowid").fetchall():
        try:
            payload = json.loads(row["payload"])
            if not isinstance(payload, dict):
                raise ValueError("event payload is not an object")
            event = MemoryEvent.from_dict(payload)
            if (
                event.event_id != str(row["event_id"])
                or event.record_id != str(row["record_id"])
                or event.event_type.value != str(row["event_type"])
                or format_time(event.created_at) != str(row["created_at"])
                or event.reason != row["reason"]
                or event.schema_version != int(row["schema_version"])
            ):
                raise ValueError("event columns and payload differ")
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            event_faults += 1
            continue
        parsed_events.append((int(row["rowid"]), event))

    record_ids = {str(row["id"]) for row in record_rows}
    for _rowid, event in parsed_events:
        if event.record_id not in record_ids:
            event_faults += 1

    hold_faults = 0
    hold_events: dict[str, list[tuple[int, Any]]] = {}
    for rowid, event in parsed_events:
        if event.event_type in {
            MemoryEventType.HOLD_CREATED,
            MemoryEventType.HOLD_RELEASED,
            MemoryEventType.HOLD_REVALIDATION_FAILED,
        }:
            hold_events.setdefault(event.record_id, []).append((rowid, event))
    raw_payloads = {str(row["id"]): row["payload"] for row in record_rows}
    for record_id, hold in holds.items():
        raw_payload = raw_payloads.get(record_id)
        events = hold_events.get(record_id, [])
        if (
            raw_payload is None
            or payload_sha256(raw_payload) != str(hold["payload_sha256"])
            or not events
            or events[-1][1].event_type is MemoryEventType.HOLD_RELEASED
        ):
            hold_faults += 1

    projection_faults = 0
    for row in connection.execute("SELECT record_id, op FROM projection_outbox"):
        record_id = str(row["record_id"])
        record = records.get(record_id)
        held = record_id in holds
        eligible = bool(record is not None and record.is_current and not held)
        if (row["op"] == "upsert" and not eligible) or (
            row["op"] == "delete" and eligible
        ):
            projection_faults += 1

    correction_faults = 0
    corrections: dict[str, list[Any]] = {}
    reverted: set[str] = set()
    annotation_events: dict[str, tuple[str, str, tuple[str, ...], str, str]] = {}
    for _rowid, event in parsed_events:
        metadata = event.metadata or {}
        correction_id = metadata.get("correction_id")
        if event.event_type is MemoryEventType.SUPERSEDED and correction_id:
            if (
                not isinstance(correction_id, str)
                or metadata.get("target_id") != event.record_id
                or not isinstance(metadata.get("snapshot"), dict)
            ):
                correction_faults += 1
            else:
                corrections.setdefault(correction_id, []).append(event)
        elif event.event_type is MemoryEventType.CORRECTION_REVERTED and isinstance(
            correction_id, str
        ):
            reverted.add(correction_id)
        elif event.event_type is MemoryEventType.ANNOTATED:
            annotation_events[event.event_id] = (
                event.record_id,
                str(metadata.get("content") or ""),
                tuple(metadata.get("evidence_refs") or ()),
                str(metadata.get("runtime") or ""),
                format_time(event.created_at),
            )
    for correction_id, events in corrections.items():
        if correction_id in reverted:
            continue
        for event in events:
            metadata = event.metadata or {}
            target = records.get(event.record_id)
            winner_id = metadata.get("winner_id")
            if (
                target is None
                or target.is_current
                or target.invalid_at != event.created_at
                or target.superseded_by != winner_id
                or (winner_id is not None and winner_id not in record_ids)
            ):
                correction_faults += 1
    for record in records.values():
        metadata = record.metadata or {}
        if SAC_PENDING_WINNER_MARKER in metadata:
            correction_faults += 1
        provenance = metadata.get(SAC_CORRECTION_PROVENANCE_KEY)
        if isinstance(provenance, dict) and provenance.get("correction_id") not in corrections:
            correction_faults += 1
        seen_annotation_events: set[str] = set()
        for key in (ANNOTATIONS_KEY, ANNOTATIONS_STALE_KEY):
            annotations = metadata.get(key) or []
            for annotation in annotations:
                # decode_record already enforced the closed annotation shape.
                # This independent check only proves the event link and the
                # denormalized values agree with the authoritative event.
                event_id = annotation["event_id"]
                if event_id in seen_annotation_events or annotation_events.get(
                    event_id
                ) != (
                    record.id,
                    annotation["content"],
                    tuple(annotation["evidence_refs"]),
                    annotation["runtime"],
                    annotation["at"],
                ):
                    correction_faults += 1
                seen_annotation_events.add(event_id)

    dangling_edges = int(
        connection.execute(
            "SELECT COUNT(*) FROM coactivation_edges e "
            "LEFT JOIN records s ON s.id=e.source_id "
            "LEFT JOIN records t ON t.id=e.target_id "
            "WHERE s.id IS NULL OR t.id IS NULL"
        ).fetchone()[0]
    )
    dangling_bindings = int(
        connection.execute(
            "SELECT COUNT(*) FROM memory_source_bindings b "
            "LEFT JOIN records r ON r.id=b.record_id WHERE r.id IS NULL"
        ).fetchone()[0]
    )
    # Delivery settlement. A result link must resolve to a retained
    # occurrence; an occurrence must resolve to a retained receipt; and any
    # link that GRANTED lifecycle credit must still name a retained record.
    # A break in that chain means credit was earned against evidence the
    # store can no longer produce. Source-projection links are exempt from
    # the record join: their identity is a corpus chunk, not a record.
    dangling_result_links = int(
        connection.execute(
            "SELECT COUNT(*) FROM query_result_links l "
            "LEFT JOIN query_occurrences q ON q.occurrence_id=l.occurrence_id "
            "LEFT JOIN records r ON r.id=l.memory_id "
            "WHERE q.occurrence_id IS NULL "
            "OR (l.lifecycle_credit=1 AND r.id IS NULL)"
        ).fetchone()[0]
    )
    unreceipted_occurrences = int(
        connection.execute(
            "SELECT COUNT(*) FROM query_occurrences q "
            "LEFT JOIN delivery_receipts d ON d.receipt_id=q.receipt_id "
            "WHERE d.receipt_id IS NULL"
        ).fetchone()[0]
    )
    missing_superseders = int(
        connection.execute(
            "SELECT COUNT(*) FROM records r "
            "LEFT JOIN records successor ON successor.id=r.superseded_by "
            "WHERE r.superseded_by IS NOT NULL AND successor.id IS NULL"
        ).fetchone()[0]
    )
    from daecore.memory.sqlcipher_backend import SqlcipherBackend

    expected_reference_rows = {
        ('record', record.id, target_id)
        for record in records.values()
        for target_id in SqlcipherBackend._record_references(record)
    }
    expected_reference_rows.update({
        ('event', event.event_id, target_id)
        for _rowid, event in parsed_events
        for target_id in SqlcipherBackend._event_references(event)
    })
    actual_reference_rows = {
        (str(row['owner_kind']), str(row['owner_id']), str(row['target_id']))
        for row in connection.execute(
            'SELECT owner_kind, owner_id, target_id '
            'FROM durable_reference_index'
        )
    }
    reference_index_faults = len(
        expected_reference_rows.symmetric_difference(actual_reference_rows)
    )
    reference_faults = sum(
        (
            dangling_edges,
            dangling_bindings,
            dangling_result_links,
            unreceipted_occurrences,
            missing_superseders,
            reference_index_faults,
        )
    )
    total_faults = sum(
        (
            payload_faults,
            event_faults,
            projection_faults,
            hold_faults,
            correction_faults,
            reference_faults,
        )
    )
    return MemoryInspection(
        present=True,
        record_count=record_count,
        projection_outbox_count=projection_outbox_count,
        consistency_faults=total_faults,
        event_count=len(parsed_events),
        hold_count=len(holds),
        payload_faults=payload_faults,
        event_faults=event_faults,
        projection_faults=projection_faults,
        hold_faults=hold_faults,
        correction_faults=correction_faults,
        reference_index_faults=reference_index_faults,
    )


def inspect_memory_lifecycle(home: Path, master_key: bytes) -> MemoryInspection:
    """Open canonical memory read-only and validate its logical references."""
    store_dir = Path(home) / "projects" / "default"
    if not (store_dir / "store.enc").is_file():
        return MemoryInspection(present=False)

    from daecore.memory.sqlcipher_backend import SqlcipherBackend
    from daecore.security.key_material import derive_memory_key

    backend = SqlcipherBackend(
        store_dir,
        derive_memory_key(bytes(master_key)),
        mode="recovery-ro",
    )
    try:
        identity = backend.read_identity_snapshot()
        connection = backend._connection()  # provider owns this read-only backend
        dangling_edges = int(
            connection.execute(
                "SELECT COUNT(*) FROM coactivation_edges e "
                "LEFT JOIN records s ON s.id=e.source_id "
                "LEFT JOIN records t ON t.id=e.target_id "
                "WHERE s.id IS NULL OR t.id IS NULL"
            ).fetchone()[0]
        )
        missing_superseders = int(
            connection.execute(
                "SELECT COUNT(*) FROM records r "
                "LEFT JOIN records successor ON successor.id=r.superseded_by "
                "WHERE r.superseded_by IS NOT NULL AND successor.id IS NULL"
            ).fetchone()[0]
        )
        return MemoryInspection(
            present=True,
            record_count=int(identity["record_count"]),
            projection_outbox_count=int(identity["projection_outbox_count"]),
            consistency_faults=(dangling_edges + missing_superseders),
        )
    finally:
        backend.close()


def inspect_memory_lifecycle_deep(home: Path, master_key: bytes) -> MemoryInspection:
    """Scan every canonical lifecycle row while holding a read-only snapshot."""
    store_dir = Path(home) / "projects" / "default"
    if not (store_dir / "store.enc").is_file():
        return MemoryInspection(present=False)

    from daecore.memory.sqlcipher_backend import SqlcipherBackend
    from daecore.security.key_material import derive_memory_key

    backend = SqlcipherBackend(
        store_dir,
        derive_memory_key(bytes(master_key)),
        mode="recovery-ro",
    )
    try:
        identity = backend.read_identity_snapshot()
        return inspect_memory_connection(
            backend._connection(),
            record_count=int(identity["record_count"]),
            projection_outbox_count=int(identity["projection_outbox_count"]),
        )
    finally:
        backend.close()


class MemoryLifecycleProvider:
    provider_id = "memory.lifecycle.provider"
    # 4: the observation now compares issued delivery receipts with their
    # terminal settlement outcomes and can report a settlement stall.
    provider_version = "4"

    def __init__(
        self,
        home: Path | str,
        master_key: bytes,
        *,
        inspector: Callable[[], MemoryInspection] | None = None,
        deep_inspector: Callable[[], MemoryInspection] | None = None,
        settlement_inspector: Callable[[], DeliverySettlementInspection] | None = None,
        clock=utc_now,
    ) -> None:
        self._home = Path(home)
        self._master_key = bytes(master_key)
        self._inspector = inspector or (
            lambda: inspect_memory_lifecycle(self._home, self._master_key)
        )
        self._deep_inspector = deep_inspector or (
            lambda: inspect_memory_lifecycle_deep(self._home, self._master_key)
        )
        self._settlement_inspector = settlement_inspector or (
            lambda: inspect_delivery_settlement(self._home, now=self._clock())
        )
        self._clock = clock

    def observe(self, health: HealthContract) -> ProviderResult:
        self._require_health(health)
        return self._result_for(self._inspector(), self._settlement_inspector())

    def observe_deep(self, health: HealthContract, _plan: Any) -> ProviderResult:
        self._require_health(health)
        return self._result_for(self._deep_inspector(), self._settlement_inspector())

    def _result_for(
        self,
        inspection: MemoryInspection,
        settlement: DeliverySettlementInspection,
    ) -> ProviderResult:
        counts = {
            "correction_faults": inspection.correction_faults,
            "consistency_faults": inspection.consistency_faults,
            "event_faults": inspection.event_faults,
            "events": inspection.event_count,
            "hold_faults": inspection.hold_faults,
            "holds": inspection.hold_count,
            "payload_faults": inspection.payload_faults,
            "projection_faults": inspection.projection_faults,
            "projection_backlog": inspection.projection_outbox_count,
            "receipt_protocol_failures": settlement.protocol_failures,
            "receipts_forfeited": settlement.forfeited,
            "receipts_issued": settlement.issued,
            "receipts_settled": settlement.settled,
            "receipt_log_unreadable": int(settlement.unreadable),
            "records": inspection.record_count,
        }
        if inspection.consistency_faults:
            return self._result(
                ObservationVerdict.FAIL,
                "memory_consistency_failed",
                counts,
            )
        if not inspection.present:
            return self._result(
                ObservationVerdict.NOT_APPLICABLE,
                "memory_not_initialized",
                counts,
            )
        if settlement.stalled:
            # Deliveries are being issued receipts that never settle, so no
            # owned memory earns lifecycle credit. Ranked above projection
            # lag: lag delays retrieval, a stall silently stops the lifecycle.
            return self._result(
                ObservationVerdict.WARN,
                "delivery_settlement_stalled",
                counts,
            )
        if inspection.projection_outbox_count:
            return self._result(
                ObservationVerdict.WARN,
                "memory_projection_pending",
                counts,
            )
        return self._result(
            ObservationVerdict.PASS,
            "memory_lifecycle_verified",
            counts,
        )

    def deep_estimate(self, health: HealthContract) -> DeepEstimate:
        self._require_health(health)
        path = self._home / "projects" / "default" / "store.enc"
        main = path_identity(path)
        wal = sqlite_wal_identity(path.with_name(path.name + "-wal"))
        work = sum(
            int(item.get("size", 0))
            for item in (main, wal)
            if item.get("state") == "file"
        )
        return DeepEstimate(
            identity_digest=digest_identity(
                {
                    "schema": "daecore.memory-assurance-subject.v2",
                    "main": main,
                    "wal": wal,
                }
            ),
            work_units=max(1, work),
            work_unit="bytes",
        )

    def _require_health(self, health: HealthContract) -> None:
        if health.provider_id != self.provider_id:
            raise ValueError("memory provider received the wrong health contract")

    def _result(
        self,
        verdict: ObservationVerdict,
        reason: str,
        counts: dict[str, int],
    ) -> ProviderResult:
        return ProviderResult(
            verdict,
            digest_evidence(self.provider_id, verdict, reason, counts),
            reason_code=reason,
            counts=counts,
            observed_at=self._clock(),
        )


__all__ = [
    "DeliverySettlementInspection",
    "MemoryInspection",
    "MemoryLifecycleProvider",
    "SETTLEMENT_WINDOW",
    "inspect_delivery_settlement",
    "inspect_memory_connection",
    "inspect_memory_lifecycle",
    "inspect_memory_lifecycle_deep",
]
