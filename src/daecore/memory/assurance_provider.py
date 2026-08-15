"""Feature-owned assurance provider for canonical memory lifecycle state."""
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from daecore.assurance.contracts import HealthContract
from daecore.assurance.deep import DeepEstimate, digest_identity, path_identity
from daecore.assurance.providers import (
    ObservationVerdict,
    ProviderResult,
    digest_evidence,
)
from daecore.time_utils import utc_now


@dataclass(frozen=True, slots=True)
class MemoryInspection:
    present: bool
    record_count: int = 0
    projection_outbox_count: int = 0
    relation_count: int = 0
    consistency_faults: int = 0
    event_count: int = 0
    hold_count: int = 0
    flagged_count: int = 0
    unscanned_count: int = 0
    payload_faults: int = 0
    event_faults: int = 0
    projection_faults: int = 0
    hold_faults: int = 0
    correction_faults: int = 0


@dataclass(frozen=True, slots=True)
class ContentSafetyInspection:
    scanner_available: bool = True
    quarantine_count: int = 0
    state_faults: int = 0


def inspect_content_safety(home: Path) -> ContentSafetyInspection:
    """Inspect bounded scanner availability and quarantine metadata."""
    try:
        from daecore.security.scanner import (
            get_flagged_count,
            tombstones_load_partial,
        )
    except Exception:  # noqa: BLE001 - unavailable scanner is the evidence
        return ContentSafetyInspection(scanner_available=False, state_faults=1)
    try:
        quarantine_count = get_flagged_count(Path(home))
        partial = tombstones_load_partial()
    except Exception:  # noqa: BLE001 - unreadable quarantine state is the evidence
        return ContentSafetyInspection(state_faults=1)
    return ContentSafetyInspection(
        quarantine_count=quarantine_count,
        state_faults=int(partial),
    )


def _record_content_safety_counts(connection: Any) -> tuple[int, int]:
    """Count exact scanner metadata without decoding unrelated record bodies."""
    flagged = 0
    unscanned = 0
    rows = connection.execute(
        "SELECT payload FROM records "
        "WHERE payload LIKE '%\"scanner_flagged\"%' "
        "OR payload LIKE '%\"scanner_unavailable\"%'"
    )
    for row in rows:
        try:
            payload = json.loads(row["payload"])
            metadata = payload.get("metadata") if isinstance(payload, dict) else None
        except (TypeError, ValueError, json.JSONDecodeError):
            continue
        if not isinstance(metadata, dict):
            continue
        flagged += metadata.get("scanner_flagged") is True
        unscanned += metadata.get("scanner_unavailable") is True
    return flagged, unscanned


def inspect_memory_connection(
    connection: Any,
    *,
    record_count: int,
    projection_outbox_count: int,
) -> MemoryInspection:
    """Fully validate lifecycle links on an already read-only connection."""
    from daecore.memory.correction import (
        ANNOTATIONS_KEY,
        SAC_CORRECTION_PROVENANCE_KEY,
        SAC_PENDING_WINNER_MARKER,
    )
    from daecore.memory.record_holds import decode_record, payload_sha256
    from daecore.memory.schema import MemoryEvent, MemoryEventType, format_time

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
                event.record_id != str(row["record_id"])
                or event.event_type.value != str(row["event_type"])
                or format_time(event.created_at) != str(row["created_at"])
                or event.reason != row["reason"]
                or event.schema_version != int(row["schema_version"])
                or event.delta_strength != float(row["delta_strength"])
                or event.half_life_multiplier != float(row["half_life_multiplier"])
            ):
                raise ValueError("event columns and payload differ")
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            event_faults += 1
            continue
        parsed_events.append((int(row["rowid"]), event))

    record_ids = {str(row["id"]) for row in record_rows}
    for row in connection.execute("SELECT record_id, payload FROM attention_events"):
        try:
            payload = json.loads(row["payload"])
        except (TypeError, ValueError, json.JSONDecodeError):
            payload = None
        if not isinstance(payload, dict) or str(row["record_id"]) not in record_ids:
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
        flagged = bool(
            record is not None
            and (record.metadata or {}).get("scanner_flagged") is True
        )
        eligible = bool(record is not None and record.is_current and not held and not flagged)
        if (row["op"] == "upsert" and not eligible) or (
            row["op"] == "delete" and eligible
        ):
            projection_faults += 1

    correction_faults = 0
    corrections: dict[str, list[Any]] = {}
    reverted: set[str] = set()
    annotation_events: set[tuple[str, str, str, str]] = set()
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
            annotation_events.add(
                (
                    event.record_id,
                    str(metadata.get("annotation_class") or ""),
                    str(metadata.get("content") or ""),
                    format_time(event.created_at),
                )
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
        annotations = metadata.get(ANNOTATIONS_KEY) or []
        if not isinstance(annotations, list):
            correction_faults += 1
            continue
        for annotation in annotations:
            if not isinstance(annotation, dict) or (
                record.id,
                str(annotation.get("class") or ""),
                str(annotation.get("content") or ""),
                str(annotation.get("at") or ""),
            ) not in annotation_events:
                correction_faults += 1

    dangling_edges = int(
        connection.execute(
            "SELECT COUNT(*) FROM coactivation_edges e "
            "LEFT JOIN records s ON s.id=e.source_id "
            "LEFT JOIN records t ON t.id=e.target_id "
            "WHERE s.id IS NULL OR t.id IS NULL"
        ).fetchone()[0]
    )
    dangling_relations = int(
        connection.execute(
            "SELECT COUNT(*) FROM relations r "
            "LEFT JOIN relation_endpoints s ON s.endpoint_id=r.source_endpoint_id "
            "LEFT JOIN relation_endpoints t ON t.endpoint_id=r.target_endpoint_id "
            "WHERE s.endpoint_id IS NULL OR t.endpoint_id IS NULL"
        ).fetchone()[0]
    )
    dangling_memory_endpoints = int(
        connection.execute(
            "SELECT COUNT(*) FROM relation_endpoints e "
            "LEFT JOIN records r ON r.id=e.logical_identity "
            "WHERE e.endpoint_type='memory' AND r.id IS NULL"
        ).fetchone()[0]
    )
    dangling_bindings = int(
        connection.execute(
            "SELECT COUNT(*) FROM memory_source_bindings b "
            "LEFT JOIN records r ON r.id=b.record_id WHERE r.id IS NULL"
        ).fetchone()[0]
    )
    dangling_representatives = int(
        connection.execute(
            "SELECT COUNT(*) FROM attention_query_representatives q "
            "LEFT JOIN records r ON r.id=q.record_id WHERE r.id IS NULL"
        ).fetchone()[0]
    )
    missing_superseders = int(
        connection.execute(
            "SELECT COUNT(*) FROM records r "
            "LEFT JOIN records successor ON successor.id=r.superseded_by "
            "WHERE r.superseded_by IS NOT NULL AND successor.id IS NULL"
        ).fetchone()[0]
    )
    relation_faults = sum(
        (
            dangling_edges,
            dangling_relations,
            dangling_memory_endpoints,
            dangling_bindings,
            dangling_representatives,
            missing_superseders,
        )
    )
    relation_count = int(connection.execute("SELECT COUNT(*) FROM relations").fetchone()[0])
    flagged_count = sum(
        (record.metadata or {}).get("scanner_flagged") is True
        for record in records.values()
    )
    unscanned_count = sum(
        (record.metadata or {}).get("scanner_unavailable") is True
        for record in records.values()
    )
    total_faults = sum(
        (
            payload_faults,
            event_faults,
            projection_faults,
            hold_faults,
            correction_faults,
            relation_faults,
        )
    )
    return MemoryInspection(
        present=True,
        record_count=record_count,
        projection_outbox_count=projection_outbox_count,
        relation_count=relation_count,
        consistency_faults=total_faults,
        event_count=len(parsed_events),
        hold_count=len(holds),
        flagged_count=flagged_count,
        unscanned_count=unscanned_count,
        payload_faults=payload_faults,
        event_faults=event_faults,
        projection_faults=projection_faults,
        hold_faults=hold_faults,
        correction_faults=correction_faults,
    )


def inspect_memory_lifecycle(home: Path, master_key: bytes) -> MemoryInspection:
    """Open canonical memory read-only and validate its logical references."""
    store_dir = Path(home) / "projects" / "default"
    if not (store_dir / "store.enc").is_file():
        return MemoryInspection(present=False)

    from daecore.memory.sqlcipher_backend import SqlcipherBackend
    from daecore.security.keys import derive_memory_key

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
        dangling_relations = int(
            connection.execute(
                "SELECT COUNT(*) FROM relations r "
                "LEFT JOIN relation_endpoints s ON s.endpoint_id=r.source_endpoint_id "
                "LEFT JOIN relation_endpoints t ON t.endpoint_id=r.target_endpoint_id "
                "WHERE s.endpoint_id IS NULL OR t.endpoint_id IS NULL"
            ).fetchone()[0]
        )
        missing_superseders = int(
            connection.execute(
                "SELECT COUNT(*) FROM records r "
                "LEFT JOIN records successor ON successor.id=r.superseded_by "
                "WHERE r.superseded_by IS NOT NULL AND successor.id IS NULL"
            ).fetchone()[0]
        )
        relation_count = int(
            connection.execute("SELECT COUNT(*) FROM relations").fetchone()[0]
        )
        flagged_count, unscanned_count = _record_content_safety_counts(connection)
        return MemoryInspection(
            present=True,
            record_count=int(identity["record_count"]),
            projection_outbox_count=int(identity["projection_outbox_count"]),
            relation_count=relation_count,
            flagged_count=flagged_count,
            unscanned_count=unscanned_count,
            consistency_faults=(
                dangling_edges + dangling_relations + missing_superseders
            ),
        )
    finally:
        backend.close()


def inspect_memory_lifecycle_deep(home: Path, master_key: bytes) -> MemoryInspection:
    """Scan every canonical lifecycle row while holding a read-only snapshot."""
    store_dir = Path(home) / "projects" / "default"
    if not (store_dir / "store.enc").is_file():
        return MemoryInspection(present=False)

    from daecore.memory.sqlcipher_backend import SqlcipherBackend
    from daecore.security.keys import derive_memory_key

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
    provider_version = "1"

    def __init__(
        self,
        home: Path | str,
        master_key: bytes,
        *,
        inspector: Callable[[], MemoryInspection] | None = None,
        deep_inspector: Callable[[], MemoryInspection] | None = None,
        content_safety_inspector: Callable[[], ContentSafetyInspection] | None = None,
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
        self._content_safety_inspector = content_safety_inspector or (
            lambda: inspect_content_safety(self._home)
        )
        self._clock = clock

    def observe(self, health: HealthContract) -> ProviderResult:
        self._require_health(health)
        return self._result_for(self._inspector())

    def observe_deep(self, health: HealthContract, _plan: Any) -> ProviderResult:
        self._require_health(health)
        return self._result_for(self._deep_inspector())

    def _result_for(self, inspection: MemoryInspection) -> ProviderResult:
        try:
            content_safety = self._content_safety_inspector()
        except Exception:  # noqa: BLE001 - an unverified scanner state is not green
            content_safety = ContentSafetyInspection(
                scanner_available=False,
                state_faults=1,
            )
        counts = {
            "correction_faults": inspection.correction_faults,
            "consistency_faults": inspection.consistency_faults,
            "event_faults": inspection.event_faults,
            "events": inspection.event_count,
            "flagged_records": inspection.flagged_count,
            "hold_faults": inspection.hold_faults,
            "holds": inspection.hold_count,
            "payload_faults": inspection.payload_faults,
            "projection_faults": inspection.projection_faults,
            "projection_backlog": inspection.projection_outbox_count,
            "quarantine_items": content_safety.quarantine_count,
            "records": inspection.record_count,
            "relations": inspection.relation_count,
            "scanner_state_faults": content_safety.state_faults,
            "unscanned_records": inspection.unscanned_count,
        }
        if inspection.consistency_faults:
            return self._result(
                ObservationVerdict.FAIL,
                "memory_consistency_failed",
                counts,
            )
        if not content_safety.scanner_available or content_safety.state_faults:
            return self._result(
                ObservationVerdict.WARN,
                "memory_scanner_state_unverified",
                counts,
            )
        if (
            inspection.flagged_count
            or inspection.unscanned_count
            or content_safety.quarantine_count
        ):
            return self._result(
                ObservationVerdict.WARN,
                "memory_content_review_required",
                counts,
            )
        if not inspection.present:
            return self._result(
                ObservationVerdict.NOT_APPLICABLE,
                "memory_not_initialized",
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
        wal = path_identity(path.with_name(path.name + "-wal"))
        work = sum(
            int(item.get("size", 0))
            for item in (main, wal)
            if item.get("state") == "file"
        )
        return DeepEstimate(
            identity_digest=digest_identity(
                {
                    "schema": "daecore.memory-assurance-subject.v1",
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
    "ContentSafetyInspection",
    "MemoryInspection",
    "MemoryLifecycleProvider",
    "inspect_content_safety",
    "inspect_memory_connection",
    "inspect_memory_lifecycle",
    "inspect_memory_lifecycle_deep",
]
