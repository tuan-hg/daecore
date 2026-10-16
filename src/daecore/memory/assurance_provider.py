"""Feature-owned assurance provider for canonical memory lifecycle state."""
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from daecore.assurance.campaign import (
    CampaignEstimate,
    digest_identity,
    sqlite_subject_identity,
)
from daecore.assurance.contracts import HealthContract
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
    from daecore.memory.canonical.record_holds import decode_record, payload_sha256
    from daecore.memory.records.contracts import (
        ANNOTATIONS_CAP,
        ANNOTATIONS_KEY,
        ANNOTATIONS_STALE_KEY,
        SAC_CORRECTION_PROVENANCE_KEY,
        MemoryEventType,
        forgotten_count,
    )
    from daecore.memory.records.schema import (
        MemoryEvent,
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
            or row["pending_winner_for"] != record.pending_winner_for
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
        if row["op"] == "delete" and eligible:
            projection_faults += 1
        # Publication and link refresh read the latest canonical state; a
        # retired or held record removes its index rows. Classification also
        # handles retirement. None requires the record to remain searchable,
        # but a missing identity leaves the obligation without its owner.
        elif row["op"] in {"upsert", "links", "classify"} and record_id not in record_ids:
            projection_faults += 1

    correction_faults = 0
    corrections: dict[str, list[Any]] = {}
    reverted: set[str] = set()
    note_events: dict[str, list[Any]] = {}
    citation_events: dict[str, list[Any]] = {}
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
        elif event.event_type in (
            MemoryEventType.ANNOTATED,
            MemoryEventType.ANNOTATION_EDITED,
            MemoryEventType.ANNOTATION_WITHDRAWN,
            MemoryEventType.ARRIVED,
        ):
            note_events.setdefault(event.record_id, []).append(event)
        elif event.event_type is MemoryEventType.CITATIONS_CHANGED:
            citation_events.setdefault(event.record_id, []).append(event)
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
    from daecore.memory.records.annotations import annotations_at, annotations_match, note_versions
    from daecore.memory.records.citations import (
        citations_match,
        citations_revision_for,
        reduce_citations,
    )

    for record in records.values():
        metadata = record.metadata or {}
        if record.pending_winner_for is not None:
            correction_faults += 1
        # The materialized citation set must be exactly what its retained
        # change events replay to; a divergence is an integrity fault.
        replayed, replayed_revision, consistent = reduce_citations(
            citation_events.get(record.id, []), incarnation_id=record.incarnation_id,
        )
        # The token the record should carry; an absent token is the initial
        # one, never whatever the replay happens to produce.
        expected_revision = citations_revision_for(record)
        if (
            not consistent
            or not citations_match(replayed, record.citations)
            or replayed_revision != expected_revision
        ):
            correction_faults += 1
        provenance = metadata.get(SAC_CORRECTION_PROVENANCE_KEY)
        if isinstance(provenance, dict) and provenance.get("correction_id") not in corrections:
            # A correction's history leaves only with the memories it corrected:
            # the winner then counts them as forgotten and names none of them.
            named = provenance.get("target_id") or provenance.get("target_ids")
            if named or not forgotten_count(provenance):
                correction_faults += 1
        # decode_record already enforced the closed note shape. Every active
        # note must be exactly what the record's own note events replay to,
        # and a replayed note may be absent only because a body change
        # archived it. The archive is a capped FIFO: once it holds
        # ANNOTATIONS_CAP notes, older archived notes are gone from the
        # record while their creation events still replay, so an absence
        # is a fault only while the archive has room. A note deleted from a
        # record whose archive is full is the one case this cannot tell.
        active_notes = metadata.get(ANNOTATIONS_KEY) or []
        active_ids = {annotation["event_id"] for annotation in active_notes}
        stale_notes = metadata.get(ANNOTATIONS_STALE_KEY) or []
        archived = {annotation["event_id"] for annotation in stale_notes}
        replayed_notes, notes_consistent = annotations_at(note_events.get(record.id, []))
        expected_active = [note for note in replayed_notes if note["event_id"] not in archived]
        present = [note for note in expected_active if note["event_id"] in active_ids]
        absent = len(expected_active) - len(present)
        if (
            not notes_consistent
            or not annotations_match(active_notes, present)
            or (absent and len(stale_notes) < ANNOTATIONS_CAP)
        ):
            correction_faults += 1
        # An archived note is one exact version of its chain: the version its
        # own events wrote under that revision, or the archive was altered.
        versions = note_versions(note_events.get(record.id, []))
        if any(
            (annotation["event_id"], annotation["revision"]) not in versions
            or not annotations_match([annotation], [versions[(annotation["event_id"], annotation["revision"])]])
            for annotation in stale_notes
        ):
            correction_faults += 1

    # occurrence; an occurrence must resolve to a retained response write; and any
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
    unrecorded_response_occurrences = int(
        connection.execute(
            "SELECT COUNT(*) FROM query_occurrences q "
            "LEFT JOIN response_writes d ON d.response_id=q.response_id "
            "WHERE d.response_id IS NULL"
        ).fetchone()[0]
    )
    missing_superseders = int(
        connection.execute(
            "SELECT COUNT(*) FROM records r "
            "LEFT JOIN records successor ON successor.id=r.superseded_by "
            "WHERE r.superseded_by IS NOT NULL AND successor.id IS NULL"
        ).fetchone()[0]
    )
    from daecore.memory.canonical.reference_cleanup import (
        event_reference_rows,
        record_reference_rows,
    )

    expected_reference_rows = {
        ('record', record.id, owner, target_id)
        for record in records.values()
        for owner, target_id in record_reference_rows(record.to_dict())
    }
    expected_reference_rows.update({
        ('event', event.event_id, owner, target_id)
        for _rowid, event in parsed_events
        for owner, target_id in event_reference_rows(event.to_dict())
    })
    actual_reference_rows = {
        (str(row['owner_kind']), str(row['owner_id']), str(row['owner']), str(row['target_id']))
        for row in connection.execute(
            'SELECT owner_kind, owner_id, owner, target_id '
            'FROM durable_reference_index'
        )
    }
    reference_index_faults = len(
        expected_reference_rows.symmetric_difference(actual_reference_rows)
    )
    from daecore.memory.canonical.citation_index import (
        CITATION_COLUMNS,
        event_citation_rows,
        record_citation_rows,
    )

    expected_citation_rows = {
        row for record in records.values() for row in record_citation_rows(record.to_dict())
    }
    expected_citation_rows.update({
        row for _rowid, event in parsed_events for row in event_citation_rows(event.to_dict())
    })
    actual_citation_rows = {
        tuple(row) for row in connection.execute('SELECT ' + ', '.join(CITATION_COLUMNS) + ' FROM canonical_citations')
    }
    reference_index_faults += len(expected_citation_rows.symmetric_difference(actual_citation_rows))
    reference_faults = sum(
        (
            dangling_result_links,
            unrecorded_response_occurrences,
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

    from daecore.memory.canonical.store_schema import open_store_snapshot
    from daecore.security.key_material import derive_memory_key

    with open_store_snapshot(store_dir / 'store.enc', derive_memory_key(bytes(master_key))) as connection:
        missing_superseders = int(
            connection.execute(
                "SELECT COUNT(*) FROM records r "
                "LEFT JOIN records successor ON successor.id=r.superseded_by "
                "WHERE r.superseded_by IS NOT NULL AND successor.id IS NULL"
            ).fetchone()[0]
        )
        return MemoryInspection(
            present=True,
            record_count=int(connection.execute('SELECT COUNT(*) FROM records').fetchone()[0]),
            projection_outbox_count=int(connection.execute('SELECT COUNT(*) FROM projection_outbox').fetchone()[0]),
            consistency_faults=missing_superseders,
        )


def inspect_memory_lifecycle_full(home: Path, master_key: bytes) -> MemoryInspection:
    """Scan every canonical lifecycle row while holding a read-only snapshot."""
    store_dir = Path(home) / "projects" / "default"
    if not (store_dir / "store.enc").is_file():
        return MemoryInspection(present=False)

    from daecore.memory.canonical.store_schema import open_store_snapshot
    from daecore.security.key_material import derive_memory_key

    with open_store_snapshot(store_dir / 'store.enc', derive_memory_key(bytes(master_key))) as connection:
        return inspect_memory_connection(
            connection,
            record_count=int(connection.execute('SELECT COUNT(*) FROM records').fetchone()[0]),
            projection_outbox_count=int(connection.execute('SELECT COUNT(*) FROM projection_outbox').fetchone()[0]),
        )


class MemoryLifecycleProvider:
    provider_id = "memory.lifecycle.provider"
    # 5: canonical return history replaces receipt-settlement observations.
    provider_version = "5"

    def __init__(
        self,
        home: Path | str,
        master_key: bytes,
        *,
        inspector: Callable[[], MemoryInspection] | None = None,
        full_inspector: Callable[[], MemoryInspection] | None = None,
        clock=utc_now,
    ) -> None:
        self._home = Path(home)
        self._master_key = bytes(master_key)
        self._inspector = inspector or (
            lambda: inspect_memory_lifecycle(self._home, self._master_key)
        )
        self._full_inspector = full_inspector or (
            lambda: inspect_memory_lifecycle_full(self._home, self._master_key)
        )
        self._clock = clock

    def observe(self, health: HealthContract) -> ProviderResult:
        self._require_health(health)
        return self._result_for(self._inspector())

    def observe_campaign(self, health: HealthContract, _plan: Any) -> ProviderResult:
        self._require_health(health)
        return self._result_for(self._full_inspector())

    def _result_for(
        self,
        inspection: MemoryInspection,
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

    def campaign_estimate(self, health: HealthContract) -> CampaignEstimate:
        self._require_health(health)
        path = self._home / "projects" / "default" / "store.enc"
        subject = sqlite_subject_identity(path)
        work = sum(
            int(item.get("size", 0))
            for item in subject.values()
            if item.get("state") == "file"
        )
        return CampaignEstimate(
            identity_digest=digest_identity(
                {
                    "schema": "daecore.memory-assurance-subject.v2",
                    **subject,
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
    "MemoryInspection",
    "MemoryLifecycleProvider",
    "inspect_memory_connection",
    "inspect_memory_lifecycle",
    "inspect_memory_lifecycle_full",
]
