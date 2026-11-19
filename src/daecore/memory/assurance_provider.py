"""Feature-owned assurance provider for canonical memory lifecycle state."""
from __future__ import annotations

import json
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from daecore import file_probe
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
from daecore.memory.name_state import ABSENCE_SECONDS, NAME_SCAN_INTERVAL
from daecore.time_utils import parse_time, utc_now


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
    retirement_drift: int = 0
    retirement_repairs: int = 0
    reference_index_faults: int = 0
    # Records the word index does not list, and entries whose record is gone.
    # Words changed behind the index are not seen here: that comparison needs a
    # write transaction, which `daecore memory rebuild-word-index --check` holds.
    word_index_faults: int = 0


def _missing_superseders(connection) -> int:
    from daecore.memory.canonical.query_projection import succession_join_sql

    return int(connection.execute(
        f'SELECT COUNT(*) FROM record_queries r LEFT JOIN record_queries successor ON {succession_join_sql("r", "successor")} '
        'WHERE r.superseded_by IS NOT NULL AND r.successor_unavailable=0 AND successor.id IS NULL',
    ).fetchone()[0])


def inspect_memory_connection(
    connection: Any,
    *,
    record_count: int,
    projection_outbox_count: int,
) -> MemoryInspection:
    """Fully validate lifecycle links on an already read-only connection."""
    from daecore.memory.canonical import word_index
    from daecore.memory.canonical.record_holds import decode_record, payload_sha256
    from daecore.memory.records.contracts import MemoryEventType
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
    undecoded: dict[str, Any] = {}
    payload_faults = 0
    for row in record_rows:
        record_id = str(row["id"])
        record, failure = decode_record(record_id, row["document"])
        if failure is not None:
            undecoded[record_id] = row["payload"]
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
        # retired or held record removes its index rows. Neither requires the
        # record to remain searchable, but a missing identity leaves the
        # obligation without its owner.
        elif row["op"] in {"upsert", "links"} and record_id not in record_ids:
            projection_faults += 1

    correction_faults = 0
    citation_events: dict[str, list[Any]] = {}
    for _rowid, event in parsed_events:
        if event.event_type is MemoryEventType.CITATIONS_CHANGED:
            citation_events.setdefault(event.record_id, []).append(event)
    from daecore.memory.canonical.correction_integrity import check_retirements, repair_count
    from daecore.memory.canonical.correction_rows import carried_date_drift

    retirement = check_retirements(connection, records=records)
    # A stored carried date that its correction's evidence no longer gives is a fault of that correction.
    correction_faults += len(retirement.conflicts | retirement.drift.keys() | carried_date_drift(connection))
    from daecore.memory.records.citations import (
        citations_match,
        citations_revision_for,
        reduce_citations,
    )

    for record in records.values():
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

    # Each result link needs a query occurrence backed by a response write.
    # Links that granted lifecycle credit also need the record that earned it.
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
    missing_superseders = _missing_superseders(connection)
    from daecore.memory.canonical.correction_references import reference_rows
    from daecore.memory.canonical.correction_row_data import read_rows_by_key
    from daecore.memory.canonical.reference_cleanup import (
        indexed_reference_rows,
    )
    from daecore.memory.canonical.reference_index import stored_reference_rows

    expected_reference_rows = {
        ('record', record.id, owner, target_id, incarnation)
        for record in records.values()
        for owner, target_id, incarnation in indexed_reference_rows(record.to_dict())
    }
    # A record that no longer decodes, such as a held one, keeps the rows its stored text still gives.
    expected_reference_rows.update({
        ('record', record_id, owner, target_id, incarnation)
        for record_id, raw in undecoded.items()
        for owner, target_id, incarnation in stored_reference_rows(raw)
    })
    expected_reference_rows.update({
        ('event', event.event_id, owner, target_id, incarnation)
        for _rowid, event in parsed_events
        for owner, target_id, incarnation in indexed_reference_rows(event.to_dict(), event=True)
    })
    for (key,) in connection.execute('SELECT operation_key FROM correction_operations'):
        expected_reference_rows.update(('operation', str(key), *reference)
                                       for reference in reference_rows(read_rows_by_key(connection, key)))
    actual_reference_rows = {
        (str(row['owner_kind']), str(row['owner_id']), str(row['owner']), str(row['target_id']), str(row['target_incarnation_id']))
        for row in connection.execute(
            'SELECT owner_kind, owner_id, owner, target_id, target_incarnation_id '
            'FROM durable_reference_index'
        )
    }
    reference_index_faults = len(
        expected_reference_rows.symmetric_difference(actual_reference_rows)
    )
    from daecore.memory.canonical.citation_index import CITATION_COLUMNS, record_citation_rows

    expected_citation_rows = {
        row for record in records.values() for row in record_citation_rows(record.to_dict())
    }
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
        retirement_drift=len(retirement.drift),
        retirement_repairs=repair_count(connection),
        reference_index_faults=reference_index_faults,
        word_index_faults=word_index.entry_faults(connection) + word_index.note_faults(connection),
    )


def _store_path(home: Path | str) -> Path:
    return Path(home) / "projects" / "default" / "store.enc"


def inspect_memory_lifecycle(home: Path, master_key: bytes) -> MemoryInspection:
    """Open canonical memory read-only and validate its logical references."""
    store = _store_path(home)
    if not file_probe.path_is_file(store):
        return MemoryInspection(present=False)

    from daecore.memory.canonical import word_index
    from daecore.memory.canonical.correction_integrity import repair_count
    from daecore.memory.canonical.store_schema import open_store_snapshot
    from daecore.security.key_material import derive_memory_key

    with open_store_snapshot(store, derive_memory_key(bytes(master_key))) as connection:
        missing_superseders = _missing_superseders(connection)
        return MemoryInspection(
            present=True,
            record_count=int(connection.execute('SELECT COUNT(*) FROM records').fetchone()[0]),
            projection_outbox_count=int(connection.execute('SELECT COUNT(*) FROM projection_outbox').fetchone()[0]),
            consistency_faults=missing_superseders,
            retirement_repairs=repair_count(connection),
            word_index_faults=word_index.entry_faults(connection),
        )


def inspect_memory_lifecycle_full(home: Path, master_key: bytes) -> MemoryInspection:
    """Scan every canonical lifecycle row while holding a read-only snapshot."""
    store = _store_path(home)
    if not file_probe.path_is_file(store):
        return MemoryInspection(present=False)

    from daecore.memory.canonical.store_schema import open_store_snapshot
    from daecore.security.key_material import derive_memory_key

    with open_store_snapshot(store, derive_memory_key(bytes(master_key))) as connection:
        return inspect_memory_connection(
            connection,
            record_count=int(connection.execute('SELECT COUNT(*) FROM records').fetchone()[0]),
            projection_outbox_count=int(connection.execute('SELECT COUNT(*) FROM projection_outbox').fetchone()[0]),
        )


class _StoreInspection:
    """One kind of inspection, reused while the store's files are unchanged.

    Concurrent callers wait for one read. The result is kept under the
    store's identity from before the read, so a store that changed during
    the read is read again by the next caller; a failed read is not kept.
    """

    def __init__(self, store: Path, inspect: Callable[[], MemoryInspection]) -> None:
        self._store = store
        self._inspect = inspect
        self._lock = threading.Lock()
        self._kept: tuple[dict[str, Any], MemoryInspection] | None = None

    def __call__(self) -> MemoryInspection:
        with self._lock:
            identity = sqlite_subject_identity(self._store)
            if self._kept is None or self._kept[0] != identity:
                self._kept = (identity, self._inspect())
            return self._kept[1]


class MemoryReading:
    """The memory store's inspection, shared by the checks that each judge one part of it.

    Doctor's full scan and the background service's quick inspection stay
    apart, because the quick one sees less; each is read once and reused
    until the store changes.
    """

    def __init__(
        self,
        home: Path | str,
        master_key: bytes,
        *,
        inspector: Callable[[], MemoryInspection] | None = None,
        full_inspector: Callable[[], MemoryInspection] | None = None,
    ) -> None:
        home, key = Path(home), bytes(master_key)
        self.store = _store_path(home)
        self.quick = _StoreInspection(self.store, inspector or (lambda: inspect_memory_lifecycle(home, key)))
        self.full = _StoreInspection(self.store, full_inspector or (lambda: inspect_memory_lifecycle_full(home, key)))


class _MemoryCheck:
    """A check that judges one part of the shared memory store inspection."""

    provider_id: str
    provider_version: str

    def __init__(self, reading: MemoryReading, *, clock=utc_now) -> None:
        self._reading = reading
        self._clock = clock

    def observe(self, health: HealthContract) -> ProviderResult:
        self._require_health(health)
        return self._judge(self._reading.quick())

    def observe_campaign(self, health: HealthContract, _plan: Any) -> ProviderResult:
        self._require_health(health)
        return self._judge(self._reading.full())

    def campaign_estimate(self, health: HealthContract) -> CampaignEstimate:
        self._require_health(health)
        subject = sqlite_subject_identity(self._reading.store)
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

    def _judge(self, inspection: MemoryInspection) -> ProviderResult:
        counts = self._counts(inspection)
        verdict, reason = (
            (ObservationVerdict.NOT_APPLICABLE, "memory_not_initialized")
            if not inspection.present
            else self._verdict(inspection)
        )
        return ProviderResult(
            verdict,
            digest_evidence(self.provider_id, verdict, reason, counts),
            reason_code=reason,
            counts=counts,
            observed_at=self._clock(),
            measures=self._measures(inspection),
        )

    def _counts(self, inspection: MemoryInspection) -> dict[str, int]:
        raise NotImplementedError

    def _measures(self, inspection: MemoryInspection) -> dict[str, int]:
        return {"records": inspection.record_count}

    def _verdict(self, inspection: MemoryInspection) -> tuple[ObservationVerdict, str]:
        raise NotImplementedError

    def _require_health(self, health: HealthContract) -> None:
        if health.provider_id != self.provider_id:
            raise ValueError("memory provider received the wrong health contract")


class MemoryLifecycleProvider(_MemoryCheck):
    """Memory links: each record agrees with its events, holds and corrections, and every reference resolves."""

    provider_id = "memory.lifecycle.provider"
    # Check each retirement and its closing key against the decisions retained by the store.
    provider_version = "9"

    def _counts(self, inspection: MemoryInspection) -> dict[str, int]:
        return {
            "correction_faults": inspection.correction_faults,
            "retirement_drift": inspection.retirement_drift,
            "consistency_faults": inspection.consistency_faults,
            "event_faults": inspection.event_faults,
            "hold_faults": inspection.hold_faults,
            "holds": inspection.hold_count,
            "payload_faults": inspection.payload_faults,
            "projection_faults": inspection.projection_faults,
        }

    def _measures(self, inspection: MemoryInspection) -> dict[str, int]:
        return {"events": inspection.event_count, "records": inspection.record_count,
                "retirement_repairs": inspection.retirement_repairs}

    def _verdict(self, inspection: MemoryInspection) -> tuple[ObservationVerdict, str]:
        if inspection.consistency_faults:
            return ObservationVerdict.FAIL, "memory_consistency_failed"
        return ObservationVerdict.PASS, "memory_lifecycle_verified"


class MemoryWordIndexProvider(_MemoryCheck):
    """Exact-word index: the word index lists exactly the memories the store holds."""

    provider_id = "memory.word-index.provider"
    provider_version = "1"

    def _counts(self, inspection: MemoryInspection) -> dict[str, int]:
        return {"word_index_faults": inspection.word_index_faults}

    def _verdict(self, inspection: MemoryInspection) -> tuple[ObservationVerdict, str]:
        if inspection.word_index_faults:
            # The index is rebuilt from the records, so its fix differs from the store's.
            return ObservationVerdict.FAIL, "memory_word_index_mismatch"
        return ObservationVerdict.PASS, "memory_word_index_verified"


class MemorySearchUpdatesProvider(_MemoryCheck):
    """Search updates: memory changes still waiting to become searchable."""

    provider_id = "memory.search-updates.provider"
    provider_version = "1"

    def _counts(self, inspection: MemoryInspection) -> dict[str, int]:
        return {"projection_backlog": inspection.projection_outbox_count}

    def _verdict(self, inspection: MemoryInspection) -> tuple[ObservationVerdict, str]:
        if inspection.projection_outbox_count:
            return ObservationVerdict.WARN, "memory_projection_pending"
        return ObservationVerdict.PASS, "memory_search_updates_current"


_ROUND_RECORDS = frozenset({
    "code_references.round_checked", "code_references.round_unfinished", "code_references.workspace_unjudged",
})


@dataclass(frozen=True, slots=True)
class RoundRecord:
    """One record the code reference checks left in the daemon's log, reduced to what Doctor judges."""

    at: float
    kind: str
    # A finished round: each workspace it judged, by id, with what it did with the names it observed.
    workspaces: Mapping[str, Mapping[str, int]] = field(default_factory=dict)
    unaccounted: int = 0
    # A workspace a round could not judge.
    workspace_id: str | None = None


def read_round_records(home: Path | str) -> tuple[RoundRecord, ...]:
    """The code reference checks' records in the daemon's log, oldest first: the current log and the one
    before it, which together hold days of them. A line that cannot be read is skipped; the event-schema
    check reports it."""
    from daecore.observability.event_log import DAEMON_EVENTS_FILENAME
    from daecore.observability.rotate import read_rotated_lines

    records = []
    for _path, _number, line in read_rotated_lines(Path(home) / DAEMON_EVENTS_FILENAME, max_rolls=1,
                                                   errors="replace"):
        if '"code_references.' not in line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if not isinstance(row, dict) or row.get("kind") not in _ROUND_RECORDS:
            continue
        at = parse_time(row.get("timestamp"))
        if at is None:
            continue
        workspaces = row.get("workspaces")
        records.append(RoundRecord(
            at.timestamp(), row["kind"],
            workspaces=workspaces if isinstance(workspaces, dict) else {},
            unaccounted=row["unaccounted"] if isinstance(row.get("unaccounted"), int) else 0,
            workspace_id=row.get("workspace_id") if isinstance(row.get("workspace_id"), str) else None,
        ))
    return tuple(sorted(records, key=lambda record: record.at))


def _running_seconds(stamps, since: float, until: float) -> float:
    """How long the daemon ran between ``since`` and ``until``, by the records its rounds left: a running
    daemon checks every interval, so the time between two records counts when they are at most one and a
    half intervals apart, and a longer gap means it was not running. Time after the last record does not
    count, nor does any time the log no longer holds."""
    total, previous = 0.0, None
    for stamp in stamps:
        if stamp > until:
            break
        if previous is not None and stamp - previous <= 1.5 * NAME_SCAN_INTERVAL:
            total += max(0.0, stamp - max(previous, since))
        previous = stamp
    return total


def judge_round_records(records, enabled: Mapping[str, str], now: float) -> tuple[str, dict[str, int], tuple]:
    """Doctor's reason, counts and named workspaces for the code reference checks.

    ``enabled`` maps each enabled workspace's id to the name an operator knows
    it by. Most severe first: a finished round in the last day left a name
    unaccounted for; three intervals of running passed without a finished
    round; a workspace has gone a day of running since a round last judged
    it, or since rounds first saw it; a workspace's every round of the last
    day, the daemon running throughout, was blocked by files being written.
    """
    stamps = [record.at for record in records]
    window = now - ABSENCE_SECONDS
    finished = [record for record in records if record.kind == "code_references.round_checked"]
    recent = [record for record in finished if record.at >= window]
    unaccounted = sum(record.unaccounted for record in recent)
    last_finished = finished[-1].at if finished else (stamps[0] if stamps else now)
    stalled = _running_seconds(stamps, last_finished, now) >= 3 * NAME_SCAN_INTERVAL
    whole_day = _running_seconds(stamps, window, now) >= ABSENCE_SECONDS - NAME_SCAN_INTERVAL
    unjudged, blocked = [], []
    for workspace_id, label in sorted(enabled.items(), key=lambda item: item[1]):
        judged = [record.at for record in finished if workspace_id in record.workspaces]
        seen = [record.at for record in records
                if workspace_id in record.workspaces or record.workspace_id == workspace_id]
        since = judged[-1] if judged else (seen[0] if seen else None)
        if since is not None and _running_seconds(stamps, since, now) >= ABSENCE_SECONDS:
            unjudged.append(label)
        rounds = [record.workspaces[workspace_id] for record in recent if workspace_id in record.workspaces]
        if whole_day and rounds and all(counts.get("unstable", 0) for counts in rounds):
            blocked.append(label)
    counts = {"rounds": len(recent), "unaccounted": unaccounted, "stalled": int(stalled),
              "unjudged_workspaces": len(unjudged), "blocked_workspaces": len(blocked)}
    if unaccounted:
        return "code_reference_round_unaccounted", counts, ()
    if stalled:
        return "code_reference_rounds_unfinished", counts, ()
    if unjudged:
        return "code_reference_workspace_unjudged", counts, tuple(unjudged)
    if blocked:
        return "code_reference_files_unstable", counts, tuple(blocked)
    return "code_reference_checks_current", counts, ()


def _enabled_workspaces() -> dict[str, str]:
    from daecore.workspace.registry import load_registry
    from daecore.workspace.scope import display_label

    registry = load_registry()
    return {entry.workspace_id: display_label(entry, registry) for entry in registry.workspaces if not entry.disabled}


class CodeReferenceChecksProvider:
    """Code reference checks: each finished round accounts for every name it observed, rounds finish,
    every enabled project is judged within a day of running, and files being written do not keep names
    from being judged for a day. It reads the daemon's log and the registry, never the store."""

    provider_id = "memory.code-references.provider"
    provider_version = "1"

    def __init__(self, home: Path | str, *, records: Callable[[], tuple[RoundRecord, ...]] | None = None,
                 workspaces: Callable[[], Mapping[str, str]] | None = None, clock=utc_now) -> None:
        self._home = Path(home)
        self._records = records or (lambda: read_round_records(self._home))
        self._workspaces = workspaces or _enabled_workspaces
        self._clock = clock

    def observe(self, health: HealthContract) -> ProviderResult:
        if health.provider_id != self.provider_id:
            raise ValueError("code reference provider received the wrong health contract")
        try:
            records, enabled = self._records(), self._workspaces()
        except (OSError, ValueError, TimeoutError, UnicodeError):
            return self._result(ObservationVerdict.WARN, "code_reference_records_unavailable",
                                {"unavailable_sources": 1})
        reason, counts, named = judge_round_records(records, enabled, self._clock().timestamp())
        verdict = ObservationVerdict.PASS if reason == "code_reference_checks_current" else ObservationVerdict.WARN
        return self._result(verdict, reason, counts, named)

    def _result(self, verdict: ObservationVerdict, reason: str, counts: Mapping[str, int],
                details: tuple[str, ...] = ()) -> ProviderResult:
        return ProviderResult(
            verdict,
            digest_evidence(self.provider_id, verdict, reason, counts),
            reason_code=reason,
            counts=counts,
            observed_at=self._clock(),
            # Which workspaces, for the reader; the counts are the health facts.
            details=tuple(row[:512] for row in details[:20] if row.isprintable()),
        )


__all__ = [
    "CodeReferenceChecksProvider",
    "MemoryInspection",
    "MemoryLifecycleProvider",
    "MemoryReading",
    "MemorySearchUpdatesProvider",
    "MemoryWordIndexProvider",
    "RoundRecord",
    "inspect_memory_connection",
    "inspect_memory_lifecycle",
    "inspect_memory_lifecycle_full",
    "judge_round_records",
    "read_round_records",
]
