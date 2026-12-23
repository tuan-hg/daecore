"""Check the canonical memory store's records and indexes."""
from __future__ import annotations

import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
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
from daecore.memory.code_references.check_record import CheckRecord, UnfinishedReason
from daecore.time_utils import utc_now


@dataclass(frozen=True, slots=True)
class MemoryInspection:
    present: bool
    record_count: int = 0
    search_update_backlog: int = 0
    consistency_faults: int = 0
    event_count: int = 0
    # The memories set aside because they could not be read.
    held_records: tuple[str, ...] = ()
    payload_faults: int = 0
    event_faults: int = 0
    projection_faults: int = 0
    hold_faults: int = 0
    correction_faults: int = 0
    retirement_drift: int = 0
    retirement_repairs: int = 0
    reference_index_faults: int = 0
    # Only rebuild-word-index --check holds the writer transaction needed to detect changes behind the index.
    word_index_faults: int = 0


def _missing_superseders(connection) -> int:
    from daecore.memory.canonical.query_projection import succession_join_sql

    return int(connection.execute(
        f'SELECT COUNT(*) FROM record_queries r LEFT JOIN record_queries successor ON {succession_join_sql("r", "successor")} '
        'WHERE r.superseded_by IS NOT NULL AND r.successor_unavailable=0 AND successor.id IS NULL',
    ).fetchone()[0])


def _search_update_backlog(connection: Any) -> int:
    """Memory changes and imported files still waiting to become searchable."""
    return int(connection.execute(
        'SELECT (SELECT COUNT(*) FROM projection_outbox) + (SELECT COUNT(*) FROM imported_file_publications)',
    ).fetchone()[0])


def inspect_memory_connection(
    connection: Any,
    *,
    record_count: int,
    search_update_backlog: int,
) -> MemoryInspection:
    """Validate the store's records, events and references on an already read-only connection."""
    from daecore.memory import _inspection
    from daecore.memory.canonical import word_index
    from daecore.memory.canonical.correction.integrity import inspect_corrections, repair_count

    records, undecoded, holds, raw_payloads, payload_faults = _inspection.read_records(connection)
    parsed_events, event_faults = _inspection.read_events(connection, raw_payloads)
    hold_faults = _inspection.hold_faults(holds, parsed_events, raw_payloads)
    projection_faults = _inspection.projection_faults(connection, records, holds, raw_payloads)
    retirement, date_drift, references = inspect_corrections(connection, records)
    correction_faults = len(retirement.conflicts | retirement.drift.keys() | date_drift)
    correction_faults += _inspection.citation_faults(records, parsed_events)
    reference_index_faults = _inspection.index_faults(connection, records, undecoded, parsed_events, references)
    reference_faults = _inspection.query_faults(connection) + _missing_superseders(connection) + reference_index_faults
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
        search_update_backlog=search_update_backlog,
        consistency_faults=total_faults,
        event_count=len(parsed_events),
        held_records=tuple(sorted(holds)),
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
    """Check logical references read-only. The full inspection separately verifies every row."""
    store = _store_path(home)
    if not file_probe.path_is_file(store):
        return MemoryInspection(present=False)

    from daecore.memory.canonical import word_index
    from daecore.memory.canonical.correction.integrity import repair_count
    from daecore.memory.canonical.store_schema import open_store_snapshot
    from daecore.security.key_material import derive_memory_key

    with open_store_snapshot(store, derive_memory_key(bytes(master_key)), prove_rows=False) as connection:
        missing_superseders = _missing_superseders(connection)
        return MemoryInspection(
            present=True,
            record_count=int(connection.execute('SELECT COUNT(*) FROM records').fetchone()[0]),
            search_update_backlog=_search_update_backlog(connection),
            consistency_faults=missing_superseders,
            held_records=tuple(str(row[0]) for row in connection.execute(
                'SELECT record_id FROM record_holds ORDER BY record_id')),
            retirement_repairs=repair_count(connection),
            word_index_faults=word_index.entry_faults(connection),
        )


def inspect_memory_lifecycle_full(home: Path, master_key: bytes) -> MemoryInspection:
    """Check all canonical memory records and their references while holding a read-only snapshot."""
    store = _store_path(home)
    if not file_probe.path_is_file(store):
        return MemoryInspection(present=False)

    from daecore.memory.canonical.store_schema import open_store_snapshot
    from daecore.security.key_material import derive_memory_key

    with open_store_snapshot(store, derive_memory_key(bytes(master_key))) as connection:
        return inspect_memory_connection(
            connection,
            record_count=int(connection.execute('SELECT COUNT(*) FROM records').fetchone()[0]),
            search_update_backlog=_search_update_backlog(connection),
        )


class _StoreInspection:
    """Share a successful read under the pre-read file identity so concurrent changes invalidate it."""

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
    """Cache separate quick and full inspections until the store changes."""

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
            details=self._details(inspection, reason),
        )

    def _counts(self, inspection: MemoryInspection) -> dict[str, int]:
        raise NotImplementedError

    def _details(self, inspection: MemoryInspection, reason: str) -> tuple[str, ...]:
        return ()

    def _measures(self, inspection: MemoryInspection) -> dict[str, int]:
        return {"records": inspection.record_count}

    def _verdict(self, inspection: MemoryInspection) -> tuple[ObservationVerdict, str]:
        raise NotImplementedError

    def _require_health(self, health: HealthContract) -> None:
        if health.provider_id != self.provider_id:
            raise ValueError("memory provider received the wrong health contract")


class MemoryLifecycleProvider(_MemoryCheck):
    """Memory links: each record can be read and agrees with its events and corrections, and every reference resolves."""

    provider_id = "memory.lifecycle.provider"
    # 10: an unreadable memory stays reported after a read has set it aside.
    provider_version = "10"

    def _counts(self, inspection: MemoryInspection) -> dict[str, int]:
        return {
            "correction_faults": inspection.correction_faults,
            "retirement_drift": inspection.retirement_drift,
            "consistency_faults": inspection.consistency_faults,
            "event_faults": inspection.event_faults,
            "hold_faults": inspection.hold_faults,
            "holds": len(inspection.held_records),
            "payload_faults": inspection.payload_faults,
            "projection_faults": inspection.projection_faults,
        }

    def _measures(self, inspection: MemoryInspection) -> dict[str, int]:
        return {"events": inspection.event_count, "records": inspection.record_count,
                "retirement_repairs": inspection.retirement_repairs}

    def _verdict(self, inspection: MemoryInspection) -> tuple[ObservationVerdict, str]:
        if inspection.consistency_faults:
            return ObservationVerdict.FAIL, "memory_consistency_failed"
        if inspection.held_records:
            return ObservationVerdict.WARN, "memory_record_unreadable"
        return ObservationVerdict.PASS, "memory_lifecycle_verified"

    def _details(self, inspection: MemoryInspection, reason: str) -> tuple[str, ...]:
        return inspection.held_records[:20] if reason == "memory_record_unreadable" else ()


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
        return {"projection_backlog": inspection.search_update_backlog}

    def _verdict(self, inspection: MemoryInspection) -> tuple[ObservationVerdict, str]:
        if inspection.search_update_backlog:
            return ObservationVerdict.WARN, "memory_projection_pending"
        return ObservationVerdict.PASS, "memory_search_updates_current"


_ROUND_ENDS = frozenset({CheckRecord.FINISHED, CheckRecord.UNFINISHED})
# Doctor counts checks, never time: the log's timestamps cannot say how long the daemon ran, since it can
# sleep, restart or have its clock changed between two lines. In ordinary operation a check finishes hourly,
# and once more each time the daemon starts, so the last 24 finished checks span about a day of running;
# retries or delays between them can stretch that. One that does not finish is tried again five minutes after
# it began, or sooner when the daemon starts, so 36 in a row is about three hours of checks failing to finish.
_RECENT_CHECKS = 24
_UNFINISHED_IN_A_ROW = 36
# Before any check has ended, nothing is wrong yet, and Doctor says so rather than calling the checks current.
_CHECKS_PASS = frozenset({"code_reference_checks_current", "code_reference_checks_not_recorded"})
# How an unfinished check ended, for the reader of a stall.
_UNFINISHED = {
    UnfinishedReason.CANCELLED: "The latest check was cancelled, as a stop, an update or an index rebuild does.",
    UnfinishedReason.FAILED: "The latest check failed with an error; the daemon log names it.",
    UnfinishedReason.INDEX_UNAVAILABLE: "The latest check could not open the search index.",
    UnfinishedReason.MUST_RUN_AGAIN: (
        "The latest check could not save its results, because projects, settings or the index changed while it "
        "ran or the memory store was busy, so it must run again."
    ),
    UnfinishedReason.UNACCOUNTED: (
        "The latest check's results did not match the names it set out to check, so it published nothing and "
        "the previous results still show."
    ),
}


def read_round_records(home: Path | str) -> tuple[CheckRecord, ...]:
    """Every check that ended in the daemon's retained log, in the order the daemon wrote them: oldest
    generation first, then line by line. Each check leaves one record that holds everything Doctor counts,
    so only possible check records need parsing. The event-schema check reports invalid JSON. A
    check's record of a shape the check cannot write is an error."""
    from daecore.observability.event_log import DAEMON_EVENTS_FILENAME
    from daecore.observability.rotate import decode_line, log_snapshot

    base = Path(home) / DAEMON_EVENTS_FILENAME
    records = []
    with log_snapshot(base) as snapshot:
        for _, _, line in snapshot.lines(errors="replace"):
            if '"code_references.round_' not in line:
                continue
            try:
                row = decode_line(line)
            except ValueError:
                continue
            kind = row.get("kind") if isinstance(row, dict) else None
            if isinstance(kind, str) and kind in _ROUND_ENDS:
                records.append(CheckRecord.parse(kind, row))
    return tuple(records)


def _since_enabled(finished, workspace_id: str) -> tuple[int, bool]:
    """One workspace since it was last enabled: how many finished checks in a row, up to the latest, could not
    check it, and whether the latest check naming it counted a name a file being written blocked through 24
    published checks in a row there. A finished check names every enabled workspace, checked or not, so one
    that names it neither way ran while it was disabled or removed, and both start again after it; a record from
    before release 2 counts no blocked names."""
    unchecked, stuck = 0, False
    for record in finished:
        if workspace_id not in record.workspaces and workspace_id not in record.unchecked:
            unchecked, stuck = 0, False
            continue
        unchecked = unchecked + 1 if workspace_id in record.unchecked else 0
        stuck = bool(record.stuck.get(workspace_id))
    return unchecked, stuck


def summarize_round_records(records, enabled: Mapping[str, str]) -> tuple[str, dict[str, int], tuple[str, ...]]:
    """Doctor's reason, counts and details for the code reference checks, from their records in the order
    they were written.

    ``enabled`` maps each enabled workspace's id to the name an operator knows it by. Most severe first: one
    of the last ``_RECENT_CHECKS`` checks did not account for the names it set out to check; the last
    ``_UNFINISHED_IN_A_ROW`` checks did not finish; that many finished checks in a row could not check a
    workspace; the latest check naming a workspace counted a name a file being written blocked through that
    many published checks in a row. The counts hold every condition, and a stall's latest reason shows even
    under a more severe one, since checks that keep failing never finish one that could clear it.
    """
    if not records:
        return "code_reference_checks_not_recorded", {}, ()
    finished = [record for record in records if record.finished]
    recent = finished[-_RECENT_CHECKS:]
    miscounted = sum(1 for record in records[-_RECENT_CHECKS:] if record.miscounted)
    unfinished = next((index for index, record in enumerate(reversed(records)) if record.finished), len(records))
    unchecked, blocked = [], []
    for workspace_id, label in sorted(enabled.items(), key=lambda item: item[1]):
        skipped, stuck = _since_enabled(finished, workspace_id)
        # Both can hold at once: a project whose name stayed blocked may since have gone unread.
        if skipped >= _RECENT_CHECKS:
            unchecked.append(label)
        if stuck:
            blocked.append(label)
    counts = {"finished_checks": len(recent), "miscounted_checks": miscounted, "unfinished_checks": unfinished,
              "unchecked_workspaces": len(unchecked), "blocked_workspaces": len(blocked)}
    stall = (_UNFINISHED[records[-1].reason],) if unfinished >= _UNFINISHED_IN_A_ROW else ()
    if miscounted:
        return "code_reference_round_unaccounted", counts, stall
    if stall:
        return "code_reference_rounds_unfinished", counts, stall
    if unchecked:
        return "code_reference_workspace_unchecked", counts, tuple(unchecked)
    if blocked:
        return "code_reference_files_unstable", counts, tuple(blocked)
    return "code_reference_checks_current", counts, ()


_LOG_UNREADABLE = (
    "The daemon log could not be read, or holds a check record of a shape this version does not write, as after "
    "returning to an older version; such a record stops counting once the log rotates it out."
)
_REGISTRY_UNREADABLE = "The project list (workspaces.toml) could not be read."


def _enabled_workspaces(home: Path) -> dict[str, str]:
    from daecore.workspace.registry import load_registry
    from daecore.workspace.scope import display_label

    registry = load_registry(home)
    return {entry.workspace_id: display_label(entry, registry) for entry in registry.workspaces if not entry.disabled}


class CodeReferenceChecksProvider:
    """Code reference checks: each check's results match the names it set out to check, checks finish, every
    enabled project is checked, and files being written do not leave names inconclusive check after
    check. It reads the checks' records in the daemon's log and the registry, never the store."""

    provider_id = "memory.code-references.provider"
    provider_version = "1"

    def __init__(self, home: Path | str, *, records: Callable[[], tuple[CheckRecord, ...]] | None = None,
                 workspaces: Callable[[], Mapping[str, str]] | None = None, clock=utc_now) -> None:
        self._home = Path(home)
        self._records = records or (lambda: read_round_records(self._home))
        # The registry of the home Doctor examines, as its log is.
        self._workspaces = workspaces or (lambda: _enabled_workspaces(self._home))
        self._clock = clock

    def observe(self, health: HealthContract) -> ProviderResult:
        if health.provider_id != self.provider_id:
            raise ValueError("code reference provider received the wrong health contract")
        # Each source says which one failed, since the remedy differs.
        try:
            records = self._records()
        except (OSError, ValueError, TimeoutError, UnicodeError):
            return self._result(ObservationVerdict.WARN, "code_reference_records_unavailable",
                                {"unavailable_sources": 1}, (_LOG_UNREADABLE,))
        try:
            enabled = self._workspaces()
        except (OSError, ValueError, TimeoutError, UnicodeError):
            return self._result(ObservationVerdict.WARN, "code_reference_records_unavailable",
                                {"unavailable_sources": 1}, (_REGISTRY_UNREADABLE,))
        reason, counts, details = summarize_round_records(records, enabled)
        verdict = ObservationVerdict.PASS if reason in _CHECKS_PASS else ObservationVerdict.WARN
        return self._result(verdict, reason, counts, details)

    def _result(self, verdict: ObservationVerdict, reason: str, counts: Mapping[str, int],
                details: tuple[str, ...] = ()) -> ProviderResult:
        return ProviderResult(
            verdict,
            digest_evidence(self.provider_id, verdict, reason, counts),
            reason_code=reason,
            counts=counts,
            observed_at=self._clock(),
            # Which workspaces, or how the latest check ended, for the reader; the counts are the health facts.
            details=tuple(row[:512] for row in details[:20] if row and row.isprintable()),
        )


__all__ = [
    "CodeReferenceChecksProvider",
    "MemoryInspection",
    "MemoryLifecycleProvider",
    "MemoryReading",
    "MemorySearchUpdatesProvider",
    "MemoryWordIndexProvider",
    "inspect_memory_connection",
    "inspect_memory_lifecycle",
    "inspect_memory_lifecycle_full",
    "summarize_round_records",
    "read_round_records",
]
