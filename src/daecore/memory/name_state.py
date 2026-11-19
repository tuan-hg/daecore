"""Assertion identity and conservative name absence, without storage or I/O."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, replace
from typing import Literal

from daecore.memory.records.continuity_provenance import is_native_absorption
from daecore.memory.records.contracts import (
    ASSERTION_EVENT_TYPES,
    MemoryEventType,
    latest_arrival_index,
)
from daecore.memory.records.origin_rights import recorded_time
from daecore.memory.records.schema import parse_time
from daecore.name_coverage import NameCoverage
from daecore.named_references import NamedReference, extract_names
from daecore.read_vocabulary import NAME_MATCHES

ABSENCE_SECONDS = 24 * 60 * 60
FileNameMatch = Literal[NAME_MATCHES]
ASSERTION_BASIS_EVENT_TYPES = ASSERTION_EVENT_TYPES | {
    MemoryEventType.ARRIVED, MemoryEventType.CORRECTION_REVERTED, MemoryEventType.HOLD_RELEASED,
}
# One transaction's share of a round, in rows written. Every writer in the
# installation waits on the store lease, so a round stays short enough that a
# waiting write never gives up, however many workspaces saw a name or names one
# record holds.
ROUND_BATCH_ROWS = 1024
# Rereading a record to confirm it still says what the round saw costs about
# this many rows, which is most of a batch of short memories.
ROUND_RECORD_ROWS = 16
# Longer than a waiting writer's lease poll, so it finds the lease free.
ROUND_BATCH_PAUSE_SECONDS = 0.06


@dataclass(frozen=True, slots=True)
class AssertionBasis:
    identity: str
    asserted_at: float
    recheck_after: float
    content_digest: str


def _authored_assertion(event) -> bool:
    if event.event_type not in ASSERTION_EVENT_TYPES or is_native_absorption(event):
        return False
    # These retained events initialized lifecycle deadlines during conversion;
    # they did not resave or endorse the memory's text. Keep the event intact
    # for its other consumers, but do not move the name-presence start date.
    return not (event.event_type is MemoryEventType.REAFFIRMED
                and event.reason == 'memory-core.v6: active at lifecycle cutover'
                and event.metadata == {'migration_id': 'memory-core.v6'})


def assertion_basis(record, events, undone) -> AssertionBasis:
    """Bind text to its current authored assertion, preserving an undone one.

    Authored assertions survive transfer. Arrival changes the local binding
    and requires a fresh local check; it does not replace the author's date.
    A note, label or mechanical copy contributes no new assertion.
    """
    written, _basis = recorded_time(record.origin, record.created_at, record.metadata)
    asserted_at = parse_time(written).timestamp()
    arrival = latest_arrival_index(events)
    local = events[arrival + 1:] if arrival is not None else events
    cancelled = undone.assertions(events)
    assertions = [event for event in events if _authored_assertion(event)
                  and event.event_id not in cancelled]
    anchor = assertions[-1] if assertions else None
    if anchor is not None:
        asserted_at = anchor.created_at.timestamp()
    recheck_after = max([asserted_at, *(
        event.created_at.timestamp() for event in local
        if event.event_type in {MemoryEventType.CORRECTION_REVERTED, MemoryEventType.HOLD_RELEASED}
    )])
    if arrival is not None:
        recheck_after = max(recheck_after, events[arrival].created_at.timestamp())
    digest = hashlib.sha256(record.content.encode('utf-8')).hexdigest()
    identity = hashlib.sha256(json.dumps((record.incarnation_id, digest, written,
                                          events[arrival].event_id if arrival is not None else None,
                                          anchor.event_id if anchor is not None else None),
                                         separators=(',', ':')).encode()).hexdigest()
    return AssertionBasis(identity, asserted_at, recheck_after, digest)


@dataclass(frozen=True, slots=True)
class NameTarget:
    record_id: str
    incarnation_id: str
    assertion_id: str
    asserted_at: float
    content_digest: str
    reference: NamedReference
    key: str = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, 'key', hashlib.sha256(json.dumps(
            (self.reference.value, sorted(self.reference.kinds)),
            ensure_ascii=False, separators=(',', ':')).encode()).hexdigest())


def tracks_code_references(record) -> bool:
    """Whether Daecore checks the code names this memory mentions: owned memories only.

    An imported memory belongs to the agent that wrote it, which keeps it up to
    date, so it has no tracked names, counts, flags or file matches.
    """
    return record.is_owned


def current_targets(record, basis) -> tuple[NameTarget, ...]:
    return tuple(NameTarget(record.id, record.incarnation_id, basis.identity, basis.asserted_at,
                            basis.content_digest, reference) for reference in extract_names(record.content))


def read_assertion_targets(record, basis, stored):
    """Reuse names bound to the current assertion; extract only when none were saved."""
    return stored.get((record.id, basis.identity)) or current_targets(record, basis)


@dataclass(frozen=True, slots=True)
class NameObservation:
    workspace_id: str
    scan_id: str
    boot_id: str
    started_at: float
    finished_at: float
    coverage_hash: str | None
    present: bool | None
    witness_path: str | None = None
    git_witness: str | None = None
    moved_to: str | None = None
    provenance: str = 'scan'
    coverage: NameCoverage | None = None
    file_paths: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class FinishedNameScan:
    """A validated workspace scan whose reconciliation reached its end."""
    workspace_id: str
    scan_id: str
    finished_at: float


@dataclass(frozen=True, slots=True)
class NameObservationMarker:
    """A workspace's paging revision and last completely reconciled scan."""
    revision: int | None = None
    scan_id: str | None = None
    finished_at: float | None = None


@dataclass(frozen=True, slots=True)
class FileObservation:
    """The finished name check used by file presence, independent of warning coverage."""
    state: str
    finished_at: float
    scan_id: str
    witness_path: str | None


@dataclass(frozen=True, slots=True)
class NameHistory:
    workspace_id: str
    state: str
    coverage_hash: str | None
    first_seen: float | None
    last_seen: float | None
    missing_since: float | None
    checked_start: float
    checked_finish: float
    scan_id: str
    boot_id: str
    witness_path: str | None = None
    git_witness: str | None = None
    moved_to: str | None = None
    first_seen_basis: str | None = None
    missing_basis: str | None = None
    checked_basis: str = 'scan'
    checked_coverage_hash: str | None = None
    coverage: NameCoverage | None = None


@dataclass(frozen=True, slots=True)
class NameCapture:
    targets: tuple[NameTarget, ...]
    histories: dict[tuple[str, str, str], dict[str, NameHistory]]
    erasure_generation: int
    history_revision: int
    # Record, assertion and name of every target the extraction rules found. An
    # assertion binds a record's instance and text, so while it stands this
    # answer stands too, and committing need not extract names again.
    extracted: frozenset[tuple[str, str, str]]
    file_counts: dict[tuple[str, str, str, str], int] = field(default_factory=dict)


def _round_units(targets, observations, file_counts):
    """What one transaction must keep together, with its cost in rows.

    A record stays whole, because a read trusts the names stored for it. One too
    long for any transaction splits by name instead, so each workspace's evidence
    for a name still lands together; if the round stops partway, reads of that
    record see only the names reached until the next round finishes it.
    """
    records: dict[str, list[NameTarget]] = {}
    for target in targets:
        records.setdefault(target.record_id, []).append(target)
    for names in records.values():
        costs = [max(1, sum(1 + len(observation.file_paths)
                           + file_counts.get((name.record_id, name.assertion_id, name.key, observation.workspace_id), 0)
                           for observation in observations.get(name, ()))) for name in names]
        whole = sum(costs) + ROUND_RECORD_ROWS
        if whole <= ROUND_BATCH_ROWS:
            yield names, whole
        else:
            yield from zip(([name] for name in names), costs, strict=True)


def round_batches(targets, observations, *, file_counts=None) -> tuple[tuple[NameTarget, ...], ...]:
    """Split a round for short transactions by what each one reads and writes."""
    batches, batch, rows = [], [], 0
    for names, cost in _round_units(targets, observations, file_counts or {}):
        if batch and rows + cost > ROUND_BATCH_ROWS:
            batches.append(tuple(batch))
            batch, rows = [], 0
        batch.extend(names)
        rows += cost
    if batch:
        batches.append(tuple(batch))
    return tuple(batches)


def advance_history(previous: NameHistory | None, observation: NameObservation, *, asserted_at: float,
                    reference: NamedReference | None = None) -> NameHistory | None:
    """This observation's row, or None when it reaches no judgment and the earlier row stands.

    An observation judges a name present, or absent under coverage comparable
    with the row's anchor. One that can do neither (a workspace that could not
    be scanned, a narrower scope, a scan older than the row) changes nothing:
    the row stays bound to the scan that last judged it, which readers already
    treat as unresolved, and the absence interval resumes from its own date
    when a later scan finds the name still missing.
    """
    first = None if previous is None else previous.first_seen
    last = None if previous is None else previous.last_seen
    coverage = None if previous is None else previous.coverage_hash
    description = None if previous is None else previous.coverage
    path = None if previous is None else previous.witness_path
    witness = None if previous is None else previous.git_witness
    first_basis = None if previous is None else previous.first_seen_basis
    missing, moved = None, None
    missing_basis = None
    # Retrying one finished scan is the same evidence. Its start naturally
    # precedes its own last-seen finish; that does not make it an older scan.
    same_scan = (previous is not None and previous.scan_id == observation.scan_id
                 and previous.boot_id == observation.boot_id
                 and previous.checked_start == observation.started_at
                 and previous.checked_finish == observation.finished_at
                 and previous.checked_coverage_hash == observation.coverage_hash)
    known = (observation.present is not None and observation.coverage_hash is not None
             and observation.started_at > asserted_at and observation.finished_at >= observation.started_at
             and (previous is None or observation.started_at >= previous.checked_start)
             and (last is None or observation.started_at >= last or same_scan))
    if not known:
        return None
    if observation.present:
        state, coverage = 'present', observation.coverage_hash
        description = observation.coverage
        first_basis = observation.provenance if first is None else first_basis
        first = observation.started_at if first is None else first
        last = observation.finished_at
        path, witness = observation.witness_path, observation.git_witness
    else:
        # An initial complete scan can establish an absence baseline even in
        # a workspace that never held this name. A narrower later scope judges
        # nothing until that scope returns or this workspace sees the name again.
        wider = (coverage is None or coverage == observation.coverage_hash
                 or (description is not None and observation.coverage is not None
                     and observation.coverage.covers(description)))
        if not wider and not (description is not None and observation.coverage is not None
                              and observation.coverage.observes(description, reference)):
            return None
        if wider:
            coverage, description = observation.coverage_hash, observation.coverage
        # Conditional coverage is evidence about today's hidden entries.
        # Keep the earlier scope so future hidden files must pass it too.
        state = 'absent'
        missing = (previous.missing_since if previous is not None and previous.state == 'absent'
                   and previous.missing_since is not None else observation.finished_at)
        missing_basis = (previous.missing_basis if previous is not None and previous.missing_since == missing
                         else observation.provenance)
        moved = observation.moved_to
    return NameHistory(observation.workspace_id, state, coverage, first, last, missing,
                       observation.started_at, observation.finished_at, observation.scan_id,
                       observation.boot_id, path, witness, moved, first_basis, missing_basis,
                       observation.provenance, observation.coverage_hash, description)


def advance_round(previous: dict[str, NameHistory], observations, *, asserted_at: float,
                  reference: NamedReference | None = None) -> dict[str, NameHistory]:
    """The rows this round judged; presence in any of them ends the installation-wide missing interval."""
    updated = {item.workspace_id: history for item in observations
               if (history := advance_history(previous.get(item.workspace_id), item, asserted_at=asserted_at,
                                              reference=reference)) is not None}
    if any(item.state == 'present' for item in updated.values()):
        updated = {key: replace(item, missing_since=None, missing_basis=None, moved_to=None) for key, item in updated.items()}
    return updated


def countdown_start(absent, history) -> float:
    """When a missing name's day began: the latest absence start among the
    ``absent`` rows, never before its latest sighting anywhere in ``history``."""
    return max([row.missing_since for row in absent] + [row.last_seen for row in history if row.last_seen is not None])


def missing_workspaces(history, *, workspace_ids, boot_id: str | None, recheck_after: float):
    """A flag needs all current workspaces known absent for at least 24 hours.

    The day counts from the latest absence start, and never from before the
    latest sighting in any workspace ``history`` holds, registered now or not:
    an interval a workspace kept through a check that could not judge it
    cannot outlast a sighting elsewhere.
    """
    ids = frozenset(workspace_ids)
    if not ids or not boot_id:
        return ()
    history = tuple(history)
    rows = {row.workspace_id: row for row in history if row.workspace_id in ids}
    if set(rows) != ids or any(row.state != 'absent' or row.missing_since is None
                               or row.boot_id != boot_id or row.checked_start <= recheck_after for row in rows.values()):
        return ()
    since = countdown_start(rows.values(), history)
    confirmed = min(row.checked_start for row in rows.values())
    if confirmed - since < ABSENCE_SECONDS:
        return ()
    return tuple(sorted((row for row in rows.values() if row.first_seen is not None), key=lambda row: row.workspace_id))


@dataclass(frozen=True, slots=True)
class NameReview:
    """A reader's acknowledgment that one disappearance leaves a memory valid.

    ``last_seen`` names the disappearance: the name's latest sighting before it
    went missing, in any workspace that held it. Only seeing the name again
    moves it, so a later disappearance is new, while a failed or narrower
    check, or a workspace added or removed, leaves it alone.
    """

    last_seen: float
    reason: str
    reviewed_at: float
    client: str | None
    model: str | None


__all__ = ['ABSENCE_SECONDS', 'ROUND_BATCH_PAUSE_SECONDS', 'ROUND_BATCH_ROWS', 'ROUND_RECORD_ROWS', 'AssertionBasis', 'FileNameMatch',
           'assertion_basis', 'NameTarget', 'current_targets', 'read_assertion_targets', 'round_batches',
           'NameObservation', 'NameHistory', 'NameReview', 'NameCapture', 'FinishedNameScan', 'NameObservationMarker', 'FileObservation',
           'advance_history', 'advance_round', 'countdown_start', 'missing_workspaces']
