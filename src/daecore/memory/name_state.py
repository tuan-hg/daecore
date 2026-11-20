"""Assertion identity and conservative name absence, without storage or I/O."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field, replace
from pathlib import PurePosixPath
from typing import Literal

from daecore.file_read import lexical_path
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
# How often the daemon checks every workspace for the names memories mention.
NAME_SCAN_INTERVAL = 3600.0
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
    if event.event_type not in ASSERTION_EVENT_TYPES or is_native_absorption(event) or event.is_duplicate_arrival:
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


_ABSOLUTE = re.compile(r'/|[A-Za-z]:/')


def root_parts(root_paths) -> tuple[tuple[str, ...], ...]:
    """Enabled projects' roots as path parts, spelled the way checks spell the files under them."""
    return tuple(PurePosixPath(lexical_path(path).as_posix()).parts for path in root_paths)


def outside_every_root(reference: NamedReference, roots) -> bool:
    """Whether no check could find ``reference``: a home path, a path holding ``..``, or an absolute path no
    enabled project's root holds.

    A check places each file under its project's registered root and matches a
    path's parts exactly, never expanding ``~`` or resolving ``..``. Such a path
    is set aside: kept, with any history it has, but neither checked nor counted
    while no check could find it. ``roots`` comes from ``root_parts``.
    """
    if 'path' not in reference.kinds:
        return False
    parts = PurePosixPath(reference.value).parts
    if parts[:1] == ('~',) or '..' in parts:
        return True
    if not _ABSOLUTE.match(reference.value):
        return False
    return not any(parts[:len(root)] == root for root in roots)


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
    # Record, assertion and name of every target already stored.
    stored: frozenset[tuple[str, str, str]]
    file_counts: dict[tuple[str, str, str, str], int] = field(default_factory=dict)

    def to_write(self, observations) -> tuple[NameTarget, ...]:
        """The targets a round has work for: those a check concluded about, those not stored yet, and stored ones
        the extraction rules no longer find. A stored name that is still found and no check concluded about, such as a
        path outside every enabled project, has nothing to write."""
        return tuple(target for target in self.targets
                     if observations.get(target) or (key := (target.record_id, target.assertion_id, target.key))
                     not in self.stored or key not in self.extracted)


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


# How one round's check of one workspace treated one name: it concluded whether the name is there, or why the
# row stands as it was.
CONCLUDED = 'concluded'
UNSTABLE = 'unstable'  # a file being written during the scan could hold the name
HELD_BACK = 'held_back'  # present before, missing now, under a scope that changed in a way that could hide it
AWAITING = 'awaiting'  # the scan started before the memory's text was asserted
UNCHECKED = 'unchecked'  # the observation carries no result, or comes from a scan older than the row
# Why a round wrote nothing for a name it observed, the memory having moved on while it ran.
CHANGED = 'changed'  # the memory's instance or text changed
ERASED = 'erased'  # the memory was erased
RETIRED = 'retired'  # the extraction rules no longer find the name
# Every way a finished round accounts for a name it observed in a workspace it checked. A complete
# scan always carries a result, so a name left unchecked is not accounted for.
ACCOUNTED = (CONCLUDED, UNSTABLE, HELD_BACK, AWAITING, CHANGED, ERASED, RETIRED)


@dataclass
class RoundTally:
    """What one round did with each name it observed, by workspace and reason. A workspace's names are
    accounted for when its reasons add up to the names the round observed there."""

    counts: dict[str, dict[str, int]] = field(default_factory=dict)

    def observed(self, workspace_id: str, names: int) -> None:
        self._counts(workspace_id)['eligible'] += names

    def add(self, workspace_id: str, reason: str) -> None:
        self._counts(workspace_id)[reason] += 1

    def unaccounted(self) -> int:
        """The net count discrepancy: in each workspace, how far the reasons given fall short of or exceed
        the names the round observed there. A name counted twice and another left out cancel."""
        return sum(abs(counts['eligible'] - sum(counts[reason] for reason in ACCOUNTED))
                   for counts in self.counts.values())

    def summary(self) -> dict[str, dict[str, int]]:
        """The tally as the round's record shows it: each workspace's observed names and nonzero reasons."""
        return {workspace_id: {'eligible': counts['eligible'],
                               **{reason: counts[reason] for reason in (*ACCOUNTED, UNCHECKED) if counts[reason]}}
                for workspace_id, counts in sorted(self.counts.items())}

    def _counts(self, workspace_id: str) -> dict[str, int]:
        counts = self.counts.get(workspace_id)
        if counts is None:
            # Observing a workspace with no names still enters it: the round checked it.
            counts = self.counts[workspace_id] = dict.fromkeys(('eligible', *ACCOUNTED, UNCHECKED), 0)
        return counts


def _comparable(previous: NameHistory, observation: NameObservation, reference: NamedReference) -> bool:
    """Whether this check sees, for ``reference``, what the last check that concluded about the row saw.

    Equal scopes need no description; a scope without one proves nothing.
    """
    if previous.coverage_hash is not None and previous.coverage_hash == observation.coverage_hash:
        return True
    return (previous.coverage is not None and observation.coverage is not None
            and observation.coverage.comparable(previous.coverage, reference))


def advance_history(previous: NameHistory | None, observation: NameObservation, *, asserted_at: float,
                    reference: NamedReference) -> tuple[NameHistory | None, str]:
    """This observation's row, or None when the earlier row stands, and what the check did.

    A finished check concludes about every name it can. Found, a name is present.
    Missing, it is absent under the current scope; a name already missing keeps
    the date it went missing whatever changed in what the check can see, and a
    workspace that never held it only confirms the absence. Two cases wait: a
    file being written could hold the name (``UNSTABLE``), or a name present at
    the row's last check is missing under a scope that changed in a way that
    could hide it (``HELD_BACK``), until a check can compare again or sees it.
    """
    first = None if previous is None else previous.first_seen
    last = None if previous is None else previous.last_seen
    path = None if previous is None else previous.witness_path
    witness = None if previous is None else previous.git_witness
    first_basis = None if previous is None else previous.first_seen_basis
    coverage, description = observation.coverage_hash, observation.coverage
    missing, moved, missing_basis = None, None, None
    # Retrying one finished scan is the same evidence. Its start naturally
    # precedes its own last-seen finish; that does not make it an older scan.
    same_scan = (previous is not None and previous.scan_id == observation.scan_id
                 and previous.boot_id == observation.boot_id
                 and previous.checked_start == observation.started_at
                 and previous.checked_finish == observation.finished_at
                 and previous.checked_coverage_hash == observation.coverage_hash)
    if not (observation.present is not None and observation.coverage_hash is not None
            and observation.finished_at >= observation.started_at
            and (previous is None or observation.started_at >= previous.checked_start)
            and (last is None or observation.started_at >= last or same_scan)):
        return None, UNCHECKED
    if observation.started_at <= asserted_at:
        return None, AWAITING
    if observation.present:
        state = 'present'
        first_basis = observation.provenance if first is None else first_basis
        first = observation.started_at if first is None else first
        last = observation.finished_at
        path, witness = observation.witness_path, observation.git_witness
    else:
        earlier = None if previous is None else previous.coverage
        if observation.coverage is not None and observation.coverage.unstable_could_hold(earlier, reference):
            return None, UNSTABLE
        # A row a retired failure path marked unknown after a sighting never saw the name go either.
        if previous is not None and (previous.state == 'present'
                                     or previous.state == 'unknown' and previous.last_seen is not None):
            if not _comparable(previous, observation, reference):
                return None, HELD_BACK
            missing = observation.finished_at
        else:
            missing = (previous.missing_since if previous is not None and previous.state == 'absent'
                       and previous.missing_since is not None else observation.finished_at)
        state = 'absent'
        missing_basis = (previous.missing_basis if previous is not None and previous.missing_since == missing
                         else observation.provenance)
        moved = observation.moved_to
    return NameHistory(observation.workspace_id, state, coverage, first, last, missing,
                       observation.started_at, observation.finished_at, observation.scan_id,
                       observation.boot_id, path, witness, moved, first_basis, missing_basis,
                       observation.provenance, observation.coverage_hash, description), CONCLUDED


def advance_round(previous: dict[str, NameHistory], observations, *, asserted_at: float,
                  reference: NamedReference) -> tuple[dict[str, NameHistory], dict[str, str]]:
    """The rows this round concluded about, and what it did in each workspace.

    Each workspace is checked on its own; then a presence in any of them ends
    the missing interval of every row the round concluded about. A row it could
    not conclude about keeps its interval, which the latest sighting outdates
    (``countdown_start``).
    """
    updated, outcomes = {}, {}
    for item in observations:
        row, outcomes[item.workspace_id] = advance_history(previous.get(item.workspace_id), item,
                                                           asserted_at=asserted_at, reference=reference)
        if row is not None:
            updated[item.workspace_id] = row
    if any(row.state == 'present' for row in updated.values()):
        updated = {key: replace(row, missing_since=None, missing_basis=None, moved_to=None) for key, row in updated.items()}
    return updated, outcomes


def countdown_start(history) -> float:
    """When a missing name's day began: the latest missing-since among the workspaces that held it,
    never before its latest sighting in any of them. Removed and disabled workspaces' rows count too;
    a workspace that never held the name only confirms its absence."""
    return max([row.missing_since for row in history if row.first_seen is not None and row.missing_since is not None]
               + [row.last_seen for row in history if row.last_seen is not None])


def unobserved_loss(history, workspace_ids) -> bool:
    """Whether the name was last seen in a workspace no longer among ``workspace_ids`` that still held it.

    No running check saw it go, so removing or disabling the project where it
    was last present creates no disappearance: the name is not tracked.
    """
    seen = [row for row in history if row.last_seen is not None]
    if not seen:
        return False
    latest = max(row.last_seen for row in seen)
    # Workspaces that saw it at the same moment count together, whatever order their rows come in.
    return any(row.last_seen == latest and row.workspace_id not in workspace_ids and row.state == 'present'
               for row in seen)


def missing_workspaces(history, *, workspace_ids, boot_id: str | None, recheck_after: float):
    """A flag needs every current workspace known absent, one of them a workspace that held the name,
    since at least 24 hours after its disappearance (``countdown_start``)."""
    ids = frozenset(workspace_ids)
    if not ids or not boot_id:
        return ()
    history = tuple(history)
    rows = {row.workspace_id: row for row in history if row.workspace_id in ids}
    if set(rows) != ids or any(row.state != 'absent' or row.boot_id != boot_id or row.checked_start <= recheck_after
                               for row in rows.values()):
        return ()
    held = tuple(sorted((row for row in rows.values() if row.first_seen is not None), key=lambda row: row.workspace_id))
    if not held or unobserved_loss(history, ids):
        return ()
    if min(row.checked_start for row in rows.values()) - countdown_start(history) < ABSENCE_SECONDS:
        return ()
    return held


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
