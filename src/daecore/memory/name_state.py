"""Assertion identity and conservative name absence, without storage or I/O."""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from enum import StrEnum
from pathlib import PurePosixPath
from typing import ClassVar, Literal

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
            counts = self.counts[workspace_id] = dict.fromkeys(TALLY_KEYS, 0)
        return counts


# The counts a round's record gives for each workspace it checked: the names it observed, then each way it
# treated them.
TALLY_KEYS = ('eligible', *ACCOUNTED, UNCHECKED)


class UncheckedReason(StrEnum):
    """Why a round could not check an enabled workspace."""

    REGISTRY_CHANGED = 'registry_changed'
    WORKSPACE_UNAVAILABLE = 'workspace_unavailable'
    NOT_SCANNED = 'not_scanned'
    SCAN_INCOMPLETE = 'scan_incomplete'
    SCAN_FROM_EARLIER_START = 'scan_from_earlier_start'
    POLICY_CHANGED = 'policy_changed'
    ROOT_CHANGED = 'root_changed'
    SCAN_REPLACED = 'scan_replaced'
    INVENTORY_UNREADABLE = 'inventory_unreadable'


class UnfinishedReason(StrEnum):
    """Why a round ended without finishing."""

    INDEX_UNAVAILABLE = 'index_unavailable'
    MUST_RUN_AGAIN = 'must_run_again'  # the registry, a policy or the index changed, or the store was busy
    CANCELLED = 'cancelled'  # a stop, an update or an index rebuild
    FAILED = 'failed'


@dataclass(frozen=True, slots=True)
class CheckRecord:
    """The one record a round leaves in the daemon's log when it ends. The round writes it with ``checked`` or
    ``unfinished`` and Doctor reads it with ``parse``, which accepts the shapes those can write and no record
    whose parts contradict each other; a zero count written out is the only difference it lets through.

    A finished round names each workspace it checked, with its counts, and each enabled workspace it could not
    check, with the reason; an unfinished one names its reason and, when it must run again, the workspaces it
    could not check. A failed round's ``detail`` names the error.
    """

    finished: bool
    workspaces: Mapping[str, Mapping[str, int]] = field(default_factory=dict)
    unchecked: Mapping[str, tuple[UncheckedReason, str | None]] = field(default_factory=dict)
    unaccounted: int = 0
    reason: UnfinishedReason | None = None
    detail: str | None = None

    FINISHED: ClassVar[str] = 'code_references.round_checked'
    UNFINISHED: ClassVar[str] = 'code_references.round_unfinished'

    def __post_init__(self) -> None:
        # No caller can make a record that contradicts itself, so none is ever written.
        if self.finished:
            if self.reason is not None or self.detail is not None or self.workspaces.keys() & self.unchecked.keys():
                raise ValueError('a finished check names no end reason and no workspace both checked and not')
        elif (self.workspaces or self.unaccounted or self.reason is None
              or (self.unchecked and self.reason is not UnfinishedReason.MUST_RUN_AGAIN)
              or (self.detail is not None and self.reason is not UnfinishedReason.FAILED)):
            raise ValueError('an unfinished check names only its reason, a failure its error, and a rerun the '
                             'workspaces it could not check')

    @classmethod
    def checked(cls, tally: RoundTally, unchecked) -> CheckRecord:
        """A finished round: ``unchecked`` holds ``(workspace_id, reason, detail)`` for each workspace it could not
        check."""
        return cls(True, workspaces=tally.summary(), unchecked=_why_unchecked(unchecked),
                   unaccounted=tally.unaccounted())

    @classmethod
    def unfinished(cls, reason: UnfinishedReason, *, detail: str | None = None, unchecked=()) -> CheckRecord:
        return cls(False, unchecked=_why_unchecked(unchecked), reason=UnfinishedReason(reason), detail=detail or None)

    @property
    def kind(self) -> str:
        return self.FINISHED if self.finished else self.UNFINISHED

    @property
    def level(self) -> str:
        """A warning when the round left names unaccounted for, could not check a workspace, or failed."""
        return 'warn' if self.unaccounted or self.unchecked or self.reason is UnfinishedReason.FAILED else 'info'

    def fields(self) -> dict:
        """The record's fields as the daemon's log stores them."""
        unchecked = {workspace_id: {'reason': str(reason), **({'detail': detail} if detail else {})}
                     for workspace_id, (reason, detail) in sorted(self.unchecked.items())}
        if self.finished:
            return {'workspaces': {key: dict(counts) for key, counts in self.workspaces.items()},
                    'unchecked': unchecked, 'unaccounted': self.unaccounted}
        return {'reason': str(self.reason), **({'detail': self.detail} if self.detail else {}),
                **({'unchecked': unchecked} if self.reason is UnfinishedReason.MUST_RUN_AGAIN else {})}

    @classmethod
    def parse(cls, kind: str, row: Mapping) -> CheckRecord:
        """The record a log row of ``kind`` holds; ValueError for any shape ``fields`` cannot write."""
        if kind == cls.UNFINISHED:
            reason, detail = row.get('reason'), row.get('detail')
            rerun = reason == UnfinishedReason.MUST_RUN_AGAIN
            if not (isinstance(reason, str) and reason in _UNFINISHED_REASONS and _detail(row)
                    and not row.keys() & {'workspaces', 'unaccounted'} and ('unchecked' in row) == rerun):
                raise ValueError('an unfinished code reference check left a record that cannot be read')
            return cls(False, unchecked=_parse_unchecked(row['unchecked']) if rerun else {},
                       reason=UnfinishedReason(reason), detail=detail)
        if kind != cls.FINISHED:
            raise ValueError(f'{kind!r} is not a code reference check record')
        if row.keys() & {'reason', 'detail'}:
            raise ValueError('a finished code reference check left a record that cannot be read')
        workspaces, unaccounted = row.get('workspaces'), row.get('unaccounted')
        unchecked = _parse_unchecked(row.get('unchecked'))
        if not (isinstance(workspaces, dict) and _count(unaccounted) and not workspaces.keys() & unchecked.keys()
                and all(_tally(counts) for counts in workspaces.values())):
            raise ValueError('a finished code reference check left a record that cannot be read')
        return cls(True, workspaces=workspaces, unchecked=unchecked, unaccounted=unaccounted)


_UNFINISHED_REASONS = frozenset(UnfinishedReason)
_UNCHECKED_REASONS = frozenset(UncheckedReason)


def _why_unchecked(unchecked) -> dict[str, tuple[UncheckedReason, str | None]]:
    return {workspace_id: (UncheckedReason(reason), detail or None) for workspace_id, reason, detail in unchecked}


def _count(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _detail(fields: Mapping) -> bool:
    """Whether ``fields`` has no error name, or a non-empty one, as a record is written."""
    return 'detail' not in fields or isinstance(fields['detail'], str) and bool(fields['detail'])


def _tally(counts: object) -> bool:
    return (isinstance(counts, dict) and 'eligible' in counts
            and all(key in TALLY_KEYS and _count(value) for key, value in counts.items()))


def _parse_unchecked(value: object) -> dict[str, tuple[UncheckedReason, str | None]]:
    if not (isinstance(value, dict) and all(
            isinstance(why, dict) and set(why) <= {'reason', 'detail'} and isinstance(why.get('reason'), str)
            and why['reason'] in _UNCHECKED_REASONS and _detail(why) for why in value.values())):
        raise ValueError('a code reference check left a record that cannot be read')
    return {workspace_id: (UncheckedReason(why['reason']), why.get('detail')) for workspace_id, why in value.items()}


def _hidden_by(previous: NameHistory, observation: NameObservation, reference: NamedReference) -> str | None:
    """The first change since the last check that concluded about the row that could hide ``reference`` (one of
    ``HIDING_REASONS``), or None when this check sees, for it, what that check saw.

    Equal scopes need no description; a scope without one proves nothing.
    """
    if previous.coverage_hash is not None and previous.coverage_hash == observation.coverage_hash:
        return None
    if previous.coverage is None or observation.coverage is None:
        return 'scope_unknown'
    return observation.coverage.hidden_by(previous.coverage, reference)


@dataclass(frozen=True, slots=True)
class NameDecision:
    """What one check concluded about one name in one workspace."""

    outcome: str  # CONCLUDED, UNSTABLE, HELD_BACK or AWAITING
    row: NameHistory | None = None  # the row after a CONCLUDED check; otherwise the earlier row stands
    hidden_by: str | None = None  # for HELD_BACK, the first change that could hide the name (HIDING_REASONS)


def decide_name(previous: NameHistory | None, observation: NameObservation, *, asserted_at: float,
                reference: NamedReference) -> NameDecision:
    """What a finished check concludes about one name in one workspace, its earlier row being ``previous``.

    A finished check concludes about every name it can. Found, a name is present.
    Missing, it is absent under the current scope; a name already missing keeps
    the date it went missing whatever changed in what the check can see, and a
    workspace that never held it only confirms the absence. Two cases wait: a
    file being written could hold the name (``UNSTABLE``), or a name present at
    the row's last check is missing under a scope that changed in a way that
    could hide it (``HELD_BACK``, with the change), until a check can compare
    again or sees it. A row already out of view keeps the scope of the check
    before that change, so its loss is proved against what that check saw.

    ``observation`` is a finished check's: whether it found the name, and its
    scope, are known.
    """
    first = None if previous is None else previous.first_seen
    last = None if previous is None else previous.last_seen
    path = None if previous is None else previous.witness_path
    witness = None if previous is None else previous.git_witness
    first_basis = None if previous is None else previous.first_seen_basis
    coverage, description = observation.coverage_hash, observation.coverage
    missing, moved, missing_basis = None, None, None
    if observation.started_at <= asserted_at:
        return NameDecision(AWAITING)
    if observation.present:
        state = 'present'
        first_basis = observation.provenance if first is None else first_basis
        first = observation.started_at if first is None else first
        last = observation.finished_at
        path, witness = observation.witness_path, observation.git_witness
    else:
        earlier = None if previous is None else previous.coverage
        if observation.coverage is not None and observation.coverage.unstable_could_hold(earlier, reference):
            return NameDecision(UNSTABLE)
        # A row a retired failure path marked unknown after a sighting never saw the name go either.
        if previous is not None and (previous.state in ('present', 'out_of_view')
                                     or previous.state == 'unknown' and previous.last_seen is not None):
            if (reason := _hidden_by(previous, observation, reference)) is not None:
                return NameDecision(HELD_BACK, hidden_by=reason)
            missing = observation.finished_at
        else:
            missing = (previous.missing_since if previous is not None and previous.state == 'absent'
                       and previous.missing_since is not None else observation.finished_at)
        state = 'absent'
        missing_basis = (previous.missing_basis if previous is not None and previous.missing_since == missing
                         else observation.provenance)
        moved = observation.moved_to
    return NameDecision(CONCLUDED, NameHistory(
        observation.workspace_id, state, coverage, first, last, missing, observation.started_at,
        observation.finished_at, observation.scan_id, observation.boot_id, path, witness, moved, first_basis,
        missing_basis, observation.provenance, observation.coverage_hash, description))


def advance_history(previous: NameHistory | None, observation: NameObservation, *, asserted_at: float,
                    reference: NamedReference) -> tuple[NameHistory | None, str]:
    """This observation's row, or None when the earlier row stands, and what the check did (``decide_name``).

    An observation without a result or a scope, or one that looks older than the
    row by its own times, is not used (``UNCHECKED``).
    """
    last = None if previous is None else previous.last_seen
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
    decision = decide_name(previous, observation, asserted_at=asserted_at, reference=reference)
    return decision.row, decision.outcome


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
           'NameDecision', 'decide_name', 'advance_history', 'advance_round', 'countdown_start', 'missing_workspaces',
           'CheckRecord',
           'UncheckedReason', 'UnfinishedReason']
