"""Assertion identity and conservative name absence, without storage or I/O."""
from __future__ import annotations

import hashlib
import heapq
import json
import re
from collections.abc import Callable, Generator, Iterable, Mapping
from contextlib import closing
from dataclasses import dataclass, field, replace
from enum import StrEnum
from itertools import batched
from operator import itemgetter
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
# The most files of one project that the publishing transaction changes in its stored listing. A larger change
# writes a whole new listing in batches first.
LISTING_CHANGE_FILES = 8 * ROUND_BATCH_ROWS
# Maximum names whose predecessor or staged evidence is decoded at once.
ROUND_READ_NAMES = 256
# Rereading a record to confirm it still says what the round saw costs about
# this many rows, which is most of a batch of short memories.
ROUND_RECORD_ROWS = 16
# Longer than a waiting writer's lease poll, so it finds the lease free.
ROUND_BATCH_PAUSE_SECONDS = 0.06


@dataclass(frozen=True, slots=True)
class AssertionBasis:
    identity: str
    asserted_at: float
    content_digest: str
    # The latest arrival, undone correction or released hold since the assertion, in the order the store wrote
    # them: a result or file match counts for the text only when its evidence was gathered under this release.
    # None when there is none.
    release: str | None = None


def _authored_assertion(event) -> bool:
    if event.event_type not in ASSERTION_EVENT_TYPES or is_native_absorption(event) or event.is_duplicate_arrival:
        return False
    # Conversion wrote these events without anyone endorsing the text again.
    # The names keep the date of the last authored assertion.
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
    # The latest release in the order the store wrote them, never by their times, which a clock set back can
    # reorder; an arrival comes before every local event.
    releases = [event for event in local
                if event.event_type in {MemoryEventType.CORRECTION_REVERTED, MemoryEventType.HOLD_RELEASED}]
    if releases:
        release = releases[-1].event_id
    else:
        release = events[arrival].event_id if arrival is not None else None
    digest = hashlib.sha256(record.content.encode('utf-8')).hexdigest()
    identity = hashlib.sha256(json.dumps((record.incarnation_id, digest, written,
                                          events[arrival].event_id if arrival is not None else None,
                                          anchor.event_id if anchor is not None else None),
                                         separators=(',', ':')).encode()).hexdigest()
    return AssertionBasis(identity, asserted_at, digest, release)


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
    coverage: NameCoverage | None = None
    file_paths: tuple[str, ...] = ()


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
    checked_coverage_hash: str | None = None
    coverage: NameCoverage | None = None


def _path_bytes(page) -> bytes:
    return json.dumps(page, separators=(',', ':')).encode('ascii')[1:-1]


def ordered_path_digest(values, *, receipts: list[bytes] | None = None) -> str:
    """Hash the original sorted JSON array without keeping the complete listing."""
    checksum = hashlib.sha256(b'[')
    for index, page in enumerate(batched(values, ROUND_BATCH_ROWS if receipts is not None else 256)):
        if index:
            checksum.update(b',')
        data = _path_bytes(page)
        checksum.update(data)
        if receipts is not None:
            receipts.append(hashlib.sha256(data).digest())
    checksum.update(b']')
    return checksum.hexdigest()


class ListingChanged(ValueError):
    """A missing or changed source page must stop the round before its next write."""


type AliasPage = tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class AliasListing:
    """A path map's identity and how to read it again if the store lacks a complete copy."""

    identity: str
    receipts: tuple[bytes, ...]
    reread: Callable[[int], Generator[AliasPage, None, None]]

    @classmethod
    def capture(cls, ordered_pairs: Iterable[tuple[str, str]], reread) -> AliasListing:
        receipts = []
        identity = ordered_path_digest(ordered_pairs, receipts=receipts)
        return cls(identity, tuple(receipts), reread)

    def verified_pages(self):
        """Never stage a different pair under the captured identity, even on a failed round."""
        if not self.receipts:
            return  # Nothing is tracked, so no file was captured although the scan may list some.
        with closing(self.reread(ROUND_BATCH_ROWS)) as pages:
            for receipt in self.receipts:
                page = next(pages, ())
                if not page or hashlib.sha256(_path_bytes(page)).digest() != receipt:
                    raise ListingChanged('the file listing changed before publication')
                yield page
            if next(pages, ()):
                raise ListingChanged('the file listing grew before publication')

    def stored_as(self, workspace_id: str, round_id: int) -> str:
        """The name of a whole copy that round ``round_id`` writes for a project. Never the content's own identity:
        later rounds change the copy in place, and a version that names copies by content must not take it for one."""
        return hashlib.sha256(json.dumps(['listing', workspace_id, round_id, self.identity]).encode('ascii')).hexdigest()


@dataclass(frozen=True, slots=True)
class ListingChange:
    """The files that turn a project's stored listing into the one its round checked."""

    alias_map: str
    gone: tuple[str, ...]
    written: tuple[tuple[str, str], ...]

    @classmethod
    def between(cls, alias_map: str, stored, listing: AliasListing, *, limit: int) -> ListingChange | None:
        """Compare two lists in path order; None once more than ``limit`` files differ."""
        gone, written = [], []
        kept = iter(stored)
        old = next(kept, None)
        with closing(listing.verified_pages()) as pages:
            for page in pages:
                for new in page:
                    while old is not None and old[0] < new[0]:
                        gone.append(old[0])
                        old = next(kept, None)
                    if old is not None and old[0] == new[0]:
                        if old[1] != new[1]:
                            written.append(new)
                        old = next(kept, None)
                    else:
                        written.append(new)
                    if len(gone) + len(written) > limit:
                        return None
        while old is not None:
            gone.append(old[0])
            if len(gone) + len(written) > limit:
                return None
            old = next(kept, None)
        return cls(alias_map, tuple(gone), tuple(written))

    def applied(self, stored):
        """The stored files in path order as they will be once this change is made."""
        changed = {*self.gone, *(logical for logical, _physical in self.written)}
        return heapq.merge((pair for pair in stored if pair[0] not in changed), self.written, key=itemgetter(0))


@dataclass(frozen=True, slots=True)
class RoundProject:
    """One project enabled when a round began: the scan the round checked there, or why it could not check it."""

    workspace_id: str
    scan_id: str | None = None
    boot_id: str | None = None
    started_at: float | None = None
    finished_at: float | None = None
    coverage_hash: str | None = None
    unchecked: UncheckedReason | None = None
    detail: str | None = None  # for a scan that ended incomplete, the error's name
    # Each file the scan listed, by its logical path under the root and its physical path, for named_file.
    listing: AliasListing | None = None
    root: str | None = None  # the root the scan listed those logical paths under


@dataclass(frozen=True, slots=True)
class NameCapture:
    """What a round starts from, read in one store snapshot.

    ``predecessor`` is the published round, or the converted baseline before
    the first publication; ``assertions`` maps each current assertion of a
    tracked memory, one with no names included, to the release its results
    must follow; ``targets`` holds their names; ``witnesses`` the predecessor's
    Git witnesses used to recognize moves. Full histories are read in batches
    from that same predecessor while its publication and removal revisions hold.
    ``floors`` holds each project's
    latest check finish on the predecessor's rows; ``carried`` the date of the
    result each project had in the predecessor; ``listings`` each project's
    file listing in the predecessor, as its alias map and root.
    """

    predecessor: int | None
    # How many times names have left the store, when captured: a round staged across a change publishes nothing.
    removals: int
    assertions: dict[tuple[str, str], str | None]
    targets: tuple[NameTarget, ...]
    witnesses: dict[tuple[str, str, str, str], str] = field(default_factory=dict)
    floors: dict[str, float] = field(default_factory=dict)
    carried: dict[str, float] = field(default_factory=dict)
    listings: dict[str, tuple[str, str | None]] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RoundReport:
    """How a round ended at the store: whether it published, its counts by checked project (``TALLY_KEYS``),
    and, when what it staged did not match the names it set out to check, how many were missing and unexpected.
    Neither published nor miscounted, it must run again."""

    published: bool
    counts: dict[str, dict[str, int]] = field(default_factory=dict)
    missing: int = 0
    unexpected: int = 0
    # Per enabled project, the names a file being written blocked through ``UNSTABLE_LIMIT`` published checks in a
    # row, the project's unchecked or not.
    stuck: dict[str, int] = field(default_factory=dict)


def target_key(target: NameTarget) -> tuple[str, str, str]:
    return target.record_id, target.assertion_id, target.key


def round_batches(entries):
    """Pack (record id, row cost, entry) in capture order, keeping a record whole whenever it fits."""
    from itertools import groupby
    from operator import itemgetter

    def units():
        for _, record in groupby(entries, key=itemgetter(0)):
            pending = []
            total = ROUND_RECORD_ROWS
            for _, cost, entry in record:
                pending.append((cost, entry))
                total += cost
                if total > ROUND_BATCH_ROWS:
                    # The record cannot fit even an empty transaction. Emit its remaining names as they arrive.
                    for size, item in pending:
                        yield (item,), size
                    for _, size, item in record:
                        yield (item,), size
                    break
            else:
                yield [item for _, item in pending], total

    batch, rows = [], 0
    for names, cost in units():
        if batch and rows + cost > ROUND_BATCH_ROWS:
            yield batch
            batch, rows = [], 0
        batch.extend(names)
        rows += cost
    if batch:
        yield batch


# How a round's own check treated one name in one project (``decide_name``).
CONCLUDED = 'concluded'
UNSTABLE = 'unstable'  # a file being written during the scan could hold the name
HELD_BACK = 'held_back'  # present before, missing now, under a scope that changed in a way that could hide it
AWAITING = 'awaiting'  # the scan started before the memory's text was asserted
# A round wrote nothing for a name it set out to check: the memory was saved again, or its text or instance
# changed, while it ran. An erasure, or a rewrite that removes names already stored, stops the round instead.
CHANGED = 'changed'
# A finished round's counts for each project it checked: the names it set out to check there, then each way it
# treated them. Records written before release 2 also counted names held back, unchecked, no longer found or
# erased; Doctor reads those until the log rotates them away.
TALLY_KEYS = ('eligible', 'concluded', 'unstable', 'out_of_view', 'awaiting', CHANGED)
_RETIRED_TALLY_KEYS = ('held_back', 'unchecked', 'retired', 'erased')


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
    # The project's scan began before the latest check its stored rows record, as after the clock was set
    # back; its rows keep their order of dates by waiting until the clock passes that check.
    CLOCK_SET_BACK = 'clock_set_back'


class UnfinishedReason(StrEnum):
    """Why a round ended without publishing."""

    INDEX_UNAVAILABLE = 'index_unavailable'
    MUST_RUN_AGAIN = 'must_run_again'  # the registry, a policy or the index changed, or the store was busy
    CANCELLED = 'cancelled'  # a stop, an update or an index rebuild
    FAILED = 'failed'
    # Its results did not match the names it set out to check: a defect, so it published nothing.
    UNACCOUNTED = 'unaccounted'


@dataclass(frozen=True, slots=True)
class CheckRecord:
    """The one record a round leaves in the daemon's log when it ends. The round writes it with ``checked`` or
    ``unfinished`` and Doctor reads it with ``parse``, which accepts the shapes those can write, and those earlier
    releases wrote, and no record whose parts contradict each other; a zero count written out is the only
    difference it lets through.

    A finished round names each project it checked, with its counts, and each enabled project it could not
    check, with the reason, and counts per project the names a file being written blocked through
    ``UNSTABLE_LIMIT`` published checks in a row (``stuck``); an unfinished one names its reason and, when it
    must run again, the projects it could not check. A failed round's ``detail`` names the error; an unaccounted one counts the results missing
    and those it did not expect. ``unaccounted`` is the net count discrepancy records before release 2 carried.
    """

    finished: bool
    workspaces: Mapping[str, Mapping[str, int]] = field(default_factory=dict)
    unchecked: Mapping[str, tuple[UncheckedReason, str | None]] = field(default_factory=dict)
    unaccounted: int = 0
    reason: UnfinishedReason | None = None
    detail: str | None = None
    missing: int = 0
    unexpected: int = 0
    stuck: Mapping[str, int] = field(default_factory=dict)

    FINISHED: ClassVar[str] = 'code_references.round_checked'
    UNFINISHED: ClassVar[str] = 'code_references.round_unfinished'

    def __post_init__(self) -> None:
        # No caller can make a record that contradicts itself, so none is ever written.
        if self.finished:
            if (self.reason is not None or self.detail is not None or self.missing or self.unexpected
                    or self.workspaces.keys() & self.unchecked.keys()
                    or not self.stuck.keys() <= self.workspaces.keys() | self.unchecked.keys()):
                raise ValueError('a finished check names no end reason, no workspace both checked and not, and '
                                 'blocked names only in a workspace it names')
        elif (self.workspaces or self.unaccounted or self.stuck or self.reason is None
              or (self.unchecked and self.reason is not UnfinishedReason.MUST_RUN_AGAIN)
              or (self.detail is not None and self.reason is not UnfinishedReason.FAILED)
              or ((self.missing or self.unexpected) and self.reason is not UnfinishedReason.UNACCOUNTED)
              or (self.reason is UnfinishedReason.UNACCOUNTED and not (self.missing or self.unexpected))):
            raise ValueError('an unfinished check names only its reason, a failure its error, a rerun the '
                             'workspaces it could not check, and an unaccounted one what it missed')

    @classmethod
    def checked(cls, counts, unchecked, stuck=None) -> CheckRecord:
        """A finished round: ``counts`` maps each project it checked to its counts (``TALLY_KEYS``),
        ``unchecked`` holds ``(workspace_id, reason, detail)`` for each project it could not check, and ``stuck``
        maps a project to its names blocked through ``UNSTABLE_LIMIT`` checks in a row."""
        return cls(True, workspaces={key: {name: value for name, value in value.items() if value or name == 'eligible'}
                                     for key, value in sorted(counts.items())},
                   unchecked=_why_unchecked(unchecked),
                   stuck={key: value for key, value in sorted((stuck or {}).items()) if value})

    @classmethod
    def unfinished(cls, reason: UnfinishedReason, *, detail: str | None = None, unchecked=(), missing: int = 0,
                   unexpected: int = 0) -> CheckRecord:
        return cls(False, unchecked=_why_unchecked(unchecked), reason=UnfinishedReason(reason), detail=detail or None,
                   missing=missing, unexpected=unexpected)

    @property
    def kind(self) -> str:
        return self.FINISHED if self.finished else self.UNFINISHED

    @property
    def miscounted(self) -> bool:
        """Whether the round's results did not match the names it set out to check."""
        return bool(self.unaccounted) or self.reason is UnfinishedReason.UNACCOUNTED

    @property
    def level(self) -> str:
        """A warning when the round miscounted, could not check a workspace, or failed."""
        return 'warn' if self.miscounted or self.unchecked or self.reason is UnfinishedReason.FAILED else 'info'

    def fields(self) -> dict:
        """The record's fields as the daemon's log stores them."""
        unchecked = {workspace_id: {'reason': str(reason), **({'detail': detail} if detail else {})}
                     for workspace_id, (reason, detail) in sorted(self.unchecked.items())}
        if self.finished:
            return {'workspaces': {key: dict(counts) for key, counts in self.workspaces.items()},
                    'unchecked': unchecked, 'stuck_unstable': dict(self.stuck)}
        return {'reason': str(self.reason), **({'detail': self.detail} if self.detail else {}),
                **({'unchecked': unchecked} if self.reason is UnfinishedReason.MUST_RUN_AGAIN else {}),
                **({'missing': self.missing, 'unexpected': self.unexpected}
                   if self.reason is UnfinishedReason.UNACCOUNTED else {})}

    @classmethod
    def parse(cls, kind: str, row: Mapping) -> CheckRecord:
        """The record a log row of ``kind`` holds; ValueError for any shape ``fields`` cannot write, now or before
        release 2."""
        if kind == cls.UNFINISHED:
            reason, detail = row.get('reason'), row.get('detail')
            rerun = reason == UnfinishedReason.MUST_RUN_AGAIN
            counted = reason == UnfinishedReason.UNACCOUNTED
            if not (isinstance(reason, str) and reason in _UNFINISHED_REASONS and _detail(row)
                    and not row.keys() & {'workspaces', 'unaccounted'} and ('unchecked' in row) == rerun
                    and (counted == ('missing' in row) == ('unexpected' in row))
                    and (not counted or (_count(row['missing']) and _count(row['unexpected'])))):
                raise ValueError('an unfinished code reference check left a record that cannot be read')
            return cls(False, unchecked=_parse_unchecked(row['unchecked']) if rerun else {},
                       reason=UnfinishedReason(reason), detail=detail,
                       missing=row.get('missing', 0), unexpected=row.get('unexpected', 0))
        if kind != cls.FINISHED:
            raise ValueError(f'{kind!r} is not a code reference check record')
        if row.keys() & {'reason', 'detail', 'missing', 'unexpected'}:
            raise ValueError('a finished code reference check left a record that cannot be read')
        # A record from before release 2 counts no blocked names.
        workspaces, unaccounted, stuck = row.get('workspaces'), row.get('unaccounted', 0), row.get('stuck_unstable', {})
        unchecked = _parse_unchecked(row.get('unchecked'))
        if not (isinstance(workspaces, dict) and _count(unaccounted) and not workspaces.keys() & unchecked.keys()
                and all(_tally(counts) for counts in workspaces.values())
                and isinstance(stuck, dict) and all(_count(count) for count in stuck.values())
                and stuck.keys() <= workspaces.keys() | unchecked.keys()):
            raise ValueError('a finished code reference check left a record that cannot be read')
        return cls(True, workspaces=workspaces, unchecked=unchecked, unaccounted=unaccounted,
                   stuck={key: value for key, value in stuck.items() if value})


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
            and all(key in (*TALLY_KEYS, *_RETIRED_TALLY_KEYS) and _count(value) for key, value in counts.items()))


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
    coverage, description = observation.coverage_hash, observation.coverage
    missing, moved = None, None
    if observation.started_at <= asserted_at:
        return NameDecision(AWAITING)
    if observation.present:
        state = 'present'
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
        moved = observation.moved_to
    return NameDecision(CONCLUDED, NameHistory(
        observation.workspace_id, state, coverage, first, last, missing, observation.started_at,
        observation.finished_at, observation.scan_id, observation.boot_id, path, witness, moved,
        observation.coverage_hash, description))


# How one round decides each code name's rows and result. A round builds a complete result from the
# published round before it (its predecessor). For each name it keeps one row per project: decided afresh in
# each project it checked (``decide_name``), carried from the predecessor in an enabled project it could not
# check, and retained for a project no longer enabled. From those rows it works out the name's one result,
# which readers show once live eligibility, acknowledgments and fresh-check rules apply. Which evidence is
# newer follows the order of rounds, never their times: a round's own scans are newer than anything its
# predecessor rests on, and the latest sighting across projects is the one from the latest round. Times only
# date a disappearance and run its 24-hour wait.

# A row's outcome in a round: what that round's own check concluded or why it could not conclude, or why the row
# stands as an earlier round left it (``carried`` for an enabled project the round could not check, ``retained``
# for one no longer enabled).
OUTCOMES = {CONCLUDED: 'concluded', UNSTABLE: 'unstable', HELD_BACK: 'out_of_view', AWAITING: 'awaiting'}
FRESH_OUTCOMES = frozenset(OUTCOMES.values())
CARRIED, RETAINED = 'carried', 'retained'
# A name's result in a round, before live eligibility, acknowledgments and fresh-check rules apply.
RESULT_STATES = ('present', 'gone', 'recently_missing', 'awaiting', 'inconclusive', 'out_of_view', 'not_tracked',
                 'set_aside')
# Doctor counts a name blocked by a file being written in this many published checks in a row.
UNSTABLE_LIMIT = 24


@dataclass(frozen=True, slots=True)
class RoundRow:
    """One name's row in one project, as a round keeps it."""

    history: NameHistory  # state 'present', 'absent', 'out_of_view' or 'unknown' (nothing concluded yet)
    outcome: str  # one of FRESH_OUTCOMES, CARRIED or RETAINED
    reason: str | None = None  # why the name is out of view, from the change that first hid it
    sighting_round: int | None = None  # the round of ``history.last_seen``; None for a converted sighting
    unstable_run: int = 0  # published checks in a row a file being written blocked it, up to UNSTABLE_LIMIT
    files: tuple[str, ...] = ()  # the physical files the check that found the name matched, while present
    # The undo, hold release or arrival in force when the check behind this row's evidence captured the memory;
    # readers show the row's files only while it is the memory's current one.
    release: str | None = None


@dataclass(frozen=True, slots=True)
class NameResult:
    """One name's result in a round, before live eligibility, acknowledgments and fresh-check rules apply.

    A disappearance keeps its ``since`` date and ``disappearance`` identity through any later round that cannot
    show the name, until a check sees it again.
    """

    state: str  # present, gone, recently_missing, awaiting, inconclusive, out_of_view, not_tracked or set_aside
    since: float | None = None  # when the disappearance began
    disappearance: str | None = None  # identifies the latest published sighting before the loss
    # The release in force when the round that decided this result captured the memory; a result carried from an
    # earlier round keeps that round's, and readers show it only while it is the memory's current one.
    release: str | None = None


def disappearance_id(target_key: tuple[str, str, str], row: RoundRow) -> str:
    """An opaque identity for the disappearance following ``row``'s sighting of the name ``target_key`` names
    (record, assertion, name): the round that saw it, or, for a converted sighting, its time."""
    sighting = ['round', row.sighting_round] if row.sighting_round is not None else ['time', row.history.last_seen]
    material = json.dumps([*target_key, *sighting], separators=(',', ':'))
    return hashlib.sha256(material.encode('utf-8')).hexdigest()[:16]


def _sighting_order(row: RoundRow):
    # A round's sighting is newer than any converted one, and sightings in one round are equally recent whatever
    # their times; converted sightings order by their times.
    if row.sighting_round is not None:
        return (True, row.sighting_round, 0.0)
    return (False, 0, row.history.last_seen)


def _first_check(observation: NameObservation, outcome: str) -> NameHistory:
    """A row for a name no check has concluded about yet, recording this check."""
    return NameHistory(observation.workspace_id, 'unknown', None, None, None, None, observation.started_at,
                       observation.finished_at, observation.scan_id, observation.boot_id,
                       checked_coverage_hash=observation.coverage_hash)


def _decide_row(previous: RoundRow | None, observation: NameObservation, *, round_id: int, asserted_at: float,
                reference: NamedReference, release: str | None) -> RoundRow:
    decision = decide_name(None if previous is None else previous.history, observation, asserted_at=asserted_at,
                           reference=reference)
    outcome = OUTCOMES[decision.outcome]
    if decision.outcome == CONCLUDED:
        row = decision.row
        present = row.state == 'present'
        sighting = round_id if present else None if previous is None else previous.sighting_round
        return RoundRow(row, outcome, sighting_round=sighting,
                        files=tuple(sorted(set(observation.file_paths))) if present else (), release=release)
    if previous is None:
        # Nothing concluded about the name yet: the row records this check and, for a file being written, the run.
        return RoundRow(_first_check(observation, outcome), outcome,
                        unstable_run=1 if decision.outcome == UNSTABLE else 0, release=release)
    if decision.outcome == UNSTABLE:
        # The row stands, with the evidence and release behind it; only the run of blocked checks grows.
        return replace(previous, outcome=outcome, unstable_run=min(UNSTABLE_LIMIT, previous.unstable_run + 1))
    if decision.outcome == HELD_BACK:
        # Out of view: the scope before the change stays the anchor, and the first change that hid it the reason;
        # this check's scope and times are recorded as the latest.
        history = replace(previous.history, state='out_of_view', missing_since=None, moved_to=None,
                          checked_start=observation.started_at, checked_finish=observation.finished_at,
                          scan_id=observation.scan_id, boot_id=observation.boot_id,
                          checked_coverage_hash=observation.coverage_hash)
        reason = previous.reason if previous.history.state == 'out_of_view' else decision.hidden_by
        return RoundRow(history, outcome, reason=reason, sighting_round=previous.sighting_round, release=release)
    return replace(previous, outcome=outcome)  # awaiting: the check began before the memory's text was asserted


def decide_rows(previous: dict[str, RoundRow], checks: dict[str, NameObservation | None], *, round_id: int,
                asserted_at: float, reference: NamedReference, release: str | None) -> dict[str, RoundRow]:
    """One name's rows in this round, by project.

    ``previous`` holds the predecessor's rows; ``checks`` each enabled project's admitted observation, or None
    for one the round could not check; ``release`` the one the capture saw, which each row this round decides
    records. A sighting anywhere ends the missing interval and move hint of every row this round concluded about.
    """
    rows = {}
    for workspace_id, row in previous.items():
        if workspace_id not in checks:
            # A project no longer enabled ends the name's run of blocked checks there.
            rows[workspace_id] = replace(row, outcome=RETAINED, unstable_run=0)
        elif checks[workspace_id] is None:
            rows[workspace_id] = replace(row, outcome=CARRIED)
    for workspace_id, observation in checks.items():
        if observation is not None:
            rows[workspace_id] = _decide_row(previous.get(workspace_id), observation, round_id=round_id,
                                             asserted_at=asserted_at, reference=reference, release=release)
    if any(_sighted(row) for row in rows.values()):
        rows = {key: replace(row, history=replace(row.history, missing_since=None, moved_to=None))
                if row.outcome == 'concluded' else row for key, row in rows.items()}
    return rows


def _sighted(row: RoundRow) -> bool:
    """Whether this round's own check found the name: a row it concluded present."""
    return row.outcome == 'concluded' and row.history.state == 'present'


def decide_result(rows: dict[str, RoundRow], previous: NameResult | None, *, enabled, target_key,
                  release: str | None, set_aside: bool = False) -> NameResult:
    """One name's result from its rows in this round (``decide_rows``) and its predecessor's result.

    ``enabled`` holds the projects enabled when the round began; ``set_aside`` says no enabled project's root
    could hold the name. A sighting this round makes it present. Otherwise a disappearance whose latest sighting
    was in a project that left without seeing the name go, or that no enabled project ever held, is not tracked.
    A blocker this round's own checks met comes next: a file being written, a lasting change in what a check sees,
    a check that began before the text. When the only obstacle is a project the round could not check, the
    predecessor's result stands, since an old result can never mature a new flag, with the release it was decided
    under. With every project checked and the name absent from each, it is missing, and gone once the earliest of
    those checks began 24 hours after the disappearance. A result this round decides records ``release``, the
    one its capture saw.
    """
    carried = previous if previous is not None and previous.state != 'present' else None
    episode = {'release': release} if carried is None else {
        'since': carried.since, 'disappearance': carried.disappearance, 'release': release}
    if set_aside:
        return NameResult('set_aside', **episode)
    if not enabled:
        return NameResult('not_tracked', **episode)
    fresh = [row for key, row in rows.items() if key in enabled and row.outcome in FRESH_OUTCOMES]
    if any(_sighted(row) for row in fresh):
        return NameResult('present', release=release)
    sighted = [row for row in rows.values() if row.history.last_seen is not None]
    if sighted:
        latest = max(map(_sighting_order, sighted))
        left = [row for key, row in rows.items() if key not in enabled and row.history.last_seen is not None
                and _sighting_order(row) == latest]
        # A project that held the latest sighting and left without a check confirming the loss saw no loss, and
        # with no enabled project holding the name, no running check can see it go.
        if any(row.history.state != 'absent' for row in left) or not any(
                key in enabled for key, row in rows.items() if row.history.last_seen is not None):
            return NameResult('not_tracked', **episode)
    outcomes = {row.outcome for row in fresh}
    for outcome, state in (('unstable', 'inconclusive'), ('out_of_view', 'out_of_view'), ('awaiting', 'awaiting')):
        if outcome in outcomes:
            return NameResult(state, **episode)
    if len(fresh) < len(enabled):
        # Only a project the round could not check stands in the way.
        return previous if previous is not None else NameResult('awaiting', release=release)
    if not sighted:
        return NameResult('not_tracked', release=release)
    holder = max(sighted, key=_sighting_order)
    identity = disappearance_id(target_key, holder)
    if carried is not None and carried.disappearance == identity and carried.since is not None:
        since = carried.since
    else:
        since = max(max(row.history.checked_finish for row in fresh),
                    max(row.history.last_seen for row in sighted))
    # Gone once the earliest of the checks confirming the loss began a day after it.
    start = min(row.history.checked_start for row in fresh)
    state = 'gone' if start >= since + ABSENCE_SECONDS else 'recently_missing'
    return NameResult(state, since=since, disappearance=identity, release=release)


@dataclass(frozen=True, slots=True)
class NameReview:
    """A reader's acknowledgment that one disappearance leaves a memory valid.

    ``disappearance`` names it by identity: the name's latest published
    sighting before it went missing. Only seeing the name again changes it, so
    a later disappearance is new, while a failed or narrower check, or a
    project added or removed, leaves it alone.
    """

    disappearance: str
    reason: str
    reviewed_at: float
    client: str | None
    model: str | None


__all__ = ['ABSENCE_SECONDS', 'LISTING_CHANGE_FILES', 'ROUND_BATCH_PAUSE_SECONDS', 'ROUND_BATCH_ROWS', 'ROUND_RECORD_ROWS', 'AssertionBasis',
           'FileNameMatch', 'assertion_basis', 'NameTarget', 'current_targets',
           'AliasListing', 'ListingChange', 'ListingChanged', 'ordered_path_digest',
           'round_batches', 'target_key', 'NameObservation', 'NameHistory', 'NameReview', 'NameCapture', 'RoundProject', 'RoundReport',
           'NameDecision', 'decide_name', 'RoundRow', 'NameResult', 'decide_rows', 'decide_result', 'disappearance_id',
           'UNSTABLE_LIMIT', 'RESULT_STATES', 'FRESH_OUTCOMES', 'CARRIED', 'RETAINED',
           'CheckRecord', 'UncheckedReason', 'UnfinishedReason', 'TALLY_KEYS', 'CHANGED']
