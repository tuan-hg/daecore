"""Read assertion-bound missing names from admitted store and index snapshots."""
from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import asdict, dataclass, replace
from typing import Literal, NotRequired, TypedDict

from daecore.documents.excerpts import bounded_prefix
from daecore.memory.name_state import (
    NameHistory,
    assertion_basis,
    countdown_start,
    missing_workspaces,
    outside_every_root,
    read_assertion_targets,
    root_parts,
    tracks_code_references,
    unobserved_loss,
)
from daecore.named_references import extract_names
from daecore.storage.database import DB_ERRORS
from daecore.storage.index.name_inventory import read_scan
from daecore.time_utils import epoch_instant, format_time
from daecore.workspace.scope import display_label


class NamesCount(TypedDict):
    # Written names Daecore saw after the memory was saved and no check of any
    # workspace has found since `since`, the latest of their disappearances; a
    # listing shows only this, and inspect's code_references section names each one.
    missing: int
    since: str


class MissingWorkspaceDetail(TypedDict):
    workspace: str
    missing_since: str
    missing_basis: Literal['scan', 'git']
    first_seen: str
    first_seen_basis: Literal['scan', 'git']
    last_seen: str
    checked_at: str
    moved_to: NotRequired[str]


class MissingNameDetail(TypedDict):
    reference: str
    kinds: list[str]
    # When its disappearance began: no check has found it since. A listing's `since` is the latest of these.
    since: str
    workspaces: list[MissingWorkspaceDetail]
    workspace_offset: NotRequired[int]
    workspaces_total: NotRequired[int]


class AcknowledgedName(TypedDict):
    reference: str
    reason: str
    at: str
    client: str | None
    model: str | None


class NamesDetails(TypedDict):
    items: list[MissingNameDetail]
    total: int
    # Disappearances a reader acknowledged as leaving the memory valid. They
    # page after the missing references; `acknowledged_total` counts all of them.
    acknowledged: NotRequired[list[AcknowledgedName]]
    acknowledged_total: NotRequired[int]


class NamesHealth(TypedDict):
    # Each count is None when the observations could not be read at all.
    # Memories with at least one name gone from every workspace for 24 hours.
    flagged_memories: int | None
    # References, not memories: missing from every workspace for less than 24 hours.
    recently_missing: int | None
    # References no finished check of some workspace has reached yet: since the memory was saved, this
    # process started or a running check began.
    awaiting_check: int | None
    # References the last check of some workspace was inconclusive for: a file being written could hold
    # them, or what that check can see changed in a way that could hide them.
    inconclusive: int | None
    # References no current workspace has ever held: never a problem, so only the
    # operator's figures carry this count.
    not_tracked: NotRequired[int | None]


NAME_DETAILS_TIME_PATHS = (('code_references', 'items', '[]', 'since'),
                           *(('code_references', 'items', '[]', 'workspaces', '[]', field)
                             for field in ('missing_since', 'first_seen', 'last_seen', 'checked_at')),
                           ('code_references', 'acknowledged', '[]', 'at'))


@dataclass(frozen=True, slots=True)
class MissingWorkspace:
    workspace: str
    history: NameHistory


@dataclass(frozen=True, slots=True)
class MissingName:
    name: str
    kinds: frozenset[str]
    workspaces: tuple[MissingWorkspace, ...]
    # The disappearance itself: the latest sighting in any workspace that held
    # the name, registered now or not, so a registry change cannot move it.
    last_seen: float | None = None
    # When its disappearance began (`countdown_start`), for a name gone 24 hours.
    since: float | None = None


def latest_sighting(name: MissingName) -> float | None:
    """The disappearance a name's acknowledgment covers: its latest sighting anywhere."""
    return name.last_seen


@dataclass(frozen=True, slots=True)
class NamesAssessment:
    """One memory's names, each in exactly one state; present ones are not counted.

    ``gone`` lists the names that flag the memory. An acknowledged name is in
    none of these: the read's ``acknowledged`` map holds it.
    """
    gone: tuple[MissingName, ...] = ()
    recently_missing: int = 0
    awaiting_check: int = 0
    inconclusive: int = 0
    not_tracked: int = 0
    # Each recently missing name with the moment its day began.
    recent: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True, slots=True)
class QueuedMemory:
    id: str
    # When the most recent of its missing names disappeared.
    missing_at: float | None
    names: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class NamesQueue:
    """The memories a code name gone from every workspace flags, most recently missing first.

    ``complete`` is false while some workspace has no current full scan or the scans cannot be read: then no
    name can be found missing, and the queue is empty. ``recently_missing`` counts names missing from every
    workspace for less than 24 hours.
    """
    complete: bool
    flagged: tuple[QueuedMemory, ...] = ()
    recently_missing: int = 0
    # A digest of every fact the queue was read from, which a listing's cursor binds; None while it is unknown.
    state: str | None = None

    @property
    def ids(self) -> list[str]:
        return [memory.id for memory in self.flagged]


class NameSupportRead:
    """One read's installation-wide coverage, independent of document selection.

    The caller supplies already captured registry, effective policy hashes and
    the verified serving process epoch. No source path or Git history is read.
    Each workspace counts only through its own current complete scan: one
    that has none leaves its names awaiting a check instead of hiding every count,
    and no name can be missing everywhere until every workspace has one.
    """

    def __init__(self, reader, index, *, registry, policy_hashes, boot_id):
        self.reader, self.boot_id = reader, boot_id
        self.entries = {entry.workspace_id: entry for entry in registry.workspaces if not entry.disabled}
        self.roots = root_parts(entry.root_path for entry in self.entries.values())
        self.labels = {key: display_label(entry, registry) for key, entry in self.entries.items()}
        self.scans = {}
        # False when the scans could not be read, as distinct from not finished:
        # then no count can be given, and memory reads go on without warnings.
        self.readable = True
        self.events, self.histories, self.reviews, self.targets = {}, {}, {}, {}
        # Per record: names whose current disappearance a reader acknowledged.
        self.acknowledged = {}
        self.undone = {}
        self._missing = {}
        self._markers = self._settled = None
        if index is None or not boot_id or not self.entries:
            return
        if not index.in_transaction:
            raise ValueError('name support requires an index snapshot')
        for key, entry in self.entries.items():
            if entry.availability != 'available' or not entry.root_identity:
                continue
            try:
                scan = read_scan(index, key)
            except (OSError, ValueError, *DB_ERRORS):
                # A derived cache failure. Canonical history reads happen
                # later and keep their own error policy.
                self.scans.clear()
                self.readable = False
                return
            if (scan is None or not scan.complete or scan.boot_id != boot_id or scan.coverage_hash is None
                    or scan.policy_hash != policy_hashes.get(key) or scan.root_identity != entry.root_identity):
                continue
            self.scans[key] = scan

    @property
    def complete(self) -> bool:
        """Whether every workspace has a current complete scan, so a name can be missing everywhere."""
        return bool(self.scans) and len(self.scans) == len(self.entries)

    def prefetch(self, records) -> None:
        """Share bounded canonical history reads across an already admitted batch; only tracked memories have any."""
        if not self.entries:
            return
        ids = tuple(dict.fromkeys(record.id for record in records
                                  if record.id not in self.events and tracks_code_references(record)))
        for offset in range(0, len(ids), 400):
            batch = ids[offset:offset + 400]
            self.events.update(self.reader.subject_events_for_records(batch))
            self.undone.update(self.reader.undone_effects(batch))
            self.histories.update(self.reader.name_histories(batch))
            self.reviews.update(self.reader.name_reviews(batch))
            self.targets.update(self.reader.name_assertion_targets(batch))

    def missing(self, record) -> tuple[MissingName, ...]:
        """The record's names missing everywhere, assessed once per record in this read."""
        if not self.complete:
            return ()
        if record.id not in self._missing:
            self._missing[record.id] = self.assess(record).gone
        return self._missing[record.id]

    def _observation_markers(self) -> dict:
        """Each enabled workspace's round markers, read once for this view."""
        if self._markers is None:
            self._markers = self.reader.name_observation_markers(tuple(sorted(self.entries)))
        return self._markers

    def _finished(self, key) -> bool:
        """Whether the round over ``key``'s current scan reached its end, so it checked every name it could."""
        marker, scan = self._observation_markers()[key], self.scans[key]
        return (marker.scan_id, marker.finished_at) == (scan.scan_id, scan.finished_at)

    def _settled_scans(self) -> bool:
        """Whether the check of every current scan reached its end, so stored names are complete.

        A check that stops partway through a very long new memory has stored
        only the names it reached.
        """
        if self._settled is None:
            self._settled = bool(self.scans) and all(self._finished(key) for key in self.scans)
        return self._settled

    def _inconclusive_at(self, key, target, row, basis, stored: bool) -> bool:
        """Whether ``key``'s latest finished check reached ``target`` and could not conclude whether it is there.

        It concluded about the name since the memory was saved and could not
        conclude again, or, the name being stored for this text, the check began after
        the memory was saved and a file being written then could hold it, as
        the round itself decides. A check still writing its results has
        concluded nothing yet.
        """
        scan = self.scans.get(key)
        if scan is None or not self._finished(key):
            return False
        if row is not None and row.checked_start > basis.recheck_after:
            return True
        return (stored and scan.started_at > basis.recheck_after and scan.coverage is not None
                and scan.coverage.unstable_could_hold(None if row is None else row.coverage, target.reference))

    def assess(self, record, *, exhaustive: bool = False, without_reviews: frozenset = frozenset()) -> NamesAssessment:
        """Each name's state against the current scans of every workspace.

        ``without_reviews`` names target keys whose acknowledgments are set
        aside, as withdrawing them would leave the state.

        Present: some workspace's current scan holds it. Acknowledged, and in
        no count: a reader acknowledged its disappearance and nothing has seen
        it since. Awaiting a check, or inconclusive: some workspace's current
        scan has not concluded about it since the memory was last asserted. Not
        tracked: every workspace checked it and none ever held it. Otherwise it
        is missing everywhere: gone once 24 hours have passed since its latest
        disappearance or sighting, by the earliest current scan, and recently
        missing before that. Only a count (``exhaustive``) tells awaiting from
        inconclusive, and counts names a stopped check never stored. A memory
        whose names are not tracked, such as an imported one, has none of
        these states and counts nowhere.
        """
        from daecore.request_deadline import check_read_budget

        check_read_budget()
        if (record is None or not record.is_current or record.pending_winner_for
                or not tracks_code_references(record)):
            return NamesAssessment()
        if not self.entries:
            # With no workspace at all, no name can ever be checked.
            return NamesAssessment(not_tracked=sum(not outside_every_root(reference, ())
                                                   for reference in extract_names(record.content)))
        self.prefetch((record,))
        events = self.events[record.id]
        basis = assertion_basis(record, events, self.undone[record.id])
        targets = self._tracked(read_assertion_targets(record, basis, self.targets))
        stored = {target.key for target in self.targets.get((record.id, basis.identity), ())}
        gone, acknowledged, recent = [], [], []
        awaiting = inconclusive = untracked = 0
        for target in targets:
            check_read_budget()
            rows = self.histories.get((record.id, basis.identity, target.key), {})
            # Match both independent snapshots to the same completed scan.
            # A newer partial scan, rebuilt index or lagging canonical commit
            # cannot make the preceding observation look current.
            concluded = {key: row for key, scan in self.scans.items()
                      if (row := rows.get(key)) is not None and self._matches(row, scan)
                      and row.state != 'unknown' and row.checked_start > basis.recheck_after}
            if any(row.state == 'present' for row in concluded.values()):
                continue
            held = sorted((row for row in concluded.values() if row.first_seen is not None),
                          key=lambda row: row.workspace_id)
            sightings = [row.last_seen for row in rows.values() if row.last_seen is not None]
            name = MissingName(target.reference.value, target.reference.kinds,
                               tuple(MissingWorkspace(self.labels[row.workspace_id], row) for row in held),
                               max(sightings) if sightings else None)
            review = None if target.key in without_reviews else self.reviews.get((record.id, basis.identity, target.key))
            if review is not None and review.last_seen == latest_sighting(name):
                # The acknowledged disappearance, unchanged: nothing has seen the name since,
                # however long ago, whatever workspace was added and whatever still awaits a check.
                acknowledged.append((name, review))
            elif len(concluded) < len(self.entries):
                # Some workspace's latest finished check was inconclusive for it, or no finished check since the
                # memory was saved (or this process started) has reached it yet. Only a count tells them apart.
                if exhaustive:
                    if any(self._inconclusive_at(key, target, rows.get(key), basis, target.key in stored)
                           for key in self.entries if key not in concluded):
                        inconclusive += 1
                    else:
                        awaiting += 1
            elif not held or unobserved_loss(rows.values(), self.entries):
                # No enabled workspace ever held it, or it was last present in a project
                # since removed or disabled, so no running check saw it go.
                untracked += 1
            # Every row, a removed workspace's included, so its sightings and losses still count.
            elif missing_workspaces(rows.values(), workspace_ids=self.entries,
                                    boot_id=self.boot_id, recheck_after=basis.recheck_after):
                gone.append(replace(name, since=countdown_start(rows.values())))
            else:
                recent.append((name.name, countdown_start(rows.values())))
        if exhaustive and self.targets.get((record.id, basis.identity)) and not self._settled_scans():
            every = self._tracked(read_assertion_targets(record, basis, {}))
            awaiting += len({target.key for target in every} - {target.key for target in targets})
        self.acknowledged[record.id] = tuple(sorted(acknowledged, key=lambda item: item[0].name))
        return NamesAssessment(tuple(sorted(gone, key=lambda item: item.name)), len(recent), awaiting, inconclusive,
                               untracked, tuple(sorted(recent)))

    def _tracked(self, targets):
        """The names a check can look for: a path no enabled project's root holds is set aside, in no count."""
        return [target for target in targets if not outside_every_root(target.reference, self.roots)]

    def counts(self, records, *, recent: list | None = None) -> NamesHealth:
        """Count an admitted page, then release its decoded event/history data.

        ``recent`` receives ``(record_id, name, since)`` for each recently missing
        name, ``since`` being when its day began.
        """
        records = tuple(records)
        totals = dict.fromkeys(('flagged_memories', 'recently_missing', 'awaiting_check', 'inconclusive',
                                'not_tracked'), 0)
        try:
            self.prefetch(records)
            for record in records:
                found = self.assess(record, exhaustive=True)
                totals['flagged_memories'] += bool(found.gone)
                totals['recently_missing'] += found.recently_missing
                if recent is not None:
                    recent.extend((record.id, name, since) for name, since in found.recent)
                totals['awaiting_check'] += found.awaiting_check
                totals['inconclusive'] += found.inconclusive
                totals['not_tracked'] += found.not_tracked
            return totals
        finally:
            self._release()

    def queue(self) -> NamesQueue:
        """The review queue, worked out only for the memories that can hold a name missing everywhere.

        Only owned memories are tracked, and a reader may always see them, so no import consent bounds it.
        """
        if not self.readable or not self.complete:
            return NamesQueue(complete=False)
        flagged, recent = [], 0
        candidates = self.reader.name_flag_candidates(tuple(self.entries))
        for offset in range(0, len(candidates), 400):
            # A retired or imported memory's observations stay in the store but never flag it: skip reading
            # its history.
            records = [record for record in map(self.reader.get_record, candidates[offset:offset + 400])
                       if record is not None and record.is_current and not record.pending_winner_for
                       and tracks_code_references(record)]
            try:
                self.prefetch(records)
                for record in records:
                    found = self.assess(record)
                    recent += found.recently_missing
                    if found.gone:
                        flagged.append(QueuedMemory(record.id, max(name.since for name in found.gone),
                                                     tuple(name.name for name in found.gone)))
            finally:
                self._release()
        flagged.sort(key=lambda memory: (memory.missing_at is None, -(memory.missing_at or 0), memory.id))
        return NamesQueue(True, tuple(flagged), recent)

    def queue_state(self) -> str:
        """A digest of every fact the queue is read from, so an equal state reads an equal queue: the store,
        its text and eligibility, its name history (rounds and acknowledgments), the assertions names are
        checked for, each workspace's observations so far, even of a round not yet finished, the serving
        process and the workspaces with their current scans."""
        reader = self.reader
        markers = self._observation_markers()
        facts = (reader.publication_epoch(), reader.query_revision(), reader.name_history_revision(),
                 reader.name_assertion_revision(),
                 sorted((key, asdict(marker)) for key, marker in markers.items()), self.boot_id,
                 sorted((key, entry.root_identity) for key, entry in self.entries.items()),
                 sorted((key, scan.scan_id, scan.boot_id, scan.coverage_hash, scan.policy_hash, scan.started_at,
                         scan.finished_at) for key, scan in self.scans.items()))
        return hashlib.sha256(json.dumps(facts, sort_keys=True, default=str).encode('utf-8')).hexdigest()

    def _release(self) -> None:
        """Drop a page's decoded event and history data."""
        self.events.clear()
        self.histories.clear()
        self.reviews.clear()
        self.targets.clear()
        self.acknowledged.clear()

    @staticmethod
    def _matches(history, scan):
        return (history.checked_basis == 'scan' and history.scan_id == scan.scan_id
                and history.boot_id == scan.boot_id and history.checked_coverage_hash == scan.coverage_hash
                and history.checked_start == scan.started_at and history.checked_finish == scan.finished_at)


_reused: NamesQueue | None = None
_reuse_lock = threading.Lock()


def flagged_queue(view: NameSupportRead | None) -> NamesQueue:
    """``view``'s review queue, reused while every fact it was read from is unchanged.

    ``view`` is None when no index or serving process can check names, which leaves the queue unknown.
    """
    global _reused
    if view is None or not view.readable or not view.complete:
        return NamesQueue(complete=False)
    state = view.queue_state()
    with _reuse_lock:
        if _reused is not None and _reused.state == state:
            return _reused
    queue = replace(view.queue(), state=state)
    with _reuse_lock:
        _reused = queue
    return queue


def _date(value):
    instant = epoch_instant(value)
    if instant is None:
        raise ValueError('name support has an invalid observation date')
    return format_time(instant)


def _workspace(item):
    history = item.history
    return {'workspace': item.workspace, 'missing_since': _date(history.missing_since),
            'missing_basis': history.missing_basis,
            **({'moved_to': history.moved_to} if history.moved_to is not None else {})}


def names_details(missing, acknowledged=()) -> NamesDetails:
    """Every exact spelling and workspace, with the provenance of its dates."""
    details = {'total': len(missing), 'items': [
        {'reference': name.name, 'kinds': sorted(name.kinds), 'since': _date(name.since), 'workspaces': [
            {**_workspace(item), 'first_seen': _date(item.history.first_seen),
             'first_seen_basis': item.history.first_seen_basis, 'last_seen': _date(item.history.last_seen),
             'checked_at': _date(item.history.checked_finish)} for item in name.workspaces]}
        for name in missing]}
    if acknowledged:
        details['acknowledged'] = [{'reference': name.name, 'reason': review.reason, 'at': _date(review.reviewed_at),
                                    'client': review.client, 'model': review.model} for name, review in acknowledged]
    return details


def _encoded_size(value):
    # The object is JSON inside the MCP result's JSON text. Account for both
    # levels of escaping; the packet owner still measures the whole envelope.
    inner = json.dumps(value, ensure_ascii=False, separators=(',', ':'))
    return len(json.dumps(inner, ensure_ascii=False).encode('utf-8'))


def shorten_field(item, field, limit):
    """Cut ``item[field]`` to ``limit`` bytes as a reply encodes it, and mark the cut with ``<field>_truncated``."""
    text = item[field]
    if _encoded_size(text) - 6 <= limit:
        return
    item[field] = bounded_prefix(text, limit - 3, size=lambda value: _encoded_size(value) - 6) + '…'
    item[field + '_truncated'] = True


def names_count(missing) -> NamesCount | None:
    """How many of a memory's written names are gone from every workspace, and since when no check has
    found any of them: the latest of their disappearances. ``inspect`` lists them."""
    return {'missing': len(missing), 'since': _date(max(name.since for name in missing))} if missing else None


__all__ = ['MissingWorkspace', 'MissingName', 'NameSupportRead', 'NamesAssessment', 'QueuedMemory',
           'NamesQueue', 'flagged_queue', 'NamesCount',
           'NamesHealth',
           'NamesDetails', 'names_count', 'names_details', 'NAME_DETAILS_TIME_PATHS']
