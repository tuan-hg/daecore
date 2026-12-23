"""Read assertion-bound missing names from admitted store and index snapshots."""
from __future__ import annotations

import hashlib
import json
import threading
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import PurePosixPath
from typing import NotRequired, TypedDict

from daecore.documents.excerpts import bounded_prefix
from daecore.memory.code_references.decisions import NameHistory
from daecore.memory.code_references.published_round import NameRound
from daecore.memory.code_references.targets import (
    assertion_basis,
    current_targets,
    outside_every_root,
    root_parts,
    tracks_code_references,
)
from daecore.memory.records.citations import cited_file
from daecore.name_presence import NameMatcher
from daecore.request_deadline import check_read_budget, read_budget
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
    first_seen: str
    last_seen: str
    checked_at: str
    moved_to: NotRequired[str]


class MissingNameDetail(TypedDict):
    reference: str
    kinds: list[str]
    # When its disappearance began: no check has found it since. A listing's `since` is the latest of these.
    since: str
    # Identifies this disappearance, the name's latest published sighting before it went missing; an
    # acknowledgment or its withdrawal echoes it.
    disappearance: str
    workspaces: list[MissingWorkspaceDetail]
    workspace_offset: NotRequired[int]
    workspaces_total: NotRequired[int]


class AcknowledgedName(TypedDict):
    reference: str
    # The acknowledged disappearance, which a withdrawal echoes.
    disappearance: str
    reason: str
    at: str
    client: str | None
    model: str | None


class NamesDetails(TypedDict):
    items: list[MissingNameDetail]
    total: int
    # When the published check these details come from was published; absent before any has.
    published_at: NotRequired[str]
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
    # References no published check has reached yet: the memory was saved, or its text asserted, undone or
    # released from a hold, since the published check captured it, or that check began before its text.
    awaiting_check: int | None
    # References the last check of some workspace was inconclusive for: a file being written could hold them.
    inconclusive: int | None
    # References no current workspace has ever held: never a problem, so only the
    # operator's figures carry this count.
    not_tracked: NotRequired[int | None]
    # References a lasting change in what a check sees may hide: quiet, so only the operator's figures carry it.
    out_of_view: NotRequired[int | None]
    # When the published check these counts come from was published, as a timestamp; None before any has.
    published_at: NotRequired[float | None]


NAME_DETAILS_TIME_PATHS = (('code_references', 'published_at'), ('code_references', 'items', '[]', 'since'),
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
    # The projects that held the name, each with its row; filled only for a memory's details.
    workspaces: tuple[MissingWorkspace, ...] = ()
    # Identifies the disappearance: the name's latest published sighting before the loss.
    disappearance: str | None = None
    # When its disappearance began.
    since: float | None = None


@dataclass(frozen=True, slots=True)
class NamesAssessment:
    """One memory's names, each in exactly one state; present, set-aside and cited ones are not counted.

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
    out_of_view: int = 0


@dataclass(frozen=True, slots=True)
class QueuedMemory:
    id: str
    # When the most recent of its missing names disappeared.
    missing_at: float | None
    names: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class NamesQueue:
    """The memories a file gone from every project flags.

    ``complete`` is false until a check has published a result: then no name can be found missing, and the
    queue is empty.
    """
    complete: bool
    flagged: tuple[QueuedMemory, ...] = ()
    # A digest of every fact the queue was read from, which a listing's cursor binds; None while it is unknown.
    state: str | None = None

    @property
    def ids(self) -> list[str]:
        return [memory.id for memory in self.flagged]


def _has_checked_names(record) -> bool:
    """Whether checks look for the files a memory names: a current memory, settled and tracked."""
    if record is None or not record.is_current:
        return False
    return not record.pending_winner_for and tracks_code_references(record)


def _shown_state(result, release, review) -> str:
    """How a read counts one published result once live rules apply."""
    if result.release != release:
        # Gathered before an undo, released hold or arrival since the text was asserted: it awaits a check.
        return 'awaiting'
    if result.state == 'present' or review is None or result.disappearance is None:
        return result.state
    # The acknowledged disappearance, unchanged: nothing has seen the name since, however long ago,
    # whatever project was added and whatever still awaits a check.
    return 'acknowledged' if review.disappearance == result.disappearance else result.state


class NameSupportRead:
    """One read's code reference results, from the published check in the read's store snapshot.

    A memory's names show the published result for its current text once live
    rules apply: only current, tracked memories have any; an acknowledgment
    covers the disappearance it names; and a text asserted, undone, released
    from a hold or arrived since the check captured it awaits the next one.
    No source path, index or Git history is read.
    """

    def __init__(self, reader, *, registry):
        self.reader = reader
        self.entries = {entry.workspace_id: entry for entry in registry.workspaces if not entry.disabled}
        self.roots = root_parts(entry.root_path for entry in self.entries.values())
        self.labels = {entry.workspace_id: display_label(entry, registry) for entry in registry.workspaces}
        self.round = NameRound(reader)
        self.events, self.undone, self.names, self.reviews = {}, {}, {}, {}
        # The (record, assertion) pairs the published check captured whole, for the records looked at.
        self.assertions = set()
        # Per record: names whose current disappearance a reader acknowledged.
        self.acknowledged = {}
        self._missing = {}
        # Records whose captured assertions were read; only those the check captured had their history read too.
        self._looked = set()

    @property
    def complete(self) -> bool:
        """Whether a check has published a result, so a name can be missing everywhere."""
        return self.round.complete

    def prefetch(self, records, *, exhaustive: bool = False) -> None:
        """Share bounded store reads across an already admitted batch; only tracked memories have any.

        A memory's history is read only when the published check captured some text of it, since no other has
        a result to show, or for a count (``exhaustive``), which counts the names awaiting a check too.
        """
        ids = tuple(dict.fromkeys(record.id for record in records
                                  if record.id not in self.events and tracks_code_references(record)
                                  and (exhaustive or record.id not in self._looked)))
        for offset in range(0, len(ids), 400):
            batch = ids[offset:offset + 400]
            if any(record_id not in self._looked for record_id in batch):
                self.assertions |= self.reader.name_round_assertions(self.round.round_id, batch)
                self._looked.update(batch)
            captured = {record_id for record_id, _assertion in self.assertions}
            needed = batch if exhaustive else tuple(record_id for record_id in batch if record_id in captured)
            if not needed:
                continue
            self.events.update(self.reader.subject_events_for_records(needed))
            self.undone.update(self.reader.undone_effects(needed))
            self.names.update(self.reader.name_round_names(self.round.round_id, needed))
            self.reviews.update(self.reader.name_reviews(needed))

    def missing(self, record) -> tuple[MissingName, ...]:
        """The record's names missing everywhere, assessed once per record in this read."""
        if not self.complete:
            return ()
        if record.id not in self._missing:
            self._missing[record.id] = self.assess(record).gone
        return self._missing[record.id]

    def _cited(self, record, targets) -> frozenset:
        """The references among ``targets`` to files the memory also cites. The citation reports the loss of such a
        file, with its repair, so counting the name too would flag one loss twice."""
        paths = [self._listed_path(*file) for file in map(cited_file, record.citations) if file is not None]
        if not paths:
            return frozenset()
        matcher = NameMatcher(target.reference for target in targets)
        return frozenset().union(*map(matcher.matching_references, paths))

    def _listed_path(self, workspace_id, path) -> str:
        """A cited file's path as a check lists it, under its project's root while that project is enabled."""
        entry = self.entries.get(workspace_id)
        return path if entry is None else PurePosixPath(*root_parts((entry.root_path,))[0], path).as_posix()

    def captured(self, record, basis) -> bool:
        """Whether the published check captured this text whole; each name's result counts only when gathered
        under the text's current release."""
        return (record.id, basis.identity) in self.assertions

    def assess(self, record, *, exhaustive: bool = False, without_reviews: frozenset = frozenset()) -> NamesAssessment:
        """Each name's state from the published check's result for the memory's current text.

        ``without_reviews`` names target keys whose acknowledgments are set
        aside, as withdrawing them would leave the state. A text no published
        check has captured as it stands has all its names awaiting one; only a
        count (``exhaustive``) counts them. A memory whose names are not
        tracked, such as an imported one, has none of these states.
        """
        check_read_budget()
        if not _has_checked_names(record):
            return NamesAssessment()
        self.prefetch((record,), exhaustive=exhaustive)
        if record.id not in self.events:
            return NamesAssessment()  # the published check captured no text of it, and no count asked
        basis = assertion_basis(record, self.events[record.id], self.undone[record.id])
        if not self.complete or not self.captured(record, basis):
            return NamesAssessment(awaiting_check=self._uncaptured(record, basis) if exhaustive else 0)
        found = defaultdict(list)
        for target, result in self._results(record, basis):
            review = None if target.key in without_reviews else self.reviews.get((record.id, basis.identity, target.key))
            state = _shown_state(result, basis.release, review)
            if state != 'present':
                missing = MissingName(target.reference.value, target.reference.kinds,
                                      disappearance=result.disappearance, since=result.since)
                found[state].append((missing, review))
        by_name = {state: sorted(names, key=lambda item: item[0].name) for state, names in found.items()}
        self.acknowledged[record.id] = tuple(by_name.get('acknowledged', ()))
        recent = tuple((missing.name, missing.since) for missing, _review in by_name.get('recently_missing', ()))
        return NamesAssessment(tuple(missing for missing, _review in by_name.get('gone', ())), len(recent),
                               len(found['awaiting']), len(found['inconclusive']), len(found['not_tracked']), recent,
                               len(found['out_of_view']))

    def _results(self, record, basis):
        """The published result of each file the memory names, but for one no enabled project's root could hold when
        the check ran and one the memory also cites, which its citation reports."""
        results = self.names.get((record.id, basis.identity), ())
        cited = self._cited(record, [target for target, _result in results])
        return [(target, result) for target, result in results
                if result.state != 'set_aside' and target.reference not in cited]

    def _uncaptured(self, record, basis) -> int:
        """How many files of a text no published check has captured await one."""
        targets = current_targets(record, basis)
        cited = self._cited(record, targets)
        return sum(target.reference not in cited and not outside_every_root(target.reference, self.roots)
                   for target in targets)

    def details(self, record) -> NamesDetails:
        """Every missing name of the memory with each project that held it, and its acknowledged names."""
        missing = self.missing(record)
        published_at = self.round.published_at()
        if not missing and not self.acknowledged.get(record.id):
            return names_details((), published_at=published_at)
        basis = assertion_basis(record, self.events[record.id], self.undone[record.id])
        rows = self.reader.name_round_rows(self.round.round_id, [record.id])
        keys = {target.reference.value: target.key for target, _result in self.names.get((record.id, basis.identity), ())}

        def held(name):
            found = rows.get((record.id, basis.identity, keys[name.name]), {})
            return replace(name, workspaces=tuple(
                MissingWorkspace(self.labels.get(workspace_id, workspace_id), row.history)
                for workspace_id, row in sorted(found.items())
                if workspace_id in self.round.projects and row.history.first_seen is not None
                and row.history.state == 'absent' and row.history.missing_since is not None))

        return names_details([held(name) for name in missing],
                             [(held(name), review) for name, review in self.acknowledged.get(record.id, ())],
                             published_at=published_at)

    def counts(self, records, *, recent: list | None = None) -> NamesHealth:
        """Count an admitted page, then release its decoded event and result data.

        ``recent`` receives ``(record_id, name, since)`` for each recently missing
        name, ``since`` being when its day began.
        """
        records = tuple(records)
        totals = dict.fromkeys(('flagged_memories', 'recently_missing', 'awaiting_check', 'inconclusive',
                                'not_tracked', 'out_of_view'), 0)
        try:
            self.prefetch(records, exhaustive=True)
            for record in records:
                found = self.assess(record, exhaustive=True)
                totals['flagged_memories'] += bool(found.gone)
                totals['recently_missing'] += found.recently_missing
                if recent is not None:
                    recent.extend((record.id, name, since) for name, since in found.recent)
                totals['awaiting_check'] += found.awaiting_check
                totals['inconclusive'] += found.inconclusive
                totals['not_tracked'] += found.not_tracked
                totals['out_of_view'] += found.out_of_view
            return totals
        finally:
            self._release()

    def queue(self) -> NamesQueue:
        """The review queue, worked out only for the memories the published check found a name gone for.

        Only owned memories are tracked, and a reader may always see them, so no import consent bounds it.
        """
        if not self.complete:
            return NamesQueue(complete=False)
        flagged = []
        candidates = self.reader.name_flag_candidates(self.round.round_id)
        for offset in range(0, len(candidates), 400):
            batch = self.reader.observe_records(candidates[offset:offset + 400], correction_facts=False)
            flagged += self._queued([item.record for item in batch if _has_checked_names(item.record)])
        return NamesQueue(True, tuple(flagged))

    def _queued(self, records) -> list[QueuedMemory]:
        try:
            self.prefetch(records)
            lost = [(record.id, self.assess(record).gone) for record in records]
            return [QueuedMemory(record_id, max(name.since for name in gone), tuple(name.name for name in gone))
                    for record_id, gone in lost if gone]
        finally:
            self._release()

    def queue_state(self) -> str:
        """A digest of every fact the queue is read from, so an equal state reads an equal queue: the store,
        its text, citations and eligibility, the assertions names are checked for, the published check and the
        acknowledgments."""
        reader = self.reader
        facts = (reader.publication_epoch(), reader.record_revision(), reader.name_assertion_revision(),
                 self.round.round_id, reader.name_review_revision(),
                 sorted((key, str(entry.root_path)) for key, entry in self.entries.items()))
        return hashlib.sha256(json.dumps(facts, sort_keys=True, default=str).encode('utf-8')).hexdigest()

    def _release(self) -> None:
        """Drop a page's decoded event and result data."""
        for cache in (self.events, self.undone, self.names, self.assertions, self.reviews, self.acknowledged,
                      self._looked):
            cache.clear()


_reused: NamesQueue | None = None
_reuse_lock = threading.Lock()


def flagged_queue(view: NameSupportRead | None) -> NamesQueue:
    """``view``'s review queue, reused while every fact it was read from is unchanged.

    ``view`` is None when no project registry can be read, which leaves the queue unknown.
    """
    global _reused
    if view is None or not view.complete:
        return NamesQueue(complete=False)
    state = view.queue_state()
    with _reuse_lock:
        if _reused is not None and _reused.state == state:
            return _reused
    queue = replace(view.queue(), state=state)
    with _reuse_lock:
        _reused = queue
    return queue


def current_name_support(reader):
    """The published code reference results a read sees, within its store snapshot; None when the project registry
    cannot be read. No workspace path is probed on this path."""
    from daecore.workspace.registry import load_registry_cached

    try:
        registry = load_registry_cached()
    except (OSError, ValueError):
        return None
    return NameSupportRead(reader, registry=registry)


@read_budget()
def read_names_upkeep(store, *, config, recent: list | None = None) -> NamesHealth:
    """Count current, visible memories' names by state with the ordinary read predicate.

    ``recent`` receives ``(record_id, name, since)`` for each recently missing name.
    Every count is None when the project registry cannot be read. Only owned
    memories are tracked, and a reader may always see them, so no import consent
    bounds the count.
    """
    from daecore.memory.support_reads import upkeep_snapshot

    with upkeep_snapshot(store, None, config=config, withdrawals_only=True) as (reader, _index):
        totals = count_names(reader, current_name_support(reader), recent=recent)
    check_read_budget()
    return totals


_last_counts: tuple[str, NamesHealth, tuple] | None = None


def count_names(reader, view, *, recent: list | None = None) -> NamesHealth:
    """``read_names_upkeep``'s counts, within a snapshot ``view`` already reads, with when the check they
    come from was published: every count None when the results could not be read."""
    global _last_counts
    totals = dict.fromkeys(('flagged_memories', 'recently_missing', 'awaiting_check', 'inconclusive', 'not_tracked',
                            'out_of_view'))
    if view is None:
        return {**totals, 'published_at': None}
    state = view.queue_state()
    cached = _last_counts
    if cached is None or cached[0] != state:
        totals = dict.fromkeys(totals, 0)
        countdowns = []
        for batch in reader.iter_record_batches(batch_size=128):
            check_read_budget()
            page = view.counts((record for record in batch if record.is_current and not record.pending_winner_for),
                               recent=countdowns)
            totals = {key: totals[key] + page[key] for key in totals}
        check_read_budget()
        cached = _last_counts = (state, {**totals, 'published_at': view.round.published_at()}, tuple(countdowns))
    if recent is not None:
        recent.extend(cached[2])
    return dict(cached[1])


def _date(value):
    instant = epoch_instant(value)
    if instant is None:
        raise ValueError('name support has an invalid observation date')
    return format_time(instant)


def _workspace(item):
    history = item.history
    return {'workspace': item.workspace, 'missing_since': _date(history.missing_since),
            **({'moved_to': history.moved_to} if history.moved_to is not None else {})}


def names_details(missing, acknowledged=(), *, published_at: float | None = None) -> NamesDetails:
    """Every exact spelling and workspace, with its dates, and when their check was published."""
    details = {'total': len(missing), 'items': [
        {'reference': name.name, 'kinds': sorted(name.kinds), 'since': _date(name.since),
         'disappearance': name.disappearance, 'workspaces': [
            {**_workspace(item), 'first_seen': _date(item.history.first_seen),
             'last_seen': _date(item.history.last_seen),
             'checked_at': _date(item.history.checked_finish)} for item in name.workspaces]}
        for name in missing]}
    if acknowledged:
        details['acknowledged'] = [{'reference': name.name, 'disappearance': review.disappearance,
                                    'reason': review.reason, 'at': _date(review.reviewed_at),
                                    'client': review.client, 'model': review.model} for name, review in acknowledged]
    if published_at is not None:
        details['published_at'] = _date(published_at)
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
           'NamesHealth', 'read_names_upkeep', 'count_names', 'current_name_support',
           'NamesDetails', 'names_count', 'names_details', 'NAME_DETAILS_TIME_PATHS']
