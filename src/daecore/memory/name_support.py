"""Read assertion-bound missing names from admitted store and index snapshots."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Literal, NotRequired, TypedDict

from daecore.documents.excerpts import bounded_prefix
from daecore.memory.name_state import (
    NameHistory,
    countdown_start,
    missing_workspaces,
    read_assertion_targets,
)
from daecore.named_references import extract_names
from daecore.storage.database import DB_ERRORS
from daecore.storage.index.name_inventory import read_scan
from daecore.time_utils import epoch_instant, format_time
from daecore.workspace.scope import display_label

NAMES_PREVIEW_BYTES = 1024
NAMES_PREVIEW_LIMIT = 5


class MissingWorkspacePreview(TypedDict):
    workspace: str
    missing_since: str
    missing_basis: Literal['scan', 'git']
    moved_to: NotRequired[str]
    workspace_truncated: NotRequired[bool]
    moved_to_truncated: NotRequired[bool]


class MissingNamePreview(TypedDict):
    reference: str
    workspaces: list[MissingWorkspacePreview]
    reference_truncated: NotRequired[bool]
    workspaces_total: NotRequired[int]


class NamesSupport(TypedDict):
    status: Literal['gone']
    items: list[MissingNamePreview]
    total: int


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
    # References some workspace has not checked since the memory was saved.
    unchecked: int | None
    # References no current workspace has ever held: never a problem, so only the
    # operator's figures carry this count.
    not_tracked: NotRequired[int | None]


NAME_SUPPORT_TIME_PATHS = (('support', 'code_references', 'items', '[]', 'workspaces', '[]', 'missing_since'),)
NAME_DETAILS_TIME_PATHS = (*(('code_references', 'items', '[]', 'workspaces', '[]', field)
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
    unchecked: int = 0
    not_tracked: int = 0
    # Each recently missing name with the moment its day began.
    recent: tuple[tuple[str, float], ...] = ()


class NameSupportRead:
    """One read's installation-wide coverage, independent of document selection.

    The caller supplies already captured registry, effective policy hashes and
    the verified serving process epoch. No source path or Git history is read.
    Each workspace counts only through its own current complete scan: one
    that has none leaves its names unchecked instead of hiding every count,
    and no name can be missing everywhere until every workspace has one.
    """

    def __init__(self, reader, index, *, registry, policy_hashes, boot_id):
        self.reader, self.boot_id = reader, boot_id
        self.entries = {entry.workspace_id: entry for entry in registry.workspaces if not entry.disabled}
        self.labels = {key: display_label(entry, registry) for key, entry in self.entries.items()}
        self.scans = {}
        # False when the scans could not be read, as distinct from not finished:
        # then no count can be given, and memory reads go on without warnings.
        self.readable = True
        self.events, self.histories, self.reviews, self.targets = {}, {}, {}, {}
        # Per record: names whose current disappearance a reader acknowledged.
        self.acknowledged = {}
        self._missing = {}
        self._settled = None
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
        """Share bounded canonical history reads across an already admitted batch."""
        if not self.entries:
            return
        ids = tuple(dict.fromkeys(record.id for record in records if record.id not in self.events))
        for offset in range(0, len(ids), 400):
            batch = ids[offset:offset + 400]
            self.events.update(self.reader.subject_events_for_records(batch))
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

    def _settled_scans(self) -> bool:
        """Whether the check of every current scan reached its end, so stored names are complete.

        A check that stops partway through a very long new memory has stored
        only the names it reached.
        """
        if self._settled is None:
            markers = self.reader.name_observation_markers(tuple(self.scans))
            self._settled = bool(self.scans) and all(
                (markers[key].scan_id, markers[key].finished_at) == (scan.scan_id, scan.finished_at)
                for key, scan in self.scans.items())
        return self._settled

    def assess(self, record, *, exhaustive: bool = False, without_reviews: frozenset = frozenset()) -> NamesAssessment:
        """Each name's state against the current scans of every workspace.

        ``without_reviews`` names target keys whose acknowledgments are set
        aside, as withdrawing them would leave the state.

        Present: some workspace's current scan holds it. Acknowledged, and in
        no count: a reader acknowledged its disappearance and nothing has seen
        it since. Unchecked: some workspace has no current scan judging it
        since the memory was last asserted. Not tracked: every workspace
        judged it and none ever held it. Otherwise it is missing everywhere:
        gone once 24 hours have passed since its latest disappearance or
        sighting, by the earliest current scan, and recently missing before
        that. ``exhaustive`` also counts names a stopped check never stored,
        which only a count needs.
        """
        from daecore.request_deadline import check_read_budget

        check_read_budget()
        if record is None or not record.is_current or record.pending_winner_for:
            return NamesAssessment()
        if not self.entries:
            # With no workspace at all, no name can ever be checked.
            return NamesAssessment(not_tracked=len(extract_names(record.content)))
        self.prefetch((record,))
        events = self.events[record.id]
        basis, targets = read_assertion_targets(record, events, self.targets)
        gone, acknowledged, recent = [], [], []
        unchecked = untracked = 0
        for target in targets:
            check_read_budget()
            rows = self.histories.get((record.id, basis.identity, target.key), {})
            # Match both independent snapshots to the same completed scan.
            # A newer partial scan, rebuilt index or lagging canonical commit
            # cannot make the preceding observation look current.
            judged = {key: row for key, scan in self.scans.items()
                      if (row := rows.get(key)) is not None and self._matches(row, scan)
                      and row.state != 'unknown' and row.checked_start > basis.recheck_after}
            if any(row.state == 'present' for row in judged.values()):
                continue
            held = sorted((row for row in judged.values() if row.first_seen is not None),
                          key=lambda row: row.workspace_id)
            sightings = [row.last_seen for row in rows.values() if row.last_seen is not None]
            name = MissingName(target.reference.value, target.reference.kinds,
                               tuple(MissingWorkspace(self.labels[row.workspace_id], row) for row in held),
                               max(sightings) if sightings else None)
            review = None if target.key in without_reviews else self.reviews.get((record.id, basis.identity, target.key))
            if review is not None and review.last_seen == latest_sighting(name):
                # The acknowledged disappearance, unchanged: nothing has seen the name
                # since, however long ago and whatever a workspace added or unchecked says.
                acknowledged.append((name, review))
            elif len(judged) < len(self.entries):
                unchecked += 1
            elif not held:
                untracked += 1
            elif any(row.missing_since is None for row in judged.values()):
                # Absent everywhere, but one workspace's row predates the
                # check that ended the sighting; the next check starts it.
                unchecked += 1
            # Every row, a removed workspace's included, so a sighting there still counts.
            elif missing_workspaces(rows.values(), workspace_ids=self.entries,
                                    boot_id=self.boot_id, recheck_after=basis.recheck_after):
                gone.append(name)
            else:
                recent.append((name.name, countdown_start(judged.values(), rows.values())))
        if exhaustive and self.targets.get((record.id, basis.identity)) and not self._settled_scans():
            _basis, every = read_assertion_targets(record, events, {}, basis=basis)
            unchecked += len({target.key for target in every} - {target.key for target in targets})
        self.acknowledged[record.id] = tuple(sorted(acknowledged, key=lambda item: item[0].name))
        return NamesAssessment(tuple(sorted(gone, key=lambda item: item.name)), len(recent), unchecked, untracked,
                               tuple(sorted(recent)))

    def counts(self, records, *, flagged: list | None = None, recent: list | None = None) -> NamesHealth:
        """Count an admitted page, then release its decoded event/history data.

        ``flagged`` receives ``(record_id, names, notes)`` for each flagged memory, in
        page order, where ``notes`` is the memory's note disclosure or None.
        ``recent`` receives ``(record_id, name, since)`` for each recently missing
        name, ``since`` being when its day began.
        """
        from daecore.memory.records.annotations import annotation_previews, note_preview_block

        records = tuple(records)
        totals = dict.fromkeys(('flagged_memories', 'recently_missing', 'unchecked', 'not_tracked'), 0)
        try:
            self.prefetch(records)
            for record in records:
                found = self.assess(record, exhaustive=True)
                if found.gone:
                    totals['flagged_memories'] += 1
                    if flagged is not None:
                        flagged.append((record.id, tuple(name.name for name in found.gone),
                                        note_preview_block(annotation_previews(record))))
                totals['recently_missing'] += found.recently_missing
                if recent is not None:
                    recent.extend((record.id, name, since) for name, since in found.recent)
                totals['unchecked'] += found.unchecked
                totals['not_tracked'] += found.not_tracked
            return totals
        finally:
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
        {'reference': name.name, 'kinds': sorted(name.kinds), 'workspaces': [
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


def names_preview(missing, record_id: str) -> NamesSupport | None:
    """Keep a byte-bounded warning, exact name count and dates in every reply."""
    if not missing:
        return None
    items = []
    for name in missing[:NAMES_PREVIEW_LIMIT]:
        workspaces = [_workspace(item) for item in name.workspaces[:2]]
        for workspace in workspaces:
            shorten_field(workspace, 'workspace', 48)
            if 'moved_to' in workspace:
                shorten_field(workspace, 'moved_to', 80)
        item = {'reference': name.name, 'workspaces': workspaces}
        shorten_field(item, 'reference', 64)
        if len(workspaces) < len(name.workspaces):
            item['workspaces_total'] = len(name.workspaces)
        items.append(item)
    result = {'status': 'gone', 'items': items, 'total': len(missing)}

    def size():
        # Public rendering replaces UTC Z with the caller's local UTC offset.
        # Reserve enough for even a timezone with seconds in its offset.
        return _encoded_size(result) + 16 * sum(len(item['workspaces']) for item in items)

    while size() > NAMES_PREVIEW_BYTES:
        # Preserve distinct names before spending room on a second workspace.
        for index, item in reversed(list(enumerate(items))):
            if len(item['workspaces']) > 1:
                item['workspaces'].pop()
                item['workspaces_total'] = len(missing[index].workspaces)
                break
        else:
            if len(items) == 1:
                raise ValueError('one bounded name warning does not fit its declared budget')
            items.pop()
    return result


__all__ = ['MissingWorkspace', 'MissingName', 'NameSupportRead', 'NamesAssessment', 'NamesSupport',
           'NamesHealth',
           'NamesDetails', 'names_preview', 'names_details', 'NAME_SUPPORT_TIME_PATHS', 'NAME_DETAILS_TIME_PATHS',
           'NAMES_PREVIEW_BYTES', 'NAMES_PREVIEW_LIMIT']
