"""Read assertion-bound missing names from admitted store and index snapshots."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Literal, NotRequired, TypedDict

from daecore.documents.excerpts import bounded_prefix
from daecore.memory.name_state import (
    NameHistory,
    assertion_basis,
    current_targets,
    missing_workspaces,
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
    name: str
    workspaces: list[MissingWorkspacePreview]
    name_truncated: NotRequired[bool]
    workspaces_total: NotRequired[int]


class NamesInspection(TypedDict):
    tool: Literal['inspect']
    id: str
    include: list[Literal['names']]


class NamesSupport(TypedDict):
    status: Literal['gone']
    items: list[MissingNamePreview]
    total: int
    details: NamesInspection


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
    name: str
    kinds: list[str]
    workspaces: list[MissingWorkspaceDetail]
    workspace_offset: NotRequired[int]
    workspaces_total: NotRequired[int]


class AcknowledgedName(TypedDict):
    name: str
    reason: str
    at: str
    client: str | None
    model: str | None


class NamesDetails(TypedDict):
    items: list[MissingNameDetail]
    total: int
    # Disappearances a reader acknowledged as leaving the memory valid. They
    # page after the missing names; `acknowledged_total` counts all of them.
    acknowledged: NotRequired[list[AcknowledgedName]]
    acknowledged_total: NotRequired[int]


class NamesHealth(TypedDict):
    # None means that current complete workspace coverage could not be proved.
    flagged_memories: int | None
    # Includes memories with any unresolved name, even if another is flagged.
    unknown_memories: int | None


NAME_SUPPORT_TIME_PATHS = (('support', 'names', 'items', '[]', 'workspaces', '[]', 'missing_since'),)
NAME_DETAILS_TIME_PATHS = (*(('names', 'items', '[]', 'workspaces', '[]', field)
                             for field in ('missing_since', 'first_seen', 'last_seen', 'checked_at')),
                           ('names', 'acknowledged', '[]', 'at'))


@dataclass(frozen=True, slots=True)
class MissingWorkspace:
    workspace: str
    history: NameHistory


@dataclass(frozen=True, slots=True)
class MissingName:
    name: str
    kinds: frozenset[str]
    workspaces: tuple[MissingWorkspace, ...]


def latest_sighting(name: MissingName) -> float | None:
    """The disappearance a name's acknowledgment covers: its latest sighting anywhere."""
    seen = [workspace.history.last_seen for workspace in name.workspaces if workspace.history.last_seen is not None]
    return max(seen) if seen else None


class NameSupportRead:
    """One read's installation-wide coverage, independent of document selection.

    The caller supplies already captured registry, effective policy hashes and
    the verified serving process epoch. No source path or Git history is read.
    Unknown coverage cannot supply or preserve a missing-name warning.
    """

    def __init__(self, reader, index, *, registry, policy_hashes, boot_id):
        self.reader, self.boot_id = reader, boot_id
        self.entries = {entry.workspace_id: entry for entry in registry.workspaces if not entry.disabled}
        self.labels = {key: display_label(entry, registry) for key, entry in self.entries.items()}
        self.scans = {}
        self.events, self.histories, self.reviews, self.targets = {}, {}, {}, {}
        # Per record: names whose current disappearance a reader acknowledged.
        self.acknowledged = {}
        if index is None or not boot_id or not self.entries:
            return
        if not index.in_transaction:
            raise ValueError('name support requires an index snapshot')
        for key, entry in self.entries.items():
            if entry.availability != 'available' or not entry.root_identity:
                self.scans.clear()
                return
            try:
                scan = read_scan(index, key)
            except (OSError, ValueError, *DB_ERRORS):
                # A derived cache failure is unknown coverage. Canonical
                # history reads happen later and retain their error policy.
                self.scans.clear()
                return
            if (scan is None or not scan.complete or scan.boot_id != boot_id or scan.coverage_hash is None
                    or scan.policy_hash != policy_hashes.get(key) or scan.root_identity != entry.root_identity):
                self.scans.clear()
                return
            self.scans[key] = scan

    def prefetch(self, records) -> None:
        """Share bounded canonical history reads across an already admitted batch."""
        if not self.scans:
            return
        ids = tuple(dict.fromkeys(record.id for record in records if record.id not in self.events))
        for offset in range(0, len(ids), 400):
            batch = ids[offset:offset + 400]
            self.events.update(self.reader.subject_events_for_records(batch))
            self.histories.update(self.reader.name_histories(batch))
            self.reviews.update(self.reader.name_reviews(batch))
            self.targets.update(self.reader.name_assertion_targets(batch))

    def missing(self, record) -> tuple[MissingName, ...]:
        return self.assess(record)[0] if self.scans else ()

    def assess(self, record) -> tuple[tuple[MissingName, ...], bool]:
        """Return verified missing names and whether any name is unresolved."""
        from daecore.request_deadline import check_read_budget

        check_read_budget()
        if record is None or not record.is_current or record.pending_winner_for:
            return (), False
        if not self.scans:
            return (), bool(extract_names(record.content))
        self.prefetch((record,))
        events = self.events[record.id]
        basis = assertion_basis(record, events)
        result, unknown, acknowledged = [], False, []
        # No stored row means no names or none scanned yet; only extraction can tell.
        for target in self.targets.get((record.id, basis.identity)) or current_targets(record, events):
            check_read_budget()
            rows = self.histories.get((record.id, basis.identity, target.key), {})
            if any(key in rows and self._matches(rows[key], scan) and rows[key].state == 'present'
                   and rows[key].checked_start > basis.recheck_after for key, scan in self.scans.items()):
                continue
            # Match both independent snapshots to the same completed scan.
            # A newer partial scan, rebuilt index or lagging canonical commit
            # cannot make the preceding observation look current.
            if (any(key not in rows or not self._matches(rows[key], scan) or rows[key].state == 'unknown'
                    or rows[key].checked_start <= basis.recheck_after for key, scan in self.scans.items())
                    or not any(rows[key].first_seen is not None for key in self.entries if key in rows)):
                unknown = True
                continue
            missing = missing_workspaces(rows.values(), workspace_ids=self.entries,
                                         boot_id=self.boot_id, recheck_after=basis.recheck_after)
            if missing:
                name = MissingName(target.reference.value, target.reference.kinds,
                                   tuple(MissingWorkspace(self.labels[row.workspace_id], row) for row in missing))
                review = self.reviews.get((record.id, basis.identity, target.key))
                if review is not None and review.last_seen == latest_sighting(name):
                    acknowledged.append((name, review))
                    continue
                result.append(name)
        self.acknowledged[record.id] = tuple(sorted(acknowledged, key=lambda item: item[0].name))
        return tuple(sorted(result, key=lambda item: item.name)), unknown

    def counts(self, records, *, flagged: list | None = None) -> tuple[int, int]:
        """Count an admitted page, then release its decoded event/history data.

        ``flagged`` receives ``(record_id, names, notes)`` for each flagged memory, in
        page order, where ``notes`` is the memory's note disclosure or None.
        """
        from daecore.memory.records.annotations import annotation_previews, note_preview_block

        records = tuple(records)
        try:
            self.prefetch(records)
            assessments = tuple(self.assess(record) for record in records)
            if flagged is not None:
                flagged.extend((record.id, tuple(name.name for name in missing),
                                note_preview_block(annotation_previews(record)))
                               for record, (missing, _) in zip(records, assessments, strict=True) if missing)
            return sum(bool(missing) for missing, _ in assessments), sum(unknown for _, unknown in assessments)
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
        {'name': name.name, 'kinds': sorted(name.kinds), 'workspaces': [
            {**_workspace(item), 'first_seen': _date(item.history.first_seen),
             'first_seen_basis': item.history.first_seen_basis, 'last_seen': _date(item.history.last_seen),
             'checked_at': _date(item.history.checked_finish)} for item in name.workspaces]}
        for name in missing]}
    if acknowledged:
        details['acknowledged'] = [{'name': name.name, 'reason': review.reason, 'at': _date(review.reviewed_at),
                                    'client': review.client, 'model': review.model} for name, review in acknowledged]
    return details


def _encoded_size(value):
    # The object is JSON inside the MCP result's JSON text. Account for both
    # levels of escaping; the packet owner still measures the whole envelope.
    inner = json.dumps(value, ensure_ascii=False, separators=(',', ':'))
    return len(json.dumps(inner, ensure_ascii=False).encode('utf-8'))


def _shorten(item, field, limit):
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
            _shorten(workspace, 'workspace', 48)
            if 'moved_to' in workspace:
                _shorten(workspace, 'moved_to', 80)
        item = {'name': name.name, 'workspaces': workspaces}
        _shorten(item, 'name', 64)
        if len(workspaces) < len(name.workspaces):
            item['workspaces_total'] = len(name.workspaces)
        items.append(item)
    result = {'status': 'gone', 'items': items, 'total': len(missing),
              'details': {'tool': 'inspect', 'id': record_id, 'include': ['names']}}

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


__all__ = ['MissingWorkspace', 'MissingName', 'NameSupportRead', 'NamesSupport',
           'NamesHealth',
           'NamesDetails', 'names_preview', 'names_details', 'NAME_SUPPORT_TIME_PATHS', 'NAME_DETAILS_TIME_PATHS',
           'NAMES_PREVIEW_BYTES', 'NAMES_PREVIEW_LIMIT']
