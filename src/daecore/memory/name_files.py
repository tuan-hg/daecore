"""Finished-scan file presence shared by exact filters and grouped counts."""
from __future__ import annotations

import posixpath
import re
from dataclasses import asdict
from datetime import UTC, datetime

from daecore.documents.resolution import fold_path
from daecore.memory.name_state import (
    ASSERTION_BASIS_EVENT_TYPES,
    assertion_basis,
    outside_every_root,
    read_assertion_targets,
    tracks_code_references,
)
from daecore.request_deadline import check_read_budget
from daecore.time_utils import format_time


class NameFileError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def _path(value):
    return posixpath.normpath(value.replace('\\', '/'))


def _absolute(value):
    return value.startswith('/') or re.match(r'^[A-Za-z]:/', value) is not None


def _matching_paths(value, candidates):
    """Exact spelling first, then a case fallback; retain every ambiguous file."""
    value = _path(value)
    if value == '..' or value.startswith('../'):
        return set()
    absolute = _absolute(value)
    exact = {item for item in candidates if _path(item[1]) == value or
             not absolute and _path(item[1]).endswith('/' + value)}
    if exact:
        return exact
    folded = fold_path(value)
    return {item for item in candidates if fold_path(_path(item[1])) == folded or
            not absolute and fold_path(_path(item[1])).endswith('/' + folded)}


class NameFileRead:
    """One snapshot's clear and possible files, with exact assertion ownership.

    Stored assertion names avoid repeating extraction across the whole store.
    Partial rounds re-extract their affected records so a partly published
    long memory cannot hide its still-unchecked names. Nothing reads live file
    contents, and an ordinary count never constructs this view.
    """

    def __init__(self, reader, *, workspaces, roots, tracked_roots, consent, state='current', index=None,
                 markers=None):
        """``roots`` maps each registered workspace to its root; ``tracked_roots`` are the enabled
        projects' roots (``root_parts``), outside which a path is set aside."""
        if reader is None:
            raise NameFileError('file_checks_unavailable', 'File-name observations need the memory store; retry when it is ready.')
        self.reader, self.workspaces, self.roots = reader, tuple(workspaces), roots
        self.tracked_roots = tracked_roots
        self.consent, self.state, self.index = consent, state, index
        self.markers = reader.name_observation_markers(self.workspaces) if markers is None else markers
        if any(marker.scan_id is None for marker in self.markers.values()):
            raise NameFileError('file_checks_unavailable', 'A selected workspace has no finished name scan yet; '
                                'retry after background scanning finishes, usually a few minutes after startup.')
        self.binding = {key: asdict(value) for key, value in self.markers.items()}
        self._records = None
        self._unchecked = set()
        self._as_of = min((marker.finished_at for marker in self.markers.values()), default=None)
        self._selected = None
        self._match = None

    def _scopes(self, record, target):
        if 'path' in target.reference.kinds:
            return self.workspaces
        return (record.workspace_id,) if record.workspace_id in self.workspaces else ()

    @property
    def ready(self):
        return self._records is not None

    def prepare(self):
        if self._records is not None:
            return
        records, unchecked, as_of = {}, set(), self._as_of
        if not self.workspaces:
            self._records = records
            return
        for batch in self.reader.iter_record_batches(batch_size=128, consent=self.consent, current_only=self.state == 'current'):
            check_read_budget()
            batch = [record for record in batch if not record.pending_winner_for and tracks_code_references(record)
                     and (self.state != 'retired' or not record.is_current)]
            if not batch:
                continue
            ids = [record.id for record in batch]
            events = self.reader.subject_events_for_records(ids, event_types=ASSERTION_BASIS_EVENT_TYPES)
            undone = self.reader.undone_effects(ids)
            bases = {record.id: assertion_basis(record, events[record.id], undone[record.id]) for record in batch}
            assertions = {key: basis.identity for key, basis in bases.items()}
            stored = self.reader.name_assertion_targets(ids, assertion_ids=assertions)
            observations = self.reader.name_file_observations(ids, self.workspaces, assertion_ids=assertions)
            files = self.reader.name_file_matches(ids, workspace_ids=self.workspaces, assertion_ids=assertions)
            for record in batch:
                check_read_budget()
                basis = bases[record.id]
                targets = self._tracked(read_assertion_targets(record, basis, stored))
                # A finished round proves the complete saved target set. A
                # partly published assertion does not, even if its first name
                # has already been observed successfully.
                if any((observation := observations.get((record.id, basis.identity, target.key, workspace))) is None
                       or observation.scan_id != self.markers[workspace].scan_id
                       for target in targets for workspace in self.workspaces):
                    targets = self._tracked(read_assertion_targets(record, basis, {}))
                matched = {}
                for target in targets:
                    if not target.reference.kinds & {'path', 'filename'}:
                        continue
                    for workspace in self._scopes(record, target):
                        key = (record.id, basis.identity, target.key, workspace)
                        observation = observations.get(key)
                        if observation is None or observation.state == 'unknown':
                            unchecked.add(record.id)
                            continue
                        as_of = observation.finished_at if as_of is None else min(as_of, observation.finished_at)
                        if observation.state != 'present':
                            continue
                        paths = files.get(key, ())
                        if not paths and (not target.reference.kinds & {'identifier', 'flag'}
                                          or observation.scan_id != self.markers[workspace].scan_id):
                            unchecked.add(record.id)
                        # A bare file name stays possible even when its own workspace holds one such
                        # file: the memory may mean a same-named file somewhere else.
                        clear = 'path' in target.reference.kinds and len(paths) == 1 and observation.witness_path is not None
                        match = 'clear' if clear else 'possible'
                        for path in paths:
                            file = (workspace, path)
                            if matched.get(file) != 'clear':
                                matched[file] = match
                records[record.id] = matched
        self._records, self._unchecked, self._as_of = records, unchecked, as_of

    def _tracked(self, targets):
        # A path no enabled project's root holds is set aside, so it is neither matched nor unchecked.
        return [target for target in targets if not outside_every_root(target.reference, self.tracked_roots)]

    def _aliases(self, value, *, required):
        from daecore.storage.database import DB_ERRORS
        from daecore.storage.index.name_inventory import inventory_paths, read_scan

        if not self.workspaces:
            return set()
        if self.index is None:
            if not required:
                return set()
            raise NameFileError('file_checks_unavailable', 'Resolving this file spelling needs a finished file inventory; '
                                'retry when workspace scanning is available.')
        candidates = {}
        try:
            for workspace in self.workspaces:
                scan = read_scan(self.index, workspace)
                if scan is None or not scan.complete:
                    if not required:
                        continue
                    raise NameFileError('file_checks_unavailable', 'This spelling may use a file alias; retry after the running '
                                        'workspace scan finishes.')
                for logical, physical in inventory_paths(self.index, scan):
                    check_read_budget()
                    candidates[workspace, _path(self.roots[workspace] + '/' + logical)] = (workspace, _path(physical))
        except (OSError, ValueError, IndexError, *DB_ERRORS) as exc:
            if not required:
                return set()
            if isinstance(exc, NameFileError):
                raise
            raise NameFileError('file_checks_unavailable', 'The completed file inventory could not be read; retry after scanning.') from exc
        return {candidates[key] for key in _matching_paths(value, candidates)}

    def select(self, value, match=None):
        self.prepare()
        self._match = match
        available = {file for files in self._records.values() for file in files}
        candidates = _matching_paths(value, available)
        normalized = _path(value)
        # An absolute physical path outside every selected logical root
        # cannot be an alias within those roots. Otherwise a completed
        # inventory may reveal an alias colliding with a physical suffix.
        outside = _absolute(normalized) and not any(
            fold_path(normalized).startswith(fold_path(_path(self.roots[workspace])) + '/') for workspace in self.workspaces)
        if not outside:
            candidates |= self._aliases(value, required=not candidates) & available
        if len(candidates) > 1:
            paths = sorted({path for _workspace, path in candidates})
            shown = '; '.join(paths[:8]) + (f'; and {len(paths) - 8} more' if len(paths) > 8 else '')
            raise NameFileError('ambiguous_name', 'This name matches several files: ' + shown
                                + '. Select a workspace or use a longer path.')
        self._selected = candidates
        return self

    def files(self, record_id):
        self.prepare()
        result = {}
        for file, match in self._records.get(record_id, {}).items():
            if (self._selected is None or file in self._selected) and (self._match is None or match == self._match):
                if result.get(file[1]) != 'clear':
                    result[file[1]] = match
        return result

    def matching_ids(self):
        self.prepare()
        return tuple(record_id for record_id in self._records if self.files(record_id))

    def matches(self, record_id):
        return bool(self.files(record_id))

    def metadata(self):
        self.prepare()
        return {'files_checked_at': format_time(datetime.fromtimestamp(self._as_of, UTC)) if self._as_of is not None else None,
                'files_unchecked': len(self._unchecked)}
