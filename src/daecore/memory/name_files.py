"""The published check's file matches, shared by exact filters and grouped counts."""
from __future__ import annotations

import posixpath
import re
from contextlib import ExitStack, closing
from datetime import UTC, datetime

from daecore.documents.resolution import fold_path
from daecore.memory.name_round import NameRound
from daecore.memory.name_state import (
    ASSERTION_BASIS_EVENT_TYPES,
    assertion_basis,
    current_targets,
    outside_every_root,
    root_parts,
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
    """Keep only matches. An exact spelling anywhere supersedes all case fallbacks."""
    value = _path(value)
    if value == '..' or value.startswith('../'):
        return set()
    absolute = _absolute(value)
    folded = fold_path(value)
    suffix, folded_suffix = '/' + value, '/' + folded
    exact, matches = False, {}
    for workspace, spelling, physical in candidates:
        check_read_budget()
        path = _path(spelling)
        if path == value or not absolute and path.endswith(suffix):
            if not exact:
                exact = True
                matches.clear()
        elif exact:
            continue
        else:
            fallback = fold_path(path)
            if fallback != folded and (absolute or not fallback.endswith(folded_suffix)):
                continue
        # A repeated normalized alias replaces its earlier destination, even if the
        # last file has no memories. Physical candidates keep their original identity.
        if physical is None:
            matches[workspace, spelling] = (workspace, spelling)
        else:
            matches[workspace, path] = (workspace, _path(physical))
    return set(matches.values())


class NameFileRead:
    """One snapshot's clear and possible files, from the published check, with exact assertion ownership.

    A memory's files count only from evidence the published check gathered under its text's current release,
    after any undo, released hold or arrival; otherwise its names await the next check. Nothing reads live file
    contents, and an ordinary count never constructs this view.
    """

    def __init__(self, reader, *, workspaces, roots, enabled_roots, consent, state='current', round=None):
        """``roots`` maps each registered workspace to its root, ``enabled_roots`` holds those of the enabled
        ones, the only roots a check looks in, and ``round`` is the read's ``NameRound``."""
        self.enabled_roots = root_parts(enabled_roots)
        if reader is None:
            raise NameFileError('file_checks_unavailable', 'File-name observations need the memory store; retry when it is ready.')
        self.reader, self.workspaces, self.roots = reader, tuple(workspaces), roots
        self.consent, self.state = consent, state
        self.round = NameRound(reader) if round is None else round
        if not self.round.complete or any(workspace not in self.round.projects for workspace in self.workspaces):
            raise NameFileError('file_checks_unavailable', 'A selected workspace is not in the published name '
                                'check yet; retry after the next check, which runs hourly and a few minutes after '
                                'Daecore starts.')
        self._records = None
        self._unchecked = set()
        self._as_of = self.round.finished_at(self.workspaces)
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
        round_id = self.round.round_id
        for batch in self.reader.iter_record_batches(batch_size=128, consent=self.consent, current_only=self.state == 'current'):
            check_read_budget()
            batch = [record for record in batch if not record.pending_winner_for and tracks_code_references(record)
                     and (self.state != 'retired' or not record.is_current)]
            if not batch:
                continue
            ids = [record.id for record in batch]
            events = self.reader.subject_events_for_records(ids, event_types=ASSERTION_BASIS_EVENT_TYPES)
            undone = self.reader.undone_effects(ids)
            captured = self.reader.name_round_assertions(round_id, ids)
            names = self.reader.name_round_names(round_id, ids)
            rows = self.reader.name_round_rows(round_id, ids, files=True)
            for record in batch:
                check_read_budget()
                basis = assertion_basis(record, events[record.id], undone[record.id])
                assertion = (record.id, basis.identity)
                if assertion not in captured:
                    # No published check has captured this text whole: its file names await one, except a path no
                    # project's root holds, which no check looks for.
                    if any(target.reference.kinds & {'path', 'filename'}
                           and not outside_every_root(target.reference, self.enabled_roots)
                           for target in current_targets(record, basis)):
                        unchecked.add(record.id)
                    continue
                matched = {}
                for target, result in names.get(assertion, ()):
                    if not target.reference.kinds & {'path', 'filename'} or result.state == 'set_aside':
                        continue
                    if result.release != basis.release:
                        unchecked.add(record.id)  # gathered under an earlier release: it awaits a check
                        continue
                    found = rows.get((*assertion, target.key), {})
                    for workspace in self._scopes(record, target):
                        row = found.get(workspace)
                        if row is None or row.release != basis.release or row.history.state == 'unknown':
                            unchecked.add(record.id)
                            continue
                        as_of = row.history.checked_finish if as_of is None else min(as_of, row.history.checked_finish)
                        if row.history.state != 'present':
                            continue
                        paths = row.files
                        if not paths and not target.reference.kinds & {'identifier', 'flag'}:
                            unchecked.add(record.id)
                        # A bare file name stays possible even when its own workspace holds one such
                        # file: the memory may mean a same-named file somewhere else.
                        clear = 'path' in target.reference.kinds and len(paths) == 1 and row.history.witness_path is not None
                        match = 'clear' if clear else 'possible'
                        for path in paths:
                            file = (workspace, path)
                            if matched.get(file) != 'clear':
                                matched[file] = match
                records[record.id] = matched
        self._records, self._unchecked, self._as_of = records, unchecked, as_of

    def _aliases(self, value, *, required):
        # Check availability before reading any rows. Close even an interrupted cursor
        # before the caller releases the snapshot.
        with ExitStack() as stack:
            listings = []
            for workspace in self.workspaces:
                listing = self.round.listing(workspace)
                if listing is None:
                    if not required:
                        continue
                    raise NameFileError('file_checks_unavailable', 'This spelling may use a file alias, and no check '
                                        'has listed that workspace\'s files yet; retry after its next check.')
                # Keep the root the published listing used, even if the registry changed.
                root, pairs = listing
                listings.append((workspace, root, stack.enter_context(closing(pairs))))
            return _matching_paths(value, ((workspace, root + '/' + logical, physical)
                                           for workspace, root, pairs in listings for logical, physical in pairs))

    def select(self, value, match=None):
        self.prepare()
        self._match = match
        available = {file for files in self._records.values() for file in files}
        candidates = _matching_paths(value, ((workspace, path, None) for workspace, path in available))
        normalized = _path(value)
        # An absolute physical path outside every selected logical root
        # cannot be an alias within those roots. Otherwise a completed
        # inventory may reveal an alias colliding with a physical suffix.
        # A listing's logical paths are under the root its check used, which may differ from the registered one.
        roots = {_path(root) for workspace in self.workspaces
                 for root in (self.roots[workspace], self.round.listing_root(workspace)) if root is not None}
        outside = _absolute(normalized) and not any(
            fold_path(normalized).startswith(fold_path(root) + '/') for root in roots)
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
