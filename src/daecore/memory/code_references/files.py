"""The published check's file matches, shared by exact filters and grouped counts."""
from __future__ import annotations

import posixpath
import re
from contextlib import ExitStack, closing
from dataclasses import dataclass
from datetime import UTC, datetime

from daecore.documents.resolution import fold_path
from daecore.memory.code_references.published_round import NameRound
from daecore.memory.code_references.targets import (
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


class _Spelling:
    """A file as a reader wrote it: a whole path, or the end of one."""

    def __init__(self, value):
        self.value, self.folded = value, fold_path(value)
        self.partial = not _absolute(value)

    def is_exactly(self, path):
        return path == self.value or self.partial and path.endswith('/' + self.value)

    def differs_only_by_case(self, path):
        folded = fold_path(path)
        return folded == self.folded or self.partial and folded.endswith('/' + self.folded)


def _matching_paths(value, candidates):
    """Keep only matches. An exact spelling anywhere supersedes all case fallbacks."""
    value = _path(value)
    if value == '..' or value.startswith('../'):
        return set()
    wanted, exact, fallback = _Spelling(value), {}, {}
    for workspace, spelling, physical in candidates:
        check_read_budget()
        path = _path(spelling)
        if wanted.is_exactly(path):
            matches = exact
        elif not exact and wanted.differs_only_by_case(path):
            matches = fallback
        else:
            continue
        # A repeated normalized alias replaces its earlier destination, even if the
        # last file has no memories. Physical candidates keep their original identity.
        if physical is None:
            matches[workspace, spelling] = (workspace, spelling)
        else:
            matches[workspace, path] = (workspace, _path(physical))
    return set((exact or fallback).values())


def _keep_clearest(files, file, match):
    """Several names can lead to one file; a clear match stays clear."""
    if files.get(file) != 'clear':
        files[file] = match


@dataclass(frozen=True, slots=True)
class _Memory:
    """One memory while its names are read: which release its evidence needs, and the files found so far."""
    id: str
    workspace_id: str
    release: object
    files: dict


class _Gathering:
    """Read every memory's files from one published round. A view takes the result only once it is whole."""

    def __init__(self, view, as_of):
        self.view, self.reader, self.round_id = view, view.reader, view.round.round_id
        self.records, self.unchecked, self.as_of = {}, set(), as_of

    def run(self):
        view = self.view
        for batch in self.reader.iter_record_batches(batch_size=128, consent=view.consent,
                                                     current_only=view.state == 'current'):
            check_read_budget()
            batch = [record for record in batch if self._counts(record)]
            if batch:
                self._read(batch)

    def _counts(self, record):
        if record.pending_winner_for or not tracks_code_references(record):
            return False
        return self.view.state != 'retired' or not record.is_current

    def _read(self, batch):
        reader, ids = self.reader, [record.id for record in batch]
        events = reader.subject_events_for_records(ids, event_types=ASSERTION_BASIS_EVENT_TYPES)
        undone = reader.undone_effects(ids)
        captured = reader.name_round_assertions(self.round_id, ids)
        names = reader.name_round_names(self.round_id, ids)
        rows = reader.name_round_rows(self.round_id, ids, files=True)
        for record in batch:
            check_read_budget()
            basis = assertion_basis(record, events[record.id], undone[record.id])
            assertion = (record.id, basis.identity)
            if assertion not in captured:
                self._note_uncaptured(record, basis)
                continue
            memory = _Memory(record.id, record.workspace_id, basis.release, {})
            for target, result in names.get(assertion, ()):
                self._add_name(memory, target, result, rows.get((*assertion, target.key), {}))
            self.records[record.id] = memory.files

    def _note_uncaptured(self, record, basis):
        # No published check has captured this text whole: its file names await one, except a path no
        # project's root holds, which no check looks for.
        if any(not outside_every_root(target.reference, self.view.enabled_roots)
               for target in current_targets(record, basis)):
            self.unchecked.add(record.id)

    def _add_name(self, memory, target, result, rows):
        if result.state == 'set_aside':
            return
        if result.release != memory.release:
            self.unchecked.add(memory.id)  # gathered under an earlier release: it awaits a check
            return
        by_path = 'path' in target.reference.kinds
        # A bare file name is looked for only where the memory was written.
        for workspace in self.view.workspaces:
            if by_path or workspace == memory.workspace_id:
                self._add_files(memory, by_path, workspace, rows.get(workspace))

    def _add_files(self, memory, by_path, workspace, row):
        if row is None or row.release != memory.release or row.history.state == 'unknown':
            self.unchecked.add(memory.id)
            return
        checked = row.history.checked_finish
        self.as_of = checked if self.as_of is None else min(self.as_of, checked)
        if row.history.state != 'present':
            return
        if not row.files:
            self.unchecked.add(memory.id)
        # A bare file name stays possible even when its own workspace holds one such
        # file: the memory may mean a same-named file somewhere else.
        clear = by_path and len(row.files) == 1 and row.history.witness_path is not None
        for path in row.files:
            _keep_clearest(memory.files, (workspace, path), 'clear' if clear else 'possible')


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

    @property
    def ready(self):
        return self._records is not None

    def prepare(self):
        if self._records is not None:
            return
        gathering = _Gathering(self, self._as_of)
        if self.workspaces:
            gathering.run()
        self._records, self._unchecked, self._as_of = gathering.records, gathering.unchecked, gathering.as_of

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
            if self._selects(file, match):
                _keep_clearest(result, file[1], match)
        return result

    def _selects(self, file, match):
        return (self._selected is None or file in self._selected) and self._match in (None, match)

    def matching_ids(self):
        self.prepare()
        return tuple(record_id for record_id in self._records if self.files(record_id))

    def matches(self, record_id):
        return bool(self.files(record_id))

    def metadata(self):
        self.prepare()
        return {'files_checked_at': format_time(datetime.fromtimestamp(self._as_of, UTC)) if self._as_of is not None else None,
                'files_unchecked': len(self._unchecked)}
