"""`daecore sources`: what Daecore reads, group by group, over the combined read model."""
from __future__ import annotations

import sys
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

from daecore import exit_codes, term
from daecore.cli import machine
from daecore.cli.source_output import render_watcher, source_app, source_names
from daecore.memory.native_folders import leaving_note
from daecore.status.sources import (
    SOURCES_SCHEMA_VERSION,
    SOURCES_TIMES,
    SourceSelectionError,
    build_sources_snapshot,
)
from daecore.workspace.scope import WorkspaceSelectorError

from .source_files import render_files

_NAMES_SHOWN = 5
# What a part of the report is called when it could not be read.
_UNAVAILABLE = {
    'workspaces': 'Workspace list unavailable',
    'consent': 'Agent memory connections unavailable',
    'discovery': 'Agent memory folder search unavailable',
    'policy': 'Automatic sync setting unavailable',
    'watcher': 'Live updates unavailable',
    'connections': 'Source connections unavailable',
}
# Parts told where they belong rather than at the top of the report.
_PLACED = frozenset({'workspaces', 'consent', 'discovery', 'eligibility', 'file_decisions'})


def _unavailable(name: str) -> str:
    return _UNAVAILABLE.get(name) or f"{name.replace('_', ' ').capitalize()} unavailable"


def _state(row) -> str | None:
    """A source's state when it is not simply connected; folders that are not connected are listed apart."""
    if row['lifecycle'] == 'disconnected':
        return 'not connected'
    if row['enabled'] == 'disabled':
        return 'disabled'
    return {
        'current': None,
        'pending': 'catch-up pending',
        'stale': 'catch-up needed',
        'disconnecting': 'disconnection pending',
        'unavailable': 'unavailable',
        'missing': 'folder missing',
        'invalid': 'source identity needs attention',
        'unknown': 'state unavailable',
    }.get(row['lifecycle'], 'not connected')


def _unrecognized(row) -> list[str]:
    """What a memory folder holds that Daecore has no rule for, which can mean the app moved it."""
    names = row.get('unrecognized') or ()
    if not names:
        return []
    more = f' and {len(names) - _NAMES_SHOWN} more' if len(names) > _NAMES_SHOWN else ''
    return [f"not recognized: {', '.join(names[:_NAMES_SHOWN])}{more}"]


def _counted(row, dot) -> str | None:
    """What a source holds, or ``None`` when it was not counted."""
    if row['kind'] != 'corpus':
        return None if row['imported_count'] is None else term.count(row['imported_count'], 'memory', 'memories')
    if row['searchable_files'] is None:
        return None
    return f"{term.count(row['searchable_files'], 'searchable file')} {dot} {term.count(row['indexed_count'], 'passage')}"


def _folders(row) -> list[str]:
    return [str(Path(path)) for path in row['paths']]


def _source_rows(row, name, dot, *, verbose):
    """One panel row per source; -v adds a workspace's folder beside it, and an agent memory's folders beneath it with
    what `daecore sync disconnect` takes."""
    gone, workspace = row.get('missing_folders') or (), row['kind'] == 'corpus'
    missing = f"{term.count(len(gone), 'folder')} missing" if gone and row['lifecycle'] != 'missing' else None
    details = [part for part in (_state(row), _counted(row, dot), missing) if part] or ['counts unavailable']
    beneath = []
    if verbose and workspace:
        details.extend(_folders(row))
    elif verbose:
        beneath = [*_folders(row), f"reference: {row['source_ref']}", *_unrecognized(row),
                   *(leaving_note(Path(item['path']), item['leaves_at']) for item in gone)]
    if row['repair'] and row['lifecycle'] != 'current':
        beneath.append(f"fix: {row['repair']}")
    return [(name, f' {dot} '.join(details)), *(('', line) for line in beneath)]


def _found_rows(row):
    """A memory folder that is not connected, with the command that connects it. A deliberate no gets no prompt to undo
    it, only what `sync connect` takes."""
    folders = _folders(row) or ['folder unknown']
    if row['availability'] != 'available':
        folders[-1] += ' (folder unavailable)'
    command = f"connect: {row['repair']}" if row['repair'] else f"reference: {row['source_ref']}"
    return [(source_app(row), folders[0]), *(('', line) for line in (*folders[1:], *_unrecognized(row), command))]


class _Report:
    """One report on screen: its groups share a label column, and each problem stands in the group it belongs to."""

    def __init__(self, payload, *, verbose: bool) -> None:
        self.payload, self.verbose = payload, verbose
        self.dot = term.glyph('·', sys.stdout)
        rows = payload['sources']
        self.workspaces = [row for row in rows if row['kind'] == 'corpus']
        native = [row for row in rows if row['kind'] == 'native']
        self.connected = [row for row in native if row['consent'] == 'consented']
        self.found = [row for row in native if row['consent'] != 'consented']
        self.names = source_names([*self.workspaces, *self.connected], self.dot)
        # A file listing or a path reads one workspace's files, and no agent memory.
        self.files_only = bool(payload['scope'].get('path') or payload['scope'].get('all_files'))

    def show(self) -> None:
        term.header('Sources', stream=sys.stdout)
        # What no group owns comes first, since the whole report depends on it.
        self._problems(name for name in self.payload['sections'] if name not in _PLACED)
        self._group('Workspaces', self.workspaces, ('workspaces',), empty='None added')
        rules_error = dict(self._errors(('eligibility',))).get('eligibility')
        for row in self.workspaces:
            render_files(row, self.dot, name=self.names[row['source_id']], rules_error=rules_error)
        if not self.files_only:
            self._group('Agent memory', self.connected, ('consent', 'discovery'), empty='None connected')
            self._unconnected()
        render_watcher(self.payload['watcher'], pending_unknown=self.payload['pending_unknown'], title='Live updates')
        self._close()

    def _errors(self, names) -> list[tuple[str, str]]:
        sections = ((name, self.payload['sections'].get(name)) for name in names)
        return [(name, section['error']) for name, section in sections if section and not section['complete']]

    def _problems(self, names) -> bool:
        errors = self._errors(names)
        for name, error in errors:
            term.step('warn', _unavailable(name), detail=error, stream=sys.stdout)
        return bool(errors)

    def _group(self, title, rows, sections, *, empty) -> None:
        """One kind of source as aligned rows, then what could not be read about it; ``empty`` when it has neither."""
        if rows:
            term.panel(title, [line for row in rows for line in _source_rows(
                row, self.names[row['source_id']], self.dot, verbose=self.verbose)], aligned_with=self.names.values(),
                       stream=sys.stdout)
        else:
            term.section(title, stream=sys.stdout)
        if not self._problems(sections) and not rows:
            term.step('info', empty, stream=sys.stdout)

    def _unconnected(self) -> None:
        """Memory folders agent apps keep that Daecore does not read: one line an app, or each with its command."""
        if self.verbose and self.found:
            term.panel('Found, not connected', [line for row in self.found for line in _found_rows(row)],
                       aligned_with=self.names.values(), stream=sys.stdout)
            return
        for app, count in Counter(source_app(row) for row in self.found).items():
            noun = f"{'more ' if self.connected else ''}{app} memory folder"
            term.step('info', f'{term.count(count, noun)} found, not connected',
                      detail=term.for_details('daecore sources -v'), stream=sys.stdout)

    def _close(self) -> None:
        payload = self.payload
        automatic = {True: 'on', False: 'off'}.get(payload['policy']['automatic'], 'unavailable')
        parts = [f'automatic sync {automatic}', term.count(len(self.workspaces), 'workspace')]
        if not self.files_only:
            parts.append(term.count(len(self.connected), 'agent memory source'))
        if not payload['complete']:
            parts.append('report incomplete')
        elif payload['needs_action']:
            parts.append('needs attention')
        term.summary(f' {self.dot} '.join(parts), ok=True if payload['complete'] and not payload['needs_action'] else None,
                     stream=sys.stdout)


def render_sources(payload, *, verbose=False):
    _Report(payload, verbose=verbose).show()


def cmd_sources(args) -> int:
    as_json = bool(getattr(args, 'json', False))
    asks_review = getattr(args, 'review', False) or getattr(args, 'test_ignore', None)
    try:
        if getattr(args, 'files', None) and not getattr(args, 'declare', None):
            raise SourceSelectionError('--files needs --declare PATH')
        if getattr(args, 'ignore', None) or getattr(args, 'declare', None):
            return _change(args, as_json)
        return _review(args, as_json) if asks_review else _report(args, as_json)
    except (SourceSelectionError, WorkspaceSelectorError) as exc:
        return _refused(str(exc), as_json, code='source_selection', exit_code=exit_codes.USAGE)
    except Exception as exc:  # noqa: BLE001 - a machine call always has one complete envelope
        return _refused(str(exc), as_json, label='Sources unavailable', exit_code=exit_codes.FAILED)


def _refused(reason: str, as_json: bool, *, exit_code: int, code: str | None = None, label: str | None = None) -> int:
    if as_json:
        machine.emit_error(reason, schema_version=SOURCES_SCHEMA_VERSION, **({'code': code} if code else {}))
    else:
        term.step('fail', label or reason, detail=reason if label else None, stream=sys.stderr)
    return exit_code


def _change(args, as_json: bool) -> int:
    from .source_changes import render_change, save_change

    try:
        with nullcontext() if as_json else term.waiting('Checking files'):
            change = save_change(args)
    except (SourceSelectionError, WorkspaceSelectorError):
        raise
    except (OSError, ValueError) as exc:
        return _refused(str(exc), as_json, code='settings_not_saved', label='Nothing was saved', exit_code=exit_codes.FAILED)
    if as_json:
        machine.emit_success(change.payload(), schema_version=SOURCES_SCHEMA_VERSION)
    else:
        render_change(change, verbose=bool(getattr(args, 'verbose', False)))
    return exit_codes.OK


def _review(args, as_json: bool) -> int:
    from daecore.status.source_review import build_review

    report = build_review(workspace=getattr(args, 'workspace', None), lines=getattr(args, 'test_ignore', None))
    if as_json:
        machine.emit_success(report, schema_version=SOURCES_SCHEMA_VERSION)
    else:
        from .source_review import render_review

        render_review(report)
    return exit_codes.OK


def _report(args, as_json: bool) -> int:
    with nullcontext() if as_json else term.waiting('Reading sources'):
        payload = build_sources_snapshot(workspace=getattr(args, 'workspace', None),
                                         source_path=getattr(args, 'path', None),
                                         include_all=bool(getattr(args, 'all', False)))
    if as_json:
        _emit(payload)
    else:
        render_sources(payload, verbose=bool(getattr(args, 'verbose', False)))
    if not payload['complete']:
        return exit_codes.PARTIAL
    return exit_codes.DRIFT if payload['needs_action'] else exit_codes.OK


def _emit(payload) -> None:
    from daecore.time_utils import calendar, shown_times

    shown = shown_times(payload, SOURCES_TIMES, calendar())
    problem = ('source information is incomplete' if not payload['complete'] else
               'source state needs attention' if payload['needs_action'] else None)
    if problem is None:
        machine.emit_success(shown, schema_version=SOURCES_SCHEMA_VERSION)
    else:
        machine.emit_error(problem, schema_version=SOURCES_SCHEMA_VERSION, **shown)


__all__ = ['cmd_sources', 'render_sources']
