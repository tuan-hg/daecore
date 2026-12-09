"""Source selection and compact rendering over the combined read model."""
from __future__ import annotations

import sys
from contextlib import nullcontext
from pathlib import Path

from daecore import exit_codes, term
from daecore.cli import machine
from daecore.cli.source_output import render_watcher, source_app, source_name
from daecore.file_status import describe
from daecore.memory.native_folders import leaving_note
from daecore.status.sources import (
    SOURCES_SCHEMA_VERSION,
    SOURCES_TIMES,
    SourceSelectionError,
    build_sources_snapshot,
)
from daecore.workspace.scope import WorkspaceSelectorError

_NAMES_SHOWN = 5
# What a part of the report is called when it could not be read.
_UNAVAILABLE = {
    'workspaces': 'Workspace list unavailable',
    'consent': 'Agent memory connections unavailable',
    'discovery': 'Agent memory folder search unavailable',
    'policy': 'Automatic sync setting unavailable',
    'watcher': 'Live updates unavailable',
    'connections': 'Source connections unavailable',
    'eligibility': 'Current rules unavailable',
}
# Parts told where they belong rather than at the top of the report.
_PLACED = frozenset({'workspaces', 'consent', 'discovery', 'eligibility', 'file_decisions'})
# Each kind of review suggestion as a counted noun, in the order the discovery page lists them.
_SUGGESTIONS = {
    'copy': ('copy', 'copies'),
    'older_version': ('older version', 'older versions'),
    'nearly_empty': ('nearly empty file', 'nearly empty files'),
    'no_readable_sentences': ('file with no readable sentences', 'files with no readable sentences'),
    'looks_like_machine_output': ('file that looks like machine output', 'files that look like machine output'),
}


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


def _state_label(state, read_notes):
    if state == 'indexed' and 'partial' in read_notes:
        label = 'partially indexed'
    else:
        label = state.replace('_', ' ')
    return f'{label} from a damaged file' if 'recovered' in read_notes else label


def _entry_details(item, dot, since):
    if item['kind'] == 'folder':
        return f"cannot list this folder since {since}", None
    state = item['state']
    details = [_state_label(state, item['read_notes'])]
    cause = describe(item['cause']) if item['cause'] and (state != 'indexed' or item['pending']) else None
    if state == 'indexed' and item['pending'] == 'read' and cause == 'queued':
        cause = 'queued for a read'
    dated = item['since'] and (state in {'out_of_date', 'not_indexed_yet'} or item['pending'])
    if cause and dated and cause.startswith('queued'):
        details.append(f'{cause} since {since}')
    else:
        details.extend(part for part in (cause, f'since {since}' if dated else None) if part)
    if state == 'out_of_date':
        details.append('search uses the previous version')
    if item['read_notes']:
        notes = item['notes']
        details.extend(f"{str(note).replace('_', ' ')} not indexed" for note in notes.get('omissions', ()))
        for key, label in (('skipped_records', 'not indexed'), ('malformed_records', 'damaged, not indexed')):
            if n := notes.get(key):
                details.append(f"{term.count(n, 'record')} {label}")
        if isinstance(notes.get('recovered'), str):
            details.append(notes['recovered'])
    if n := item['notes'].get('replaced_count'):
        details.append(f"{term.count(n, 'unreadable character')} replaced")
    if item['passage_count'] is not None:
        details.append(term.count(item['passage_count'], 'passage'))
    return f' {dot} '.join(details), item['fix']


def _render_entry(item, dot):
    since = term.format_when(item['since']) if item['since'] else None
    detail, fix = _entry_details(item, dot, since)
    term.step('warn' if item['needs_attention'] else 'info', item['source_path'],
              detail=detail, fix=fix, keep_together=(f'queued since {since}', f'since {since}') if since else (),
              stream=sys.stdout)


def _unrecognized(row) -> str | None:
    """What a memory folder holds that Daecore has no rule for, which can mean the app moved it."""
    names = row.get('unrecognized') or ()
    if not names:
        return None
    more = f' and {len(names) - _NAMES_SHOWN} more' if len(names) > _NAMES_SHOWN else ''
    return f"not recognized: {', '.join(names[:_NAMES_SHOWN])}{more}"


def _workspace_names(corpus) -> dict:
    """Each workspace's name, with its suffix when another workspace has the same name, as `add` prints it."""
    from collections import Counter

    from daecore.workspace.identity import qualified_name

    taken = Counter(row['display_attribution'] for row in corpus)
    return {id(row): qualified_name(row['display_attribution'], row['workspace_id'])
            if taken[row['display_attribution']] > 1 and row.get('workspace_id') else row['display_attribution']
            for row in corpus}


def _source_rows(row, dot, *, verbose, name=None):
    """One panel row per source, under ``name`` when given; -v adds its folders."""
    details = [state] if (state := _state(row)) else []
    if row['kind'] == 'corpus' and row['searchable_files'] is not None:
        details.append(f"{term.count(row['searchable_files'], 'searchable file')} {dot} "
                       f"{term.count(row['indexed_count'], 'passage')}")
    elif row['kind'] == 'native' and row['imported_count'] is not None:
        details.append(term.count(row['imported_count'], 'memory', 'memories'))
    missing = row.get('missing_folders') or ()
    if missing and row['lifecycle'] != 'missing':
        details.append(f"{term.count(len(missing), 'folder')} missing")
    if not details:
        details.append('counts unavailable')
    folders = [str(Path(path)) for path in row['paths']] if verbose else []
    if row['kind'] == 'corpus':
        details.extend(folders)
        folders = []
    elif verbose:
        # What `daecore sync disconnect` takes.
        folders.append(f"reference: {row['source_ref']}")
        if unknown := _unrecognized(row):
            folders.append(unknown)
        folders.extend(leaving_note(Path(item['path']), item['leaves_at']) for item in missing)
    rows = [(name or source_name(row, dot), f' {dot} '.join(details)), *(('', folder) for folder in folders)]
    if row['repair'] and row['lifecycle'] != 'current':
        rows.append(('', f"fix: {row['repair']}"))
    return rows


def _render_unconnected(found, *, verbose, listed) -> None:
    """Memory folders agent apps keep that Daecore does not read: one line, or each with its command."""
    if verbose:
        rows = []
        for row in found:
            folders = [str(Path(path)) for path in row['paths']] or ['folder unknown']
            if row['availability'] != 'available':
                folders[-1] += ' (folder unavailable)'
            rows.extend([(source_app(row), folders[0]), *(('', folder) for folder in folders[1:])])
            if unknown := _unrecognized(row):
                rows.append(('', unknown))
            # A deliberate no gets no prompt to undo it, only what `sync connect` takes.
            rows.append(('', f"connect: {row['repair']}" if row['repair'] else f"reference: {row['source_ref']}"))
        term.panel('Found, not connected', rows, stream=sys.stdout)
        return
    apps: dict[str, int] = {}
    for row in found:
        apps[source_app(row)] = apps.get(source_app(row), 0) + 1
    for app, count in apps.items():
        noun = f"{'more ' if listed else ''}{app} memory folder"
        term.step('info', f'{term.count(count, noun)} found, not connected',
                  detail=term.for_details('daecore sources -v'), stream=sys.stdout)


def _eligibility_phrase(eligibility) -> str:
    """Which rule includes the file now, or why none does."""
    if eligibility['lane'] == 'declared':
        also = eligibility['also_declared_by']
        return f"included by declared source {eligibility['declared_by']}" + (
            f" (also selected by {', '.join(also)})" if also else '')
    if eligibility['lane'] == 'discovered':
        return 'included by automatic discovery'
    if rule := eligibility.get('ignore_rule'):
        if rule['pattern'] is not None:
            return f"ignored by the rule {rule['pattern']!r} in {rule['source']}"
        return f"ignored: {rule['path']} is a linked Git worktree"
    if eligibility.get('state') == 'ignored':
        return f"ignored: {eligibility['reason']}"
    return eligibility['reason']


def _signal_counts(counts, dot) -> str:
    """Each kind of review suggestion with its file count, in the order the discovery page lists them."""
    order = list(_SUGGESTIONS)
    return f' {dot} '.join(
        term.count(n, *_SUGGESTIONS[signal]) if signal in _SUGGESTIONS else
        f"{term.count(n, 'file')} {signal.replace('_', ' ')}"
        for signal, n in sorted(counts.items(), key=lambda item: (
            order.index(item[0]) if item[0] in order else len(order), item[0])))


def _suggestions(row, dot) -> str | None:
    """Each kind of review suggestion with its file count, or that the counts are unknown; None when none."""
    review = term.for_details('daecore sources --review')
    counts = row.get('suggestions')
    if counts:
        return f'{_signal_counts(counts, dot)} {dot} {review}'
    if 'suggestions' in row and counts is None and row['availability'] == 'available' and row['enabled'] != 'disabled':
        return f'counts unavailable {dot} {review}'
    return None


def _render_files(row, dot, *, name, rules_error=None) -> None:
    """A workspace's files under its name: the problems or the files asked for, then the empty files it left out
    and its review suggestions. Nothing when there is nothing to show."""
    decisions = row['decisions']
    eligibility = row.get('eligibility')
    path = row.get('path_unavailable')
    entries = decisions['entries'] if decisions else []
    truncated = bool(decisions and decisions['entries_truncated'])
    empty = decisions['empty_files'] if decisions and decisions['entry_scope'] == 'attention' else 0
    suggestions = _suggestions(row, dot)
    if not (row['decisions_error'] or rules_error or path or entries or eligibility or truncated or empty
            or suggestions):
        return
    term.section(f'Files in {name}', stream=sys.stdout)
    if row['decisions_error']:
        term.step('warn', 'File list unavailable', detail=row['decisions_error'], stream=sys.stdout)
    if rules_error:
        term.step('warn', _unavailable('eligibility'), detail=rules_error, stream=sys.stdout)
    if path:
        term.step('info', path, detail='file status unavailable while this workspace is offline',
                  fix=row['repair'], stream=sys.stdout)
    for item in entries:
        _render_entry(item, dot)
    if eligibility:
        current = _eligibility_phrase(eligibility)
        if decisions and decisions['entries']:
            term.paragraph(current, indent=4, stream=sys.stdout)
        else:
            if decisions and eligibility['lane']:
                current += ' (not indexed yet)'
            term.step('info', eligibility['path'], detail=current, stream=sys.stdout)
    if truncated:
        from daecore.workspace.scope import command_argument

        term.step('info', f"{decisions['remaining']:,} more",
                  detail=f"to show all, run `daecore sources -w {command_argument(row['source_ref'])} --all`",
                  stream=sys.stdout)
    if empty:
        term.step('info', f"{term.count(empty, 'empty file')} left out", stream=sys.stdout)
    if suggestions:
        term.step('info', 'Suggestions', detail=suggestions, stream=sys.stdout)


def _errors(payload, names) -> list[tuple[str, str]]:
    return [(name, section['error']) for name in names
            if not (section := payload['sections'].get(name, {'complete': True}))['complete']]


def _render_group(title, rows, errors, dot, *, verbose, empty, names=None) -> None:
    """One kind of source as aligned rows, then what could not be read about it; ``empty`` when it has neither."""
    if rows:
        term.panel(title, [line for row in rows for line in _source_rows(
            row, dot, verbose=verbose, name=(names or {}).get(id(row)))], stream=sys.stdout)
    else:
        term.section(title, stream=sys.stdout)
    for name, error in errors:
        term.step('warn', _unavailable(name), detail=error, stream=sys.stdout)
    if not rows and not errors:
        term.step('info', empty, stream=sys.stdout)


def render_sources(payload, *, verbose=False):
    dot = term.glyph('·', sys.stdout)
    term.header('Sources', stream=sys.stdout)
    # What no group owns comes first, since the whole report depends on it.
    for name, section in payload['sections'].items():
        if not section['complete'] and name not in _PLACED:
            term.step('warn', _unavailable(name), detail=section['error'], stream=sys.stdout)
    corpus = [row for row in payload['sources'] if row['kind'] == 'corpus']
    native = [row for row in payload['sources'] if row['kind'] == 'native']
    connected = [row for row in native if row['consent'] == 'consented']
    found = [row for row in native if row['consent'] != 'consented']
    # A file listing or a path reads one workspace's files, and no agent memory.
    files_only = bool(payload['scope'].get('path') or payload['scope'].get('all_files'))
    names = _workspace_names(corpus)
    _render_group('Workspaces', corpus, _errors(payload, ('workspaces',)), dot, verbose=verbose, empty='None added',
                  names=names)
    rules_error = dict(_errors(payload, ('eligibility',))).get('eligibility')
    for row in corpus:
        _render_files(row, dot, name=names[id(row)], rules_error=rules_error)
    if not files_only:
        _render_group('Agent memory', connected, _errors(payload, ('consent', 'discovery')), dot, verbose=verbose,
                      empty='None connected')
        if found:
            _render_unconnected(found, verbose=verbose, listed=bool(connected))
    render_watcher(payload['watcher'], pending_unknown=payload['pending_unknown'], title='Live updates')
    automatic = payload['policy']['automatic']
    parts = [f"automatic sync {'on' if automatic is True else 'off' if automatic is False else 'unavailable'}",
             term.count(len(corpus), 'workspace')]
    if not files_only:
        parts.append(term.count(len(connected), 'agent memory source'))
    summary = f' {dot} '.join(parts)
    suffix = (f' {dot} report incomplete' if not payload['complete'] else
              f' {dot} needs attention' if payload['needs_action'] else '')
    term.summary(summary + suffix, ok=True if payload['complete'] and not payload['needs_action'] else None,
                 stream=sys.stdout)


def cmd_sources(args) -> int:
    try:
        if getattr(args, 'review', False) or getattr(args, 'test_ignore', None):
            from daecore.status.source_review import build_review

            report = build_review(workspace=getattr(args, 'workspace', None), lines=getattr(args, 'test_ignore', None))
            if getattr(args, 'json', False):
                machine.emit_success(report, schema_version=SOURCES_SCHEMA_VERSION)
            else:
                _render_review(report)
            return exit_codes.OK
        with nullcontext() if getattr(args, 'json', False) else term.waiting('Reading sources'):
            payload = build_sources_snapshot(
                workspace=getattr(args, 'workspace', None), source_path=getattr(args, 'path', None),
                include_all=bool(getattr(args, 'all', False)),
            )
    except (SourceSelectionError, WorkspaceSelectorError) as exc:
        if getattr(args, 'json', False):
            machine.emit_error(str(exc), schema_version=SOURCES_SCHEMA_VERSION, code='source_selection')
        else:
            term.step('fail', str(exc), stream=sys.stderr)
        return exit_codes.USAGE
    except Exception as exc:  # noqa: BLE001 - a machine call always has one complete envelope
        if getattr(args, 'json', False):
            machine.emit_error(str(exc), schema_version=SOURCES_SCHEMA_VERSION)
        else:
            term.step('fail', 'Sources unavailable', detail=str(exc), stream=sys.stderr)
        return exit_codes.FAILED
    result = (exit_codes.PARTIAL if not payload['complete'] else
              exit_codes.DRIFT if payload['needs_action'] else exit_codes.OK)
    if getattr(args, 'json', False):
        from daecore.time_utils import calendar, shown_times

        shown = shown_times(payload, SOURCES_TIMES, calendar())
        if result == exit_codes.OK:
            machine.emit_success(shown, schema_version=SOURCES_SCHEMA_VERSION)
        else:
            machine.emit_error('source information is incomplete' if not payload['complete'] else
                               'source state needs attention', schema_version=SOURCES_SCHEMA_VERSION, **shown)
    else:
        render_sources(payload, verbose=bool(getattr(args, 'verbose', False)))
    return result


def _evidence(file, dot) -> str:
    """Why one file was flagged, then whether a memory cites it and whether anything links to it."""
    evidence = []
    for signal, facts in file['signals'].items():
        label = signal.replace('_', ' ')
        if 'path' in facts:
            shared = term.count(facts['shared_units'], 'matching unit')
            label += f" of {facts['path']} ({facts['share']:.0%}, {shared})"
        elif 'words' in facts:
            label += f" ({term.count(facts['words'], 'word')})"
        elif 'templates' in facts:
            label += f" ({term.count(facts['templates'], 'template')} across {term.count(facts['lines'], 'line')})"
        else:
            label += f" ({facts['sentence_line_share']:.1%} of {term.count(facts['lines'], 'line')} are sentence-like)"
        evidence.append(label)
    if file['memory_cites']:
        evidence.append('cited by a memory')
    if not file['has_inbound_reference']:
        evidence.append('nothing refers to it')
    return f' {dot} '.join(evidence)


def _render_review(report):
    """`--review`: each workspace's flagged groups with every file's evidence, then the ignore lines to paste.
    `--test-ignore`: what the tested lines would exclude, keep and bring back. Lines are written whole, so a path
    or a line to paste is never broken."""
    import json

    dot = term.glyph('·', sys.stdout)

    def show(line, indent):
        term.emit_line(' ' * indent + line, stream=sys.stdout, required=True)

    term.header('Sources', stream=sys.stdout)
    workspaces = report['workspaces']
    if any('lines' in workspace for workspace in workspaces):
        totals = dict.fromkeys(('excluded', 'kept', 'newly_included'), 0)
        for workspace in workspaces:
            term.section(f"Ignore lines tested in {workspace['name']}", stream=sys.stdout)
            for key in totals:
                totals[key] += len(workspace[key])
                if workspace[key]:
                    show(f"{key.replace('_', ' ').capitalize()} {dot} {term.count(len(workspace[key]), 'file')}", 2)
                    for path in workspace[key]:
                        show(path, 4)
            if not any(workspace[key] for key in totals):
                term.step('info', 'No files', stream=sys.stdout)
        term.summary(f"{term.count(totals['excluded'], 'file')} excluded {dot} {totals['kept']:,} kept {dot} "
                     f"{totals['newly_included']:,} newly included", notes=('daecore.toml is unchanged',),
                     stream=sys.stdout)
        return
    for workspace in workspaces:
        term.section(f"Suggestions in {workspace['name']}", stream=sys.stdout)
        lines = []
        for group in workspace['groups']:
            extent = (f"{group['selected_flagged_count']:,} of {term.count(group['selected_count'], 'selected file')} "
                      'flagged' if group['selected_count'] is not None else 'current selection incomplete')
            show(f"{group['path']} {dot} {extent} {dot} {_signal_counts(group['signal_counts'], dot)}", 2)
            for file in group['files']:
                show(f"{file['path']} — {_evidence(file, dot)}", 4)
                for facts in file['signals'].values():
                    for passage in facts.get('passages', ()):
                        show(f"unit {passage['unit']} also appears as unit {passage['other_unit']} in "
                             f"{facts['path']}: {passage['text']}", 6)
            if group['declaration']:
                cited = any(file['memory_cites'] for file in group['files'])
                show(f"{'Selected by declaration' if cited else 'Narrow the declaration'} {group['declaration']}", 4)
                if source := group.get('current_declaration'):
                    show('path = ' + json.dumps(source['path'], ensure_ascii=False), 6)
                    if source['files']:
                        show('files = ' + json.dumps(source['files'], ensure_ascii=False), 6)
            elif group['ignore_line']:
                lines.append(group['ignore_line'])
        for path in workspace['not_fully_compared']:
            show(f"{path} — not fully compared: most of its units are in more than "
                 f"{term.count(workspace['unit_file_cap'], 'file')}", 2)
        if not workspace['groups'] and not workspace['not_fully_compared']:
            term.step('info', 'No files suggested for review', stream=sys.stdout)
        if lines:
            # One block, as written: it pastes into the workspace's ignore patterns in daecore.toml.
            show('Suggested ignore patterns', 2)
            for line in lines:
                show(json.dumps(line, ensure_ascii=False) + ',', 4)
    flagged = sum(workspace['flagged_count'] for workspace in workspaces)
    where = f" in {term.count(len(workspaces), 'workspace')}" if len(workspaces) > 1 else ''
    term.summary(f"{term.count(flagged, 'file')} suggested for review{where}" if flagged else
                 'No files suggested for review', stream=sys.stdout)
