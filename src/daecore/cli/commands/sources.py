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


def _state(row) -> str:
    """A connected source's state; folders that are not connected are listed apart."""
    if row['lifecycle'] == 'disconnected':
        return 'not connected'
    if row['enabled'] == 'disabled':
        return 'disabled'
    return {
        'current': 'connected',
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
        label = 'Partially indexed'
    else:
        label = state.replace('_', ' ').capitalize()
    return f'{label} from a damaged file' if 'recovered' in read_notes else label


def _entry_details(item, dot, since):
    if item['kind'] == 'folder':
        return f"Cannot list this folder since {since}", None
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


def _source_rows(row, dot, *, verbose):
    """One panel row per source; -v adds its folders."""
    details = [_state(row)]
    if row['kind'] == 'corpus' and row['searchable_files'] is not None:
        details.append(f"{term.count(row['searchable_files'], 'searchable file')} {dot} "
                       f"{term.count(row['indexed_count'], 'passage')}")
    elif row['kind'] == 'native' and row['imported_count'] is not None:
        details.append(term.count(row['imported_count'], 'memory', 'memories'))
    missing = row.get('missing_folders') or ()
    if missing and row['lifecycle'] != 'missing':
        details.append(f"{term.count(len(missing), 'folder')} missing")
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
    rows = [(source_name(row, dot), f' {dot} '.join(details)), *(('', folder) for folder in folders)]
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


def _render_decisions(row, dot) -> None:
    """A workspace's stored file decisions that need attention, or the ones asked for."""
    if row['decisions_error']:
        term.step('warn', f"File decisions unavailable for {row['display_attribution']}",
                  detail=row['decisions_error'], stream=sys.stdout)
    decisions = row['decisions']
    eligibility = row.get('eligibility')
    if path := row.get('path_unavailable'):
        term.step('info', path, detail='file status unavailable while this workspace is offline',
                  fix=row['repair'], stream=sys.stdout)
    if not eligibility and (not decisions or not (decisions['entries'] or decisions['entries_truncated'])):
        return
    term.section('Needs attention' if decisions and decisions['entry_scope'] == 'attention' else
                 f"Files in {row['display_attribution']}", stream=sys.stdout)
    for item in decisions['entries'] if decisions else ():
        _render_entry(item, dot)
    if eligibility:
        current = _eligibility_phrase(eligibility)
        if decisions and decisions['entries']:
            term.paragraph(current, indent=4, stream=sys.stdout)
        else:
            if decisions and eligibility['lane']:
                current += ' (not indexed yet)'
            term.step('info', eligibility['path'], detail=current, stream=sys.stdout)
    if decisions and decisions['entries_truncated']:
        from daecore.workspace.scope import command_argument

        term.step('info', f"{decisions['remaining']:,} more",
                  detail=f"to show all, run `daecore sources -w {command_argument(row['source_ref'])} --all`",
                  stream=sys.stdout)


def render_sources(payload, *, verbose=False):
    dot = term.glyph('·', sys.stdout)
    term.header('Sources', stream=sys.stdout)
    corpus = [row for row in payload['sources'] if row['kind'] == 'corpus']
    native = [row for row in payload['sources'] if row['kind'] == 'native']
    connected = [row for row in native if row['consent'] == 'consented']
    found = [row for row in native if row['consent'] != 'consented']
    for label, rows, sections in (('Workspaces', corpus, ('workspaces',)),
                                  ('Agent memory', connected, ('consent', 'discovery'))):
        if rows:
            if label == 'Workspaces':
                for row in rows:
                    term.panel('Workspace', _source_rows(row, dot, verbose=verbose), stream=sys.stdout)
                    _render_decisions(row, dot)
                    decisions = row['decisions']
                    if decisions and decisions['entry_scope'] == 'attention' and decisions['empty_files']:
                        term.step('info', f"{term.count(decisions['empty_files'], 'empty file')} left out",
                                  stream=sys.stdout)
                    for signal, count in sorted((row.get('suggestions') or {}).items()):
                        parts = term.count(count, 'file'), signal.replace('_', ' '), term.for_details('daecore sources --review')
                        term.paragraph(f' {dot} '.join(parts), indent=4, stream=sys.stdout)
                    if ('suggestions' in row and row['suggestions'] is None and row['availability'] == 'available'
                            and row['enabled'] != 'disabled'):
                        term.paragraph(f"Review counts unavailable {dot} {term.for_details('daecore sources --review')}",
                                       indent=4, stream=sys.stdout)
            else:
                term.panel(label, [line for row in rows for line in _source_rows(row, dot, verbose=verbose)],
                           stream=sys.stdout)
            continue
        incomplete = any(not payload['sections'].get(name, {'complete': True})['complete'] for name in sections)
        term.section(label, stream=sys.stdout)
        term.step('warn' if incomplete else 'info',
                  'Source list unavailable' if incomplete else 'None connected', stream=sys.stdout)
    if found:
        _render_unconnected(found, verbose=verbose, listed=bool(connected))
    for name, section in payload['sections'].items():
        if not section['complete'] and name != 'file_decisions':
            term.step('warn', f"{name.replace('_', ' ').capitalize()} unavailable",
                      detail=section['error'], stream=sys.stdout)
    if payload['scope']['workspace_id'] and (payload['watcher'] or payload['pending_unknown']):
        term.section('Live updates', stream=sys.stdout)
    render_watcher(payload['watcher'], pending_unknown=payload['pending_unknown'])
    automatic = payload['policy']['automatic']
    summary = (f"automatic sync {'on' if automatic is True else 'off' if automatic is False else 'unavailable'} "
               f"{dot} {term.count(len(corpus), 'workspace')} {dot} "
               f"{term.count(len(connected), 'agent memory source')}")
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


def _render_review(report):
    import json

    def show(line):
        term.emit_line(line, stream=sys.stdout, required=True)

    for workspace in report['workspaces']:
        term.section(workspace['name'], stream=sys.stdout)
        if 'lines' in workspace:
            for key in ('excluded', 'kept', 'newly_included'):
                show(key.replace('_', ' ').capitalize())
                for path in workspace[key]:
                    show(f'  {path}')
            continue
        show(term.count(workspace['flagged_count'], 'file') + ' suggested for review')
        lines = []
        for group in workspace['groups']:
            extent = (f"{group['selected_flagged_count']} flagged of {group['selected_count']} currently selected"
                      if group['selected_count'] is not None else 'current selection incomplete')
            show(f"{group['path']} ({extent})")
            show('  ' + ', '.join(f"{count} {name.replace('_', ' ')}" for name, count in group['signal_counts'].items()))
            for file in group['files']:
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
                show(f"  {file['path']} — " + ', '.join(evidence))
                for facts in file['signals'].values():
                    for passage in facts.get('passages', ()):
                        show(f"    Unit {passage['unit']} also appears as unit {passage['other_unit']} in "
                              f"{facts['path']}: {passage['text']}")
            if group['declaration']:
                cited = any(file['memory_cites'] for file in group['files'])
                instruction = 'Selected by declaration' if cited else 'Narrow the declaration'
                show(f"  {instruction} {group['declaration']}")
                if source := group.get('current_declaration'):
                    show('    path = ' + json.dumps(source['path'], ensure_ascii=False))
                    if source['files']:
                        show('    files = ' + json.dumps(source['files'], ensure_ascii=False))
            elif group['ignore_line']:
                lines.append(group['ignore_line'])
        for path in workspace['not_fully_compared']:
            show(f'  {path} — not fully compared (unit file cap {workspace["unit_file_cap"]})')
        if lines:
            show('Suggested ignore patterns')
            for line in lines:
                show('  ' + json.dumps(line, ensure_ascii=False) + ',')
