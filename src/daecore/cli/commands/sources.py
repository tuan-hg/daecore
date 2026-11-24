"""Source selection and compact rendering over the combined read model."""
from __future__ import annotations

import sys
from contextlib import nullcontext
from pathlib import Path

from daecore import exit_codes, term
from daecore.cli import machine
from daecore.cli.source_output import render_watcher, source_app, source_name
from daecore.memory.native_folders import leaving_note
from daecore.status.sources import (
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


def _admission_phrase(item) -> str:
    """Why discovery kept or excluded a file, as a person would say it."""
    reason = item['reason']
    if item['stage'] == 'stage2':
        return 'structural document'
    if item['flagged']:
        return 'low confidence'
    if item['stage'] == 'stage3':
        return 'like your useful documents' if item['verdict'] == 'admit' else 'like noise'
    return reason


def _decision(item) -> tuple[str, str]:
    """One stored file decision: its state and the reason in plain words."""
    if item['entry_kind'] == 'admission':
        return ('kept' if item['verdict'] == 'admit' else 'excluded'), _admission_phrase(item)
    reason = item['reason'].replace('_', ' ')
    if item['entry_kind'] == 'walker':
        return 'excluded', reason
    return (item['parser_disposition'] or 'recorded'), reason


def _unrecognized(row) -> str | None:
    """What a memory folder holds that Daecore has no rule for, which can mean the app moved it."""
    names = row.get('unrecognized') or ()
    if not names:
        return None
    more = f' and {len(names) - _NAMES_SHOWN} more' if len(names) > _NAMES_SHOWN else ''
    return f"not recognized: {', '.join(names[:_NAMES_SHOWN])}{more}"


def _source_rows(row, dot, *, verbose):
    """One panel row per source; -v adds its folders and low-confidence files."""
    details = [_state(row)]
    if row['kind'] == 'corpus' and row['searchable_files'] is not None:
        details.append(f"{term.count(row['searchable_files'], 'file')} {dot} "
                       f"{term.count(row['indexed_count'], 'chunk')}")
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
    # Files the intake check kept although it was unsure; nobody is asked to review them.
    unsure = ((row['decisions'] or {}).get('summary') or {}).get('flagged_files')
    if verbose and unsure:
        rows.append(('', f"{term.count(unsure, 'file')} kept with low confidence"))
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
    """Which lane takes the file now, or why none does."""
    if eligibility['lane'] == 'declared':
        also = eligibility['also_declared_by']
        return f"taken by declared source {eligibility['declared_by']}" + (
            f" (also selected by {', '.join(also)})" if also else '')
    if eligibility['lane'] == 'discovered':
        return 'taken by discovery'
    return f"left out: {eligibility['reason']}"


def _render_decisions(row, dot, *, verbose) -> None:
    """A workspace's stored file decisions that need attention, or the ones asked for."""
    if row['decisions_error']:
        term.step('warn', f"File decisions unavailable for {row['display_attribution']}",
                  detail=row['decisions_error'], stream=sys.stdout)
    decisions = row['decisions']
    eligibility = row.get('eligibility')
    if not eligibility and (not decisions or not (decisions['entries'] or decisions['entries_truncated'])):
        return
    term.section(f"Files in {row['display_attribution']}", stream=sys.stdout)
    if eligibility:
        term.step('info', eligibility['path'], detail=f'now: {_eligibility_phrase(eligibility)}', stream=sys.stdout)
    for item in decisions['entries'] if decisions else ():
        state, phrase = _decision(item)
        detail = f'{state}: {phrase}'
        if item['chunk_count'] is not None:
            detail += f" {dot} {term.count(item['chunk_count'], 'chunk')}"
        if verbose and item['entry_kind'] == 'admission' and phrase != item['reason']:
            detail += f" {dot} {item['reason']}"
        if verbose and item['margin'] is not None:
            detail += f" {dot} intake margin {item['margin']}"
        term.step('warn' if item['needs_attention'] else 'info',
                  item['source_path'], detail=detail, stream=sys.stdout)
    if decisions and decisions['entries_truncated']:
        from daecore.workspace.scope import command_argument

        term.step('info', 'More file decisions available',
                  detail=f"daecore sources -w {command_argument(row['source_ref'])} --all",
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
            term.panel(label, [line for row in rows for line in _source_rows(row, dot, verbose=verbose)],
                       stream=sys.stdout)
            continue
        incomplete = any(not payload['sections'].get(name, {'complete': True})['complete'] for name in sections)
        term.section(label, stream=sys.stdout)
        term.step('warn' if incomplete else 'info',
                  'Source list unavailable' if incomplete else 'None connected', stream=sys.stdout)
    if found:
        _render_unconnected(found, verbose=verbose, listed=bool(connected))
    for row in corpus:
        _render_decisions(row, dot, verbose=verbose)
    for name, section in payload['sections'].items():
        if not section['complete'] and name != 'file_decisions':
            term.step('warn', f"{name.replace('_', ' ').capitalize()} unavailable",
                      detail=section['error'], stream=sys.stdout)
    if payload['scope']['workspace_id'] and (payload['watcher'] or payload['pending_unknown']):
        term.section('Installation updates', stream=sys.stdout)
    render_watcher(payload['watcher'], pending_unknown=payload['pending_unknown'])
    automatic = payload['policy']['automatic']
    summary = (f"automatic sync {'on' if automatic is True else 'off' if automatic is False else 'unavailable'} "
               f"{dot} {term.count(len(corpus), 'workspace')} {dot} "
               f"{term.count(len(connected), 'agent memory source')}")
    suffix = f' {dot} incomplete' if not payload['complete'] else f' {dot} needs attention' if payload['needs_action'] else ''
    term.summary(summary + suffix, ok=True if payload['complete'] and not payload['needs_action'] else None,
                 stream=sys.stdout)


def cmd_sources(args) -> int:
    try:
        with nullcontext() if getattr(args, 'json', False) else term.waiting('Reading sources'):
            payload = build_sources_snapshot(
                workspace=getattr(args, 'workspace', None), source_path=getattr(args, 'path', None),
                include_all=bool(getattr(args, 'all', False)),
            )
    except (SourceSelectionError, WorkspaceSelectorError) as exc:
        if getattr(args, 'json', False):
            machine.emit_error(str(exc), code='source_selection')
        else:
            term.step('fail', str(exc), stream=sys.stderr)
        return exit_codes.USAGE
    except Exception as exc:  # noqa: BLE001 - a machine call always has one complete envelope
        if getattr(args, 'json', False):
            machine.emit_error(str(exc))
        else:
            term.step('fail', 'Sources unavailable', detail=str(exc), stream=sys.stderr)
        return exit_codes.FAILED
    result = (exit_codes.PARTIAL if not payload['complete'] else
              exit_codes.DRIFT if payload['needs_action'] else exit_codes.OK)
    if getattr(args, 'json', False):
        from daecore.time_utils import calendar, shown_times

        shown = shown_times(payload, SOURCES_TIMES, calendar())
        if result == exit_codes.OK:
            machine.emit_success(shown)
        else:
            machine.emit_error('source information is incomplete' if not payload['complete'] else
                               'source state needs attention', **shown)
    else:
        render_sources(payload, verbose=bool(getattr(args, 'verbose', False)))
    return result
