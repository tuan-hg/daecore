"""Source selection and compact rendering over the combined read model."""
from __future__ import annotations

import sys

from daecore import exit_codes, term
from daecore.cli import machine
from daecore.cli.source_output import render_watcher
from daecore.status.sources import (
    SOURCES_SCHEMA_VERSION,
    SourceSelectionError,
    build_sources_snapshot,
)
from daecore.workspace.scope import WorkspaceSelectorError


def _state(row):
    if row['consent'] == 'unconsented':
        return 'info', 'needs your approval' if row['availability'] == 'available' else 'not connected'
    if row['consent'] == 'revoked' or row['lifecycle'] == 'disconnected':
        return 'info', 'not connected'
    if row['enabled'] == 'disabled':
        return 'info', 'disabled'
    return {
        'current': ('ok', 'connected'),
        'pending': ('info', 'catch-up pending'),
        'stale': ('warn', 'catch-up needed'),
        'disconnecting': ('warn', 'disconnection pending'),
        'unavailable': ('warn', 'unavailable'),
        'invalid': ('warn', 'source identity needs attention'),
        'unknown': ('warn', 'state unavailable'),
    }.get(row['lifecycle'], ('info', 'not connected'))


def render_sources(payload, *, verbose=False):
    dot = term.glyph('·', sys.stdout)
    term.header('Sources', stream=sys.stdout)
    automatic = payload['policy']['automatic']
    term.step('info' if automatic is not None else 'warn', 'Automatic sync',
              detail='on' if automatic is True else 'off' if automatic is False else 'unavailable',
              stream=sys.stdout)
    for family, label in (('corpus', 'Workspaces'), ('native', 'Agent memory')):
        rows = [row for row in payload['sources'] if row['kind'] == family]
        term.section(label, stream=sys.stdout)
        if not rows:
            sections = ('workspaces',) if family == 'corpus' else ('consent', 'discovery')
            incomplete = any(not payload['sections'].get(name, {'complete': True})['complete'] for name in sections)
            term.step('warn' if incomplete else 'info',
                      'Source list unavailable' if incomplete else 'None recorded', stream=sys.stdout)
        for row in rows:
            marker, state = _state(row)
            decisions = row['decisions']
            details = [state]
            if decisions:
                summary = decisions['summary']
                details.append(f"{summary['parser_files']:,} files {dot} {summary['emitted_chunks']:,} chunks")
            elif row['kind'] == 'native' and row['imported_count'] is not None:
                details.append(f"{row['imported_count']:,} mirrored at last sync")
            term.step(marker, row['source_ref'], detail=f' {dot} '.join(details), stream=sys.stdout)
            if verbose:
                term.step('info', f"workspace: {row['display_attribution']}",
                          detail='\n'.join(row['paths']), stream=sys.stdout)
            if row['repair'] and row['lifecycle'] != 'current':
                term.fix_hint(row['repair'], stream=sys.stdout)
            if row['decisions_error']:
                term.step('warn', 'File decisions unavailable', detail=row['decisions_error'], stream=sys.stdout)
            if not decisions:
                continue
            for item in decisions['entries']:
                state = ('kept' if item['verdict'] == 'admit' else 'excluded'
                         if item['verdict'] == 'reject' or item['entry_kind'] == 'walker'
                         else (item['parser_disposition'] or 'recorded'))
                reason = item['reason'].replace('_', ' ')
                detail = f'{state}: {reason}'
                if item['chunk_count'] is not None:
                    detail += f" {dot} {item['chunk_count']:,} chunks"
                if verbose and item['margin'] is not None:
                    detail += f" {dot} classifier margin {item['margin']}"
                term.step('warn' if item['needs_attention'] else 'info',
                          item['source_path'], detail=detail, stream=sys.stdout)
            if decisions['entries_truncated']:
                from daecore.workspace.scope import command_argument

                term.step('info', 'More file decisions available',
                          detail=f"daecore sources -w {command_argument(row['source_ref'])} --all",
                          stream=sys.stdout)
    for name, section in payload['sections'].items():
        if not section['complete'] and name != 'file_decisions':
            term.step('warn', f"{name.replace('_', ' ').capitalize()} unavailable",
                      detail=section['error'], stream=sys.stdout)
    if payload['scope']['workspace_id'] and (payload['watcher'] or payload['pending_unknown']):
        term.section('Installation updates', stream=sys.stdout)
    render_watcher(payload['watcher'], pending_unknown=payload['pending_unknown'])
    total = len(payload['sources'])
    suffix = f' {dot} incomplete' if not payload['complete'] else f' {dot} needs attention' if payload['needs_action'] else ''
    term.summary(f"{total:,} {'source' if total == 1 else 'sources'}{suffix}",
                 ok=True if payload['complete'] and not payload['needs_action'] else None,
                 stream=sys.stdout)


def cmd_sources(args) -> int:
    try:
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
        if result == exit_codes.OK:
            machine.emit_success(payload, schema_version=SOURCES_SCHEMA_VERSION)
        else:
            machine.emit_error('source information is incomplete' if not payload['complete'] else
                               'source state needs attention', schema_version=SOURCES_SCHEMA_VERSION, **payload)
    else:
        render_sources(payload, verbose=bool(getattr(args, 'verbose', False)))
    return result
