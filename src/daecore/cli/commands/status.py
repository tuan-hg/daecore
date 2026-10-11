"""Status arguments, compact rendering and read-only live output."""
from __future__ import annotations

import io
import sys
from contextlib import closing

from daecore import exit_codes, term
from daecore.cli import data, machine
from daecore.status.snapshot import STATUS_SCHEMA_VERSION, build_status_snapshot


def cmd_version(args):
    from daecore import __version__

    data.emit(f'daecore {__version__}', flush=True)
    return exit_codes.OK


def _recall_state(daemon):
    phase = (daemon.readiness or {}).get('phase')
    if phase == 'failed':
        return 'unavailable'
    if daemon.recall_ready is True:
        return 'ready'
    if phase in {'pending', 'warming'} or daemon.recall_ready is False:
        return 'warming'
    return 'unknown'


def _incomplete(snapshot):
    return set(snapshot.inventory) != {'memory', 'corpus'} or any(
        section['state'] != 'available' for section in snapshot.inventory.values())


def _payload(snapshot):
    complete = not _incomplete(snapshot)
    return {**snapshot.as_dict(), 'schema_version': STATUS_SCHEMA_VERSION, 'ok': complete,
            **({'error': 'some installation totals are unavailable'} if not complete else {})}


def _operation_name(value):
    from daecore.operations.registry import CLI_ENTRYPOINT_OPERATION_TYPES

    return next((path for path, operations in CLI_ENTRYPOINT_OPERATION_TYPES.items()
                 if value in operations),
                (value or 'unknown operation').removeprefix('daecore.internal.').replace('.', ' '))


def render_status(snapshot, *, verbose=False, stream=None):
    stream = stream or sys.stdout
    dot = term.glyph('·', stream)
    daemon = snapshot.daemon
    term.header('Daecore status', snapshot.daecore_home if verbose else None, stream=stream)
    term.panel('Installation', [
        ('daemon', f'{daemon.state} {dot} recall {_recall_state(daemon)}' if daemon.state == 'running' else daemon.state),
        ('runtime', f'{snapshot.runtime.state} {dot} update required' if snapshot.runtime.repair_needed else snapshot.runtime.state),
        ('automatic sync', 'unavailable' if snapshot.sync.error else 'on' if snapshot.sync.automatic else 'off'),
        ('scope', snapshot.workspace.user_sentinel_state.replace('_', ' ')),
    ], stream=stream)
    memory = snapshot.inventory.get('memory', {})
    counts = memory.get('data')
    if counts is not None:
        term.panel('Memory', [
            ('usable', f"{counts['usable']:,} memories"),
            ('saved', f"{counts['saved']['current']:,}"),
            ('connected agents', f"{counts['imported']['usable']:,}"),
        ], stream=stream)
        if verbose:
            term.panel('Retained storage', [
                ('saved revisions', f"{counts['saved']['retained']:,}"),
                ('active / dormant', f"{counts['saved']['active']:,} / {counts['saved']['dormant']:,}"),
                ('imported revisions', f"{counts['imported']['retained']:,}"),
                ('withheld imports', f"{counts['imported']['withheld']:,}"),
                ('other revisions', f"{counts['retired']:,}"),
                ('held records', f"{counts['held']:,}"),
                ('database file', term.format_transfer_bytes(counts['bytes'])),
                *[(provider['name'], f"{provider['usable']:,} usable {dot} {provider['retained']:,} retained")
                  for provider in counts['providers'].values()],
            ], stream=stream)
    else:
        term.step('warn', 'Memory totals unavailable', stream=stream)
    for name, section in snapshot.inventory.items():
        if section['observed_at']:
            from daecore.time_utils import parse_time, utc_now

            age = max(0, int((utc_now() - parse_time(section['observed_at'])).total_seconds()))
            term.step('info', f'{name.capitalize()} counted {age}s ago', stream=stream)
        if section['error']:
            term.step('warn', f"{name.capitalize()} totals {'retained from an earlier observation' if section['data'] else 'unavailable'}",
                      detail=section['error'], stream=stream)
    corpus = snapshot.inventory.get('corpus', {}).get('data')
    by_workspace = {row['workspace_id']: row for row in corpus['workspaces']} if corpus else {}
    rows = []
    for workspace in snapshot.workspaces:
        count = by_workspace.get(workspace['workspace_id'], {})
        detail = (f"{count.get('files', 0):,} files {dot} {count.get('chunks', 0):,} chunks"
                  if corpus is not None else 'file totals unavailable')
        if workspace['disabled']:
            detail += f' {dot} disabled'
        elif workspace['availability'] != 'available':
            detail += f" {dot} {workspace['availability'].replace('_', ' ')}"
        if verbose:
            detail += f" {dot} {workspace['root']}"
        rows.append((workspace['name'], detail))
    if rows:
        term.panel('Workspaces', rows, stream=stream)
    if verbose:
        term.panel('Serving', [
            ('bind', f'{daemon.host}:{daemon.port}' if daemon.host and daemon.port else 'unavailable'),
            ('accelerator', daemon.accelerator or 'unknown'),
            ('models', snapshot.models.posture if snapshot.models else 'unavailable'),
            ('execution profile', str((daemon.execution_profile or {}).get('label') or (daemon.execution_profile or {}).get('active_profile') or 'unknown')),
            ('index generation', str(snapshot.index.generation) if snapshot.index.generation is not None else 'not published'),
            *((('index rebuild', 'pending'),) if snapshot.index.rebuild_deferred else ()),
            ('workspace here', snapshot.workspace.name or 'not registered here'),
            ('workspace scope', (snapshot.workspace.workspace_sentinel_state or 'not applicable').replace('_', ' ')),
        ], stream=stream)
    if snapshot.runtime.rollback_error:
        term.step('warn', 'Rollback evidence unavailable',
                  detail=f'{snapshot.runtime.rollback_error}; model cleanup paused', stream=stream)
    if snapshot.maintenance.get('active'):
        term.panel('Work in progress', [
            ('operation', _operation_name(snapshot.maintenance.get('operation'))),
            ('phase', str(snapshot.maintenance.get('phase') or 'unknown').replace('_', ' ')),
            ('recovery', 'needs attention' if snapshot.maintenance.get('recovery_required') else 'owned by the running operation'),
        ], stream=stream)
        if snapshot.maintenance.get('action'):
            term.step('warn', snapshot.maintenance['action'], stream=stream)
    elif snapshot.operations.get('active'):
        active = snapshot.operations['active']
        if active['verified']:
            term.step('info', _operation_name(active['operation']), detail='in progress', stream=stream)
        else:
            term.step('warn', 'Operation state unavailable', stream=stream)
    if snapshot.operations.get('recent'):
        term.section('Recent work', stream=stream)
    for operation in snapshot.operations.get('recent', ()):
        marker = 'ok' if operation['outcome'] == 'succeeded' else 'info' if operation['outcome'] == 'running' else 'warn'
        outcome = 'outcome unknown' if operation['outcome'] == 'unknown' else operation['outcome'].replace('_', ' ')
        if operation.get('recorded_at'):
            from daecore.time_utils import parse_time

            recorded = parse_time(operation['recorded_at'])
            if recorded is not None:
                outcome += f' {dot} ' + recorded.astimezone().strftime('%d %b, %H:%M %Z')
        name = _operation_name(operation['operation'])
        if operation.get('evidence') == 'maintenance':
            name += ' window'
        term.step(marker, name, detail=outcome, stream=stream)
    if snapshot.operations.get('gaps'):
        term.step('warn', 'Some recent operation evidence is unavailable', stream=stream)
    from daecore.cli.source_output import render_watcher

    render_watcher(snapshot.live_updates, pending_unknown=False, stream=stream)
    if snapshot.background_tasks['failed_tasks']:
        term.panel('Background tasks', [
            (name.replace('_', ' '), f"last run failed ({failure['error_type']}); automatic retry planned")
            for name, failure in snapshot.background_tasks['failed_tasks'].items()
        ], stream=stream)
    if snapshot.degradation:
        term.step('warn', 'Needs attention', detail=', '.join(item.replace('_', ' ') for item in snapshot.degradation), stream=stream)
    if snapshot.degradation or _incomplete(snapshot):
        term.fix_hint('daecore doctor', stream=stream)
    workspace_count = len(snapshot.workspaces)
    summary = ('workspace total unavailable' if 'workspace_registry_unreadable' in snapshot.degradation else
               f"{workspace_count:,} {'workspace' if workspace_count == 1 else 'workspaces'}")
    if counts is not None:
        summary += f" {dot} {counts['usable']:,} usable memories"
    if _incomplete(snapshot):
        summary += f' {dot} incomplete'
    term.summary(summary, ok=None if snapshot.degradation or _incomplete(snapshot) else True, stream=stream)


def cmd_status(args):
    if getattr(args, 'watch', False):
        return _watch(args)
    as_json = bool(getattr(args, 'json', False))
    ok, snapshot = machine.guard_json_call(
        lambda: build_status_snapshot(requested_root=getattr(args, 'project_root', None)),
        enabled=as_json, schema_version=STATUS_SCHEMA_VERSION,
    )
    if not ok or snapshot is None:
        return exit_codes.FAILED
    if as_json:
        machine.emit_document(_payload(snapshot))
    else:
        render_status(snapshot, verbose=bool(getattr(args, 'verbose', False)))
    return exit_codes.PARTIAL if _incomplete(snapshot) else exit_codes.OK


class _ScreenBuffer(io.StringIO):
    """Static renderers see the destination's actual width and glyph support."""
    def __init__(self, stream):
        super().__init__()
        self.stream = stream

    @property
    def encoding(self):
        return self.stream.encoding

    def isatty(self):
        return self.stream.isatty()

    def fileno(self):
        return self.stream.fileno()


def _watch(args):
    from contextlib import nullcontext

    from daecore.status.watch import comparison_value, observations
    from daecore.time_utils import utc_now

    json_mode = bool(getattr(args, 'json', False))
    terminal = not json_mode and sys.stdout.isatty()
    previous = None
    feed = observations(requested_root=getattr(args, 'project_root', None))
    try:
        with closing(feed), term.screen(sys.stdout) if terminal else nullcontext() as redraw:
            for snapshot in feed:
                payload = ({'schema_version': STATUS_SCHEMA_VERSION, 'ok': False, 'error': str(snapshot),
                            'observed_at': utc_now().isoformat()}
                           if isinstance(snapshot, Exception) else _payload(snapshot))
                compared = comparison_value(payload)
                changed = compared != previous
                if not terminal and not changed:
                    continue
                previous = compared
                if json_mode:
                    machine.emit_document(payload, ndjson=True)
                    continue
                stream = _ScreenBuffer(sys.stdout) if terminal else sys.stdout
                term.step('info', payload['observed_at'], detail='Ctrl-C stops only this view', stream=stream)
                if isinstance(snapshot, Exception):
                    term.step('warn', 'Status unavailable', detail=str(snapshot), stream=stream)
                else:
                    render_status(snapshot, verbose=bool(getattr(args, 'verbose', False)), stream=stream)
                if terminal:
                    redraw(stream.getvalue(), changed=changed)
    except KeyboardInterrupt:
        return exit_codes.INTERRUPTED
    return exit_codes.OK
