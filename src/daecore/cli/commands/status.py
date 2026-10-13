"""Status arguments, compact rendering and read-only live output."""
from __future__ import annotations

import io
import sys
from contextlib import closing

from daecore import exit_codes, term
from daecore.cli import machine
from daecore.status.snapshot import STATUS_SCHEMA_VERSION, build_status_snapshot


def _recall_state(daemon):
    phase = (daemon.readiness or {}).get('phase')
    if phase == 'failed':
        return 'unavailable'
    if daemon.recall_ready is True:
        return 'ready'
    if phase in {'pending', 'warming'} or daemon.recall_ready is False:
        return 'warming'
    return 'unknown'


def _installation_state(snapshot):
    daemon, scope = snapshot.daemon, snapshot.workspace
    if scope.user_disabled:
        return 'Disabled'
    if scope.user_sentinel_state != 'enabled':
        return 'Scope unavailable'
    if snapshot.runtime.repair_needed:
        return 'Needs attention · runtime repair required'
    if snapshot.runtime.state in {'draining', 'starting'}:
        return snapshot.runtime.state.capitalize()
    if snapshot.runtime.state == 'orphan':
        return 'Needs attention · runtime ownership unresolved'
    if daemon.locked:
        return 'Locked · memory unavailable'
    if daemon.state == 'running':
        if snapshot.runtime.state == 'down':
            return 'Service running · runtime down'
        return f'Online · recall {_recall_state(daemon)}'
    return daemon.state.replace('_', ' ').capitalize()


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


def _disk_label(disk, stream):
    if disk.get('state') not in {'available', 'partial'}:
        return 'not yet measured' if 'Not yet' in disk.get('detail', '') else 'unavailable'
    from daecore.status.resources import REFRESH_SECONDS
    from daecore.time_utils import parse_time, utc_now

    age = max(0, int((utc_now() - parse_time(disk['observed_at'])).total_seconds()))
    label = term.format_transfer_bytes(disk['unique_file_bytes']) + ' stored'
    if disk['state'] == 'partial':
        label = 'at least ' + label + ' (incomplete)'
    age_label = f'{age // 3600}h' if age >= 3600 else f'{age // 60}m' if age >= 60 else f'{age}s'
    return f'{label} {term.glyph("·", stream)} measured {age_label} ago' + (' (stale)' if age > 2 * REFRESH_SECONDS else '')


def _count(value, noun):
    return f'{value:,} {noun}{"" if value == 1 else "s"}'


def _usage_label(usage, stream):
    if usage.get('state') != 'available':
        return 'not yet recorded' if usage.get('state') == 'not_started' else 'unavailable'
    recent = usage['recent']
    return (f"{_count(recent['calls'], 'call')} {term.glyph('·', stream)} {_count(recent['tools'], 'tool')} in 24h"
            + (' (partial coverage)' if not recent['complete_window'] else ' (recorded)'))


def _render_resource_details(snapshot, stream):
    from datetime import UTC, datetime

    daemon = snapshot.daemon
    dot = term.glyph('·', stream)
    hardware = [(row.partition(': ')[0], row.partition(': ')[2].replace('·', dot))
                for row in snapshot.resources.get('hardware', ())]
    # Available system RAM was a setup-time fact; only installed capacity is
    # stable enough to repeat from the hourly hardware observation.
    hardware = [(name, detail.split(f' {dot} ')[0] if name == 'Memory' else detail) for name, detail in hardware]
    if not hardware:
        hardware.append(('hardware', 'not yet measured'))
    hardware.extend([
        ('daemon uptime', f'{int(daemon.uptime_sec) // 60:,} min' if daemon.uptime_sec is not None else 'unavailable'),
        ('daemon RAM', term.format_transfer_bytes(daemon.rss_bytes) + ' RSS' if daemon.rss_bytes is not None else 'unavailable'),
    ])
    term.panel('Resources', hardware, stream=stream)
    disk = snapshot.resources.get('disk', {})
    if disk.get('categories'):
        term.panel('Disk use', [(name, term.format_transfer_bytes(size)) for name, size in disk['categories'].items()], stream=stream)
        term.step('info', 'Shared files counted once', detail='Unique file bytes; allocated and reclaimable space are not measured.', stream=stream)
        for root in disk['roots']:
            term.step('info', root, stream=stream)
    if disk.get('detail') or disk.get('issues'):
        term.step('warn', 'Disk measurement incomplete', detail=disk.get('detail') or '; '.join(disk['issues']), stream=stream)
    usage = snapshot.tool_usage
    if usage.get('state') != 'available':
        term.step('info', 'Tool use unavailable', detail=usage.get('detail'), stream=stream)
        return
    lifetime = usage['all_time']
    since = datetime.fromtimestamp(usage['started_at'], UTC).astimezone().strftime('%d %b %Y, %H:%M %Z')
    term.panel(f'MCP tool use {dot} all time', [('recorded', f"{_count(lifetime['calls'], 'call')} since {since}"),
        *[(row['name'], f"{_count(row['calls'], 'call')} {dot} {row['duration_ms'] / row['calls']:,.1f} ms average")
          for row in lifetime['by_tool']]], stream=stream)
    term.panel('Outcomes', [(row['name'], f"{row['calls']:,}") for row in lifetime['by_outcome']], stream=stream)
    term.panel('Agent apps', [(row['name'], _count(row['calls'], 'call')) for row in lifetime['by_agent']], stream=stream)
    term.step('info', usage['coverage'], detail='Processing time excludes network delivery.', stream=stream)


def render_status(snapshot, *, verbose=False, stream=None):
    stream = stream or sys.stdout
    dot = term.glyph('·', stream)
    daemon = snapshot.daemon
    term.header('Daecore' + (f' {dot} {snapshot.version}' if snapshot.version else ' status'),
                snapshot.daecore_home if verbose else None, stream=stream)
    profile = daemon.execution_profile or {}
    mode = profile.get('mode')
    compute = mode.upper() if mode else 'unavailable'
    if mode in {'cuda', 'vulkan'} and daemon.device:
        import re

        device = re.sub(r'^GPU \d+: ', '', daemon.device).partition(' (UUID:')[0]
        compute = f'{device} {dot} {compute}'
    term.panel('Installation', [
        ('state', _installation_state(snapshot).replace('·', dot)),
        ('automatic sync', 'unavailable' if snapshot.sync.error else 'on' if snapshot.sync.automatic else 'off'),
        ('compute', compute),
        ('disk use', _disk_label(snapshot.resources.get('disk', {}), stream)),
        ('MCP tool use', _usage_label(snapshot.tool_usage, stream)),
    ], stream=stream)
    if snapshot.models:
        labels = {'embedder': 'Embedding', 'reranker': 'Reranking', 'classifier': 'Classification'}
        placements = {'embedder': ('corpus_embedding', 'query_embedding'), 'reranker': ('reranking',),
                      'classifier': ('bulk_classification', 'write_classification')}
        rows = []
        for model in snapshot.models.roles:
            label = labels[model['role']]
            state = 'disabled for this profile' if model['state'] == 'not-applicable' else model['state']
            detail = f"{model.get('model_id') or 'identity unavailable'} {dot} {state}"
            if verbose:
                devices = []
                for role in placements[model['role']]:
                    placement = (profile.get('roles') or {}).get(role, {})
                    devices.append(f"{role.replace('_', ' ')}: {placement.get('provider') or 'unavailable'}")
                detail += f" {dot} profile placement: " + '; '.join(devices)
            rows.append((label, detail))
        term.panel('Local models', rows, stream=stream)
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
        _render_resource_details(snapshot, stream)
        term.panel('Serving', [
            ('daemon', daemon.state),
            ('runtime', snapshot.runtime.state),
            ('scope', snapshot.workspace.user_sentinel_state.replace('_', ' ')),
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
    if 'not_set_up' in snapshot.degradation:
        # Everything else follows from the missing setup; name the one prerequisite.
        term.step('warn', 'Daecore is not set up for this account yet', stream=stream)
        term.fix_hint('daecore setup', stream=stream)
    else:
        if snapshot.degradation:
            term.step('warn', 'Needs attention', detail=', '.join(item.replace('_', ' ') for item in snapshot.degradation),
                      stream=stream)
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
