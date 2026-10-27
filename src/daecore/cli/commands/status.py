"""Status arguments, compact rendering and read-only live output."""
from __future__ import annotations

import io
import sys
import time
from contextlib import closing
from pathlib import Path

from daecore import exit_codes, term
from daecore.cli import machine
from daecore.status.snapshot import STATUS_SCHEMA_VERSION, STATUS_TIMES, build_status_snapshot

# Command types whose last outcome the Installation block reports.
_LAST_UPDATE = 'daecore.cli.update'
_LAST_BACKUP = 'daecore.cli.store.backup'
# Each model's jobs in the execution profile, and their short names on screen.
_MODEL_JOBS = {'embedder': ('corpus_embedding', 'query_embedding'), 'reranker': ('reranking',),
               'classifier': ('bulk_classification',)}
_JOBS = {'corpus_embedding': 'corpus', 'query_embedding': 'queries', 'reranking': 'reranking',
         'bulk_classification': 'labeling'}
# MCP client names, as the agent apps people know.
_AGENT_APPS = (('claude-code', 'Claude Code'), ('codex', 'Codex'), ('cursor', 'Cursor'),
               ('github-copilot', 'GitHub Copilot'), ('copilot', 'GitHub Copilot'))
# Degradation codes in the words a person would use; JSON keeps the codes.
_DEGRADATION = {
    'workspace_registry_unreadable': 'the workspace list cannot be read',
    'sync_policy_unreadable': 'the sync setting cannot be read',
    'background_task_status_unreadable': 'background task status cannot be read',
    'background_tasks_failed': 'a background task failed',
    'store_locked': 'memory is locked',
    'daemon_identity_mismatch': 'another process answers on the Daecore port',
    'daemon_health_unavailable': 'Daecore did not report its health',
    'daemon_legacy_relay_refused': 'an agent connection needs a reconnect',
    'user_disable_state_unreadable': 'the on/off state cannot be read',
    'workspace_disable_state_unreadable': "this workspace's on/off state cannot be read",
    'index_generation_unreadable': 'the index cannot be read',
    'runtime_state_unreadable': 'the runtime state cannot be read',
    'runtime_pointer_broken': 'the active runtime is missing',
    'runtime_rollback_unreadable': 'rollback evidence cannot be read',
    'index_rebuild_deferred': 'an index rebuild is pending',
    'maintenance_evidence_invalid': 'maintenance records need attention',
    'models_unavailable': 'local models are unavailable',
}


def _render_custody_refusal(refusal, stream, *, setup_repairs: bool = False) -> None:
    """Why control writes refuse a folder or file, where, and its one fix: setup
    makes a home your account owns private; anything else is a change by hand."""
    from daecore.private_files import custody_refusal

    if refusal is None:  # repaired since the snapshot
        return
    problem, remedy = custody_refusal(refusal)
    term.step('warn', problem, path=refusal.path,
              fix='daecore setup' if setup_repairs and refusal.kind == 'write' else remedy, stream=stream)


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
        return 'disabled'
    if scope.user_sentinel_state != 'enabled':
        return 'scope unavailable'
    if snapshot.runtime.repair_needed:
        return 'needs attention · runtime repair required'
    if snapshot.runtime.state in {'draining', 'starting'}:
        return snapshot.runtime.state
    if snapshot.runtime.state == 'orphan':
        return 'needs attention · runtime ownership unresolved'
    if daemon.locked:
        return 'locked · memory unavailable'
    if daemon.state == 'running':
        if snapshot.runtime.state == 'down':
            return 'service running · runtime down'
        return f'online · recall {_recall_state(daemon)}'
    return daemon.state.replace('_', ' ')


def _incomplete(snapshot):
    return set(snapshot.inventory) != {'memory', 'corpus'} or any(
        section['state'] != 'available' for section in snapshot.inventory.values())


def _payload(snapshot):
    complete = not _incomplete(snapshot)
    return {**snapshot.as_dict(), 'schema_version': STATUS_SCHEMA_VERSION, 'ok': complete,
            **({'error': 'some installation totals are unavailable'} if not complete else {})}


def _shown(payload):
    """The payload as ``--json`` emits it: a copy with its times local, so ages and watch comparisons
    keep reading the canonical values."""
    from daecore.time_utils import calendar, shown_times

    return shown_times(payload, STATUS_TIMES, calendar())


def _operation_name(value):
    from daecore.operations.registry import CLI_ENTRYPOINT_OPERATION_TYPES

    # A retired command's records keep its operation type; name it as it was typed.
    fallback = (value or 'unknown operation').removeprefix('daecore.internal.').removeprefix('daecore.cli.')
    return next((path for path, operations in CLI_ENTRYPOINT_OPERATION_TYPES.items()
                 if value in operations), fallback.replace('.', ' '))


def _when(recorded_at) -> str | None:
    from daecore.time_utils import parse_time

    moment = parse_time(recorded_at) if recorded_at else None
    return term.format_when(moment) if moment is not None else None


def _outcome_label(outcome: str) -> str:
    return 'outcome unknown' if outcome == 'unknown' else outcome.replace('_', ' ')


def _last_outcome(snapshot, operation_type: str, *, never: str, dot: str) -> str:
    entry = (snapshot.operations.get('last') or {}).get(operation_type)
    if entry is None:
        return never
    when = _when(entry.get('recorded_at'))
    return f'{when} {dot} {_outcome_label(entry["outcome"])}' if when else _outcome_label(entry['outcome'])


def _last_checkpoint(snapshot) -> str:
    """The newest automatic checkpoint in the dated recovery inventory."""
    from daecore.time_utils import parse_time

    items = (snapshot.resources.get('artifacts') or {}).get('items') or []
    moments = [moment for item in items
               if item.get('owner') == 'checkpoints' and item.get('role') == 'managed_backup'
               and (moment := parse_time(item.get('created_at'))) is not None]
    return term.format_when(max(moments)) if moments else 'none recorded'


def _memory_label(daemon, dot: str) -> str:
    """The daemon and the model workers it started, with committed memory when known."""
    if daemon.rss_bytes is None:
        return 'unavailable'
    workers = daemon.worker_rss_bytes or 0
    parts = [f'{term.format_bytes(daemon.rss_bytes + workers)} in use', f'daemon {term.format_bytes(daemon.rss_bytes)}']
    if daemon.worker_count:
        noun = 'worker' if daemon.worker_count == 1 else 'workers'
        parts.append(f'{daemon.worker_count} {noun} {term.format_bytes(workers)}')
    if daemon.committed_bytes is not None:
        parts.append(f'{term.format_bytes(daemon.committed_bytes)} committed')
    return f' {dot} '.join(parts)


def _disk_label(disk, dot):
    if disk.get('state') not in {'available', 'partial'}:
        return 'not yet measured' if 'Not yet' in disk.get('detail', '') else 'unavailable'
    from daecore.resources import REFRESH_SECONDS
    from daecore.time_utils import parse_time, utc_now

    age = max(0, int((utc_now() - parse_time(disk['observed_at'])).total_seconds()))
    allocated = disk.get('allocated_bytes')
    label = (term.format_bytes(allocated) + ' allocated' if allocated is not None else
             term.format_bytes(disk['unique_file_bytes']) + ' file bytes')
    if disk['state'] == 'partial':
        label = 'at least ' + label + ' (incomplete)'
    return f'{label} {dot} measured {term.format_ago(age)}' + (' (stale)' if age > 2 * REFRESH_SECONDS else '')


def _agent_app(name: str) -> str:
    return next((label for prefix, label in _AGENT_APPS if name.startswith(prefix)),
                'unknown agent' if name == 'unknown' else name)


def _busiest_first(rows):
    """Usage rows by call count, highest first; equal counts by name."""
    return sorted(rows, key=lambda row: (-row['calls'], row['name']))


def _total_row(value: str) -> tuple:
    """A panel's whole, bold so it stands apart from the parts listed beneath it."""
    return ('total', value, ('bold',), ('bold',))


def _measured_roots(roots, home) -> list[str]:
    """The measured folders, home first; a folder inside another was counted with it."""
    paths = [Path(root) for root in roots]
    outer = [root for root, path in zip(roots, paths, strict=True)
             if not any(other != path and path.is_relative_to(other) for other in paths)]
    return sorted(outer, key=lambda root: Path(root) != Path(home))


def _placement(jobs) -> str:
    """Where a model runs: one provider when all its jobs agree, otherwise each job's."""
    providers = {provider for _job, provider in jobs}
    if len(providers) == 1:
        provider = providers.pop()
        return f'on {provider}' if provider else 'placement unavailable'
    return '; '.join(f'{_JOBS[job]} on {provider}' if provider else f'{_JOBS[job]} placement unavailable'
                     for job, provider in jobs)


def _uptime(seconds: float) -> str:
    minutes = int(seconds) // 60
    if minutes < 60:
        return f'{minutes} min'
    hours, minutes = divmod(minutes, 60)
    if hours >= 48:
        return f'{hours // 24} days {hours % 24} h'
    return f'{hours} h {minutes} min' if minutes else f'{hours} h'


def _agent_rows(snapshot, dot):
    """Live sessions, the latest tool call and the last day's calls."""
    from daecore.operations.registry import MCP_ENTRYPOINT_OPERATION_TYPES

    daemon, usage = snapshot.daemon, snapshot.tool_usage
    attachments = (daemon.attachments or {}).get('attachments')
    if isinstance(attachments, dict):
        sessions = f"{int(attachments.get('conversation') or 0):,} connected now"
    else:
        sessions = 'none while Daecore is stopped' if daemon.state == 'stopped' else 'unavailable'
    rows = [('sessions', sessions)]
    if usage.get('state') != 'available':
        rows.append(('tool calls', 'not yet recorded' if usage.get('state') == 'not_started' else 'unavailable'))
        return rows
    recent = usage['recent']
    last = recent.get('last_call')
    rows.append(('last call', f"{term.format_ago(usage['observed_at'] - last['at'])} {dot} {last['tool']}"
                 if last else 'none recorded'))
    calls = (f"{term.count(recent['calls'], 'recorded MCP call')} {dot} "
             f"{recent['tools']:,} of {term.count(len(MCP_ENTRYPOINT_OPERATION_TYPES), 'tool')}")
    rows.append(('last 24 hours', calls + ('' if recent['complete_window'] else ' (partial coverage)')))
    return rows


def _render_resource_details(snapshot, stream):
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
        ('daemon uptime', _uptime(daemon.uptime_sec) if daemon.uptime_sec is not None else 'unavailable'),
        ('RAM', _memory_label(daemon, dot)),
    ])
    term.panel('Resources', hardware, stream=stream)
    disk = snapshot.resources.get('disk', {})
    if disk.get('categories'):
        largest_first = sorted(disk['categories'].items(), key=lambda item: -item[1])
        total = term.format_bytes(disk['unique_file_bytes']) + ' unique file bytes'
        term.panel('Disk use', [_total_row(f'at least {total} (incomplete)' if disk['state'] == 'partial' else total),
                                *[(name, term.format_bytes(size)) for name, size in largest_first]], stream=stream)
        if disk.get('allocated_bytes') is not None:
            term.report([('info', 'file allocation', term.format_bytes(disk['allocated_bytes'])),
                         ('info', 'shared outside measured roots', term.format_bytes(disk.get('shared_allocated_bytes')))], stream=stream)
        roots = _measured_roots(disk.get('roots') or (), snapshot.daecore_home)
        if roots:
            term.step('info', 'Measured in ' + ' and '.join(roots), detail='shared files counted once', stream=stream)
        else:
            term.step('info', 'Shared files counted once', stream=stream)
    if disk.get('detail') or disk.get('issues'):
        term.step('warn', 'Disk measurement incomplete', detail=disk.get('detail') or '; '.join(disk['issues']), stream=stream)
    usage = snapshot.tool_usage
    if usage.get('state') != 'available':
        term.step('info', 'Tool use unavailable', detail=usage.get('detail'), stream=stream)
        return
    recall = usage['recent'].get('recall_ms')
    if recall:
        term.panel('Last 24 hours', [('recall speed', (
            f"median {term.format_duration_ms_with_seconds(recall['median'])} {dot} slowest "
            f"{term.format_duration_ms_with_seconds(recall['slowest'])} {dot} {term.count(recall['calls'], 'recall')}"))],
            stream=stream)
    lifetime = usage['all_time']
    since = term.format_when(usage['started_at'])
    term.panel(f'MCP tool use {dot} all time', [_total_row(f"{term.count(lifetime['calls'], 'call')} since {since}"),
        *[(row['name'], f"{term.count(row['calls'], 'call')} {dot} "
                        f"{term.format_duration_ms_with_seconds(row['duration_ms'] / row['calls'])} avg.")
          for row in _busiest_first(lifetime['by_tool'])]], stream=stream)
    term.panel('Outcomes', [(row['name'], f"{row['calls']:,}") for row in _busiest_first(lifetime['by_outcome'])],
               stream=stream)
    term.panel('Agent apps', [(_agent_app(row['name']), term.count(row['calls'], 'call'))
                              for row in _busiest_first(lifetime['by_agent'])], stream=stream)
    # JSON keeps the full coverage statement; the screen keeps what changes a reading.
    term.step('info', 'Recorded MCP calls only', detail='times exclude network delivery', stream=stream)


def _inventory_notes(section, counted: str, totals: str, *, settings, verbose: bool, stream) -> None:
    """Beneath its block: when a count was taken (-v), and why its totals are retained or missing."""
    if section is None:
        return
    if verbose and section['observed_at']:
        from daecore.time_utils import parse_time, utc_now

        age = max(0, int((utc_now() - parse_time(section['observed_at'])).total_seconds()))
        term.step('info', f'{counted} counted {term.format_ago(age)}', stream=stream)
    if section['error']:
        # The settings row already gives an invalid file's reason, with or without its path.
        reason = settings.get('error')
        shared = reason and section['error'] in {reason, reason.removeprefix(f"{settings['path']}: ")}
        term.step('warn', f"{totals} totals {'retained from an earlier observation' if section['data'] else 'unavailable'}",
                  detail='the settings file is invalid' if shared else section['error'], stream=stream)


def _render_recent_work(snapshot, stream, dot):
    # The background service runs as long as Daecore does; Serving and Resources show it.
    work = [operation for operation in snapshot.operations.get('recent', ())
            if _operation_name(operation['operation']) != 'serve']
    if work:
        term.section('Recent work', stream=stream)
    # The record keeps the oldest first; the newest is what a reader looks for.
    for operation in reversed(work):
        marker = 'ok' if operation['outcome'] == 'succeeded' else 'info' if operation['outcome'] == 'running' else 'warn'
        when = _when(operation.get('recorded_at'))
        outcome = _outcome_label(operation['outcome']) + (f' {dot} {when}' if when else '')
        name = _operation_name(operation['operation'])
        if operation.get('evidence') == 'maintenance':
            name += ' window'
        term.step(marker, name, detail=outcome, stream=stream)
    if snapshot.operations.get('gaps'):
        term.step('warn', 'Some recent command records are unreadable', stream=stream)


def _sync_label(snapshot, corpus, dot):
    """Automatic sync, and why live sync is waiting when it is."""
    if snapshot.sync.error:
        return 'unavailable'
    if not snapshot.sync.automatic:
        return 'off'
    if corpus.get('state') != 'waiting':
        return 'on'
    if corpus.get('waiting_for') == 'index_rebuild':
        return f'on {dot} paused until the index rebuild finishes'
    return f'on {dot} paused until the new settings apply'


def _rebuild_label(rebuild, dot):
    """The running installation-wide rebuild: its latest stage and start."""
    parts = ['running']
    stage = rebuild.get('stage')
    if isinstance(stage, str) and stage:
        stage = stage[:1].lower() + stage[1:]
        done, total = rebuild.get('done'), rebuild.get('total')
        if type(done) is int and type(total) is int and total > 0:
            stage += f' {done:,} of {total:,}'
        parts.append(stage)
    started = rebuild.get('started_at')
    if isinstance(started, int | float):
        parts.append(f'started {term.format_ago(time.time() - started)}')
    return f' {dot} '.join(parts)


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
    corpus = (snapshot.live_updates or {}).get('corpus') or {}
    rebuild = corpus.get('index_rebuild')
    term.panel('Installation', [
        ('state', _installation_state(snapshot).replace('·', dot)),
        ('last update', _last_outcome(snapshot, _LAST_UPDATE, never='none recorded', dot=dot)),
        ('last checkpoint', _last_checkpoint(snapshot)),
        ('last manual backup', _last_outcome(snapshot, _LAST_BACKUP, dot=dot,
                                             never=f'none yet {dot} daecore memory backup <path>')),
        ('automatic sync', _sync_label(snapshot, corpus, dot)),
        *((('index rebuild', _rebuild_label(rebuild, dot)),) if isinstance(rebuild, dict) else ()),
        ('compute', compute),
        ('disk use', _disk_label(snapshot.resources.get('disk', {}), dot)),
    ], stream=stream)
    term.panel('Agents', _agent_rows(snapshot, dot), stream=stream)
    errors = snapshot.tool_usage.get('recent', {}).get('errors') if snapshot.tool_usage.get('state') == 'available' else None
    if errors:
        term.step('warn', 'Agent tool errors in the last 24 hours', detail=term.count(errors, 'failed call'), stream=stream)
        for failure in snapshot.tool_usage['recent']['error_groups']:
            reason = failure['code'].replace('_', ' ') if failure['code'] else 'reason not recorded'
            term.paragraph(f"{failure['tool']}: {reason} {dot} {term.count(failure['calls'], 'call')}",
                           indent=4, stream=stream)
        omitted = snapshot.tool_usage['recent']['errors_omitted']
        if omitted:
            term.paragraph(f"{term.count(omitted, 'more failed call')} (details omitted)", indent=4, stream=stream)
    if snapshot.models:
        labels = {'embedder': 'Embedding', 'reranker': 'Reranking', 'classifier': 'Classification'}
        rows = []
        for model in snapshot.models.roles:
            label = labels[model['role']]
            state = 'disabled for this profile' if model['state'] == 'not-applicable' else model['state']
            detail = f"{model.get('model_id') or 'identity unavailable'} {dot} {state}"
            if verbose:
                jobs = [(job, ((profile.get('roles') or {}).get(job) or {}).get('provider'))
                        for job in _MODEL_JOBS[model['role']]]
                detail += f' {dot} ' + _placement(jobs)
            rows.append((label, detail))
        term.panel('Local models', rows, stream=stream)
    if daemon.labeling is not None:
        labeling = daemon.labeling
        owed = labeling.get('owed') or {}
        detail = labeling['state']
        if owed.get('inputs') is not None:
            detail += f" {dot} {owed['inputs']} texts remaining"
            if owed.get('retrying'):
                detail += f" {dot} {owed['retrying']} waiting to retry"
        if labeling.get('detail'):
            detail += f" {dot} {labeling['detail']}"
        term.panel('Labeling', [('background', detail)], stream=stream)
    memory = snapshot.inventory.get('memory', {})
    counts = memory.get('data')
    if counts is not None:
        saved, imported = counts['saved'], counts['imported']
        by_agent = ''.join(f" {dot} {provider['name']} {provider['usable']:,}"
                           for provider in counts['providers'].values() if provider['usable'])
        term.panel('Memory', [
            ('saved', f"{saved['current']:,} {dot} {saved['long_term']:,} long-term {dot} "
                      f"{saved['short_term']:,} short-term"),
            ('imported', f"{imported['usable']:,}{by_agent}"),
        ], stream=stream)
        if verbose:
            changes = counts['changes_24h']
            term.panel('Retained storage', [
                ('saved revisions', f"{saved['retained']:,}"),
                ('active / dormant', f"{saved['active']:,} / {saved['dormant']:,}"),
                ('changes in 24 hours', f"{changes['saved']:,} saved {dot} {changes['corrected']:,} corrected "
                                        f"{dot} {changes['annotated']:,} annotated {dot} {changes['readopted']:,} readopted"),
                ('imported revisions', f"{imported['retained']:,}"),
                ('withheld imports', f"{imported['withheld']:,}"),
                ('other revisions', f"{counts['retired']:,}"),
                ('held records', f"{counts['held']:,}"),
                ('database file', term.format_bytes(counts['bytes'])),
                *[(provider['name'], f"{provider['usable']:,} usable {dot} {provider['retained']:,} retained")
                  for provider in counts['providers'].values()],
            ], stream=stream)
    elif not memory.get('error'):
        # With an error, the notes below name the same gap and its reason.
        term.step('warn', 'Memory totals unavailable', stream=stream)
    _inventory_notes(snapshot.inventory.get('memory'), 'Memory', 'Memory', settings=snapshot.settings,
                     verbose=verbose, stream=stream)
    corpus = snapshot.inventory.get('corpus', {}).get('data')
    by_workspace = {row['workspace_id']: row for row in corpus['workspaces']} if corpus else {}
    rows = []
    for workspace in snapshot.workspaces:
        count = by_workspace.get(workspace['workspace_id'], {})
        # Searchable chunks only: recall leaves archived passages out.
        detail = (f"{term.count(count.get('live_files') or 0, 'file')} {dot} "
                  f"{term.count(count.get('live_chunks') or 0, 'chunk')}"
                  if corpus is not None else 'file totals unavailable')
        if workspace['disabled']:
            detail += f' {dot} disabled'
        elif workspace['availability'] != 'available':
            detail += f" {dot} {workspace['availability'].replace('_', ' ')}"
        if verbose:
            if count.get('sealed_chunks'):
                detail += f" {dot} {count['sealed_chunks']:,} archived"
            detail += f" {dot} {Path(workspace['root'])}"
        rows.append((workspace['name'], detail))
    if rows:
        term.panel('Workspaces', rows, stream=stream)
    _inventory_notes(snapshot.inventory.get('corpus'), 'Workspace files', 'Workspace file', settings=snapshot.settings,
                     verbose=verbose, stream=stream)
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
    from daecore.resources.artifacts import render_artifacts

    render_artifacts(snapshot.resources.get('artifacts', {}), verbose=verbose, stream=stream)
    if snapshot.runtime.rollback_error:
        term.step('warn', 'Rollback evidence unavailable',
                  detail=f'{snapshot.runtime.rollback_error}; model cleanup paused', stream=stream)
    if 'control_unsafe' in snapshot.degradation:
        # Unreadable maintenance records, because others can change their folder or file.
        from daecore.daemon.maintenance.status import maintenance_custody_refusal

        _render_custody_refusal(maintenance_custody_refusal(), stream)
    elif snapshot.maintenance.get('active'):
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
    if verbose:
        _render_recent_work(snapshot, stream, dot)
    settings = snapshot.settings
    if settings.get('error'):
        # The reason opens with the file; the path gets its own line, as below.
        term.step('warn', 'Settings file invalid', detail=settings['error'].removeprefix(f"{settings['path']}: "),
                  path=settings['path'], fix='correct the file and save it', stream=stream)
    if settings.get('unknown_keys'):
        term.step('warn', 'Unknown settings ignored', detail=', '.join(settings['unknown_keys']),
                  path=settings['path'], fix='correct or remove them', stream=stream)
    from daecore.cli.source_output import render_watcher

    render_watcher(snapshot.live_updates, pending_unknown=False, stream=stream)
    if snapshot.background_tasks['failed_tasks']:
        term.panel('Background tasks', [
            (name.replace('_', ' '), 'last run failed; automatic retry planned')
            for name in snapshot.background_tasks['failed_tasks']
        ], stream=stream)
    if 'home_unsafe' in snapshot.degradation:
        # Its own row, before setup as well: setup repairs a home your account owns.
        from daecore.private_files import control_refusal

        _render_custody_refusal(control_refusal(Path(snapshot.daecore_home)), stream, setup_repairs=True)
    if 'not_set_up' in snapshot.degradation:
        # Everything else follows from the missing setup; name the one prerequisite.
        term.step('warn', 'Daecore is not set up for this account yet', stream=stream)
        term.fix_hint('daecore setup', stream=stream)
    else:
        # Folder custody and the settings file show as their own rows with their own fixes.
        others = [item for item in snapshot.degradation
                  if item not in {'home_unsafe', 'control_unsafe', 'settings_invalid'}]
        if others:
            term.step('warn', 'Needs attention', detail='; '.join(
                _DEGRADATION.get(item, item.replace('_', ' ')) for item in others), stream=stream)
        if others or _incomplete(snapshot):
            term.fix_hint('daecore doctor', stream=stream)
    summary = ('workspace total unavailable' if 'workspace_registry_unreadable' in snapshot.degradation
               else term.count(len(snapshot.workspaces), 'workspace'))
    if counts is not None:
        summary += f" {dot} {term.count(counts['usable'], 'usable memory', 'usable memories')}"
    if _incomplete(snapshot):
        summary += f' {dot} incomplete'
    term.summary(summary, ok=None if snapshot.degradation or _incomplete(snapshot) else True, stream=stream)


def cmd_status(args):
    if getattr(args, 'watch', False):
        return _watch(args)
    as_json = bool(getattr(args, 'json', False))
    ok, snapshot = machine.guard_json_call(
        build_status_snapshot,
        enabled=as_json, schema_version=STATUS_SCHEMA_VERSION,
    )
    if not ok or snapshot is None:
        return exit_codes.FAILED
    if as_json:
        machine.emit_document(_shown(_payload(snapshot)))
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
    feed = observations()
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
                shown = _shown(payload)
                if json_mode:
                    machine.emit_document(shown, ndjson=True)
                    continue
                stream = _ScreenBuffer(sys.stdout) if terminal else sys.stdout
                term.step('info', shown['observed_at'], detail='Ctrl-C stops only this view', stream=stream)
                if isinstance(snapshot, Exception):
                    term.step('warn', 'Status unavailable', detail=str(snapshot), stream=stream)
                else:
                    render_status(snapshot, verbose=bool(getattr(args, 'verbose', False)), stream=stream)
                if terminal:
                    redraw(stream.getvalue(), changed=changed)
    except KeyboardInterrupt:
        return exit_codes.INTERRUPTED
    return exit_codes.OK
