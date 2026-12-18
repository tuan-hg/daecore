"""Status arguments, compact rendering and read-only live output."""
from __future__ import annotations

import io
import sys
import time
from contextlib import closing, nullcontext
from pathlib import Path

from daecore import exit_codes, term
from daecore.cli import machine
from daecore.cli.commands.memory.common import recent_returns_row
from daecore.runtime_contracts import (
    CPU_PROVIDER,
    provider_label,
    runtime_install_plan,
    runtime_modes,
)
from daecore.status.problems import PROBLEMS
from daecore.status.snapshot import STATUS_SCHEMA_VERSION, STATUS_TIMES, build_status_snapshot

# Command types whose last outcome the Installation block reports.
_LAST_UPDATE = 'daecore.cli.update'
_LAST_BACKUP = 'daecore.cli.store.backup'
# Each model's jobs in the execution profile, and their short names on screen.
_MODEL_JOBS = {'embedder': ('corpus_embedding', 'query_embedding'), 'reranker': ('reranking',),
               'classifier': ('bulk_classification',)}
_JOBS = {'corpus_embedding': 'corpus', 'query_embedding': 'queries', 'reranking': 'reranking',
         'bulk_classification': 'labeling'}
# Execution profiles that place models on a GPU, and where each runtime provider runs.
_GPU_MODES = {mode for mode in runtime_modes() if runtime_install_plan(mode).provider != CPU_PROVIDER}


def _render_custody_refusal(refusal, stream, *, setup_repairs: bool = False) -> None:
    """Why control writes refuse a folder or file, where, and its one fix: setup
    makes a home your account owns private; anything else is a change by hand."""
    from daecore.private_files import custody_refusal

    if refusal is None:  # repaired since the snapshot
        return
    problem, remedy = custody_refusal(refusal)
    term.step('warn', problem, path=refusal.path,
              fix='daecore setup' if setup_repairs and refusal.kind == 'write' else remedy, stream=stream)


def _refused(daemon, scope):
    """Whether the running service refuses calls in this scope, such as every read."""
    return any(refusal['refuses'] == scope for refusal in daemon.read_refusals or ())


def _refusal_rows(snapshot):
    """Why the service refuses its tools, and the fix for each."""
    if snapshot.daemon.state != 'running':
        return ()
    return tuple(row for refusal in snapshot.daemon.read_refusals or ()
                 for row in (('', refusal['reason']), ('', f"fix: {refusal['fix']}")))


def _recall_state(daemon):
    phase = (daemon.readiness or {}).get('phase')
    # A service that lists its refusals says when a failed warm-up still stands.
    if _refused(daemon, 'search') if daemon.read_refusals is not None else phase == 'failed':
        return 'unavailable'
    if (daemon.search_timeouts or {}).get('repeating') is True:
        return 'timing out'
    if daemon.recall_ready is True:
        return 'ready'
    if phase in {'pending', 'warming'} or daemon.recall_ready is False:
        return 'warming'
    return 'unknown'


def _search_timeout_rows(snapshot):
    """Why recall reads as timing out: the searches that ran out of time, and the step that used most of it."""
    from daecore.observability.rolling import describe_search_timeouts

    timeouts = snapshot.daemon.search_timeouts or {}
    if snapshot.daemon.state == 'running' and timeouts.get('repeating') is True:
        return (('', describe_search_timeouts(timeouts)), ('', 'fix: daecore doctor'))
    return ()


def _warming_rows(snapshot):
    """Why recall is still warming, such as a model waiting for free memory."""
    readiness = snapshot.daemon.readiness or {}
    if (snapshot.daemon.state == 'running' and readiness.get('phase') in {'pending', 'warming'}
            and readiness.get('detail')):
        return (('warming', readiness['detail']),)
    return ()


def _state_problem(snapshot) -> str | None:
    """The listed problem the state row names, unless a plainer state such as disabled or draining comes first."""
    found, scope, daemon = snapshot.degradation, snapshot.workspace, snapshot.daemon
    if 'startup_blocked' in found:
        return 'startup_blocked'
    if scope.user_disabled or scope.user_sentinel_state != 'enabled':
        return None
    for code in ('runtime_state_unreadable', 'runtime_pointer_broken', 'runtime_ownership_unresolved'):
        if code in found:
            return code
    if snapshot.runtime.state in {'draining', 'starting', 'down'} or daemon.locked:
        return None
    refused = _refused(daemon, 'all') or _refused(daemon, 'reads')
    return 'setup_unfinished' if 'setup_unfinished' in found and not refused else None


def _state_problem_rows(snapshot, code):
    """Beneath the state row: why it needs attention and the fix, where Doctor would not name them."""
    if code == 'startup_blocked':
        return (('', snapshot.startup_block['detail']),)
    if code is None or PROBLEMS[code].fix is None:
        return ()
    return ('', PROBLEMS[code].words), ('', f'fix: {PROBLEMS[code].fix}')


def _installation_state(snapshot, problem):
    daemon, scope = snapshot.daemon, snapshot.workspace
    # Only a listed problem needs attention, so this row and the closing mark always agree.
    if problem is not None:
        return f'needs attention · {PROBLEMS[problem].state}'
    if scope.user_disabled:
        return 'disabled'
    if scope.user_sentinel_state != 'enabled':
        return 'scope unavailable'
    if snapshot.runtime.state in {'draining', 'starting'}:
        return snapshot.runtime.state
    if daemon.locked:
        return 'locked · memory unavailable'
    if daemon.state == 'running':
        if snapshot.runtime.state == 'down':
            return 'service running · runtime down'
        if _refused(daemon, 'all'):
            return 'online · memory unavailable'
        if _refused(daemon, 'reads'):
            return 'online · reads refused'
        return f'online · recall {_recall_state(daemon)}'
    return daemon.state.replace('_', ' ')


def _incomplete(snapshot):
    return set(snapshot.inventory) != {'memory', 'corpus'} or any(
        section['state'] != 'available' for section in snapshot.inventory.values())


def _only_interrupted(snapshot):
    """Every missing total ran out of time or met other work; running status again is the fix."""
    gaps = [section for section in snapshot.inventory.values() if section['state'] != 'available']
    return set(snapshot.inventory) == {'memory', 'corpus'} and all(section.get('interrupted') for section in gaps)


def _payload(snapshot, *, verbose=False):
    """The JSON result; the per-file list of retained files only with -v."""
    from daecore.resources.artifacts import artifact_counts

    complete = not _incomplete(snapshot)
    payload = {**snapshot.as_dict(), 'schema_version': STATUS_SCHEMA_VERSION, 'ok': complete,
               **({'error': 'some installation totals are unavailable'} if not complete else {})}
    resources = payload['resources']
    if not verbose and 'artifacts' in resources:
        payload['resources'] = {**resources, 'artifacts': artifact_counts(resources['artifacts'])}
    return payload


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


def _automatic_backup(snapshot) -> str:
    """The newest automatic checkpoint in the dated recovery inventory; "none" only once it was read."""
    from daecore.time_utils import parse_time

    artifacts = snapshot.resources.get('artifacts') or {}
    moments = [moment for item in artifacts.get('items') or ()
               if item.get('owner') == 'checkpoints' and item.get('role') == 'managed_backup'
               and (moment := parse_time(item.get('created_at'))) is not None]
    if moments:
        return term.format_when(max(moments))
    if artifacts.get('state') == 'available':
        return 'none yet'
    return 'not yet checked' if 'Not yet' in (artifacts.get('detail') or '') else 'unavailable'


def _bytes(value) -> str:
    return term.format_bytes(value) if value is not None else 'unknown'


def _total_ram(total):
    if total['private_bytes'] is not None:
        return _bytes(total['private_bytes'])
    if total['measured_processes']:
        return f"at least {_bytes(total['measured_bytes'])} (incomplete)"
    return 'unknown'


def _ram_label(memory, dot) -> str:
    """Show the measured total first. A missing reading is never zero."""
    total = memory['total']
    if total['private_bytes'] is None:
        return _total_ram(total)
    connections = memory['connections']
    linked = f"{term.count(connections['processes'], 'agent connection')} {_bytes(connections['private_bytes'])}"
    if not memory['service']['processes']:
        return f'service stopped {dot} {linked}' if connections['processes'] else 'none while Daecore is stopped'
    own = memory['service']['private_bytes'] + memory['workers']['private_bytes']
    if not connections['processes']:
        return f'{_total_ram(total)} {dot} no agent connections'
    return f'{_total_ram(total)} total {dot} service and workers {_bytes(own)} {dot} {linked}'


def _gpu_label(gpu) -> str:
    """GPU memory the service and its workers recorded holding, and the adapter's size."""
    if gpu is None:
        return 'none in use'
    if gpu['used_bytes'] is None:
        return 'not measured'
    total = gpu['total_bytes']
    return term.format_bytes(gpu['used_bytes']) + (f' of {term.format_bytes(total)}' if total else '')


def _disk_label(disk, dot):
    if disk.get('state') not in {'available', 'partial'}:
        return 'not yet measured' if 'Not yet' in disk.get('detail', '') else 'unavailable'
    from daecore.resources.artifacts import observed_ago

    if last := disk.get('last_complete'):
        from daecore.resources import disk_coverage
        from daecore.time_utils import calendar, parse_time

        date = calendar().wall(parse_time(last['observed_at'])).date()
        pending, _ = disk_coverage(disk)
        progress = 'measuring again' if pending else 'latest scan incomplete'
        return f"{term.format_bytes(last['unique_file_bytes'])} {dot} last complete {date} {dot} {progress}"
    # The size of Daecore's files, each counted once; the categories in -v add up to it.
    label = term.format_bytes(disk['unique_file_bytes'])
    if disk['state'] == 'partial':
        label = 'at least ' + label + ' (incomplete)'
    return f"{label} {dot} measured {observed_ago(disk['observed_at'])}"


def _resource_rows(snapshot, dot):
    """What Daecore holds: RAM, GPU memory on a GPU profile, and disk."""
    memory = snapshot.daemon.process_memory
    rows = [('RAM', _ram_label(memory, dot) if memory is not None else 'unavailable')]
    if (snapshot.daemon.execution_profile or {}).get('mode') in _GPU_MODES:
        rows.append(('GPU memory', _gpu_label(memory['gpu']) if memory is not None else 'unavailable'))
    rows.append(('disk', _disk_label(snapshot.resources.get('disk', {}), dot)))
    return rows


def _update_problem_rows(problem):
    """Why the newest update did not commit, and its fix; a later successful update removes both."""
    if not problem:
        return ()
    return (('', problem['detail']), *((('', f"fix: {problem['repair']}"),) if problem.get('repair') else ()))


def _acceleration_rows(check):
    """Why automatic acceleration serves on the GPU or the CPU, and the fix when its timing is out of date."""
    if not check:
        return ()
    rows = []
    if check['reason']:
        rows.append(('', f"{'GPU' if check['kept'] == 'gpu' else 'CPU'} kept: {check['reason']}"))
    if check['recheck_due']:
        rows.append(('', f"GPU timing out of date: {check['recheck_due']}"))
    elif check['outcome'] == 'refused':
        rows.append(('', 'update the GPU driver to try the GPU again'))
    if check['pace_note']:
        rows.append(('', check['pace_note']))
    if check['fix']:
        rows.append(('', f"fix: {check['fix']}"))
    return tuple(rows)


def _old_folder_rows(old, dot, *, verbose: bool):
    """The folder the last move left, while it is still being removed or still holds files that were never Daecore's."""
    from daecore.cli.old_folder import describe_old_folder

    return (('old folder', describe_old_folder(old, dot, verbose=verbose)),) if old else ()


def _retained_note(artifacts, stream) -> None:
    """One line when retained files need attention, which -v lists; an incomplete list may hold more.
    Both lines say when the list was checked: files cleaned up after that still appear."""
    from daecore.resources.artifacts import artifact_counts, observed_ago

    attention = artifact_counts(artifacts).get('needs_attention')
    partial = bool(artifacts.get('issues'))
    if attention:
        headline = term.count(attention, 'retained file') + (' needs' if attention == 1 else ' need') + ' attention'
        term.step('warn', ('at least ' if partial else '') + headline,
                  detail=f"checked {observed_ago(artifacts['observed_at'])}; {term.for_details('daecore status -v')}",
                  stream=stream)
    elif partial:
        term.step('info', 'Retained files only partly checked',
                  detail=f"{observed_ago(artifacts['observed_at'])}; {term.for_details('daecore status -v')}",
                  stream=stream)


def _memory_use_rows(memory, dot):
    """Each part's private RAM and the most it has held since it started."""
    def detail(part, *extra):
        peak = f"peak {term.format_bytes(part['peak_bytes'])}" if part['peak_bytes'] is not None else None
        return f' {dot} '.join(item for item in (_bytes(part['private_bytes']), peak, *extra) if item)

    service, workers, connections = memory['service'], memory['workers'], memory['connections']
    total = memory['total']
    if not total['processes'] and total['enumerated']:
        return []
    count = term.count(total['processes'], 'process', 'processes')
    if not total['enumerated']:
        count += ' found'
    rows = [_total_row(f'{_total_ram(total)} {dot} {count}')]
    if service['processes']:
        rows.append(('service', detail(service)))
    if workers['processes']:
        gpu = memory['gpu']
        held = None if gpu is None else ('GPU memory not measured' if gpu['used_bytes'] is None
                                         else f"{term.format_bytes(gpu['used_bytes'])} GPU memory")
        rows.append(('workers', detail(workers, term.count(workers['processes'], 'process', 'processes'), held)))
    if connections['processes']:
        rows.append(('agent connections', detail(connections, f"{connections['processes']:,} connected")))
    return rows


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


def _placement(jobs, mode=None) -> str:
    """Where a model runs: one place when all its jobs agree, otherwise each job's."""
    def place(provider):
        if not provider or provider == CPU_PROVIDER:
            return 'CPU' if provider else None
        return f'GPU ({provider_label(provider, mode=mode)})'

    places = {place(provider) for _job, provider in jobs}
    if len(places) == 1:
        place = places.pop()
        return f'on {place}' if place else 'placement unavailable'
    return '; '.join(f'{_JOBS[job]} on {place(provider)}' if provider
                     else f'{_JOBS[job]} placement unavailable' for job, provider in jobs)


def _compute_label(snapshot, dot) -> str:
    """The device models run on and how many are ready; -v names each model."""
    import re

    daemon = snapshot.daemon
    mode = (daemon.execution_profile or {}).get('mode')
    compute = mode.upper() if mode else 'unavailable'
    if mode in _GPU_MODES and daemon.device:
        device = re.sub(r'^GPU \d+: ', '', daemon.device).partition(' (UUID:')[0]
        compute = f'{device} {dot} {compute}'
    from daecore.daemon.status import not_serving_models

    live = ', '.join(not_serving_models(daemon.models))
    live = f' {dot} {live}' if live else ''
    models = snapshot.models
    if models is None:
        return f'{compute} {dot} model status unavailable{live}'
    # Unverified bytes still serve, as the serving posture counts them.
    ready = sum(role['state'] in {'ready', 'unverified'} for role in models.roles)
    if ready == len(models.roles):
        return f"{compute} {dot} {term.count(ready, 'model')} ready{live}"
    return (f"{compute} {dot} {ready:,} of {term.count(len(models.roles), 'model')} ready"
            + (f' {dot} {models.detail}' if models.detail else '') + live)


def _uptime(seconds: float) -> str:
    minutes = int(seconds) // 60
    if minutes < 60:
        return f'{minutes} min'
    hours, minutes = divmod(minutes, 60)
    if hours >= 48:
        return f'{hours // 24} days {hours % 24} h'
    return f'{hours} h {minutes} min' if minutes else f'{hours} h'


def _agent_rows(snapshot, dot, *, verbose=False):
    """Live sessions, the latest tool call and the last day's calls; -v adds recall speed."""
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
    recall = recent.get('recall_ms')
    if verbose and recall:
        rows.append(('recall speed', f"median {term.format_duration_ms_with_seconds(recall['median'])} {dot} slowest "
                                     f"{term.format_duration_ms_with_seconds(recall['slowest'])} {dot} "
                                     f"{term.count(recall['calls'], 'recall')}"))
    return rows


def _render_details(snapshot, stream):
    """The -v panels: this computer, each part's memory and disk use, tool use and the service."""
    daemon = snapshot.daemon
    dot = term.glyph('·', stream)
    hardware = [(row.partition(': ')[0], row.partition(': ')[2].replace('·', dot))
                for row in snapshot.resources.get('hardware', ())]
    # Available system RAM was a setup-time fact; only installed capacity is
    # stable enough to repeat from the hourly hardware observation.
    hardware = [(name, detail.split(f' {dot} ')[0] if name == 'Memory' else detail) for name, detail in hardware]
    if not hardware:
        hardware.append(('hardware', 'not yet measured'))
    hardware.append(('running for', _uptime(daemon.uptime_sec) if daemon.uptime_sec is not None else 'not running'))
    term.panel('System', hardware, stream=stream)
    rows = _memory_use_rows(daemon.process_memory, dot) if daemon.process_memory is not None else []
    if rows:
        term.panel('Memory use', rows, stream=stream)
        term.step('info', 'Private memory' + (', as Task Manager shows it' if sys.platform == 'win32' else ''),
                  detail='a peak is the most held since start, shared memory included', stream=stream)
    disk = snapshot.resources.get('disk', {})
    if disk.get('categories'):
        largest_first = sorted(disk['categories'].items(), key=lambda item: -item[1])
        heading = 'Disk use so far' if disk.get('last_complete') else 'Disk use'
        term.panel(heading, [(name, term.format_bytes(size)) for name, size in largest_first], stream=stream)
        roots = _measured_roots(disk.get('roots') or (), snapshot.daecore_home)
        if roots:
            term.step('info', 'Measured in ' + ' and '.join(roots), detail='shared files counted once', stream=stream)
        else:
            term.step('info', 'Shared files counted once', stream=stream)
    if disk.get('issues'):
        from daecore.resources import disk_coverage

        _, problems = disk_coverage(disk)
        if problems:
            term.step('warn', 'Disk measurement incomplete', detail='; '.join(problems), stream=stream)
        else:
            term.step('info', 'Measuring disk use in the background', stream=stream)
    elif disk.get('state') == 'unavailable' and 'Not yet' not in disk.get('detail', ''):
        term.step('warn', 'Disk use unavailable', detail=disk.get('detail'), stream=stream)
    usage = snapshot.tool_usage
    if usage.get('state') != 'available':
        term.step('info', 'Tool use unavailable', detail=usage.get('detail'), stream=stream)
    else:
        lifetime = usage['all_time']
        outcomes = {row['name']: row['calls'] for row in lifetime['by_outcome']}
        total = f"{term.count(lifetime['calls'], 'call')} since {term.format_when(usage['started_at'])}"
        if outcomes.get('error'):
            total += f" {dot} {term.count(outcomes['error'], 'error')}"
        if outcomes.get('refused'):
            total += f" {dot} {outcomes['refused']:,} refused"
        term.panel(f'MCP tool use {dot} all time', [_total_row(total), *[
            (row['name'], f"{term.count(row['calls'], 'call')} {dot} "
                          f"{term.format_duration_ms_with_seconds(row['duration_ms'] / row['calls'])} avg.")
            for row in _busiest_first(lifetime['by_tool'])]], stream=stream)
        from daecore.cli.client_names import client_label, explain_same_app

        term.panel('Agent apps', [(client_label(row['name']), term.count(row['calls'], 'call'))
                                  for row in _busiest_first(lifetime['by_agent'])], stream=stream)
        explain_same_app((row['name'] for row in lifetime['by_agent']), stream=stream)
        # JSON keeps the full coverage statement; the screen keeps what changes a reading.
        term.step('info', 'Recorded MCP calls only', detail='times exclude network delivery', stream=stream)
    term.panel('Service', [
        ('address', f'{daemon.host}:{daemon.port}' if daemon.host and daemon.port else 'not running'),
        ('search index', _index_label(snapshot.index)),
        ('workspace here', _workspace_here(snapshot.workspace, dot)),
    ], stream=stream)


def _index_label(index) -> str:
    if index.rebuild_deferred:
        return 'rebuild pending'
    if index.generation is None:
        return 'not built yet'
    return f'rebuilt {term.format_when(index.last_flip)}' if index.last_flip is not None else 'built'


def _workspace_here(workspace, dot) -> str:
    """The workspace for this folder and whether Daecore works in it, as both on/off switches decide."""
    if workspace.name is None:
        return 'not registered here'
    if workspace.user_disabled or workspace.workspace_disabled:
        state = 'disabled'
    elif workspace.user_sentinel_state == workspace.workspace_sentinel_state == 'enabled':
        state = 'enabled'
    else:
        state = 'on/off state unknown'
    return f'{workspace.name} {dot} {state}'


def _labeling_shown(labeling) -> bool:
    """Only work waiting, retrying or failed needs a reader's eye."""
    owed = labeling.get('owed') or {}
    return labeling['state'] == 'failed' or bool(owed.get('inputs') or owed.get('retrying'))


def _inventory_notes(section, totals: str, *, settings, stream) -> None:
    """Beneath its block: why its totals are missing, or how old the earlier ones shown are."""
    if section is None or not section['error']:
        return
    if section['data'] is not None and section['observed_at']:
        from daecore.time_utils import parse_time, utc_now

        age = max(0, int((utc_now() - parse_time(section['observed_at'])).total_seconds()))
        headline = f'{totals} totals from {term.format_ago(age)}'
    else:
        headline = f'{totals} totals unavailable'
    if section.get('interrupted'):
        detail = 'counting took too long, run status again'
    else:
        # The settings row already gives an invalid file's reason, with or without its path.
        reason = settings.get('error')
        shared = reason and section['error'] in {reason, reason.removeprefix(f"{settings['path']}: ")}
        detail = 'the settings file is invalid' if shared else section['error']
    term.step('warn', headline, detail=detail, stream=stream)


def _sync_label(snapshot, corpus, dot):
    """The saved automatic-sync setting, and whether it is in effect: the running service applies it within a
    tick, and a stopped one when it starts. Also why live sync is waiting when it is."""
    if snapshot.sync.error:
        return 'unavailable'
    if not snapshot.sync.automatic:
        return 'off'
    if snapshot.daemon.state != 'running':
        return f'on {dot} starts with Daecore'
    if corpus.get('state') != 'waiting':
        return 'on'
    if corpus.get('waiting_for') == 'index_rebuild':
        return f'on {dot} paused until the index rebuild finishes'
    return f'on {dot} paused until the new settings apply'


def _rebuild_label(rebuild, dot):
    """The background indexing as the live row shows it: what it works on, the phase with its count,
    the file it is on, and when it started; ``running`` until its first report."""
    parts = []
    heading = rebuild.get('heading')
    if isinstance(heading, list | tuple) and heading and isinstance(heading[0], str) and heading[0]:
        detail = heading[1] if len(heading) > 1 and isinstance(heading[1], str) else ''
        parts.append(heading[0] + (f' {dot} {detail}' if detail else ''))
    stage = rebuild.get('stage')
    if isinstance(stage, str) and stage:
        stage = stage[:1].lower() + stage[1:]
        done, total, tally = rebuild.get('done'), rebuild.get('total'), rebuild.get('tally')
        if type(done) is int and type(total) is int and total > 0:
            stage += f' {done:,} of {total:,}'
        elif type(done) is int and isinstance(tally, str) and tally:
            stage += f' {dot} {done:,} {tally}'
        parts.append(stage)
    place = rebuild.get('place')
    if isinstance(place, str) and place:
        parts.append(place)
    if not parts:
        parts.append('running')
    started = rebuild.get('started_at')
    if isinstance(started, int | float):
        parts.append(f'started {term.format_ago(time.time() - started)}')
    return f' {dot} '.join(parts)


def _render_installation(snapshot, dot, *, verbose, stream):
    corpus = (snapshot.live_updates or {}).get('corpus') or {}
    rebuild = corpus.get('index_rebuild')
    problem = _state_problem(snapshot)
    term.panel('Installation', [
        ('state', _installation_state(snapshot, problem).replace('·', dot)),
        *_state_problem_rows(snapshot, problem),
        *_warming_rows(snapshot),
        *_refusal_rows(snapshot),
        *_search_timeout_rows(snapshot),
        ('last update', _last_outcome(snapshot, _LAST_UPDATE, never='none recorded', dot=dot)),
        *_update_problem_rows(snapshot.last_update),
        ('automatic backup', _automatic_backup(snapshot)),
        ('manual backup', _last_outcome(snapshot, _LAST_BACKUP, dot=dot,
                                        never=f'none yet {dot} daecore memory backup <path>')),
        ('automatic sync', _sync_label(snapshot, corpus, dot)),
        *((('workspace files', _rebuild_label(rebuild, dot)),) if isinstance(rebuild, dict) else ()),
        ('compute', _compute_label(snapshot, dot)),
        *_acceleration_rows(snapshot.acceleration_check),
        *_old_folder_rows(snapshot.old_folder, dot, verbose=verbose),
    ], stream=stream)


def _render_tool_errors(usage, dot, *, verbose, stream):
    """The last day's failed agent calls, when there were any."""
    recent = usage.get('recent', {}) if usage.get('state') == 'available' else {}
    if not recent.get('errors'):
        return
    term.step('warn', 'Agent tool errors in the last 24 hours', detail=term.count(recent['errors'], 'failed call'),
              stream=stream)
    for failure in recent['error_groups']:
        # The tool's error code is an exact token: -v and --json carry it.
        reason = f": {failure['code'] or 'no error code recorded'}" if verbose else ''
        term.paragraph(f"{failure['tool']}{reason} {dot} {term.count(failure['calls'], 'call')}", indent=4, stream=stream)
    if recent['errors_omitted']:
        term.paragraph(f"{term.count(recent['errors_omitted'], 'more failed call')} (details omitted)", indent=4,
                       stream=stream)


def _render_models(snapshot, dot, stream):
    """Each local model's identity, state and where it runs."""
    labels = {'embedder': 'Embedding', 'reranker': 'Reranking', 'classifier': 'Classification'}
    profile = snapshot.daemon.execution_profile or {}
    rows = []
    for model in snapshot.models.roles:
        jobs = [(job, ((profile.get('roles') or {}).get(job) or {}).get('provider')) for job in _MODEL_JOBS[model['role']]]
        rows.append((labels[model['role']],
                     f"{model.get('model_id') or 'identity unavailable'} {dot} {model['state']} {dot} "
                     f"{_placement(jobs, profile.get('mode'))}"))
    term.panel('Local models', rows, stream=stream)


def _render_labeling(labeling, dot, stream):
    if labeling is None or not _labeling_shown(labeling):
        return
    owed = labeling.get('owed') or {}
    detail = labeling['state']
    if owed.get('inputs') is not None:
        detail += f" {dot} {term.count(owed['inputs'], 'text')} remaining"
        if owed.get('retrying'):
            detail += f" {dot} {owed['retrying']:,} waiting to retry"
    if labeling.get('detail'):
        detail += f" {dot} {labeling['detail']}"
    term.panel('Labeling', [('background', detail)], stream=stream)


def _render_memory(snapshot, dot, *, verbose, stream):
    memory = snapshot.inventory.get('memory', {})
    counts = memory.get('data')
    if counts is not None:
        saved, imported = counts['saved'], counts['imported']
        by_agent = ''.join(f" {dot} {provider['name']} {provider['usable']:,}"
                           for provider in counts['providers'].values() if provider['usable'])
        rows = [
            ('saved', f"{saved['current']:,}"),
            ('agent memory', f"{imported['usable']:,}{by_agent}"),
        ]
        if verbose:
            rows.append(recent_returns_row(counts['returned_in_last_30_days']))
        term.panel('Memory', rows, stream=stream)
    elif not memory.get('error'):
        # With an error, the notes below name the same gap and its reason.
        term.step('warn', 'Memory totals unavailable', stream=stream)
    _inventory_notes(snapshot.inventory.get('memory'), 'Memory', settings=snapshot.settings, stream=stream)


def _workspace_detail(workspace, corpus, count, dot) -> str:
    """One workspace's searchable files and passages, then its switch, its folder or its file states."""
    if corpus is None:
        detail = 'file totals unavailable'
    else:
        detail = (f"{term.count(count.get('files') or 0, 'searchable file')} {dot} "
                  f"{term.count(count.get('chunks') or 0, 'passage')}")
    if workspace['disabled']:
        return f'{detail} {dot} disabled'
    if workspace['availability'] != 'available':
        return f"{detail} {dot} {workspace['availability'].replace('_', ' ')}"
    if corpus is None:
        return detail
    states = count.get('state_counts')
    if states is None:
        detail += f" {dot} file state counts unknown"
    else:
        for state in ('out_of_date', 'not_indexed_yet', 'left_out'):
            detail += f" {dot} {states[state]:,} {state.replace('_', ' ')}"
    flagged = count.get('flagged_files')
    return detail + (f" {dot} {flagged:,} flagged for review" if flagged is not None else f" {dot} review count unknown")


def _render_workspaces(snapshot, dot, *, verbose, stream):
    corpus = snapshot.inventory.get('corpus', {}).get('data')
    counts = {row['workspace_id']: row for row in corpus['workspaces']} if corpus else {}
    rows = []
    for workspace in snapshot.workspaces:
        detail = _workspace_detail(workspace, corpus, counts.get(workspace['workspace_id'], {}), dot)
        rows.append((workspace['name'], f"{detail} {dot} {Path(workspace['root'])}" if verbose else detail))
    if rows:
        term.panel('Workspaces', rows, stream=stream)
    _inventory_notes(snapshot.inventory.get('corpus'), 'Workspace file', settings=snapshot.settings, stream=stream)


def _render_work(snapshot, stream):
    """The maintenance or command in progress, or why its records cannot be read."""
    maintenance, active = snapshot.maintenance, snapshot.operations.get('active')
    if 'control_unsafe' in snapshot.degradation:
        # Unreadable maintenance records, because others can change their folder or file.
        from daecore.daemon.maintenance.status import maintenance_custody_refusal

        _render_custody_refusal(maintenance_custody_refusal(), stream)
    elif maintenance.get('active'):
        term.panel('Work in progress', [
            ('operation', _operation_name(maintenance.get('operation'))),
            ('phase', str(maintenance.get('phase') or 'unknown').replace('_', ' ')),
            ('recovery', 'needs attention' if maintenance.get('recovery_required') else 'owned by the running operation'),
        ], stream=stream)
        if maintenance.get('action'):
            term.step('warn', maintenance['action'], stream=stream)
    elif active and active['verified']:
        term.step('info', _operation_name(active['operation']), detail='in progress', stream=stream)
    elif active:
        term.step('warn', 'Operation state unavailable', stream=stream)


def _render_settings(settings, stream):
    if settings.get('error'):
        # The reason opens with the file; the path gets its own line, as below.
        term.step('warn', 'Settings file invalid', detail=settings['error'].removeprefix(f"{settings['path']}: "),
                  path=settings['path'], fix='correct the file and save it', stream=stream)
    if settings.get('unknown_keys'):
        term.step('warn', 'Unknown settings ignored', detail=', '.join(settings['unknown_keys']),
                  path=settings['path'], fix='correct or remove them', stream=stream)


def _render_attention(snapshot, stream):
    """The listed problems no row above explains, then the command that looks into them."""
    if 'home_unsafe' in snapshot.degradation:
        # Its own row, before setup as well: setup repairs a home your account owns.
        from daecore.private_files import control_refusal

        _render_custody_refusal(control_refusal(Path(snapshot.daecore_home)), stream, setup_repairs=True)
    if 'not_set_up' in snapshot.degradation:
        from _daecore_entry import NOT_SET_UP

        # Everything else follows from the missing setup; name the one prerequisite.
        term.step('warn', NOT_SET_UP, stream=stream)
        term.fix_hint('daecore setup', stream=stream)
        return
    explained = {refusal['code'] for refusal in snapshot.daemon.read_refusals or ()}
    state_problem = _state_problem(snapshot)
    if _state_problem_rows(snapshot, state_problem):
        explained.add(state_problem)
    others = [code for code in snapshot.degradation if code not in explained and not PROBLEMS[code].own_row]
    if others:
        term.step('warn', 'Needs attention', detail='; '.join(PROBLEMS[code].words for code in others), stream=stream)
    if others or not _only_interrupted(snapshot):
        term.fix_hint('daecore doctor', stream=stream)


def _render_closing(snapshot, dot, stream):
    text = ('workspace total unavailable' if 'workspace_registry_unreadable' in snapshot.degradation
            else term.count(len(snapshot.workspaces), 'workspace'))
    counts = snapshot.inventory.get('memory', {}).get('data')
    if counts is not None:
        text += f" {dot} {term.count(counts['usable'], 'usable memory', 'usable memories')}"
    if _incomplete(snapshot):
        text += f' {dot} incomplete'
    term.summary(text, ok=None if snapshot.degradation or _incomplete(snapshot) else True, stream=stream)


def render_status(snapshot, *, verbose=False, stream=None):
    stream = stream or sys.stdout
    dot = term.glyph('·', stream)
    term.header('Daecore ' + (term.version(snapshot.version) if snapshot.version else 'status'),
                snapshot.daecore_home if verbose else None, stream=stream)
    _render_installation(snapshot, dot, verbose=verbose, stream=stream)
    term.panel('Resources', _resource_rows(snapshot, dot), stream=stream)
    if not verbose:
        _retained_note(snapshot.resources.get('artifacts') or {}, stream)
    term.panel('Agents', _agent_rows(snapshot, dot, verbose=verbose), stream=stream)
    _render_tool_errors(snapshot.tool_usage, dot, verbose=verbose, stream=stream)
    if verbose and snapshot.models:
        _render_models(snapshot, dot, stream)
    _render_labeling(snapshot.daemon.labeling, dot, stream)
    _render_memory(snapshot, dot, verbose=verbose, stream=stream)
    _render_workspaces(snapshot, dot, verbose=verbose, stream=stream)
    if verbose:
        from daecore.resources.artifacts import render_retained

        _render_details(snapshot, stream)
        render_retained(snapshot.resources.get('artifacts', {}), stream=stream)
    if snapshot.runtime.rollback_error:
        term.step('warn', 'Rollback evidence unavailable',
                  detail=f'{snapshot.runtime.rollback_error}; model cleanup paused', stream=stream)
    _render_work(snapshot, stream)
    _render_settings(snapshot.settings, stream)
    from daecore.cli.source_output import render_watcher

    render_watcher(snapshot.live_updates, pending_unknown=False, stream=stream)
    if snapshot.background_tasks['failed_tasks']:
        term.panel('Background tasks', [
            (name.replace('_', ' '), 'last run failed; automatic retry planned')
            for name in snapshot.background_tasks['failed_tasks']
        ], stream=stream)
    _render_attention(snapshot, stream)
    _render_closing(snapshot, dot, stream)


def cmd_status(args):
    if getattr(args, 'watch', False):
        return _watch(args)
    as_json = bool(getattr(args, 'json', False))
    verbose = bool(getattr(args, 'verbose', False))
    with nullcontext() if as_json else term.waiting('Reading status'):
        ok, snapshot = machine.guard_json_call(
            lambda: build_status_snapshot(recent_returns=verbose),
            enabled=as_json, schema_version=STATUS_SCHEMA_VERSION,
        )
    if not ok or snapshot is None:
        return exit_codes.FAILED
    if as_json:
        machine.emit_document(_shown(_payload(snapshot, verbose=verbose)))
    else:
        render_status(snapshot, verbose=verbose)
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
    from daecore.status.watch import comparison_value, observations
    from daecore.time_utils import utc_now

    json_mode = bool(getattr(args, 'json', False))
    verbose = bool(getattr(args, 'verbose', False))
    terminal = not json_mode and sys.stdout.isatty()
    previous = None
    feed = observations(recent_returns=verbose)
    try:
        with closing(feed), term.screen(sys.stdout) if terminal else nullcontext() as redraw:
            for snapshot in feed:
                payload = ({'schema_version': STATUS_SCHEMA_VERSION, 'ok': False, 'error': str(snapshot),
                            'observed_at': utc_now().isoformat()}
                           if isinstance(snapshot, Exception) else _payload(snapshot, verbose=verbose))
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
                    render_status(snapshot, verbose=verbose, stream=stream)
                if terminal:
                    redraw(stream.getvalue(), changed=changed)
    except KeyboardInterrupt:
        return exit_codes.INTERRUPTED
    return exit_codes.OK
