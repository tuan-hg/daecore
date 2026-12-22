"""The panels only ``-v`` shows: this computer, memory and disk use, tool use and the service."""
from __future__ import annotations

import sys

from daecore import term
from daecore.cli.commands.status.activity import render_tool_use
from daecore.cli.commands.status.resources import measured_roots, memory_use_rows


def _uptime(seconds: float) -> str:
    minutes = int(seconds) // 60
    if minutes < 60:
        return f'{minutes} min'
    hours, minutes = divmod(minutes, 60)
    if hours >= 48:
        return f'{hours // 24} days {hours % 24} h'
    return f'{hours} h {minutes} min' if minutes else f'{hours} h'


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


def _render_system(snapshot, dot, stream) -> None:
    hardware = [(row.partition(': ')[0], row.partition(': ')[2].replace('·', dot))
                for row in snapshot.resources.get('hardware', ())]
    # Available system RAM was a setup-time fact; only installed capacity is
    # stable enough to repeat from the hourly hardware observation.
    hardware = [(name, detail.split(f' {dot} ')[0] if name == 'Memory' else detail) for name, detail in hardware]
    uptime = snapshot.daemon.uptime_sec
    term.panel('System', [*(hardware or [('hardware', 'not yet measured')]),
                          ('running for', _uptime(uptime) if uptime is not None else 'not running')], stream=stream)


def _render_memory_use(memory, dot, stream) -> None:
    rows = memory_use_rows(memory, dot) if memory is not None else []
    if rows:
        term.panel('Memory use', rows, stream=stream)
        term.step('info', 'Private memory' + (', as Task Manager shows it' if sys.platform == 'win32' else ''),
                  detail='a peak is the most held since start, shared memory included', stream=stream)


def _render_disk_categories(disk, home, stream) -> None:
    largest_first = sorted(disk['categories'].items(), key=lambda item: -item[1])
    heading = 'Disk use so far' if disk.get('last_complete') else 'Disk use'
    term.panel(heading, [(name, term.format_bytes(size)) for name, size in largest_first], stream=stream)
    roots = measured_roots(disk.get('roots') or (), home)
    if roots:
        term.step('info', 'Measured in ' + ' and '.join(roots), detail='shared files counted once', stream=stream)
    else:
        term.step('info', 'Shared files counted once', stream=stream)


def _render_disk_coverage(disk, stream) -> None:
    """Why the disk figures are incomplete, when they are."""
    if disk.get('issues'):
        from daecore.resources import disk_coverage

        _, problems = disk_coverage(disk)
        if problems:
            term.step('warn', 'Disk measurement incomplete', detail='; '.join(problems), stream=stream)
        else:
            term.step('info', 'Measuring disk use in the background', stream=stream)
    elif disk.get('state') == 'unavailable' and 'Not yet' not in disk.get('detail', ''):
        term.step('warn', 'Disk use unavailable', detail=disk.get('detail'), stream=stream)


def render_details(snapshot, dot, stream):
    """The -v panels: this computer, each part's memory and disk use, tool use and the service."""
    daemon, disk = snapshot.daemon, snapshot.resources.get('disk', {})
    _render_system(snapshot, dot, stream)
    _render_memory_use(daemon.process_memory, dot, stream)
    if disk.get('categories'):
        _render_disk_categories(disk, snapshot.daecore_home, stream)
    _render_disk_coverage(disk, stream)
    render_tool_use(snapshot.tool_usage, dot, stream)
    term.panel('Service', [
        ('address', f'{daemon.host}:{daemon.port}' if daemon.host and daemon.port else 'not running'),
        ('search index', _index_label(snapshot.index)),
        ('workspace here', _workspace_here(snapshot.workspace, dot)),
    ], stream=stream)
