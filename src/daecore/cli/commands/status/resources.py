"""The RAM, GPU memory and disk Daecore holds."""
from __future__ import annotations

from pathlib import Path

from daecore import term
from daecore.cli.commands.status.models import GPU_MODES


def bytes_label(value) -> str:
    return term.format_bytes(value) if value is not None else 'unknown'


def _total_ram(total):
    if total['private_bytes'] is not None:
        return bytes_label(total['private_bytes'])
    if total['measured_processes']:
        return f"at least {bytes_label(total['measured_bytes'])} (incomplete)"
    return 'unknown'


def _ram_label(memory, dot) -> str:
    """Show the measured total first. A missing reading is never zero."""
    total = memory['total']
    if total['private_bytes'] is None:
        return _total_ram(total)
    connections = memory['connections']
    linked = f"{term.count(connections['processes'], 'agent connection')} {bytes_label(connections['private_bytes'])}"
    if not memory['service']['processes']:
        return f'service stopped {dot} {linked}' if connections['processes'] else 'none while Daecore is stopped'
    own = memory['service']['private_bytes'] + memory['workers']['private_bytes']
    if not connections['processes']:
        return f'{_total_ram(total)} {dot} no agent connections'
    return f'{_total_ram(total)} total {dot} service and workers {bytes_label(own)} {dot} {linked}'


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


def resource_rows(snapshot, dot):
    """What Daecore holds: RAM, GPU memory on a GPU profile, and disk."""
    memory = snapshot.daemon.process_memory
    rows = [('RAM', _ram_label(memory, dot) if memory is not None else 'unavailable')]
    if (snapshot.daemon.execution_profile or {}).get('mode') in GPU_MODES:
        rows.append(('GPU memory', _gpu_label(memory['gpu']) if memory is not None else 'unavailable'))
    rows.append(('disk', _disk_label(snapshot.resources.get('disk', {}), dot)))
    return rows


def render_retained_note(artifacts, stream) -> None:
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


def total_row(value: str) -> tuple:
    """A panel's whole, bold so it stands apart from the parts listed beneath it."""
    return ('total', value, ('bold',), ('bold',))


def memory_use_rows(memory, dot):
    """Each part's private RAM and the most it has held since it started."""
    def detail(part, *extra):
        peak = f"peak {term.format_bytes(part['peak_bytes'])}" if part['peak_bytes'] is not None else None
        return f' {dot} '.join(item for item in (bytes_label(part['private_bytes']), peak, *extra) if item)

    service, workers, connections = memory['service'], memory['workers'], memory['connections']
    total = memory['total']
    if not total['processes'] and total['enumerated']:
        return []
    count = term.count(total['processes'], 'process', 'processes')
    if not total['enumerated']:
        count += ' found'
    rows = [total_row(f'{_total_ram(total)} {dot} {count}')]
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


def measured_roots(roots, home) -> list[str]:
    """The measured folders, home first; a folder inside another was counted with it."""
    paths = [Path(root) for root in roots]
    outer = [root for root, path in zip(roots, paths, strict=True)
             if not any(other != path and path.is_relative_to(other) for other in paths)]
    return sorted(outer, key=lambda root: Path(root) != Path(home))
