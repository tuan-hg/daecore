"""Memory held by Daecore's own processes: the service, its workers and agent connections."""
from __future__ import annotations

import os
import sys
from pathlib import Path


def measure_process_memory(pid: int | None, home: Path) -> dict:
    """Each part's private RAM and peak, and the GPU memory the service and workers recorded.

    Private memory is what a process holds alone, Task Manager's default column
    on Windows. A PID that no longer shows the start its service published is a
    recycled one and counts as no service. Committed memory is space the system
    promised to back, mostly GPU runtime reservations; JSON keeps it.
    """
    import psutil

    from daecore.daemon.process_control import published_start_token
    from daecore.relay_support.processes import process_start_token

    service = None
    if pid is not None:
        try:
            published = published_start_token(pid)
            if published is not None and process_start_token(pid) == published:
                service = psutil.Process(pid)
        except (psutil.Error, OSError):
            pass
    services = [service] if service is not None else []
    workers = _workers(service) if service is not None else []
    parts = {name: [row for row in map(_measure, processes) if row is not None]
             for name, processes in (('service', services), ('workers', workers),
                                     ('connections', _connections(home)))}
    gpu = None
    identities = [row['identity'] for name in ('service', 'workers') for row in parts[name]
                  if row['identity'] is not None]
    if identities:
        from daecore.inference.memory_budget import recorded_gpu_use

        try:
            gpu = recorded_gpu_use(identities)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError):
            gpu = {'used_bytes': None, 'total_bytes': None}  # unreadable: unknown, not none
    return {
        **{name: {'processes': len(rows), 'private_bytes': _sum(rows, 'private'), 'peak_bytes': _sum(rows, 'peak')}
           for name, rows in parts.items()},
        'gpu': gpu,
        'committed_bytes': _sum(parts['service'] + parts['workers'], 'committed'),
    }


def _workers(service) -> list:
    """Every process the service started; a console program's console host belongs to Windows."""
    import psutil

    try:
        children = service.children(recursive=True)
    except (psutil.Error, OSError):
        return []
    return [child for child in children if _name(child) != 'conhost.exe']


def _connections(home: Path) -> list:
    """The relay each agent app starts, found by this installation's relay script.

    Relays are children of the agent apps, not of the service, which keeps no
    record of them. Hosts run the script with a Python interpreter, so only
    those command lines are read.
    """
    import psutil

    from daecore.paths import relay_script_path

    script = os.path.normcase(os.path.abspath(relay_script_path(home)))
    found = []
    for process in psutil.process_iter(['name']):
        if not (process.info.get('name') or '').casefold().startswith('python'):
            continue
        try:
            arguments = process.cmdline()[1:]
        except (psutil.Error, OSError):
            continue
        if any(os.path.normcase(os.path.abspath(argument)) == script for argument in arguments):
            found.append(process)
    return found


def _name(process) -> str:
    import psutil

    try:
        return process.name().casefold()
    except (psutil.Error, OSError):
        return ''


def _measure(process) -> dict | None:
    """One process's figures, or None once it has exited."""
    import psutil

    from daecore.inference.memory_budget import private_resident_bytes
    from daecore.lifecycle_gate import process_start_mark

    try:
        identity = (process.pid, process_start_mark(process))
        info = process.memory_info()
    except psutil.NoSuchProcess:
        return None
    except (psutil.Error, OSError):
        return {'identity': None, 'private': None, 'peak': None, 'committed': None}
    private = private_resident_bytes(process.pid)
    if private is None and not process.is_running():
        return None
    return {'identity': identity, 'private': private, 'peak': _peak_bytes(process.pid, info),
            'committed': getattr(info, 'private', None)}


def _peak_bytes(pid: int, info) -> int | None:
    """The most memory the process has held since it started, where the system keeps it.

    Windows keeps a peak working set and Linux a high-water mark; unlike
    private memory, both count pages shared with other programs.
    """
    peak = getattr(info, 'peak_wset', None)
    if peak is not None:
        return int(peak)
    if sys.platform.startswith('linux'):
        try:
            with open(f'/proc/{pid}/status', encoding='ascii') as status:
                for line in status:
                    if line.startswith('VmHWM:'):
                        return int(line.split()[1]) * 1024
        except (OSError, ValueError, IndexError):
            return None
    return None


def _sum(rows: list[dict], key: str) -> int | None:
    values = [row[key] for row in rows]
    return None if None in values else sum(values)
