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

    from daecore.daemon.trust import published_start_token
    from daecore.relay_support.processes import process_start_token

    service = published = None
    if pid is not None:
        try:
            published = published_start_token(pid)
            if published and process_start_token(pid) == published:
                service = psutil.Process(pid)
        except (psutil.Error, OSError):
            pass
    workers = _workers(service) if service is not None else []
    try:
        connections, inspected = _connections()
    except (psutil.Error, OSError):
        connections, inspected = [], False
    # A client launched under the service can also appear in the child tree.
    # Measure it once, in the same category as independently launched relays.
    seen = set()

    def measure(group):
        rows = []
        for process in group:
            if process.pid in seen:
                continue
            seen.add(process.pid)
            row = _measure(process)
            if row is not None:
                rows.append(row)
        return rows

    parts = {
        'service': measure([service] if service is not None else []),
        'connections': measure(connections),
        'workers': measure(workers or []),
    }
    enumerated = workers is not None and inspected
    try:
        same_service = bool(parts['service']) and process_start_token(pid) == published
    except OSError:
        same_service = False
    if pid is not None and not same_service:
        # A stopped or replaced service cannot vouch for the children we saw.
        parts['service'] = []
        parts['workers'] = []
        enumerated = False
    rows = [row for group in parts.values() for row in group]
    measured = [row['private'] for row in rows if row['private'] is not None]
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
        'total': {
            'processes': len(rows), 'measured_processes': len(measured), 'enumerated': enumerated,
            'private_bytes': _sum(rows, 'private') if enumerated else None, 'measured_bytes': sum(measured),
        },
        **{name: {'processes': len(rows), 'private_bytes': _sum(rows, 'private'), 'peak_bytes': _sum(rows, 'peak')}
           for name, rows in parts.items()},
        'gpu': gpu,
        'committed_bytes': _sum(parts['service'] + parts['workers'], 'committed'),
    }


def _workers(service) -> list | None:
    """Every process the service started; a console program's console host belongs to Windows."""
    import psutil

    try:
        children = service.children(recursive=True)
    except (psutil.Error, OSError):
        return None
    return [child for child in children if _name(child) != 'conhost.exe']


def _connections() -> tuple[list, bool]:
    """The relay each agent app starts, found by this account's script or managed executable.

    Relays are children of the agent apps, not of the service, which keeps no
    record of them. Read only Python and named relay command lines. A
    recognizable name alone cannot prove which script the process runs.
    """
    import psutil

    from daecore.paths import relay_script_path
    from daecore.relay_support.processes import RELAY_IMAGE
    from daecore.subprocesses import WINDOWS_RELAY_LOADER

    script = os.path.normcase(os.path.abspath(relay_script_path()))
    found = []
    inspected = True
    for process in psutil.process_iter(['name']):
        name = (process.info.get('name') or '').casefold()
        if name != RELAY_IMAGE and not name.startswith('python'):
            continue
        try:
            arguments = process.cmdline()[1:]
            if name == RELAY_IMAGE and arguments[:1] == ['--managed']:
                from daecore.daemon import runtime

                if runtime.matches_native_relay(process.exe(), arguments):
                    found.append(process)
                continue
        except psutil.NoSuchProcess:
            continue
        except (psutil.Error, OSError):
            if name == RELAY_IMAGE:
                inspected = False
            continue
        # A script mentioned as data (e.g. by a test or editor) is not a relay.
        if tuple(arguments[:-1]) == WINDOWS_RELAY_LOADER:
            arguments = arguments[-1:]
        elif arguments and arguments[0] == '-I':
            arguments = arguments[1:]
        if arguments and os.path.isabs(arguments[0]) and os.path.normcase(os.path.abspath(arguments[0])) == script:
            found.append(process)
    return found, inspected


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
    try:
        if not process.is_running():
            return None
    except psutil.NoSuchProcess:
        return None
    except (psutil.Error, OSError):
        return {'identity': None, 'private': None, 'peak': None, 'committed': None}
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
