"""Dated resource observations; the scheduler measures, status only reads.

Disk figures are unique logical file bytes, not allocated or reclaimable space.
Links are never followed; hardlinks count once across all named roots.
"""
from __future__ import annotations

import json
import math
import os
import re
import stat
import time
from pathlib import Path

from daecore._atomic_file import atomic_write_bytes
from daecore.time_utils import utc_now

FILENAME = 'resource-usage.json'
REFRESH_SECONDS = 3600.0
_MAX_ENTRIES = 200_000
_MEASURE_SECONDS = 15.0
_HOME_CATEGORIES = {'runtime': 'Runtimes', 'recovery': 'Recovery', 'projects': 'Memory',
                    'models': 'Models', 'work': 'Temporary work'}


def measure_disk(roots: tuple[tuple[str, Path], ...], *, index_base: Path | None = None) -> dict:
    """One bounded metadata walk; partial evidence is never a complete total."""
    started = time.monotonic()
    deadline = started + _MEASURE_SECONDS
    seen = set()
    categories: dict[str, int] = {}
    issues = set()
    entries = 0
    files = 0
    index_pattern = None
    if index_base is not None:
        from daecore.storage.index.pointer import ACTIVATION_SUFFIX, POINTER_SUFFIX

        # Observation only, never deletion authority. Unknown names inside
        # this namespace make coverage partial rather than silently vanish.
        suffix = (r'(?:-wal|-shm|\.gen-\d+(?:\.quarantined-\d+)?(?:-wal|-shm)?'
                  r'|\.objects-[0-9a-f]{32}\.enc(?:-wal|-shm|\.roots)?'
                  r'|\.rebuild(?:-wal|-shm)?|\.generation\.lock'
                  '|' + re.escape(POINTER_SUFFIX) + '|' + re.escape(ACTIVATION_SUFFIX) + ')?')
        index_pattern = re.compile(re.escape(index_base.name) + suffix, re.IGNORECASE if os.name == 'nt' else 0)
    walk_roots = (*roots, *((('Indexes', index_base.parent),) if index_base is not None else ()))
    # Stop even inside a single unusually wide directory.
    for category, root in walk_roots:
        stack = [root]
        while stack:
            path = stack.pop()
            if time.monotonic() >= deadline or entries >= _MAX_ENTRIES:
                issues.add('measurement budget exhausted')
                break
            entries += 1
            try:
                info = path.lstat()
                if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
                    issues.add('linked entries excluded')
                    continue
                identity = (info.st_dev, info.st_ino)
                if not info.st_ino:
                    issues.add('file identity unavailable')
                    continue
                index_parent = category == 'Indexes' and index_base is not None and path == index_base.parent
                if identity in seen and not index_parent:
                    continue
                if not index_parent:
                    seen.add(identity)
                if stat.S_ISDIR(info.st_mode):
                    with os.scandir(path) as children:
                        for child in children:
                            if len(stack) + entries >= _MAX_ENTRIES or time.monotonic() >= deadline:
                                issues.add('measurement budget exhausted')
                                break
                            if index_parent:
                                entries += 1
                                if index_pattern.fullmatch(child.name) is None:
                                    if os.path.normcase(child.name).startswith((os.path.normcase(index_base.name) + '.', os.path.normcase(index_base.name) + '-')):
                                        issues.add('unrecognized index artifacts excluded')
                                    continue
                            stack.append(Path(child.path))
                elif stat.S_ISREG(info.st_mode):
                    name = category
                    if category == 'Installation':
                        first = path.relative_to(root).parts[0]
                        name = _HOME_CATEGORIES.get(first, 'Indexes' if first.startswith('index.db') else 'Logs and state')
                    categories[name] = categories.get(name, 0) + info.st_size
                    files += 1
            except FileNotFoundError:
                # An absent root is empty; a disappearing child makes the
                # observation partial because this is not a filesystem snapshot.
                if path != root:
                    issues.add('files changed during measurement')
            except OSError:
                issues.add('some entries could not be read')
    return {'state': 'partial' if issues else 'available', 'observed_at': utc_now().isoformat(),
            'unique_file_bytes': sum(categories.values()), 'categories': categories, 'files': files,
            'entries': entries, 'duration_ms': round((time.monotonic() - started) * 1000, 1),
            'roots': [str(root) for _, root in roots]
                     + ([f'{index_base} (index family)'] if index_base is not None else []),
            'issues': sorted(issues)}


def refresh_resources(config) -> None:
    """Reuse the daemon scheduler, model home and hardware display owners."""
    from daecore.daemon.runtime import inspect_seed_launcher
    from daecore.inference.profile import probe_hardware
    from daecore.inference.system import system_details
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect
    from daecore.paths import home, models_home

    require_operation_authority(Authority.CONTROL_PLANE, Effect.MUTATE)
    # Collapse dot segments for containment without resolving linked entries.
    owner_home = Path(os.path.abspath(home()))
    roots = [('Models', models_home()), ('Installation', owner_home)]
    index = Path(os.path.abspath(config.index_path))
    seed = inspect_seed_launcher().seed_venv
    if seed is not None:
        roots.append(('Launcher', seed))
    disk = measure_disk(tuple(roots), index_base=index if not index.is_relative_to(owner_home) else None)
    hardware = system_details(probe_hardware())
    value = {'schema': 1, 'disk': disk, 'hardware': list(hardware)}
    if not atomic_write_bytes(owner_home / FILENAME, json.dumps(value).encode('utf-8')):
        raise OSError('resource observation could not be published')


def read_resources(home: Path) -> dict:
    try:
        with (home / FILENAME).open('rb') as handle:
            body = handle.read(16_385)
        if len(body) > 16_384:
            raise ValueError('resource observation is oversized')
        value = json.loads(body)
        disk = value['disk']
        if (set(value) != {'schema', 'disk', 'hardware'} or value['schema'] != 1
                or set(disk) != {'state', 'observed_at', 'unique_file_bytes', 'categories', 'files',
                                 'entries', 'duration_ms', 'roots', 'issues'}
                or disk['state'] not in {'available', 'partial'}
                or type(disk['unique_file_bytes']) is not int or disk['unique_file_bytes'] < 0
                or not math.isfinite(disk['unique_file_bytes'])
                or not isinstance(disk['categories'], dict)
                or any(type(size) is not int or size < 0 for size in disk['categories'].values())
                or sum(disk['categories'].values()) != disk['unique_file_bytes']
                or any(type(disk[key]) is not int or disk[key] < 0 for key in ('files', 'entries'))
                or not isinstance(disk['duration_ms'], int | float) or not math.isfinite(disk['duration_ms']) or disk['duration_ms'] < 0
                or any(not isinstance(disk[key], list) or any(not isinstance(item, str) for item in disk[key])
                       for key in ('roots', 'issues'))
                or not isinstance(value['hardware'], list) or any(not isinstance(row, str) or ': ' not in row for row in value['hardware'])):
            raise ValueError('invalid resource observation')
        from daecore.time_utils import parse_time

        observed = parse_time(disk['observed_at'])
        if observed is None or observed > utc_now():
            raise ValueError('resource observation time is invalid')
        return value
    except FileNotFoundError:
        return {'disk': {'state': 'unavailable', 'detail': 'Not yet measured by the daemon.'}, 'hardware': []}
    except (OSError, ValueError, KeyError, TypeError, RecursionError, OverflowError) as exc:
        return {'disk': {'state': 'unavailable', 'detail': str(exc)}, 'hardware': []}


def process_memory(pid: int | None, started_at: float | None) -> int | None:
    """RSS only for the same daemon process, never a recycled PID or its children."""
    if pid is None or started_at is None:
        return None
    import psutil

    try:
        process = psutil.Process(pid)
        if process.create_time() > started_at:
            return None
        return process.memory_info().rss
    except (psutil.Error, OSError):
        return None
