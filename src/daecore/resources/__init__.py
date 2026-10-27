"""Current resource observations, with no dependency on diagnostic consumers."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from re import Pattern

from daecore.artifact_observation import REFRESH_SECONDS as REFRESH_SECONDS
from daecore.artifact_observation import ArtifactObservation
from daecore.time_utils import utc_now

FILENAME = 'resource-usage.json'
MAX_RESOURCE_BYTES = 512 * 1024
RESOURCE_SCHEMA_VERSION = 3
# The disk walk's time limit; a partial walk that lasted this long was cut by time.
DISK_CENSUS_SECONDS = 15.0


def measure_resources(roots: tuple[tuple[str, Path], ...], *, index_family: tuple[Path, Pattern[str]] | None = None,
                      artifacts: tuple[ArtifactObservation, ...] = (), seconds: float = DISK_CENSUS_SECONDS,
                      max_entries: int = 200_000) -> tuple[dict, tuple[ArtifactObservation, ...]]:
    """One bounded read-only census for aggregate and artifact byte evidence."""
    from daecore.resources._disk import measure

    return measure(roots, index_family=index_family, artifacts=artifacts, seconds=seconds, max_entries=max_entries)


def encode_resources(*, disk: dict, hardware: list[str], artifacts: dict) -> bytes:
    """Serialize the current bounded contract, without publishing or repairing."""
    value = {'schema': RESOURCE_SCHEMA_VERSION, 'disk': disk, 'hardware': hardware, 'artifacts': artifacts}
    _validate_record(value)
    encoded = json.dumps(value).encode('utf-8')
    if len(encoded) > MAX_RESOURCE_BYTES:
        raise ValueError('resource observation exceeds its publication budget')
    return encoded


def _validate_disk(disk: dict) -> None:
    fields = {'state', 'observed_at', 'logical_file_bytes', 'unique_file_bytes', 'allocated_bytes',
              'shared_allocated_bytes', 'categories', 'files', 'file_paths', 'entries',
              'duration_ms', 'roots', 'issues'}
    if not isinstance(disk, dict) or set(disk) != fields or disk['state'] not in {'available', 'partial'}:
        raise ValueError('invalid disk observation fields')
    for key in ('logical_file_bytes', 'unique_file_bytes', 'allocated_bytes', 'shared_allocated_bytes',
                'files', 'file_paths', 'entries'):
        value = disk[key]
        if value is None and key in {'allocated_bytes', 'shared_allocated_bytes'}:
            continue
        if type(value) is not int or not 0 <= value <= 2**63 - 1:
            raise ValueError('invalid disk observation size')
    if (not isinstance(disk['categories'], dict)
            or any(not isinstance(name, str) or type(size) is not int or size < 0
                   for name, size in disk['categories'].items())
            or sum(disk['categories'].values()) != disk['unique_file_bytes']
            or disk['unique_file_bytes'] > disk['logical_file_bytes']
            or disk['files'] > disk['file_paths']
            or type(disk['duration_ms']) not in (int, float) or not math.isfinite(disk['duration_ms'])
            or disk['duration_ms'] < 0
            or any(not isinstance(disk[key], list) or any(not isinstance(item, str) for item in disk[key])
                   for key in ('roots', 'issues'))):
        raise ValueError('invalid disk observation')
    if (disk['shared_allocated_bytes'] is not None
            and (disk['allocated_bytes'] is None or disk['shared_allocated_bytes'] > disk['allocated_bytes'])):
        raise ValueError('shared allocation exceeds measured allocation')
    from daecore.time_utils import parse_time

    observed = parse_time(disk['observed_at'])
    if observed is None or observed > utc_now():
        raise ValueError('resource observation time is invalid')


def _validate_record(value: dict) -> None:
    from daecore.resources.artifacts import validate_observation

    if (not isinstance(value, dict) or set(value) != {'schema', 'disk', 'hardware', 'artifacts'}
            or type(value['schema']) is not int or value['schema'] != RESOURCE_SCHEMA_VERSION
            or not isinstance(value['hardware'], list)
            or any(not isinstance(row, str) or ': ' not in row for row in value['hardware'])):
        raise ValueError('invalid resource observation')
    _validate_disk(value['disk'])
    validate_observation(value['artifacts'])


def read_resources(home: Path) -> dict:
    from daecore.file_read import read_bounded_regular

    try:
        body = read_bounded_regular(home / FILENAME, max_bytes=MAX_RESOURCE_BYTES)
        value = json.loads(body)
        _validate_record(value)
        return value
    except FileNotFoundError:
        detail = 'Not yet measured by Daecore.'
    except (OSError, ValueError, KeyError, TypeError, RecursionError, OverflowError) as exc:
        detail = str(exc)
    return {'disk': {'state': 'unavailable', 'detail': detail}, 'hardware': [],
            'artifacts': {'state': 'unavailable', 'detail': detail}}


@dataclass(frozen=True)
class ProcessMemory:
    daemon_bytes: int
    worker_bytes: int
    workers: int
    committed_bytes: int | None


def process_memory(pid: int | None, started_at: float | None) -> ProcessMemory | None:
    """Working set of the same daemon process and of every process it started.

    Model inference runs in child processes, so the daemon's own working set
    leaves out most of Daecore's memory. Committed memory, which counts
    against the system's commit limit, is reported where the platform
    exposes it (Windows private bytes). A recycled PID reports nothing."""
    if pid is None or started_at is None:
        return None
    import psutil

    try:
        process = psutil.Process(pid)
        if process.create_time() > started_at:
            return None
        daemon = process.memory_info()
        workers = []
        for child in process.children(recursive=True):
            try:
                workers.append(child.memory_info())
            except (psutil.Error, OSError):
                continue  # exited during the walk
    except (psutil.Error, OSError):
        return None
    committed = [getattr(info, 'private', None) for info in (daemon, *workers)]
    return ProcessMemory(
        daemon_bytes=daemon.rss, worker_bytes=sum(info.rss for info in workers), workers=len(workers),
        committed_bytes=sum(committed) if all(value is not None for value in committed) else None,
    )
