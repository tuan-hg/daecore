"""Spawn record formats, recovery metadata and bounded artifact cleanup.

Custody, recovery salvage and final outcomes intentionally use different
validation rules. Only the process owner can prove whether a child is live.
"""
from __future__ import annotations

import json
import math
import os
import threading
import time
from pathlib import Path

from daecore.relay_support import processes, protocol, startup_files

SPAWN_OUTCOME_SCHEMA_VERSION = 1


SPAWN_OUTCOMES = frozenset({
    'peer-startup', 'lifecycle-busy', 'handed-off', 'disabled', 'uninstalled', 'maintenance', 'failed',
})


SPAWN_RECOVERY_WAIT_SEC = 3 * 300.0 + 15.0


# How many times longer a start may take than one connection waits for it. If a slow start were stopped after the first
# wait, every new connection would start Daecore from the beginning, and none would ever get through.
_WAITS_PER_START = 3


def spawn_timeout() -> float:
    """Return how many seconds one connection waits for a start: ``DAECORE_SPAWN_TIMEOUT``, or 60 if it is not a number."""
    try:
        seconds = float(os.environ.get('DAECORE_SPAWN_TIMEOUT', ''))
    except ValueError:
        seconds = math.nan
    return seconds if math.isfinite(seconds) else 60.0


def start_allowance() -> float:
    """Return how many seconds a start may take in total. The service uses the same limit for itself."""
    return _WAITS_PER_START * max(0.0, spawn_timeout())


def pending_spawn_path(home: Path) -> Path:
    return startup_files.lifecycle_control_dir(home) / 'spawn-pending.json'


def read_spawn_pending(path: Path) -> dict:
    if path.stat().st_size > 4096:
        raise ValueError('oversized pending spawn record')
    payload = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(payload, dict) or not protocol.is_lower_hex(payload.get('attempt'), 32):
        raise ValueError('invalid pending spawn record')
    return payload


def write_spawn_pending(path: Path, payload: dict) -> None:
    """Replace metadata without losing the original reservation on interruption."""
    temporary = path.with_suffix('.tmp')
    try:
        with temporary.open('w', encoding='utf-8') as stream:
            json.dump(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def validate_spawn_state(payload, attempt_id: str, path: Path) -> dict:
    """Check custody records without tightening the existing schema reader."""
    if (not isinstance(payload, dict)
            or payload.get('schema') != SPAWN_OUTCOME_SCHEMA_VERSION
            or payload.get('attempt') != attempt_id
            or not protocol.is_lower_hex(attempt_id, 32)
            or path.name != f'.daemon-outcome-{attempt_id}.json'
            or not _valid_spawn_children(payload.get('children'))):
        raise ValueError('spawn reservation identity changed')
    return payload


def _valid_spawn_children(children) -> bool:
    return (isinstance(children, list) and len(children) <= 128
            and all(_valid_spawn_child(child) for child in children))


def _valid_spawn_child(child) -> bool:
    return (isinstance(child, dict) and set(child) == {'pid', 'start'}
            and type(child['pid']) is int and 0 < child['pid'] <= processes.PID_MAX
            and (child['start'] is None or isinstance(child['start'], str)))


def repair_spawn_timing(payload: dict, stamp: float) -> bool:
    """Repair missing time bounds once, without renewing a reservation's age."""
    changed = False
    for key, default in (('written_at', min(stamp, time.time())), ('startup_allowance_sec', SPAWN_RECOVERY_WAIT_SEC)):
        value = payload.get(key)
        minimum = SPAWN_RECOVERY_WAIT_SEC if key == 'startup_allowance_sec' else 0
        maximum = threading.TIMEOUT_MAX if key == 'startup_allowance_sec' else time.time()
        if type(value) not in (int, float) or not minimum <= value <= maximum:
            payload[key] = default
            changed = True
    return changed


def recovery_spawn_children(raw_state: dict, attempt_id: str) -> list:
    """Salvage bounded child claims; the process owner decides their liveness."""
    children = raw_state.get('children', [])
    if not isinstance(children, list) or raw_state.get('attempt') != attempt_id:
        return []
    return [child for child in children[:128] if isinstance(child, dict) and set(child) == {'pid', 'start'}]


def spawn_recovery_reason(state, child_statuses, owner_status, reason):
    if state is None:
        return reason
    if state.get('settling'):
        return 'cleanup after it failed was interrupted'
    if state.get('launching'):
        return 'launching its process was interrupted'
    if 'unknown' in child_statuses:
        return 'a process it launched cannot be identified'
    if owner_status == 'unknown':
        return 'the process that began it cannot be identified'
    return reason


def decode_spawn_outcome(payload, attempt_id: str) -> str | None:
    """A final result requires a typed schema, matching attempt and publisher."""
    if (not isinstance(payload, dict)
            or set(payload) != {'schema', 'attempt', 'outcome', 'pid'}
            or type(payload.get('schema')) is not int
            or payload['schema'] != SPAWN_OUTCOME_SCHEMA_VERSION
            or payload.get('attempt') != attempt_id
            or not isinstance(payload.get('outcome'), str)
            or payload.get('outcome') not in SPAWN_OUTCOMES
            or type(payload.get('pid')) is not int
            or payload['pid'] <= 0):
        return None
    return payload['outcome']


def valid_spawn_publication(reservation, path: Path, *, only_if_pending: bool) -> bool:
    """Check publication authority, including the initial pending/handoff form."""
    return (isinstance(reservation, dict)
            and reservation.get('schema') == SPAWN_OUTCOME_SCHEMA_VERSION
            and protocol.is_lower_hex(reservation.get('attempt'), 32)
            and path.name == f".daemon-outcome-{reservation['attempt']}.json"
            # Handoff is pending until the successor decides admission.
            and (not only_if_pending or (isinstance(reservation.get('outcome'), str)
                                         and reservation['outcome'] in {'pending', 'handed-off'})))


def _reserved_spawn_artifacts(directory: Path) -> set[Path] | None:
    try:
        pending = read_spawn_pending(pending_spawn_path(directory.parent))
        outcome = Path(pending['path'])
        return {outcome, outcome.with_name(f".daemon-start-{pending['attempt']}.json")}
    except FileNotFoundError:
        return set()
    except (OSError, ValueError, KeyError, TypeError):
        return None  # Cannot prove which artifacts a damaged record still owns.


def sweep_spawn_artifacts(directory: Path) -> None:
    import re

    # reserve() shares this publication lock with the sweep. The external
    # reservation, not a state-file flag, protects both named artifacts.
    protected = _reserved_spawn_artifacts(directory)
    if protected is None:
        return
    # Age out unreferenced leftovers after a day, at most 128 per attempt.
    # Include the longer temporary names used by earlier publishers.
    cutoff = time.time() - 86400
    removed = 0
    with os.scandir(directory) as entries:
        for entry in entries:
            if not re.fullmatch(
                r'\.daemon-(?:outcome-[0-9a-f]{32}\.(?:json(?:\.[0-9a-f]{32}\.tmp)?|tmp)|start-[0-9a-f]{32}\.json)',
                entry.name,
            ):
                continue
            if Path(entry.path) in protected:
                continue
            try:
                if entry.is_file(follow_symlinks=False) and entry.stat().st_mtime < cutoff:
                    os.unlink(entry.path)
                    removed += 1
                    if removed >= 128:
                        break
            except (OSError, ValueError, AttributeError):
                pass
