"""Durable per-task scheduler for the daecore daemon.

Background tasks (release-notice refresh, artifact hygiene, future bounded
maintenance work) fire on a logical interval even when the daemon
idle-shuts overnight and respawns the next morning.  Without durable
state the in-memory "last run" timestamp resets on every spawn, and the
release check silently starves on workstations whose daemons are
short-lived.

Contract: each registered task has a name + interval + callback.  On
daemon bootstrap the scheduler calls `replay_overdue()`, which scans the
persisted state, identifies tasks whose `(now - last_run) >= interval`,
records the new `last_run` BEFORE invoking callbacks, and then fires
each callback outside the lock.  Recording first guarantees that two
concurrent bootstrap calls cannot double-fire — the second caller reads
the updated `last_run` and treats the task as not-overdue.

State file format (`~/.daecore/scheduler_state.json`):

    {
      "version": 1,
      "tasks": {
        "<task_name>": <unix_timestamp_seconds>
      },
      "failures": {
        "<task_name>": {"failed_at": <seconds>, "retry_at": <seconds>,
                        "error_type": "<exception class>"}
      }
    }

Existing version-1 files may omit failures. A successful retry clears the
failure only if it still owns the recorded attempt. One validator and a
64 KiB bound govern both reads and writes. The scheduler can rebuild unreadable
state on startup; read-only Doctor/status report it as unreadable. State
publication uses the shared leased-file owner. Once callbacks are reserved,
an outcome-write failure is reported after the remaining callbacks run.
"""
from __future__ import annotations

import json
import logging
import math
import stat
import threading
import time
from collections.abc import Callable
from pathlib import Path

from daecore import exception_text
from daecore.operations.context import require_operation_authority
from daecore.operations.contract import Authority, Effect

logger = logging.getLogger(__name__)


SCHEDULER_STATE_VERSION = 1
_MAX_STATE_BYTES = 65536


def _validate_state(data: object) -> dict:
    if (not isinstance(data, dict) or type(data.get('version')) is not int
            or data['version'] != SCHEDULER_STATE_VERSION
            or set(data) - {'version', 'tasks', 'failures'}
            or not isinstance(data.get('tasks'), dict)
            or not isinstance(data.get('failures', {}), dict)):
        raise ValueError('scheduler state schema is invalid')
    for name, timestamp in data['tasks'].items():
        # A failed run uses the established retry offset, which can be
        # negative for a logical clock near zero. It is not a success time.
        if (not isinstance(name, str) or not name
                or type(timestamp) not in (int, float) or not math.isfinite(timestamp)):
            raise ValueError('scheduler task state is invalid')
    failures = data.get('failures', {})
    for name, failure in failures.items():
        if (name not in data['tasks'] or not isinstance(failure, dict)
                or set(failure) != {'failed_at', 'retry_at', 'error_type'}
                or not isinstance(failure['error_type'], str) or not failure['error_type']
                or any(type(failure[key]) not in (int, float)
                       or not math.isfinite(failure[key]) or failure[key] < 0
                       for key in ('failed_at', 'retry_at'))
                or failure['retry_at'] < failure['failed_at']):
            raise ValueError('scheduler failure state is invalid')
    return {**data, 'failures': failures}


def _read_state(path: Path) -> dict:
    info = path.lstat()
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
            or getattr(info, 'st_file_attributes', 0) & 0x400 or info.st_size > _MAX_STATE_BYTES):
        raise ValueError('scheduler state is linked or oversized')
    with path.open('rb') as handle:
        payload = handle.read(_MAX_STATE_BYTES + 1)
    if len(payload) > _MAX_STATE_BYTES:
        raise ValueError('scheduler state is oversized')
    return _validate_state(json.loads(payload))


def read_status(path: Path) -> dict:
    """Read bounded task outcomes without starting a scheduler or writing state."""
    try:
        state = _read_state(Path(path))
    except FileNotFoundError:
        return {'state': 'absent', 'tasks': 0, 'failed_tasks': {}, 'error': None}
    except (OSError, ValueError, UnicodeError, OverflowError, RecursionError) as exc:
        return {'state': 'unreadable', 'tasks': None, 'failed_tasks': {}, 'error': exception_text.type_name(exc)}
    return {'state': 'recorded', 'tasks': len(state['tasks']),
            'failed_tasks': dict(sorted(state['failures'].items())), 'error': None}


def default_state_path() -> Path:
    """Resolve ~/.daecore/scheduler_state.json honoring DAECORE_HOME."""
    from daecore.paths import home
    return home() / 'scheduler_state.json'


class Scheduler:
    """Coordinates durable scheduling for daemon background tasks.

    Constructor takes the state-file path so tests can use tmp_path and
    production code can use `default_state_path()`.  Callers register
    tasks once at startup, then call `replay_overdue()` from daemon
    bootstrap. The scheduler does not own a background thread; the daemon
    service adapter drives cadence from its explicit timer thread.
    """

    #: When a callback raises, reschedule the retry this many seconds from now
    #: rather than waiting a full interval.  5 minutes ensures transient errors
    #: (network, disk) are retried quickly without hammering on every bootstrap.
    RETRY_SEC: int = 300

    def __init__(self, state_path: Path) -> None:
        self._state_path = state_path
        self._registered: dict[str, tuple[float, Callable[[], None]]] = {}
        self._lock = threading.Lock()

    def register(
        self,
        task_name: str,
        interval_sec: float,
        callback: Callable[[], None],
    ) -> None:
        """Register a task; later registrations with the same name overwrite."""
        with self._lock:
            self._registered[task_name] = (interval_sec, callback)

    def last_run(self, task_name: str) -> float | None:
        """Return the persisted last_run timestamp, or None if never recorded."""
        with self._lock:
            state = self._read_state_locked()
            ts = state.get('tasks', {}).get(task_name)
            return float(ts) if ts is not None else None

    def mark_run(self, task_name: str, ts: float | None = None) -> None:
        """Record that `task_name` ran at `ts` (defaults to wall-clock now)."""
        ts = ts if ts is not None else time.time()
        with self._lock:
            state = self._read_state_locked()
            state.setdefault('tasks', {})[task_name] = ts
            self._write_state(state)

    def has_overdue(self, now: float | None = None) -> bool:
        """Return whether at least one registered task is due.

        This is a cheap preflight for daemon polling. It deliberately does not
        reserve work; :meth:`replay_overdue` remains the atomic authority that
        marks tasks before callbacks. A second scheduler can win the race after
        this check, in which case the later replay safely returns no work.
        """
        now = now if now is not None else time.time()
        with self._lock:
            state = self._read_state_locked()
            tasks_state = state.get('tasks', {})
            return any(
                tasks_state.get(name) is None
                or (now - float(tasks_state[name])) >= interval
                for name, (interval, _callback) in self._registered.items()
            )

    def replay_overdue(self, now: float | None = None) -> list[str]:
        """Fire any registered task whose `(now - last_run) >= interval`.

        The state file is updated BEFORE callbacks execute, so a second
        concurrent bootstrap caller observes the refreshed `last_run`
        and treats the task as not-overdue — no double-fire.  Callbacks
        run outside the lock; a slow callback never blocks the next
        bootstrap caller.
        """
        now = now if now is not None else time.time()
        to_fire: list[tuple[str, Callable[[], None], bool]] = []
        with self._lock:
            state = self._read_state_locked()
            tasks_state = state.setdefault('tasks', {})
            for name, (interval, callback) in self._registered.items():
                last = tasks_state.get(name)
                # No persisted last_run means the task has never fired in
                # any prior daemon lifecycle — treat as guaranteed overdue
                # so a newly registered task fires once on first install.
                if last is None or (now - float(last)) >= interval:
                    tasks_state[name] = now
                    to_fire.append((name, callback, name in state['failures']))
            if to_fire:
                self._write_state(state)
        fired: list[str] = []
        write_error: Exception | None = None
        for name, callback, was_failed in to_fire:
            failure: Exception | None = None
            try:
                callback()
            except Exception as exc:  # noqa: BLE001 - one failing task is logged and recorded, never fatal
                failure = exc
                logger.error("daecore scheduler: task %r raised %s", name, exception_text.type_name(exc))
            fired.append(name)
            if failure is None and not was_failed:
                continue
            try:
                # An older callback must not replace a newer attempt's result.
                with self._lock:
                    outcome = self._read_state_locked()
                    if outcome['tasks'].get(name) != now:
                        continue
                    if failure is not None:
                        interval = self._registered[name][0]
                        outcome['tasks'][name] = now - interval + self.RETRY_SEC
                        outcome['failures'][name] = {
                            'failed_at': now, 'retry_at': now + self.RETRY_SEC,
                            'error_type': exception_text.type_name(failure),
                        }
                    else:
                        outcome['failures'].pop(name, None)
                    self._write_state(outcome)
            except (OSError, ValueError, OverflowError) as exc:
                write_error = write_error or exc
                logger.error("daecore scheduler: task %r outcome was not saved (%s)", name, exception_text.type_name(exc))
        if write_error is not None:
            raise OSError('scheduler task outcomes could not be recorded') from write_error
        return fired

    def _read_state_locked(self) -> dict:
        """Best-effort read; returns empty state on any error or schema drift."""
        assert self._lock.locked()
        try:
            return _read_state(self._state_path)
        except (OSError, ValueError, UnicodeError, OverflowError, RecursionError):
            return {'version': SCHEDULER_STATE_VERSION, 'tasks': {}, 'failures': {}}

    def _write_state(self, state: dict) -> None:
        """Atomic write — temp file + os.replace.  Caller must hold self._lock."""
        require_operation_authority(Authority.CONTROL_PLANE, Effect.MUTATE)
        from daecore._atomic_file import atomic_write_bytes

        payload = json.dumps(_validate_state(state), sort_keys=True).encode('utf-8')
        if len(payload) > _MAX_STATE_BYTES:
            raise ValueError('scheduler state is oversized')
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        if not atomic_write_bytes(self._state_path, payload):
            raise OSError('scheduler state could not be published')


__all__ = [
    'SCHEDULER_STATE_VERSION',
    'Scheduler',
    'default_state_path',
    'read_status',
]
