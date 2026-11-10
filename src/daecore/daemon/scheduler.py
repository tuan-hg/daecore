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
the updated `last_run` and treats the task as not-overdue.  A callback may
return a number of seconds shorter than its interval: the task then falls
due again after that delay, without recording a failure.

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

A task may request one delayed startup run, replacing any overdue interval
run for this boot. Polling, wake times and reservation use the same due rule;
after reservation, the usual interval and retry rules apply.

Existing version-1 files may omit failures. A successful retry clears the
failure only if it still owns the recorded attempt. A task that returns
``DEFERRED`` did not run, so it is due again after the retry delay and neither
adds nor clears a failure. One validator and a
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
#: What a task returns when the daemon could not admit it, such as during maintenance.
DEFERRED = object()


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


def _follow_up_delay(value, interval: float) -> float | None:
    """A callback's request to run again sooner than its interval, or None."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    if not math.isfinite(value) or not 0 < value < interval:
        return None
    return float(value)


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
        self._registered: dict[str, tuple[float, Callable[[], float | None]]] = {}
        self._startup_due: dict[str, float] = {}
        self._lock = threading.Lock()

    def register(
        self,
        task_name: str,
        interval_sec: float,
        callback: Callable[[], float | None],
        *,
        startup_delay_sec: float | None = None,
    ) -> None:
        """Register a task, optionally scheduling one delayed run this boot.

        The first run replaces any already-due hourly run, then follows the
        persisted interval and ordinary retry rules. Nothing new is persisted.
        """
        if startup_delay_sec is not None and (
            isinstance(startup_delay_sec, bool) or not isinstance(startup_delay_sec, int | float)
            or not math.isfinite(startup_delay_sec) or startup_delay_sec < 0
        ):
            raise ValueError('startup delay must be a finite nonnegative number')
        with self._lock:
            self._registered[task_name] = (interval_sec, callback)
            self._startup_due.pop(task_name, None)
            if startup_delay_sec is not None:
                self._startup_due[task_name] = time.time() + startup_delay_sec

    def _wait(self, name, tasks_state, now):
        """One due rule for polling, wake times and the reservation itself."""
        if name in self._startup_due:
            return self._startup_due[name] - now
        last = tasks_state.get(name)
        return 0.0 if last is None else self._registered[name][0] - (now - float(last))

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
            return any(self._wait(name, tasks_state, now) <= 0 for name in self._registered)

    def seconds_until_due(self, now: float | None = None) -> float | None:
        """Seconds until the earliest registered task falls due.

        Zero when one is already due and None when nothing is registered. Like
        :meth:`has_overdue` it reserves nothing; the daemon loop uses it to
        wake in time for a task's requested follow-up.
        """
        now = now if now is not None else time.time()
        with self._lock:
            tasks_state = self._read_state_locked().get('tasks', {})
            waits = [self._wait(name, tasks_state, now) for name in self._registered]
        return max(0.0, min(waits)) if waits else None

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
            for name, (_interval, callback) in self._registered.items():
                # No persisted last_run means the task has never fired in
                # any prior daemon lifecycle — treat as guaranteed overdue
                # so a newly registered task fires once on first install.
                if self._wait(name, tasks_state, now) <= 0:
                    tasks_state[name] = now
                    to_fire.append((name, callback, name in state['failures']))
            if to_fire:
                self._write_state(state)
                for name, _callback, _was_failed in to_fire:
                    self._startup_due.pop(name, None)
        fired: list[str] = []
        write_error: Exception | None = None
        for name, callback, was_failed in to_fire:
            failure: Exception | None = None
            follow_up = None
            result = None
            try:
                result = callback()
                follow_up = _follow_up_delay(result, self._registered[name][0])
            except Exception as exc:  # noqa: BLE001 - one failing task is logged and recorded, never fatal
                failure = exc
                logger.error("daecore scheduler: task %r raised %s", name, exception_text.type_name(exc))
            fired.append(name)
            deferred = result is DEFERRED
            if failure is None and not was_failed and follow_up is None and not deferred:
                continue
            try:
                # An older callback must not replace a newer attempt's result.
                with self._lock:
                    outcome = self._read_state_locked()
                    if outcome['tasks'].get(name) != now:
                        continue
                    if deferred:
                        outcome['tasks'][name] = now - self._registered[name][0] + self.RETRY_SEC
                    elif failure is not None:
                        interval = self._registered[name][0]
                        outcome['tasks'][name] = now - interval + self.RETRY_SEC
                        outcome['failures'][name] = {
                            'failed_at': now, 'retry_at': now + self.RETRY_SEC,
                            'error_type': exception_text.type_name(failure),
                        }
                    else:
                        outcome['failures'].pop(name, None)
                        if follow_up is not None:
                            outcome['tasks'][name] = now - self._registered[name][0] + follow_up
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
