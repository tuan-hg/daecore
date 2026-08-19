"""Durable per-task scheduler for the daecore daemon.

Background tasks (release-notice refresh, coactivation synthesis, future
cognitive-layer meta-learner) fire on a logical interval even when the daemon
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
      }
    }

The version field is a forward-compatibility hook; readers fall back to
an empty state on schema mismatch or any I/O error so a corrupt state
file never bricks daemon startup.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path

from daecore.operations.context import require_operation_authority
from daecore.operations.contract import Authority, Effect

logger = logging.getLogger(__name__)


SCHEDULER_STATE_VERSION = 1


def default_state_path() -> Path:
    """Resolve ~/.daecore/scheduler_state.json honoring DAECORE_HOME."""
    from daecore.paths import home
    return home() / 'scheduler_state.json'


class Scheduler:
    """Coordinates durable scheduling for daemon background tasks.

    Constructor takes the state-file path so tests can use tmp_path and
    production code can use `default_state_path()`.  Callers register
    tasks once at startup, then call `replay_overdue()` from daemon
    bootstrap — the scheduler does not own a background thread; cadence
    is driven by the daemon's existing idle-watcher loop or any explicit
    timer the caller maintains.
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
        to_fire: list[tuple[str, Callable[[], None]]] = []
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
                    to_fire.append((name, callback))
            if to_fire:
                self._write_state(state)
        fired: list[str] = []
        for name, callback in to_fire:
            try:
                callback()
                fired.append(name)
            except Exception as exc:  # noqa: BLE001
                # Re-acquire the lock and re-read fresh state so this worker does not
                # clobber concurrent mark_run or sibling-task writes.
                interval = self._registered[name][0]
                retry_ts = now - interval + self.RETRY_SEC
                with self._lock:
                    retry_state = self._read_state_locked()
                    retry_state.setdefault('tasks', {})[name] = retry_ts
                    self._write_state(retry_state)
                logger.error(
                    "daecore scheduler: task %r raised %s; "
                    "scheduled retry in %ds (last_run set to %.1f)",
                    name,
                    type(exc).__name__,
                    self.RETRY_SEC,
                    retry_ts,
                )
                fired.append(name)
        return fired

    def _read_state_locked(self) -> dict:
        """Best-effort read; returns empty state on any error or schema drift."""
        assert self._lock.locked()
        try:
            raw = self._state_path.read_text(encoding='utf-8')
        except FileNotFoundError:
            return {'version': SCHEDULER_STATE_VERSION, 'tasks': {}}
        except OSError:
            return {'version': SCHEDULER_STATE_VERSION, 'tasks': {}}
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return {'version': SCHEDULER_STATE_VERSION, 'tasks': {}}
        if not isinstance(data, dict) or data.get('version') != SCHEDULER_STATE_VERSION:
            return {'version': SCHEDULER_STATE_VERSION, 'tasks': {}}
        if not isinstance(data.get('tasks'), dict):
            data['tasks'] = {}
        return data

    def _write_state(self, state: dict) -> None:
        """Atomic write — temp file + os.replace.  Caller must hold self._lock."""
        require_operation_authority(Authority.CONTROL_PLANE, Effect.MUTATE)
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._state_path.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(state, indent=2, sort_keys=True), encoding='utf-8')
        os.replace(tmp, self._state_path)


__all__ = [
    'SCHEDULER_STATE_VERSION',
    'Scheduler',
    'default_state_path',
]
