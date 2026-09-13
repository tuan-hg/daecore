"""Graceful drain state machine for the daecore HTTP daemon.

The explicit updater drives a replacement cycle by POSTing to
`/admin/replace`;
this module owns the state machine that endpoint flips, the gate that
rejects new requests once draining has begun, and the wait loop that
either completes naturally (every in-flight request finished) or fires
the force-close timeout (default 30 seconds).

Replacement state transitions are one-way and reset only by process restart:

    ACTIVE  → DRAINING   `/admin/replace` accepted, drain started
    DRAINING → DRAINED   in-flight count reached zero before the deadline
    DRAINING → FORCED    deadline fired with in-flight requests still open

`ACTIVE` is the only state in which the request-gate middleware allows
new traffic.  Once `DRAINING` (or later) the gate returns 503, so the
updater never points clients at a daemon that
is about to vanish.

Shutdown itself is intentionally NOT triggered from this module.  The
endpoint handler decides whether to raise SIGINT to the main thread,
call `os._exit`, or hand control back to the caller — coupling the
state machine to a process-exit primitive would make the controller
untestable without forking.
"""
from __future__ import annotations

import threading
import time
from enum import Enum

from packaging.version import InvalidVersion, Version

DEFAULT_FORCE_CLOSE_TIMEOUT_SEC: float = 30.0
"""Force-close deadline: how long the drain loop waits for in-flight requests
to complete before flipping to FORCED.  30 s mirrors uvicorn's default
graceful shutdown timeout."""


class DrainState(Enum):
    """Lifecycle states for the daemon's drain protocol."""

    ACTIVE = 'active'
    DRAINING = 'draining'
    DRAINED = 'drained'
    FORCED = 'forced'


class DrainController:
    """Coordinates the daemon's drain lifecycle.

    One instance per daemon process; the module-level `get_controller()`
    returns the singleton, but the class itself takes no globals so
    tests construct fresh instances with synthetic time and in-flight
    counters.
    """

    def __init__(
        self,
        *,
        force_close_timeout_sec: float = DEFAULT_FORCE_CLOSE_TIMEOUT_SEC,
        poll_interval_sec: float = 0.05,
    ) -> None:
        self._state: DrainState = DrainState.ACTIVE
        self._lock = threading.Lock()
        self._force_close_timeout_sec = force_close_timeout_sec
        self._poll_interval_sec = poll_interval_sec
        self._drain_started_at: float | None = None
        self._drain_ended_at: float | None = None
        self._drained_event = threading.Event()
        self._active_requests = 0

    @property
    def state(self) -> DrainState:
        with self._lock:
            return self._state

    @property
    def drain_started_at(self) -> float | None:
        with self._lock:
            return self._drain_started_at

    @property
    def drain_ended_at(self) -> float | None:
        with self._lock:
            return self._drain_ended_at

    def is_accepting_requests(self) -> bool:
        """True when new HTTP requests should be accepted.

        Called from the request-gate middleware on every inbound request,
        so the lock is held for the read to avoid torn observations of
        the state field across CPython implementations that don't
        guarantee enum assignment atomicity.
        """
        return self.state == DrainState.ACTIVE

    @property
    def active_request_count(self) -> int:
        """Number of content requests admitted under this controller."""
        with self._lock:
            return self._active_requests

    def try_admit_request(self) -> bool:
        """Atomically admit and register one content request while ACTIVE."""
        with self._lock:
            if self._state is not DrainState.ACTIVE:
                return False
            self._active_requests += 1
            return True

    def finish_request(self) -> None:
        """Release one request previously admitted by :meth:`try_admit_request`."""
        with self._lock:
            if self._active_requests > 0:
                self._active_requests -= 1

    def request_drain(self) -> bool:
        """Move ACTIVE → DRAINING.  Returns False if already past ACTIVE.

        Idempotent in spirit: a second caller observes the in-flight
        drain via `state` / `wait_for_drain`.  The boolean return is for
        endpoint handlers that want to log "first caller" telemetry.
        """
        with self._lock:
            if self._state != DrainState.ACTIVE:
                return False
            self._state = DrainState.DRAINING
            self._drain_started_at = time.monotonic()
        return True

    @property
    def force_close_timeout_sec(self) -> float:
        """The whole budget one planned drain may spend before force-close."""
        return self._force_close_timeout_sec

    def wait_for_drain(
        self,
        *,
        timeout_sec: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> DrainState:
        """Block until in-flight count reaches zero, or force-close fires.

        Admission and registration use the same lock as ``request_drain``.
        The controller therefore owns the count it waits on: a request cannot
        observe ACTIVE and register after the drain has already observed zero.
        Returns the final state (DRAINED or FORCED).

        Idempotent: if drain already completed, returns the recorded
        terminal state without blocking.  If called from outside the
        DRAINING window, returns the current state untouched.

        ``cancel_event`` lets a cancellation request pre-empt the wait: when
        it fires, the drain window closes as FORCED (a terminal state), so
        ``reopen_after_failed_maintenance`` can restore admission
        immediately instead of queueing behind the full timeout.
        """
        with self._lock:
            if self._state == DrainState.ACTIVE:
                return DrainState.ACTIVE
            if self._state in (DrainState.DRAINED, DrainState.FORCED):
                return self._state
            started_at = self._drain_started_at
        assert started_at is not None  # invariant: set on DRAINING entry

        budget = timeout_sec if timeout_sec is not None else self._force_close_timeout_sec
        deadline = started_at + budget

        while True:
            # An exhausted wait budget does not make completed work active.
            if self.active_request_count <= 0:
                return self._finish(DrainState.DRAINED)
            if cancel_event is not None and cancel_event.is_set():
                return self._finish(DrainState.FORCED)
            remaining = deadline - time.monotonic()
            if not remaining > 0:
                return self._finish(DrainState.FORCED)
            if self._drained_event.wait(timeout=min(self._poll_interval_sec, remaining)):
                # Another caller closed the drain window.
                return self.state

    def _finish(self, terminal: DrainState) -> DrainState:
        """Internal helper: flip DRAINING → terminal once, idempotent."""
        with self._lock:
            if self._state in (DrainState.DRAINED, DrainState.FORCED):
                return self._state
            self._state = terminal
            self._drain_ended_at = time.monotonic()
        self._drained_event.set()
        return terminal

    def reopen_after_failed_maintenance(self) -> bool:
        """Restore admission after a maintenance-owned drain aborts.

        Maintenance entry differs from daemon replacement: a failed entry
        leaves the current daemon serving, so its provisional drain must not
        become a permanent process-local outage.  Callers may use this only
        after their own drain reached a terminal state; an in-progress or
        untouched controller is never reopened here.
        """
        with self._lock:
            if self._state not in (DrainState.DRAINED, DrainState.FORCED):
                return False
            self._state = DrainState.ACTIVE
            self._drain_started_at = None
            self._drain_ended_at = None
            self._drained_event.clear()
        return True


_global_controller: DrainController | None = None
_global_controller_lock = threading.Lock()


def get_controller() -> DrainController:
    """Return the singleton DrainController bound to the daemon process.

    Imported by `server.py` middleware + the `/admin/replace` handler;
    tests reach for the class directly rather than the singleton so two
    test cases don't share state.
    """
    global _global_controller
    with _global_controller_lock:
        if _global_controller is None:
            _global_controller = DrainController()
        return _global_controller


def reset_controller_for_tests() -> None:
    """Drop the singleton so the next `get_controller()` returns a fresh one.

    The drain state is one-way per process by design; tests that exercise
    multiple state transitions need this escape hatch.
    """
    global _global_controller
    with _global_controller_lock:
        _global_controller = None


def _is_downgrade(target: str, current: str) -> bool:
    """Return True when `target` is a strictly older version than `current`.

    Release candidates and local release identities follow PEP 440. A malformed
    identity fails closed as a refusal: an unparseable caller must never gain
    permission to drain a known running daemon. Equal versions are not a
    downgrade.
    """
    try:
        return Version(target) < Version(current)
    except InvalidVersion:
        return True


__all__ = [
    'DEFAULT_FORCE_CLOSE_TIMEOUT_SEC',
    'DrainController',
    'DrainState',
    'get_controller',
    'reset_controller_for_tests',
    '_is_downgrade',
]
