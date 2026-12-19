"""Bounded, coalescing work queue for daemon-owned filesystem changes.

One fixed worker drains a queue.  Repeated edits to one path coalesce behind a
trailing quiet window with a hard first-seen deadline.  When distinct paths
exceed the bound, their scope is marked dirty and recovered once from an
authoritative inventory instead of retaining an unbounded stale event log.

``change_buffer`` keeps what waits and for how long. The queue owns the worker,
the lock and the callbacks.
"""
from __future__ import annotations

import threading
import time
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from enum import Enum
from typing import Any

from daecore import exception_text
from daecore.relay_support.diagnostics import stderr_note
from daecore.server.watch.change_buffer import Batch, Change, ChangeBuffer, QueueTiming, Work


class QueueOutcome(str, Enum):
    """Explicit callback disposition for one buffered change.

    ``RETRY`` is evidence of a fault and consumes one bounded attempt;
    exhausted attempts escalate (path -> dirty scope -> blocked scope).
    ``DEFER`` is "not now" — admission was fenced, nothing failed — so the
    work is rescheduled with its attempt budget untouched: a maintenance
    fence that outlasts every retry delay must not exhaust a scope into
    the terminal blocked state.
    """

    APPLIED = "applied"
    RETRY = "retry"
    DEFER = "defer"
    DROP = "drop"


@dataclass(frozen=True)
class QueueSnapshot:
    name: str
    pending_paths: int
    dirty_scopes: tuple[str, ...]
    blocked_scopes: tuple[str, ...]
    worker_running: bool
    closed: bool
    # Work popped for the batch currently applying — `pending_paths` alone
    # reads 0 for the whole duration of a batch, hiding a busy queue.
    inflight: int = 0
    # Age of the oldest fence-deferred item, or None when nothing is
    # deferring. DEFER is deliberately unbounded, so this is the only signal
    # that a fence has been holding live updates for a long time.
    oldest_deferred_age_seconds: float | None = None


class CoalescingChangeQueue:
    """A bounded path queue with scope-level overload recovery."""

    def __init__(
        self,
        *,
        name: str,
        quiet_seconds: float,
        max_wait_seconds: float,
        limit: int,
        apply: Callable[[str, str, Any], QueueOutcome],
        recover: Callable[[str, Any], QueueOutcome],
        path_batch=nullcontext,
        on_overflow: Callable[[str, int], None] | None = None,
        on_error: Callable[[str, str, BaseException], None] | None = None,
        on_exhausted: Callable[[str, int, str], None] | None = None,
        on_rearmed: Callable[[str], None] | None = None,
        max_attempts: int = 3,
        retry_base_seconds: float | None = None,
        retry_max_seconds: float | None = None,
        blocked_cooldown_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
        autostart: bool = True,
    ) -> None:
        if not name.strip():
            raise ValueError('queue name must be non-empty')
        if limit < 1:
            raise ValueError('queue limit must be positive')
        if max_attempts < 1:
            raise ValueError('queue max_attempts must be positive')
        self.name = name
        self._apply = apply
        self._path_batch = path_batch
        self._recover = recover
        self._on_overflow = on_overflow
        self._on_error = on_error
        self._on_exhausted = on_exhausted
        self._on_rearmed = on_rearmed
        quiet = max(0.0, float(quiet_seconds))
        max_wait = max(quiet, float(max_wait_seconds))
        retry_base = max(0.05, float(retry_base_seconds if retry_base_seconds is not None else quiet))
        self._buffer = ChangeBuffer(
            QueueTiming(
                quiet=quiet, max_wait=max_wait, retry_base=retry_base,
                retry_max=max(retry_base, float(retry_max_seconds if retry_max_seconds is not None else max_wait)),
                # A blocked scope stays blocked this long; a change after it re-arms
                # one full bounded recovery instead of waiting for a restart.
                blocked_cooldown=max(0.0, float(blocked_cooldown_seconds)),
            ),
            limit=int(limit), max_attempts=int(max_attempts),
        )
        self._clock = clock
        self._autostart = bool(autostart)
        self._condition = threading.Condition(threading.Lock())
        self._inflight = 0
        self._worker: threading.Thread | None = None
        self._worker_running = False
        self._closing = False
        self._drain_on_close = False
        self._closed = False

    def enqueue(self, key: str, *, scope: str, payload: Any, delay_seconds: float = 0.0) -> bool:
        """Coalesce ``key`` or collapse its scope to one recovery operation.

        ``delay_seconds`` holds a new change at least that long. A delayed
        request leaves a change already buffered for ``key``, and a scope
        already being recovered or blocked, as they are; a change replaces a
        delayed request. A shutdown drain drops a delayed request that is not
        due yet; its caller asks again after a restart.
        Returns ``False`` only after the queue has been closed.  Overflow is a
        successful durable handoff to the dirty-scope recovery state, not a
        dropped event.
        """
        now = self._clock()
        arriving = Change(scope=str(scope), payload=payload, first_seen=now, last_seen=now,
                          not_before=now + delay_seconds, delayed=delay_seconds > 0)
        with self._condition:
            if self._closing:
                return False
            added = self._buffer.add(str(key), arriving)
            self._wake_worker_locked()
        if added.overflow is not None:
            self._report(self._on_overflow, *added.overflow)
        if added.rearmed is not None:
            self._report(self._on_rearmed, added.rearmed)
        return True

    def unblock_scope(self, scope: str) -> bool:
        """Re-arm one blocked scope as a fresh bounded scope recovery.

        Callers own the evidence that the blocking cause was repaired (for the
        corpus queue: a new index generation was published). Attempts reset so
        the re-armed recovery gets the full bounded budget; a still-broken
        scope re-blocks with a fresh visible receipt.
        """
        with self._condition:
            if self._closing or not self._buffer.unblock(str(scope)):
                return False
            self._wake_worker_locked()
            return True

    def snapshot(self) -> QueueSnapshot:
        with self._condition:
            buffer = self._buffer
            deferred = [change.deferred_since for change in buffer.waiting() if change.deferred_since > 0.0]
            return QueueSnapshot(
                name=self.name,
                pending_paths=len(buffer.paths),
                dirty_scopes=tuple(sorted(buffer.recovering)),
                blocked_scopes=tuple(sorted(buffer.blocked)),
                worker_running=self._worker_running,
                closed=self._closed,
                inflight=self._inflight,
                oldest_deferred_age_seconds=max(0.0, self._clock() - min(deferred)) if deferred else None,
            )

    def drain_ready(self, *, now: float | None = None) -> int:
        """Synchronously apply work whose quiet/max-wait deadline has arrived."""
        return self._drain(self._buffer.take_due, self._clock() if now is None else float(now))

    def drain_now(self) -> int:
        """Force-flush all buffered work, primarily for orderly shutdown/tests.

        A delayed request that is not due yet is dropped: it holds no change.
        """
        return self._drain(self._buffer.take_all, self._clock())

    def _drain(self, take: Callable[[float], Batch], now: float) -> int:
        with self._condition:
            batch = take(now)
            self._inflight += len(batch)
        for scope in batch.rearmed:
            self._report(self._on_rearmed, scope)
        try:
            with self._path_batch():
                for work in batch.paths:
                    self._perform(work)
            for work in batch.scopes:
                self._perform(work)
        finally:
            with self._condition:
                self._inflight -= len(batch)
                self._condition.notify_all()
        return len(batch)

    def close(self, *, drain: bool = False, timeout: float = 2.0) -> None:
        """Stop admission and let the owned worker finish within one deadline.

        A timeout leaves that worker and its pending changes owned for a later
        close. A late retry becomes a blocked scope with its recovery receipt.
        """
        deadline = time.monotonic() + max(0.0, timeout)
        with self._condition:
            if self._closed:
                return
            self._closing = True
            self._drain_on_close = self._drain_on_close or drain
            if self._drain_on_close and self._buffer.waiting() and not self._worker_running:
                self._start_worker_locked()
            self._condition.notify_all()
            self._wait_until_idle_locked(deadline)
            self._closed = True

    def _wait_until_idle_locked(self, deadline: float) -> None:
        while self._worker_running or self._inflight:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or self._worker is threading.current_thread():
                raise TimeoutError(f'{self.name} queue is still running')
            self._condition.wait(remaining)

    def _wake_worker_locked(self) -> None:
        """Let the worker look at what waits now, starting one if none runs. A closing queue starts none."""
        if self._autostart and not self._closing and not self._worker_running:
            self._start_worker_locked()
        self._condition.notify_all()

    def _start_worker_locked(self) -> None:
        self._worker = threading.Thread(
            target=self._worker_loop,
            name=f'daecore-{self.name}-queue',
            daemon=True,
        )
        self._worker_running = True
        try:
            self._worker.start()
        except Exception:
            if self._worker.ident is None:
                self._worker_running = False
                self._worker = None
            raise

    def _worker_loop(self) -> None:
        try:
            while (drain := self._next_drain()) is not None:
                drain()
        finally:
            with self._condition:
                self._worker_running = False
                self._worker = None
                self._condition.notify_all()
                # An enqueue can land while the worker is leaving its final
                # iteration.  Re-arm under the same lock so buffered work never
                # waits for an unrelated future event.
                if self._next_due_locked() is not None:
                    self._wake_worker_locked()

    def _next_drain(self) -> Callable[[], int] | None:
        """Wait until a change falls due or the queue closes, and say how to take what waits. None ends this worker."""
        with self._condition:
            while not self._closing:
                due = self._next_due_locked()
                if due is None:
                    return None
                delay = due - self._clock()
                if delay <= 0:
                    return self.drain_ready
                self._condition.wait(timeout=delay)
            if self._drain_on_close and self._next_due_locked() is not None:
                return self.drain_now
            return None

    def _next_due_locked(self) -> float | None:
        return self._buffer.next_due(stopping=self._closing)

    def _perform(self, work: Work) -> None:
        """Run one callback. A fault uses up one of the work's attempts; a fence does not."""
        outcome, error = self._call(work)
        if outcome not in {QueueOutcome.RETRY, QueueOutcome.DEFER}:
            return
        now = self._clock()
        with self._condition:
            if outcome is QueueOutcome.RETRY:
                work.change.attempts += 1
            gave_up = self._put_back_locked(work, outcome, error, now)
            self._wake_worker_locked()
        if gave_up is not None:
            self._report(self._on_exhausted, work.change.scope, *gave_up)

    def _put_back_locked(self, work: Work, outcome: QueueOutcome, error: BaseException | None,
                         now: float) -> tuple[int, str] | None:
        """Keep unfinished work for another time. The answer is the attempts and reason when its scope is given up."""
        if self._closing:
            return (work.change.attempts, _unfinished(work, outcome, error)) if self._buffer.retain(work) else None
        if outcome is QueueOutcome.DEFER:
            self._buffer.defer(work, now)
            return None
        attempts = self._buffer.retry(work, now)
        return None if attempts is None else (attempts, _reason(error, 'recovery callback requested retry'))

    def _call(self, work: Work) -> tuple[QueueOutcome, BaseException | None]:
        change = work.change
        try:
            if work.kind == 'path':
                outcome = self._apply(work.key, change.scope, change.payload)
            else:
                outcome = self._recover(work.key, change.payload)
            if not isinstance(outcome, QueueOutcome):
                raise TypeError(f'{self.name} {work.kind} callback returned {outcome!r}; expected QueueOutcome')
            return outcome, None
        except Exception as exc:  # noqa: BLE001 - one callback must not kill the worker
            self._report(self._on_error, work.kind, work.key, exc)
            return QueueOutcome.RETRY, exc

    def _report(self, observer: Callable[..., Any] | None, *args) -> None:
        """Tell an observer; its failure is noted and never stops the queue."""
        if observer is None:
            return
        try:
            observer(*args)
        except Exception as exc:  # noqa: BLE001 - an observer's failure must not stop the queue
            # The note is best-effort too: a closed or broken stderr loses it,
            # never the queue's own retry bookkeeping.
            stderr_note(f'daecore: {self.name} queue could not report ({exception_text.reason(exc)})', bounded=True)


def _reason(error: BaseException | None, requested: str) -> str:
    return requested if error is None else exception_text.reason(error)


def _unfinished(work: Work, outcome: QueueOutcome, error: BaseException | None) -> str:
    """Why a shutdown drain kept this work, in its scope's receipt."""
    action = 'apply' if work.kind == 'path' else 'recover'
    why = ('admission was fenced during the shutdown drain' if outcome is QueueOutcome.DEFER
           else _reason(error, 'callback requested retry'))
    return f'shutdown drain could not {action} {work.kind} {work.key}: {why}'


__all__ = [
    'CoalescingChangeQueue',
    'QueueOutcome',
    'QueueSnapshot',
]
