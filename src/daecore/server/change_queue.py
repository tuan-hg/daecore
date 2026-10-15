"""Bounded, coalescing work queue for daemon-owned filesystem changes.

One fixed worker drains a queue.  Repeated edits to one path coalesce behind a
trailing quiet window with a hard first-seen deadline.  When distinct paths
exceed the bound, their scope is marked dirty and recovered once from an
authoritative inventory instead of retaining an unbounded stale event log.
"""
from __future__ import annotations

import threading
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any

from daecore import exception_text
from daecore.relay_support.diagnostics import stderr_note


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
class QueueRetry:
    """Retry disposition that narrows or otherwise replaces the payload."""

    payload: Any


_UNCHANGED_PAYLOAD = object()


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


@dataclass
class _Pending:
    scope: str
    payload: Any
    first_seen: float
    last_seen: float
    attempts: int = 0
    not_before: float = 0.0
    # Clock time of the FIRST fence deferral; 0.0 when never deferred.
    deferred_since: float = 0.0
    # A blocked scope received a change it has not applied: it re-arms with
    # that change when its cooldown (``not_before``) ends.
    held_change: bool = False
    # Delayed requests only, still waiting for their time: a look to take
    # later, with no change of its own to apply.
    delayed: bool = False


class CoalescingChangeQueue:
    """A bounded path queue with scope-level overload recovery."""

    def __init__(
        self,
        *,
        name: str,
        quiet_seconds: float,
        max_wait_seconds: float,
        limit: int,
        apply: Callable[[str, str, Any], QueueOutcome | QueueRetry],
        recover: Callable[[str, Any], QueueOutcome | QueueRetry],
        on_overflow: Callable[[str, int], None] | None = None,
        on_error: Callable[[str, str, BaseException], None] | None = None,
        on_exhausted: Callable[[str, int, str], None] | None = None,
        on_rearmed: Callable[[str], None] | None = None,
        merge_scope_retry: (
            Callable[[Any, list[tuple[str, Any]], Any | None], Any] | None
        ) = None,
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
        self._quiet = max(0.0, float(quiet_seconds))
        self._max_wait = max(self._quiet, float(max_wait_seconds))
        self._limit = int(limit)
        self._apply = apply
        self._recover = recover
        self._on_overflow = on_overflow
        self._on_error = on_error
        self._on_exhausted = on_exhausted
        self._on_rearmed = on_rearmed
        # A blocked scope stays blocked this long; a change after it re-arms
        # one full bounded recovery instead of waiting for a restart.
        self._blocked_cooldown = max(0.0, float(blocked_cooldown_seconds))
        # Called under the queue lock when a scope retry must reconcile the
        # recovery callback's (possibly narrowed) payload with events that
        # arrived while the recovery ran: (retry_payload, [(key, payload)...],
        # dirty_payload|None) -> merged payload, or None to keep the default
        # newest-event-wins payload. Must be cheap and must not call back
        # into the queue.
        self._merge_scope_retry = merge_scope_retry
        self._max_attempts = int(max_attempts)
        self._retry_base = max(
            0.05,
            float(retry_base_seconds if retry_base_seconds is not None else self._quiet),
        )
        self._retry_max = max(
            self._retry_base,
            float(retry_max_seconds if retry_max_seconds is not None else self._max_wait),
        )
        self._clock = clock
        self._autostart = bool(autostart)
        self._condition = threading.Condition(threading.Lock())
        self._pending: dict[str, _Pending] = {}
        self._dirty: dict[str, _Pending] = {}
        self._blocked: dict[str, _Pending] = {}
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
        key = str(key)
        scope = str(scope)
        now = self._clock()
        overflow: tuple[str, int] | None = None
        rearmed = False
        with self._condition:
            if self._closing or self._closed:
                return False
            blocked = self._blocked.get(scope)
            if delay_seconds and (blocked is not None or scope in self._dirty):
                return True
            if blocked is not None and now < blocked.not_before:
                # Hold the newest change until the cooldown ends; the scope then
                # re-arms with it, so a repair that arrives early is not lost.
                blocked.last_seen = now
                blocked.payload = payload
                blocked.held_change = True
                self._ensure_worker_locked()
                self._condition.notify_all()
                return True
            dirty = self._dirty.get(scope)
            if blocked is not None:
                # A change after the cooldown re-arms one full bounded recovery,
                # waiting out its quiet window like any new change: the cause may
                # be repaired, and a scope still broken blocks again with a fresh
                # receipt.
                del self._blocked[scope]
                self._dirty[scope] = _Pending(
                    scope=scope, payload=payload, first_seen=now, last_seen=now,
                )
                rearmed = True
            elif dirty is not None:
                dirty.last_seen = now
                if dirty.delayed:
                    # A change makes a recovery of delayed requests due.
                    dirty.delayed, dirty.not_before = False, 0.0
                # A blind newest-event overwrite would discard a payload the
                # recovery callback deliberately narrowed (a QueueRetry
                # replacement carrying its two-consecutive-failure standing).
                # Route through the owner-supplied merger, exactly as the
                # out-of-lock absorption path does; without one, newest wins.
                merged = None
                if self._merge_scope_retry is not None:
                    try:
                        merged = self._merge_scope_retry(
                            dirty.payload, [(key, payload)], None,
                        )
                    except Exception:  # noqa: BLE001 - a merge fault must not lose the event
                        merged = None
                dirty.payload = merged if merged is not None else payload
            else:
                pending = self._pending.get(key)
                if pending is not None and pending.delayed and not delay_seconds:
                    self._pending[key] = _Pending(
                        scope=scope, payload=payload, first_seen=now, last_seen=now,
                    )
                elif pending is not None:
                    if not delay_seconds:
                        pending.last_seen = now
                        pending.scope = scope
                        pending.payload = payload
                elif len(self._pending) >= self._limit:
                    # The bound is global, so collapse the scope consuming the
                    # most slots. Escalating a brand-new one-path workspace
                    # while evicting nothing neither restores the bound nor
                    # reflects where overload occurred.
                    counts = Counter(item.scope for item in self._pending.values())
                    largest = max(counts.values())
                    largest_scopes = sorted(
                        candidate
                        for candidate, count in counts.items()
                        if count == largest
                    )
                    collapse_scope = largest_scopes[0]
                    # Prefer the incoming scope on a tie because this event is
                    # itself another member of that scope's collapsed set.
                    if scope in largest_scopes:
                        collapse_scope = scope
                    scoped = [
                        (pending_key, item)
                        for pending_key, item in self._pending.items()
                        if item.scope == collapse_scope
                    ]
                    for pending_key, _item in scoped:
                        self._pending.pop(pending_key, None)
                    latest = max(scoped, key=lambda pair: pair[1].last_seen)[1]
                    collapsed_payload = payload if collapse_scope == scope else latest.payload
                    # Delayed requests alone collapse into one delayed recovery,
                    # due with the earliest of them; a change among them is due now.
                    joins = collapse_scope == scope
                    delayed = all(item.delayed for _key, item in scoped) and (delay_seconds > 0 or not joins)
                    due = min([item.not_before for _key, item in scoped] + ([now + delay_seconds] if joins else []))
                    self._dirty[collapse_scope] = _Pending(
                        scope=collapse_scope,
                        payload=collapsed_payload,
                        first_seen=min(item.first_seen for _key, item in scoped),
                        last_seen=now if collapse_scope == scope else latest.last_seen,
                        not_before=due if delayed else 0.0,
                        delayed=delayed,
                    )
                    overflow = (collapse_scope, len(scoped))
                    if collapse_scope != scope:
                        self._pending[key] = _Pending(
                            scope=scope,
                            payload=payload,
                            first_seen=now,
                            last_seen=now,
                            not_before=now + delay_seconds,
                            delayed=delay_seconds > 0,
                        )
                else:
                    self._pending[key] = _Pending(
                        scope=scope,
                        payload=payload,
                        first_seen=now,
                        last_seen=now,
                        not_before=now + delay_seconds,
                        delayed=delay_seconds > 0,
                    )
            self._ensure_worker_locked()
            self._condition.notify_all()
        if overflow is not None:
            self._report(self._on_overflow, *overflow)
        if rearmed:
            self._report(self._on_rearmed, scope)
        return True

    def request_scope_recovery(self, scope: str, *, payload: Any) -> bool:
        """Mark ``scope`` dirty for one authoritative recovery pass.

        The caller supplies the recovery payload (for the corpus queue: the
        workspace Config whose complete inventory should be applied) and owns
        the evidence that recovery should run — today, an operator re-enabled
        the workspace after it sat outside watch coverage. Per-path pending
        work for the scope is absorbed: the inventory pass supersedes path
        hints. A blocked scope re-arms with the full bounded attempt budget.
        """
        scope = str(scope)
        now = self._clock()
        with self._condition:
            if self._closing or self._closed:
                return False
            blocked = self._blocked.pop(scope, None)
            base = blocked or self._dirty.get(scope)
            self._dirty[scope] = _Pending(
                scope=scope,
                payload=payload,
                first_seen=base.first_seen if base is not None else now,
                last_seen=now,
                attempts=0,
            )
            for key in [
                key
                for key, item in self._pending.items()
                if item.scope == scope
            ]:
                self._pending.pop(key, None)
            self._ensure_worker_locked()
            self._condition.notify_all()
            return True

    def unblock_scope(self, scope: str) -> bool:
        """Re-arm one blocked scope as a fresh bounded scope recovery.

        Callers own the evidence that the blocking cause was repaired (for the
        corpus queue: a new index generation was published). Attempts reset so
        the re-armed recovery gets the full bounded budget; a still-broken
        scope re-blocks with a fresh visible receipt.
        """
        scope = str(scope)
        with self._condition:
            if self._closing or self._closed:
                return False
            blocked = self._blocked.pop(scope, None)
            if blocked is None:
                return False
            self._dirty[scope] = _Pending(
                scope=scope,
                payload=blocked.payload,
                first_seen=blocked.first_seen,
                last_seen=blocked.last_seen,
                attempts=0,
            )
            self._ensure_worker_locked()
            self._condition.notify_all()
            return True

    def snapshot(self) -> QueueSnapshot:
        with self._condition:
            deferred = [
                item.deferred_since
                for item in (*self._pending.values(), *self._dirty.values())
                if item.deferred_since > 0.0
            ]
            oldest_deferred_age = (
                max(0.0, self._clock() - min(deferred)) if deferred else None
            )
            return QueueSnapshot(
                name=self.name,
                pending_paths=len(self._pending),
                dirty_scopes=tuple(sorted(self._dirty)),
                blocked_scopes=tuple(sorted(self._blocked)),
                worker_running=self._worker_running,
                closed=self._closed,
                inflight=self._inflight,
                oldest_deferred_age_seconds=oldest_deferred_age,
            )

    def drain_ready(self, *, now: float | None = None) -> int:
        """Synchronously apply work whose quiet/max-wait deadline has arrived."""
        effective_now = self._clock() if now is None else float(now)
        with self._condition:
            rearmed = [
                scope for scope, item in self._blocked.items()
                if item.held_change and item.not_before <= effective_now
            ]
            for scope in rearmed:
                held = self._blocked.pop(scope)
                self._dirty[scope] = _Pending(
                    scope=scope, payload=held.payload,
                    first_seen=held.last_seen, last_seen=held.last_seen,
                )
            ready_paths = [
                (key, item)
                for key, item in self._pending.items()
                if self._deadline(item) <= effective_now
            ]
            ready_scopes = [
                (scope, item)
                for scope, item in self._dirty.items()
                if self._deadline(item) <= effective_now
            ]
            for key, _item in ready_paths:
                self._pending.pop(key, None)
            for scope, _item in ready_scopes:
                self._dirty.pop(scope, None)
            self._inflight += len(ready_paths) + len(ready_scopes)
        for scope in rearmed:
            self._report(self._on_rearmed, scope)
        try:
            self._run_batch(ready_paths, ready_scopes)
        finally:
            with self._condition:
                self._inflight -= len(ready_paths) + len(ready_scopes)
                self._condition.notify_all()
        return len(ready_paths) + len(ready_scopes)

    def drain_now(self) -> int:
        """Force-flush all buffered work, primarily for orderly shutdown/tests.

        A delayed request that is not due yet is dropped: it holds no change.
        """
        now = self._clock()

        def due(item: _Pending) -> bool:
            return not (item.delayed and item.not_before > now)

        with self._condition:
            ready_paths = [(key, item) for key, item in self._pending.items() if due(item)]
            ready_scopes = [(scope, item) for scope, item in self._dirty.items() if due(item)]
            self._pending.clear()
            self._dirty.clear()
            self._inflight += len(ready_paths) + len(ready_scopes)
        try:
            self._run_batch(ready_paths, ready_scopes)
        finally:
            with self._condition:
                self._inflight -= len(ready_paths) + len(ready_scopes)
                self._condition.notify_all()
        return len(ready_paths) + len(ready_scopes)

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
            if self._drain_on_close and (self._pending or self._dirty):
                self._ensure_worker_locked(for_shutdown=True)
            self._condition.notify_all()
            while self._worker_running or self._inflight:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or self._worker is threading.current_thread():
                    raise TimeoutError(f'{self.name} queue is still running')
                self._condition.wait(remaining)
            self._closed = True

    def _deadline(self, item: _Pending) -> float:
        return max(
            item.not_before,
            min(
                item.last_seen + self._quiet,
                item.first_seen + self._max_wait,
            ),
        )

    def _ensure_worker_locked(self, *, for_shutdown: bool = False) -> None:
        if self._closed or self._worker_running:
            return
        if not for_shutdown and (self._closing or not self._autostart):
            return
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
            while True:
                with self._condition:
                    if self._closed or (self._closing and not self._drain_on_close):
                        return
                    deadlines = self._deadlines_locked()
                    if not deadlines:
                        return
                    delay = max(0.0, min(deadlines) - self._clock())
                    if delay > 0 and not self._closing:
                        self._condition.wait(timeout=delay)
                        continue
                    closing = self._closing
                if closing:
                    self.drain_now()
                else:
                    self.drain_ready()
        finally:
            with self._condition:
                self._worker_running = False
                self._worker = None
                self._condition.notify_all()
                # An enqueue can land while the worker is leaving its final
                # iteration.  Re-arm under the same lock so buffered work never
                # waits for an unrelated future event.
                if not self._closing and not self._closed and self._deadlines_locked():
                    self._ensure_worker_locked()

    def _deadlines_locked(self) -> list[float]:
        """When each buffered change, and each change a blocked scope holds, falls due."""
        # A shutdown drain retains blocked scopes, held changes included.
        held = () if self._closing else (
            item.not_before for item in self._blocked.values() if item.held_change
        )
        return [
            *(self._deadline(item) for item in (*self._pending.values(), *self._dirty.values())),
            *held,
        ]

    @staticmethod
    def _retry_reason(error: BaseException | None) -> str:
        if error is None:
            return 'callback requested retry'
        return exception_text.reason(error)

    def _block_shutdown_retry_locked(
        self,
        *,
        scope: str,
        item: _Pending,
        attempts: int,
        kind: str,
        identity: str,
        error: BaseException | None,
        reason: str | None = None,
    ) -> tuple[str, int, str] | None:
        """Retain and surface work a shutdown drain could not finish."""
        existing = self._blocked.get(scope)
        if existing is not None:
            if item.last_seen >= existing.last_seen:
                existing.payload = item.payload
                existing.last_seen = item.last_seen
            existing.first_seen = min(existing.first_seen, item.first_seen)
            existing.attempts = max(existing.attempts, attempts)
            return None
        self._blocked[scope] = _Pending(
            scope=scope,
            payload=item.payload,
            first_seen=item.first_seen,
            last_seen=item.last_seen,
            attempts=attempts,
        )
        action = 'apply' if kind == 'path' else 'recover'
        return (
            scope,
            attempts,
            f'shutdown drain could not {action} {kind} {identity}: '
            f'{reason if reason is not None else self._retry_reason(error)}',
        )

    def _emit_exhausted(self, exhausted: tuple[str, int, str] | None) -> None:
        if exhausted is not None:
            self._report(self._on_exhausted, *exhausted)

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

    def _run_batch(
        self,
        paths: list[tuple[str, _Pending]],
        scopes: list[tuple[str, _Pending]],
    ) -> None:
        for key, item in paths:
            outcome, error, retry_payload = self._call(
                'path', key, self._apply, key, item.scope, item.payload,
            )
            if outcome is QueueOutcome.DEFER:
                self._defer_path(key, item)
            elif outcome is QueueOutcome.RETRY:
                if retry_payload is not _UNCHANGED_PAYLOAD:
                    item.payload = retry_payload
                self._retry_path(key, item, error=error)
        for scope, item in scopes:
            outcome, error, retry_payload = self._call(
                'scope', scope, self._recover, scope, item.payload,
            )
            if outcome is QueueOutcome.DEFER:
                self._defer_scope(scope, item)
            elif outcome is QueueOutcome.RETRY:
                if retry_payload is not _UNCHANGED_PAYLOAD:
                    item.payload = retry_payload
                self._retry_scope(scope, item, error=error)

    def _retry_delay(self, attempts: int) -> float:
        return min(self._retry_max, self._retry_base * (2 ** max(0, attempts - 1)))

    def _defer_path(self, key: str, item: _Pending) -> None:
        """Reschedule fenced path work without consuming a bounded attempt."""
        now = self._clock()
        exhausted: tuple[str, int, str] | None = None
        with self._condition:
            if self._closing:
                exhausted = self._block_shutdown_retry_locked(
                    scope=item.scope,
                    item=item,
                    attempts=item.attempts,
                    kind='path',
                    identity=key,
                    error=None,
                    reason='admission was fenced during the shutdown drain',
                )
            elif self._closed or item.scope in self._blocked:
                pass
            else:
                existing = self._pending.get(key)
                latest = existing if existing is not None else item
                deferred_since = min(
                    (
                        stamp
                        for stamp in (item.deferred_since, latest.deferred_since)
                        if stamp > 0.0
                    ),
                    default=now,
                )
                self._pending[key] = _Pending(
                    scope=item.scope,
                    payload=latest.payload,
                    first_seen=min(item.first_seen, latest.first_seen),
                    last_seen=max(item.last_seen, latest.last_seen),
                    attempts=max(item.attempts, latest.attempts),
                    not_before=now + self._retry_max,
                    deferred_since=deferred_since,
                )
                self._ensure_worker_locked()
                self._condition.notify_all()
        self._emit_exhausted(exhausted)

    def _defer_scope(self, scope: str, item: _Pending) -> None:
        """Reschedule a fenced scope recovery without consuming an attempt."""
        now = self._clock()
        exhausted: tuple[str, int, str] | None = None
        with self._condition:
            if self._closing:
                exhausted = self._block_shutdown_retry_locked(
                    scope=scope,
                    item=item,
                    attempts=item.attempts,
                    kind='scope',
                    identity=scope,
                    error=None,
                    reason='admission was fenced during the shutdown drain',
                )
            elif self._closed or scope in self._blocked:
                pass
            else:
                candidates, payload = self._absorb_concurrent_scope_work_locked(
                    scope, item,
                )
                deferred_since = min(
                    (
                        p.deferred_since
                        for p in candidates
                        if p.deferred_since > 0.0
                    ),
                    default=now,
                )
                self._dirty[scope] = _Pending(
                    scope=scope,
                    payload=payload,
                    first_seen=min(p.first_seen for p in candidates),
                    last_seen=max(p.last_seen for p in candidates),
                    attempts=max(p.attempts for p in candidates),
                    not_before=now + self._retry_max,
                    deferred_since=deferred_since,
                )
                self._ensure_worker_locked()
                self._condition.notify_all()
        self._emit_exhausted(exhausted)

    def _absorb_concurrent_scope_work_locked(
        self,
        scope: str,
        item: _Pending,
    ) -> tuple[list[_Pending], Any]:
        """Fold events that arrived during an out-of-lock scope callback.

        A filesystem event can land while the recovery callback runs outside
        the queue lock. It must be absorbed into the same scope-level state:
        leaving it as a path would duplicate a retrying inventory, and
        leaving it after exhaustion would make a supposedly blocked scope
        continue mutating. Returns the merged candidate set and the payload
        to carry forward. Caller holds ``_condition``.
        """
        concurrent_paths = [
            (key, pending)
            for key, pending in self._pending.items()
            if pending.scope == scope
        ]
        for key, _pending in concurrent_paths:
            self._pending.pop(key, None)
        concurrent_dirty = self._dirty.pop(scope, None)
        candidates = [
            item,
            *(pending for _key, pending in concurrent_paths),
        ]
        if concurrent_dirty is not None:
            candidates.append(concurrent_dirty)
        # Newest-event-wins would overwrite a payload the recovery callback
        # deliberately narrowed (a QueueRetry replacement) with a concurrent
        # event's broader one, discarding the narrowing. The owner-supplied
        # merger reconciles both sides; without one, the newest payload
        # remains the only safe choice.
        payload = max(candidates, key=lambda pending: pending.last_seen).payload
        if self._merge_scope_retry is not None and (
            concurrent_paths or concurrent_dirty is not None
        ):
            try:
                merged = self._merge_scope_retry(
                    item.payload,
                    [
                        (key, pending.payload)
                        for key, pending in concurrent_paths
                    ],
                    concurrent_dirty.payload
                    if concurrent_dirty is not None
                    else None,
                )
            except Exception:  # noqa: BLE001 - a merge fault must not lose the retry
                merged = None
            if merged is not None:
                payload = merged
        return candidates, payload

    def _retry_path(
        self,
        key: str,
        item: _Pending,
        *,
        error: BaseException | None,
    ) -> None:
        now = self._clock()
        attempts = item.attempts + 1
        exhausted: tuple[str, int, str] | None = None
        with self._condition:
            if self._closing:
                exhausted = self._block_shutdown_retry_locked(
                    scope=item.scope,
                    item=item,
                    attempts=attempts,
                    kind='path',
                    identity=key,
                    error=error,
                )
            elif self._closed:
                return
            elif item.scope in self._blocked:
                return
            elif attempts >= self._max_attempts:
                scoped = [
                    (pending_key, pending)
                    for pending_key, pending in self._pending.items()
                    if pending.scope == item.scope
                ]
                for pending_key, _pending in scoped:
                    self._pending.pop(pending_key, None)
                existing = self._dirty.get(item.scope)
                candidates = [item, *(pending for _key, pending in scoped)]
                if existing is not None:
                    candidates.append(existing)
                latest = max(candidates, key=lambda pending: pending.last_seen)
                self._dirty[item.scope] = _Pending(
                    scope=item.scope,
                    payload=latest.payload,
                    first_seen=min(pending.first_seen for pending in candidates),
                    last_seen=latest.last_seen,
                    # A path exhaustion escalates INTO scope recovery; it must
                    # not hand an already-retrying dirty scope a fresh budget.
                    attempts=existing.attempts if existing is not None else 0,
                    not_before=now + self._retry_delay(attempts),
                )
            else:
                existing = self._pending.get(key)
                latest = existing if existing is not None else item
                self._pending[key] = _Pending(
                    scope=item.scope,
                    payload=latest.payload,
                    first_seen=min(item.first_seen, latest.first_seen),
                    last_seen=max(item.last_seen, latest.last_seen),
                    attempts=max(attempts, latest.attempts),
                    not_before=now + self._retry_delay(attempts),
                )
            if not self._closing:
                self._ensure_worker_locked()
                self._condition.notify_all()
        self._emit_exhausted(exhausted)

    def _retry_scope(
        self,
        scope: str,
        item: _Pending,
        *,
        error: BaseException | None,
    ) -> None:
        now = self._clock()
        attempts = item.attempts + 1
        exhausted: tuple[str, int, str] | None = None
        with self._condition:
            if self._closing:
                exhausted = self._block_shutdown_retry_locked(
                    scope=scope,
                    item=item,
                    attempts=attempts,
                    kind='scope',
                    identity=scope,
                    error=error,
                )
            elif self._closed:
                return
            else:
                candidates, retry_payload = (
                    self._absorb_concurrent_scope_work_locked(scope, item)
                )
                first_seen = min(pending.first_seen for pending in candidates)
                last_seen = max(pending.last_seen for pending in candidates)
                attempts = max(
                    attempts,
                    *(pending.attempts for pending in candidates),
                )
                if attempts >= self._max_attempts:
                    self._blocked[scope] = _Pending(
                        scope=scope,
                        payload=retry_payload,
                        first_seen=first_seen,
                        last_seen=last_seen,
                        attempts=attempts,
                        not_before=now + self._blocked_cooldown,
                        # A change that landed during the failed attempt may
                        # never have been applied; a delayed look holds none.
                        held_change=any(not pending.delayed for pending in candidates[1:]),
                    )
                    reason = (
                        exception_text.reason(error)
                        if error is not None
                        else 'recovery callback requested retry'
                    )
                    exhausted = (scope, attempts, reason)
                else:
                    self._dirty[scope] = _Pending(
                        scope=scope,
                        payload=retry_payload,
                        first_seen=first_seen,
                        last_seen=last_seen,
                        attempts=attempts,
                        # A delayed look's time is a schedule, not a backoff:
                        # this retry looks at the whole scope itself.
                        not_before=max([
                            now + self._retry_delay(attempts),
                            *(pending.not_before for pending in candidates if not pending.delayed),
                        ]),
                    )
                    self._ensure_worker_locked()
                    self._condition.notify_all()
        self._emit_exhausted(exhausted)

    def _call(
        self,
        kind: str,
        identity: str,
        callback,
        *args,
    ) -> tuple[QueueOutcome, BaseException | None, Any]:
        try:
            outcome = callback(*args)
            if isinstance(outcome, QueueRetry):
                return QueueOutcome.RETRY, None, outcome.payload
            if not isinstance(outcome, QueueOutcome):
                raise TypeError(
                    f'{self.name} {kind} callback returned {outcome!r}; '
                    'expected QueueOutcome or QueueRetry'
                )
            return outcome, None, _UNCHANGED_PAYLOAD
        except Exception as exc:  # noqa: BLE001 - one callback must not kill the worker
            self._report(self._on_error, kind, identity, exc)
            return QueueOutcome.RETRY, exc, _UNCHANGED_PAYLOAD


__all__ = [
    'CoalescingChangeQueue',
    'QueueOutcome',
    'QueueRetry',
    'QueueSnapshot',
]
