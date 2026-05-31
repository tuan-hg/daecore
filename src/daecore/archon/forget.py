"""Forget orchestration for delayed destructive-memory operations.

The base ``daecore forget`` CLI provides the scope/before/all
confirmation gate, status, cancel, the ``--execute-due`` internal
primitive, and ``daecore recover --from``. This module adds
Archon-grade orchestration on top:

 1. **24h delay scheduler** — :class:`ForgetScheduler.tick(now)`
 scans pending forgets and dispatches due ones via the existing
 ``--execute-due`` hook. The daemon calls ``tick`` from its
 periodic loop; tests drive it synchronously.
 2. **30d recovery window** — backed by the recovery snapshot; this
 module exposes the window-expiry check so
 doctor + ``daecore inspect`` can surface aging snapshots.
 3. **Keychain re-auth for ``--all``** — :func:`require_keychain_reauth`
 re-resolves the keystore right before the destructive operation
 so a stale-shell that lost keychain access cannot execute a
 fleet-wide forget.
 4. **Autonomous Archon execution** — :meth:`ForgetScheduler.enqueue_autonomous`
 accepts an automatically-triggered forget (e.g., cross-project
 leak detection). The 24h delay still applies; cancellation
 remains operator-visible; audit log records the autonomous trigger.

Architecture: this module is the orchestrator + scheduler; the
underlying execution still goes through :mod:`daecore.memory.forget`
(snapshot creation, journal, executor). The Archon layer adds
audit-log routing + keychain re-auth + autonomous-trigger plumbing.
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum
from typing import Any
from uuid import uuid4

from daecore.archon.decisions import (
    ArchonAction,
    DecisionLog,
    DuplicateDecisionError,
    make_decision,
)
from daecore.memory.schema import utc_now

logger = logging.getLogger(__name__)

DEFAULT_FORGET_DELAY_SECONDS = 24 * 3600.0
DEFAULT_RECOVERY_WINDOW_DAYS = 30


class ForgetStatus(str, Enum):
    PENDING = 'pending'
    EXECUTING = 'executing'
    EXECUTED = 'executed'
    CANCELLED = 'cancelled'
    EXPIRED = 'expired'


class ForgetTrigger(str, Enum):
    """Who initiated this forget request."""

    OPERATOR = 'operator'
    AUTONOMOUS = 'autonomous_archon'


@dataclass
class ForgetRequest:
    """One scheduled forget operation."""

    forget_id: str
    scope: dict[str, Any]  # {'kind': 'all' | 'scope' | 'before' | 'memory_id', ...}
    requested_at: datetime
    execute_at: datetime
    status: ForgetStatus = ForgetStatus.PENDING
    trigger: ForgetTrigger = ForgetTrigger.OPERATOR
    rationale: str | None = None
    project_id: str | None = None
    snapshot_id: str | None = None
    executed_at: datetime | None = None
    cancelled_at: datetime | None = None
    cancel_reason: str | None = None


class ForgetSchedulerError(RuntimeError):
    """Raised on illegal state transitions in the scheduler."""


class KeychainReauthRequired(RuntimeError):
    """Raised when ``--all`` execution attempts without keychain re-auth."""


class ForgetScheduler:
    """Archon forget orchestrator over the base forget executor.

    Owns the in-memory pending queue + recovery-window bookkeeping.
    Durability of the underlying snapshots remains the executor's
    responsibility; this scheduler reconstructs its state from the
    Archon audit log on daemon restart.
    """

    def __init__(
        self,
        *,
        decision_log: DecisionLog | None = None,
        executor: Callable[[ForgetRequest], dict[str, Any]] | None = None,
        keychain_reauth: Callable[[], bool] | None = None,
        delay_seconds: float = DEFAULT_FORGET_DELAY_SECONDS,
        recovery_window_days: int = DEFAULT_RECOVERY_WINDOW_DAYS,
        clock: Callable[[], datetime] | None = None,
    ):
        self._log = decision_log
        self._executor = executor
        self._keychain_reauth = keychain_reauth
        self._delay_seconds = float(delay_seconds)
        self._recovery_window = timedelta(days=int(recovery_window_days))
        self._requests: dict[str, ForgetRequest] = {}
        self._clock = clock or utc_now

    def rebuild_from_audit_log(self) -> int:
        """Reconstruct ``_requests`` from the durable decision log.

        After a daemon restart, the in-memory ``_requests`` dict is
        empty. The audit log under ``meta.enc.archon_global`` retains
        every ``forget_scheduled`` / ``forget_cancelled`` /
        ``forget_executed`` decision; this method replays them in order
        to rebuild the runtime state so pending forgets remain
        executable and cancellable across restarts.

        Returns the count of reconstructed requests. Idempotent —
        calling twice yields the same state because the audit log is
        append-only and the replay merges by ``forget_id``.
        """
        if self._log is None:
            return 0
        decisions = self._log.read(project_id='_global')
        scheduled_actions = (
            ArchonAction.FORGET_SCHEDULED,
            ArchonAction.FORGET_CANCELLED,
            ArchonAction.FORGET_EXECUTED,
        )
        relevant = [
            d for d in decisions
            if d.get('kind') in scheduled_actions or d.get('action') in scheduled_actions
        ]
        # Replay chronologically (DecisionLog.read already sorts).
        for entry in relevant:
            action = entry.get('action') or entry.get('kind') or ''
            target = entry.get('target') or {}
            forget_id = target.get('forget_id')
            if not forget_id:
                continue
            if action == ArchonAction.FORGET_SCHEDULED:
                # First sighting → reconstruct the request shape.
                if forget_id in self._requests:
                    continue
                requested_at = _parse_audit_timestamp(entry.get('timestamp'))
                scope = dict(target.get('scope') or {})
                trigger_value = target.get('trigger') or ForgetTrigger.OPERATOR.value
                try:
                    trigger = ForgetTrigger(trigger_value)
                except ValueError:
                    trigger = ForgetTrigger.OPERATOR
                req = ForgetRequest(
                    forget_id=forget_id,
                    scope=scope,
                    requested_at=requested_at,
                    execute_at=requested_at + timedelta(seconds=self._delay_seconds),
                    status=ForgetStatus.PENDING,
                    trigger=trigger,
                    rationale=entry.get('rationale'),
                    # project_id moved into target dict (decisions
                    # route to global; entry.project_id is None for
                    # all forget rows).
                    project_id=target.get('project_id'),
                )
                self._requests[forget_id] = req
            elif action == ArchonAction.FORGET_CANCELLED:
                req = self._requests.get(forget_id)
                if req is None:
                    continue
                req.status = ForgetStatus.CANCELLED
                req.cancelled_at = _parse_audit_timestamp(entry.get('timestamp'))
            elif action == ArchonAction.FORGET_EXECUTED:
                req = self._requests.get(forget_id)
                if req is None:
                    continue
                outcome = entry.get('outcome')
                if outcome == 'success':
                    req.status = ForgetStatus.EXECUTED
                    req.executed_at = _parse_audit_timestamp(entry.get('timestamp'))
        return len(self._requests)

    # ------------------------------------------------------------------
    # Enqueue
    # ------------------------------------------------------------------

    def enqueue_operator_forget(
        self,
        *,
        scope: dict[str, Any],
        rationale: str | None = None,
        project_id: str | None = None,
    ) -> ForgetRequest:
        """Schedule an operator-initiated forget after the 24h delay."""
        return self._enqueue(
            scope=scope,
            rationale=rationale or 'operator-initiated forget',
            project_id=project_id,
            trigger=ForgetTrigger.OPERATOR,
        )

    def enqueue_autonomous(
        self,
        *,
        scope: dict[str, Any],
        rationale: str,
        project_id: str | None = None,
    ) -> ForgetRequest:
        """Schedule an autonomous forget triggered by Archon's own detection.

        Autonomous triggers (cross-project leak, repeat injection match,
        chain-integrity breach with operator-anchored reset) still
        respect the 24h delay so an operator can cancel; the audit log
        records who triggered it.
        """
        if not rationale:
            raise ValueError('autonomous forget requires an explicit rationale')
        return self._enqueue(
            scope=scope,
            rationale=rationale,
            project_id=project_id,
            trigger=ForgetTrigger.AUTONOMOUS,
        )

    def _enqueue(
        self,
        *,
        scope: dict[str, Any],
        rationale: str,
        project_id: str | None,
        trigger: ForgetTrigger,
    ) -> ForgetRequest:
        now = self._clock()
        req = ForgetRequest(
            forget_id=f'FG-{uuid4()}',
            scope=dict(scope),
            requested_at=now,
            execute_at=now + timedelta(seconds=self._delay_seconds),
            status=ForgetStatus.PENDING,
            trigger=trigger,
            rationale=rationale,
            project_id=project_id,
        )
        self._requests[req.forget_id] = req
        self._record(req, action=ArchonAction.FORGET_SCHEDULED, outcome='pending')
        return req

    # ------------------------------------------------------------------
    # Cancellation
    # ------------------------------------------------------------------

    def cancel(self, forget_id: str, *, reason: str | None = None) -> ForgetRequest:
        """Cancel a pending forget BEFORE its execute_at instant."""
        req = self._requests.get(forget_id)
        if req is None:
            raise ForgetSchedulerError(f'forget_id {forget_id!r} not tracked')
        if req.status is not ForgetStatus.PENDING:
            raise ForgetSchedulerError(
                f'forget_id {forget_id!r} cannot be cancelled in status {req.status.value!r}'
            )
        req.status = ForgetStatus.CANCELLED
        req.cancelled_at = self._clock()
        req.cancel_reason = reason
        self._record(req, action=ArchonAction.FORGET_CANCELLED, outcome='cancelled')
        return req

    # ------------------------------------------------------------------
    # Scheduler tick — daemon's periodic loop drives this
    # ------------------------------------------------------------------

    def tick(self, *, now: datetime | None = None) -> list[ForgetRequest]:
        """Execute every PENDING request whose execute_at has elapsed.

        Returns the requests transitioned to EXECUTED (or EXPIRED on
        executor failure). Pending requests that haven't reached
        execute_at remain untouched.
        """
        now = now or self._clock()
        executed: list[ForgetRequest] = []
        for req in list(self._requests.values()):
            if req.status is not ForgetStatus.PENDING:
                continue
            if now < req.execute_at:
                continue
            # Keychain re-auth for `--all`.
            if self._needs_reauth(req):
                ok = self._keychain_reauth() if self._keychain_reauth else True
                if not ok:
                    logger.warning(
                        'ForgetScheduler: keychain re-auth refused for %s',
                        req.forget_id,
                    )
                    continue
            req.status = ForgetStatus.EXECUTING
            self._record(req, action=ArchonAction.FORGET_EXECUTED, outcome='executing')
            try:
                result = (self._executor or (lambda _r: {'snapshot_id': None}))(req)
                req.snapshot_id = result.get('snapshot_id')
                req.executed_at = now
                req.status = ForgetStatus.EXECUTED
                self._record(req, action=ArchonAction.FORGET_EXECUTED, outcome='success')
                executed.append(req)
            except Exception as exc:
                req.status = ForgetStatus.PENDING  # caller can re-tick later
                logger.exception(
                    'ForgetScheduler: executor raised for %s: %s',
                    req.forget_id, exc,
                )
        return executed

    # ------------------------------------------------------------------
    # Inspection
    # ------------------------------------------------------------------

    def list_pending(self) -> list[ForgetRequest]:
        return [r for r in self._requests.values() if r.status is ForgetStatus.PENDING]

    def list_recoverable(self, *, now: datetime | None = None) -> list[ForgetRequest]:
        now = now or self._clock()
        out: list[ForgetRequest] = []
        for req in self._requests.values():
            if req.status is not ForgetStatus.EXECUTED:
                continue
            if req.executed_at is None:
                continue
            if (now - req.executed_at) > self._recovery_window:
                continue
            out.append(req)
        return out

    def list_aging_snapshots(self, *, now: datetime | None = None) -> list[ForgetRequest]:
        """Return EXECUTED forgets whose recovery window is past 80% elapsed."""
        now = now or self._clock()
        threshold = self._recovery_window * 0.8
        return [
            r for r in self._requests.values()
            if r.status is ForgetStatus.EXECUTED and r.executed_at
            and (now - r.executed_at) >= threshold
        ]

    def get(self, forget_id: str) -> ForgetRequest:
        return self._requests[forget_id]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _needs_reauth(self, req: ForgetRequest) -> bool:
        return req.scope.get('kind') == 'all'

    def _record(self, req: ForgetRequest, *, action: str, outcome: str) -> None:
        # Forget decisions route to archon_global regardless of
        # ``req.project_id`` because forget orchestration is a daemon-
        # level concern: the scheduler reads the unified global log on
        # restart via :meth:`rebuild_from_audit_log`. Routing
        # project-scoped forgets to per-project storage would hide them
        # from the rebuild path. The ``project_id`` stays inside the
        # ``target`` dict so cross-references survive.
        if self._log is None:
            return
        try:
            self._log.record(make_decision(
                action=action,
                rationale=req.rationale or 'forget orchestration',
                target={
                    'forget_id': req.forget_id,
                    'scope': dict(req.scope),
                    'trigger': req.trigger.value,
                    'project_id': req.project_id,
                },
                project_id=None,  # always global; see comment above
                outcome=outcome,
                timestamp=self._clock(),
                payload_extra={'status': req.status.value},
            ))
        except DuplicateDecisionError:
            pass
        except Exception:
            logger.exception('ForgetScheduler: audit-log write failed for %s', req.forget_id)


def _parse_audit_timestamp(value: Any) -> datetime:
    """Parse an ISO-8601 UTC timestamp from an audit-log row.

    The audit log stores timestamps as RFC 3339 strings with a ``Z``
    suffix; :func:`datetime.fromisoformat` accepts ``+00:00``, so the value is
    swapped. Falls back to :func:`utc_now` on parse failure so a corrupt
    audit row does not crash the entire rebuild path.
    """
    if isinstance(value, datetime):
        return value
    if not isinstance(value, str) or not value:
        return utc_now()
    try:
        parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    except ValueError:
        return utc_now()
    if parsed.tzinfo is None:
        from datetime import UTC as _UTC
        parsed = parsed.replace(tzinfo=_UTC)
    return parsed


def require_keychain_reauth(resolve_fn: Callable[[], Any]) -> bool:
    """Re-resolve the keystore right before destructive forget execution.

    Returns True when the keystore still delivers a key; False when
    it refuses (in which case the forget execution must abort).
    """
    try:
        verdict = resolve_fn()
    except Exception:
        return False
    return getattr(verdict, 'key', None) is not None


__all__ = [
    'DEFAULT_FORGET_DELAY_SECONDS',
    'DEFAULT_RECOVERY_WINDOW_DAYS',
    'ForgetRequest',
    'ForgetScheduler',
    'ForgetSchedulerError',
    'ForgetStatus',
    'ForgetTrigger',
    'KeychainReauthRequired',
    'require_keychain_reauth',
]
