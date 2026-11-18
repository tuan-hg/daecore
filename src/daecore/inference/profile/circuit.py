"""Shared bounded retry / circuit-breaker policy for retrieval model sessions.

Retrieval roles share this policy; classification keeps its provider-incident
owner. A fault reported through a worker is paced by that worker's recovery
owner instead, so it neither counts here nor cools the role. Any other native
failure retires the session and opens a cooldown; repeated consecutive failures latch the
role as suspect — visible in health, Doctor, and responses. A latched role
retries by itself: once 30 minutes have passed real use may try it again, a
retry that fails doubles that wait, up to a day, and one refused for memory
pauses briefly without counting. A success, an explicit repair or a restart
clears the latch. The breaker never changes
profiles, rebuilds indexes, or downloads anything: it only bounds retries
and makes the degradation observable.
Capacity, queue and request-budget exhaustion cool briefly without counting a
provider failure. Pressure cannot replace a still-active native-fault diagnosis.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass

from daecore import exception_text
from daecore.inference.profile.contracts import ModelRole
from daecore.relay_support.diagnostics import stderr_note

RETRY_COOLDOWN_SECONDS = 60.0
CAPACITY_RETRY_COOLDOWN_SECONDS = 2.0
LATCH_AFTER_CONSECUTIVE_FAILURES = 5
# The classifier's provider-incident timings: first retry after 30 minutes,
# then each failed retry doubles the wait, up to a day.
LATCHED_RETRY_SECONDS = 30 * 60.0
LATCHED_RETRY_CAP_SECONDS = 24 * 3600.0


class ResidencyRefused(RuntimeError):
    """A resident-session owner refused or failed to provide its session.

    Raised only by code that has ALREADY fed this breaker (an open-breaker
    refusal, or a construction failure it just recorded). Downstream embed
    paths re-raise it without their own ``note_failure`` — otherwise one
    real device fault would count once at construction and again per caller,
    and cooldown deferrals would masquerade as fresh consecutive failures.
    """


@dataclass(frozen=True)
class BreakerSnapshot:
    """One role's live breaker state for health/status rendering."""

    role: ModelRole
    state: str  # 'closed' | 'cooling' | 'latched'
    consecutive_failures: int
    last_failure_reason: str | None
    last_failure_monotonic: float | None
    temporary: bool = False

    def payload(self) -> dict:
        return {
            "state": self.state,
            "consecutive_failures": self.consecutive_failures,
            "last_failure_reason": self.last_failure_reason,
            **({'temporary': True} if self.temporary else {}),
        }


class _Breaker:
    def __init__(self, role: ModelRole):
        self.role = role
        self.consecutive_failures = 0
        self.last_failure_reason: str | None = None
        self.last_failure_at: float | None = None
        self.latched = False
        self.temporary = False
        self.retry_wait = LATCHED_RETRY_SECONDS
        self.retry_at: float | None = None
        # An attempt refused for capacity after a real fault pauses the next
        # one here. It never moves ``retry_at`` or the fault's cooldown, so a
        # real failure that follows still counts as that attempt's failure.
        self.retry_paused_until = 0.0

    def state(self, now: float) -> str:
        if self.latched:
            return "latched"
        if (
            self.last_failure_at is not None
            and (now - self.last_failure_at) < (
                CAPACITY_RETRY_COOLDOWN_SECONDS if self.temporary else RETRY_COOLDOWN_SECONDS
            )
        ):
            return "cooling"
        return "closed"


_lock = threading.Lock()
_breakers: dict[ModelRole, _Breaker] = {}


def _breaker(role: ModelRole) -> _Breaker:
    breaker = _breakers.get(role)
    if breaker is None:
        breaker = _Breaker(role)
        _breakers[role] = breaker
    return breaker


def _persist_suspect(role: ModelRole, reason: str) -> None:
    """Best-effort durable suspect record; in-memory state stays authoritative
    for this process when the home is absent or contended."""
    from daecore.inference.profile import state as profile_state

    try:
        profile_state.record_suspect(role, reason)
    except Exception as exc:  # noqa: BLE001 - durable record is best-effort
        stderr_note(f"daecore: could not persist suspect state for {role.value}: {exc}")


def _clear_persisted_suspect(role: ModelRole) -> None:
    from daecore.inference.profile import state as profile_state

    try:
        view = profile_state.load_state()
        record = view.record
        if record is None or record.suspect is None:
            return
        if role.value in record.suspect:
            # Scope-exact: only this role's marker clears; another role's
            # concurrent degradation (or the boot-time profile marker) stays.
            profile_state.clear_suspect(role)
    except Exception:  # noqa: BLE001 - recovery bookkeeping is best-effort
        pass


def should_attempt(role: ModelRole) -> bool:
    """Whether a (re)initialization or retry of ``role`` is currently allowed.

    Asking never claims the retry, so a caller may check more than once.
    """
    with _lock:
        breaker = _breaker(role)
        now = time.monotonic()
        if now < breaker.retry_paused_until:
            return False
        if breaker.latched:
            return breaker.retry_at is not None and now >= breaker.retry_at
        return breaker.state(now) == "closed"


def note_failure(role: ModelRole, reason: str | BaseException, *, context: str | None = None) -> BreakerSnapshot:
    """Record one failed session use or (re)initialization.

    The caller owns session retirement. Healthy sessions can survive pressure;
    the breaker decides when to retry and whether a native fault makes a role suspect.
    A worker-owned fault belongs to the worker's recovery owner, and a caller's
    spent time to that caller alone, so neither changes the breaker.
    """
    from daecore.inference.failures import accelerator_failure

    fault = accelerator_failure(reason) if isinstance(reason, BaseException) else None
    if fault is not None and (fault.worker_owned or fault.caller_limit):
        return breaker_snapshot(role)
    temporary = fault is not None and fault.temporary
    reason = exception_text.reason(reason) if isinstance(reason, BaseException) else reason
    if context:
        reason = f'{context}: {reason}'
    now = time.monotonic()
    with _lock:
        breaker = _breaker(role)
        # Pressure after a real provider fault cannot shorten that fault's
        # cooldown or replace its diagnosis; it only pauses the next attempt.
        if temporary and breaker.consecutive_failures:
            breaker.retry_paused_until = now + CAPACITY_RETRY_COOLDOWN_SECONDS
            return _snapshot_locked(breaker, now)
        if not temporary:
            breaker.consecutive_failures += 1
        breaker.temporary = temporary
        breaker.last_failure_reason = reason[:500]
        breaker.last_failure_at = now
        newly_latched = (
            not temporary and not breaker.latched
            and breaker.consecutive_failures >= LATCH_AFTER_CONSECUTIVE_FAILURES
        )
        if newly_latched:
            breaker.latched = True
            breaker.retry_wait = LATCHED_RETRY_SECONDS
            breaker.retry_at = now + breaker.retry_wait
        elif breaker.latched and breaker.retry_at is not None and now >= breaker.retry_at:
            # This failure is the retry's. Calls that share the retried session
            # report after the deadline moved, so they cannot double the wait again.
            breaker.retry_wait = min(LATCHED_RETRY_CAP_SECONDS, breaker.retry_wait * 2)
            breaker.retry_at = now + breaker.retry_wait
        snapshot = _snapshot_locked(breaker, now)
    if newly_latched:
        _persist_suspect(role, reason[:500])
    return snapshot


def note_success(role: ModelRole) -> None:
    """Record one healthy use; closes the breaker and clears a matching
    persisted suspect record."""
    with _lock:
        breaker = _breaker(role)
        breaker.consecutive_failures = 0
        breaker.last_failure_reason = None
        breaker.last_failure_at = None
        breaker.latched = False
        breaker.temporary = False
        breaker.retry_wait = LATCHED_RETRY_SECONDS
        breaker.retry_at = None
        breaker.retry_paused_until = 0.0
    # The durable marker survives a process restart while the in-memory
    # breaker deliberately does not. A proven healthy use must therefore
    # clear the marker even when this process has no failure history yet.
    _clear_persisted_suspect(role)


def _snapshot_locked(breaker: _Breaker, now: float) -> BreakerSnapshot:
    return BreakerSnapshot(
        role=breaker.role,
        state=breaker.state(now),
        consecutive_failures=breaker.consecutive_failures,
        last_failure_reason=breaker.last_failure_reason,
        last_failure_monotonic=breaker.last_failure_at,
        temporary=breaker.temporary,
    )


def breaker_snapshot(role: ModelRole) -> BreakerSnapshot:
    with _lock:
        return _snapshot_locked(_breaker(role), time.monotonic())


def breaker_snapshots() -> dict[str, dict]:
    """Live breaker payloads for the health snapshot, roles with history only."""
    now = time.monotonic()
    with _lock:
        return {
            role.value: _snapshot_locked(breaker, now).payload()
            for role, breaker in _breakers.items()
            if breaker.consecutive_failures or breaker.latched or breaker.state(now) == 'cooling'
        }


def reset_breakers_for_tests() -> None:
    with _lock:
        _breakers.clear()


__all__ = [
    "BreakerSnapshot",
    "LATCHED_RETRY_CAP_SECONDS",
    "LATCHED_RETRY_SECONDS",
    "LATCH_AFTER_CONSECUTIVE_FAILURES",
    "RETRY_COOLDOWN_SECONDS",
    "ResidencyRefused",
    "breaker_snapshot",
    "breaker_snapshots",
    "note_failure",
    "note_success",
    "reset_breakers_for_tests",
    "should_attempt",
]
