"""Shared bounded retry / circuit-breaker policy for accelerated sessions.

Every role that executes a model on an accelerator shares this one policy
instead of inventing caller-specific backoff constants. A failure retires
the session and opens a cooldown; repeated consecutive failures latch the
role as suspect — visible in health, Doctor, and responses — until an
explicit repair succeeds or the process restarts. The breaker never changes
profiles, rebuilds indexes, or downloads anything: it only bounds retries
and makes the degradation observable.
"""
from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass

from daecore.inference.profile.contracts import ModelRole

RETRY_COOLDOWN_SECONDS = 60.0
LATCH_AFTER_CONSECUTIVE_FAILURES = 5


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

    def payload(self) -> dict:
        return {
            "state": self.state,
            "consecutive_failures": self.consecutive_failures,
            "last_failure_reason": self.last_failure_reason,
        }


class _Breaker:
    def __init__(self, role: ModelRole):
        self.role = role
        self.consecutive_failures = 0
        self.last_failure_reason: str | None = None
        self.last_failure_at: float | None = None
        self.latched = False

    def state(self, now: float) -> str:
        if self.latched:
            return "latched"
        if (
            self.last_failure_at is not None
            and (now - self.last_failure_at) < RETRY_COOLDOWN_SECONDS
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
        print(
            f"daecore: could not persist suspect state for {role.value}: {exc}",
            file=sys.stderr,
        )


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
    """Whether a (re)initialization or retry of ``role`` is currently allowed."""
    with _lock:
        return _breaker(role).state(time.monotonic()) == "closed"


def note_failure(role: ModelRole, reason: str) -> BreakerSnapshot:
    """Record one failed session use or (re)initialization.

    The caller retires its session before calling; the breaker decides only
    when the next attempt may happen and whether the role is now suspect.
    """
    now = time.monotonic()
    with _lock:
        breaker = _breaker(role)
        breaker.consecutive_failures += 1
        breaker.last_failure_reason = reason[:500]
        breaker.last_failure_at = now
        newly_latched = (
            not breaker.latched
            and breaker.consecutive_failures >= LATCH_AFTER_CONSECUTIVE_FAILURES
        )
        if newly_latched:
            breaker.latched = True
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
    # The durable marker survives a process restart while the in-memory
    # breaker deliberately does not. A proven healthy use must therefore
    # clear the marker even when this process has no failure history yet.
    _clear_persisted_suspect(role)


def reset(role: ModelRole) -> None:
    """Explicit preparation-owner reset after a successful model probe."""
    note_success(role)


def _snapshot_locked(breaker: _Breaker, now: float) -> BreakerSnapshot:
    return BreakerSnapshot(
        role=breaker.role,
        state=breaker.state(now),
        consecutive_failures=breaker.consecutive_failures,
        last_failure_reason=breaker.last_failure_reason,
        last_failure_monotonic=breaker.last_failure_at,
    )


def snapshot(role: ModelRole) -> BreakerSnapshot:
    with _lock:
        return _snapshot_locked(_breaker(role), time.monotonic())


def snapshot_all() -> dict[str, dict]:
    """Live breaker payloads for the health snapshot, roles with history only."""
    now = time.monotonic()
    with _lock:
        return {
            role.value: _snapshot_locked(breaker, now).payload()
            for role, breaker in _breakers.items()
            if breaker.consecutive_failures or breaker.latched
        }


def reset_all_for_tests() -> None:
    with _lock:
        _breakers.clear()


__all__ = [
    "BreakerSnapshot",
    "LATCH_AFTER_CONSECUTIVE_FAILURES",
    "RETRY_COOLDOWN_SECONDS",
    "ResidencyRefused",
    "note_failure",
    "note_success",
    "reset",
    "reset_all_for_tests",
    "should_attempt",
    "snapshot",
    "snapshot_all",
]
