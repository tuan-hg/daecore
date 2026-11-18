"""Live evidence of each model role in this process: real inference, not configuration.

A role's failure stands, per provider, until a real inference on that provider
succeeds. A cache hit, a session construction or another provider's success
proves nothing about it, so only role owners report outcomes: a failure where
it reaches the role's caller, a success where native work completed. Caller
deadlines, queue waits, input errors and coordination faults are not model
failures and are never recorded.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass

from daecore.inference.failures import CALLER_LIMIT_CODES, INPUT, QUEUE, native_failure
from daecore.inference.profile import ModelRole


@dataclass(frozen=True, slots=True)
class RoleFailure:
    """A failure that reached the role's caller.

    ``at`` orders outcomes on this process's monotonic clock; ``wall`` is the
    same moment in epoch seconds, for people. ``session`` is the worker
    session it ran in, as (session id, worker generation), when the fault
    carried it.
    """

    code: str
    provider: str
    message: str
    at: float
    wall: float
    session: tuple[str, int] | None = None


@dataclass(frozen=True, slots=True)
class RoleSuccess:
    """Native inference that completed, with the realization its session was built as, when known."""

    provider: str
    realization: str | None
    at: float
    wall: float
    session: tuple[str, int] | None = None


@dataclass(frozen=True, slots=True)
class RoleEvidence:
    """One role's latest real outcomes.

    ``model`` is the file its latest reported outcome ran, kept to look up that
    model's own recovery and never published.
    """

    success: RoleSuccess | None
    failures: tuple[RoleFailure, ...]
    model: str | None = None

    def failure_on(self, provider: str) -> RoleFailure | None:
        return next((failure for failure in self.failures if failure.provider == provider), None)


def session_identity(session) -> tuple[str, int] | None:
    """A worker session's (session id, worker generation), or None for any other session."""
    identity = getattr(session, 'execution_identity', None)
    if (isinstance(identity, tuple) and len(identity) == 2 and isinstance(identity[0], str)
            and isinstance(identity[1], int) and not isinstance(identity[1], bool)):
        return identity
    return None


class RoleHealth:
    def __init__(self, clock=time.monotonic, wall=time.time):
        self.clock, self.wall = clock, wall
        self._lock = threading.Lock()
        self._served: dict[ModelRole, RoleSuccess] = {}
        self._failures: dict[tuple[ModelRole, str], RoleFailure] = {}
        self._models: dict[ModelRole, str] = {}

    def succeeded(self, role: ModelRole, provider: str, *, model=None, realization: str | None = None,
                  session: tuple[str, int] | None = None) -> None:
        """Native inference for ``role`` completed on ``provider``, running ``model`` when known.

        ``realization`` is what the session was built as, None when unknown;
        ``session`` is its worker session identity.
        """
        with self._lock:
            self._served[role] = RoleSuccess(provider, realization, self.clock(), self.wall(), session)
            self._failures.pop((role, provider), None)
            if model is not None:
                self._models[role] = str(model)

    def failed(self, role: ModelRole, error: BaseException, *, provider: str, model=None) -> bool:
        """Record a failure that reached ``role``'s caller; False when it is not the model's."""
        fault = native_failure(error, provider=provider, operation=role.value)
        if fault.code in CALLER_LIMIT_CODES or fault.fault_kind in {INPUT, QUEUE}:
            return False
        if fault.provider != 'GPU':
            provider = fault.provider
        evidence = fault.evidence
        session = ((evidence.session_id, evidence.worker_generation)
                   if evidence.session_id is not None and evidence.worker_generation is not None else None)
        with self._lock:
            self._failures[(role, provider)] = RoleFailure(fault.code, provider, fault.user_message, self.clock(),
                                                           self.wall(), session)
            if model is not None:
                self._models[role] = str(model)
        return True

    def evidence(self, role: ModelRole) -> RoleEvidence:
        with self._lock:
            failures = tuple(failure for (owner, _), failure in self._failures.items() if owner == role)
            return RoleEvidence(self._served.get(role), failures, self._models.get(role))

    def reset_for_tests(self) -> None:
        with self._lock:
            self._served.clear()
            self._failures.clear()
            self._models.clear()


ROLE_HEALTH = RoleHealth()

__all__ = ['ROLE_HEALTH', 'RoleEvidence', 'RoleFailure', 'RoleHealth', 'RoleSuccess', 'session_identity']
