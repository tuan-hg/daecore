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

from daecore.inference.failures import INPUT, QUEUE, native_failure
from daecore.inference.profile import ModelRole

_REQUEST_LIMITS = frozenset({'gpu_request_deadline', 'gpu_queue_timeout', 'gpu_availability_timeout'})


@dataclass(frozen=True, slots=True)
class RoleFailure:
    code: str
    provider: str
    message: str
    at: float


@dataclass(frozen=True, slots=True)
class RoleEvidence:
    """One role's latest real outcomes; times are on this process's monotonic clock.

    ``model`` is the file its latest reported outcome ran, kept to look up that
    model's own recovery and never published.
    """

    served_by: str | None
    served_at: float | None
    failures: tuple[RoleFailure, ...]
    model: str | None = None

    def failure_on(self, provider: str) -> RoleFailure | None:
        return next((failure for failure in self.failures if failure.provider == provider), None)


class RoleHealth:
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self._lock = threading.Lock()
        self._served: dict[ModelRole, tuple[str, float]] = {}
        self._failures: dict[tuple[ModelRole, str], RoleFailure] = {}
        self._models: dict[ModelRole, str] = {}

    def succeeded(self, role: ModelRole, provider: str, *, model=None) -> None:
        """Native inference for ``role`` completed on ``provider``, running ``model`` when known."""
        with self._lock:
            self._served[role] = (provider, self.clock())
            self._failures.pop((role, provider), None)
            if model is not None:
                self._models[role] = str(model)

    def failed(self, role: ModelRole, error: BaseException, *, provider: str, model=None) -> bool:
        """Record a failure that reached ``role``'s caller; False when it is not the model's."""
        fault = native_failure(error, provider=provider, operation=role.value)
        if fault.code in _REQUEST_LIMITS or fault.fault_kind in {INPUT, QUEUE}:
            return False
        if fault.provider != 'GPU':
            provider = fault.provider
        with self._lock:
            self._failures[(role, provider)] = RoleFailure(fault.code, provider, fault.user_message, self.clock())
            if model is not None:
                self._models[role] = str(model)
        return True

    def evidence(self, role: ModelRole) -> RoleEvidence:
        with self._lock:
            served = self._served.get(role)
            failures = tuple(failure for (owner, _), failure in self._failures.items() if owner == role)
            return RoleEvidence(served[0] if served else None, served[1] if served else None, failures,
                                self._models.get(role))

    def reset_for_tests(self) -> None:
        with self._lock:
            self._served.clear()
            self._failures.clear()
            self._models.clear()


ROLE_HEALTH = RoleHealth()

__all__ = ['ROLE_HEALTH', 'RoleEvidence', 'RoleFailure', 'RoleHealth']
