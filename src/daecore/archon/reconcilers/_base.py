"""Reconciler protocol + framework.

Shared reconciler contract every reconciler honors. Reconcilers are
Kubernetes-controller-pattern observers: each observes current state,
compares against desired, and emits a typed :class:`ReconcilerEvaluation`.
The registry coordinates dispatch by cadence (event-driven / periodic /
hybrid) and forwards every emission as a Bus event.

State enum + emission discipline:
  - Every evaluate() MUST return a state (silence violates the
    promotion-gate completeness invariant).
  - Seven states: ``IN_SYNC`` / ``DRIFT_DETECTED`` / ``REPAIR_STARTED`` /
    ``REPAIR_SUCCEEDED`` / ``REPAIR_BLOCKED_EXTERNAL`` / ``BREACH_SIGNAL`` /
    ``NOT_OBSERVING``.
  - ``NOT_OBSERVING`` means a registered/expected reconciler has no
    trustworthy observation supplier or current evidence. It never means drift
    was observed or repair was attempted, and it must never be reported as
    ``IN_SYNC``.
  - Only ``BREACH_SIGNAL`` and ``REPAIR_BLOCKED_EXTERNAL`` surface in doctor by
    default; operational states route to ``daecore reports inspect
    reconcilers``. ``NOT_OBSERVING`` surfaces in doctor through a separate
    applicability predicate (applicable or unknown → loud; positive typed
    inapplicability → skipped), not through the doctor-visible-state set.
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any, Protocol
from uuid import uuid4

from daecore.archon.bus import (
    ArchonBus,
    EventType,
    LayerEvent,
    LayerId,
    Severity,
)
from daecore.time_utils import utc_now

logger = logging.getLogger(__name__)


class ReconcilerState(str, Enum):
    """Per-evaluation state."""

    IN_SYNC = 'IN_SYNC'
    DRIFT_DETECTED = 'DRIFT_DETECTED'
    REPAIR_STARTED = 'REPAIR_STARTED'
    REPAIR_SUCCEEDED = 'REPAIR_SUCCEEDED'
    REPAIR_BLOCKED_EXTERNAL = 'REPAIR_BLOCKED_EXTERNAL'
    BREACH_SIGNAL = 'BREACH_SIGNAL'
    NOT_OBSERVING = 'NOT_OBSERVING'


class ReconcilerCadence(str, Enum):
    """When the registry should dispatch evaluate()."""

    EVENT_DRIVEN = 'event_driven'
    PERIODIC = 'periodic'
    HYBRID = 'hybrid'


_DOCTOR_VISIBLE_STATES: frozenset[ReconcilerState] = frozenset({
    ReconcilerState.BREACH_SIGNAL,
    ReconcilerState.REPAIR_BLOCKED_EXTERNAL,
})


@dataclass(frozen=True, slots=True)
class ReconcilerEvaluation:
    """Single reconciler-evaluation cycle output.

    Audit-logged to ``archon.jsonl`` (via the Bus subscription wired in
    :func:`subscribe_reconciler_audit`). Tests assert the state +
    drift_evidence shape.
    """

    state: ReconcilerState
    reconciler_id: str
    catalog_categories: tuple[str, ...]
    timestamp: datetime
    correlation_id: str
    drift_evidence: dict[str, Any] | None = None
    detail: str | None = None
    project_id: str | None = None

    def is_doctor_visible(self) -> bool:
        """True when this state should surface in ``daecore doctor``."""
        return self.state in _DOCTOR_VISIBLE_STATES

    def to_payload(self) -> dict[str, Any]:
        return {
            'state': self.state.value,
            'reconciler_id': self.reconciler_id,
            'catalog_categories': list(self.catalog_categories),
            'timestamp': self.timestamp.isoformat().replace('+00:00', 'Z'),
            'correlation_id': self.correlation_id,
            'drift_evidence': dict(self.drift_evidence) if self.drift_evidence else None,
            'detail': self.detail,
            'project_id': self.project_id,
        }


class Reconciler(Protocol):
    """The shared reconciler interface.

    Concrete reconcilers (DoctorSignal, ChainIntegrity, Encryption, etc.)
    implement this protocol. Stubs whose full implementation is deferred
    still implement the protocol — they just always emit ``IN_SYNC``.
    """

    reconciler_id: str
    catalog_categories: tuple[str, ...]
    cadence: ReconcilerCadence
    # Bus events route by event_type/layer, not by free-form name, so the
    # event-name → reconciler trigger lives on the registry (dispatch_event).
    # An EVENT_DRIVEN/HYBRID reconciler names the event it reacts to here;
    # PERIODIC reconcilers leave it None and fire only on the sweep.
    subscribed_event: str | None

    def evaluate(self) -> ReconcilerEvaluation: ...


class ReconcilerBase:
    """Convenience base for concrete reconcilers + stubs.

    Holds id + catalog_categories + cadence; subclass implements
    :meth:`evaluate`. Convenience methods help build the
    :class:`ReconcilerEvaluation` without recomputing the boilerplate
    fields.
    """

    reconciler_id: str = ''
    catalog_categories: tuple[str, ...] = ()
    cadence: ReconcilerCadence = ReconcilerCadence.PERIODIC
    subscribed_event: str | None = None

    def evaluate(self) -> ReconcilerEvaluation:  # pragma: no cover — abstract
        raise NotImplementedError

    def _evaluation(
        self,
        state: ReconcilerState,
        *,
        drift_evidence: dict[str, Any] | None = None,
        detail: str | None = None,
        project_id: str | None = None,
        correlation_id: str | None = None,
        timestamp: datetime | None = None,
    ) -> ReconcilerEvaluation:
        return ReconcilerEvaluation(
            state=state,
            reconciler_id=self.reconciler_id,
            catalog_categories=tuple(self.catalog_categories),
            timestamp=timestamp or utc_now(),
            correlation_id=correlation_id or str(uuid4()),
            drift_evidence=drift_evidence,
            detail=detail,
            project_id=project_id,
        )


class ReconcilerRegistry:
    """Coordinates reconciler registration + per-cadence dispatch.

    The daemon's main task spawns periodic dispatch loops; tests drive
    :meth:`evaluate_all` synchronously to verify state-emission
    completeness. Every evaluation produces a :class:`LayerEvent` of
    type ``RECONCILER_STATE`` published on the Bus.
    """

    def __init__(self, bus: ArchonBus | None = None):
        self._registry: dict[str, Reconciler] = {}
        self._bus = bus
        self._evaluations: list[ReconcilerEvaluation] = []

    def register(self, reconciler: Reconciler) -> None:
        if not reconciler.reconciler_id:
            raise ValueError('reconciler must carry a non-empty reconciler_id')
        if reconciler.reconciler_id in self._registry:
            raise ValueError(
                f'reconciler_id {reconciler.reconciler_id!r} already registered'
            )
        self._registry[reconciler.reconciler_id] = reconciler

    def get(self, reconciler_id: str) -> Reconciler:
        return self._registry[reconciler_id]

    def all(self) -> list[Reconciler]:
        return list(self._registry.values())

    def reconciler_ids(self) -> list[str]:
        return list(self._registry.keys())

    def evaluate_one(self, reconciler_id: str) -> ReconcilerEvaluation:
        """Dispatch one reconciler's evaluate() + publish the resulting event."""
        reconciler = self._registry[reconciler_id]
        try:
            evaluation = reconciler.evaluate()
        except Exception as exc:
            # Capture the crash and emit a REPAIR_STARTED state so the
            # operator sees a reconciler-level escalation; the broader
            # RepairOrchestrator handles process-level respawn.
            logger.exception(
                'reconciler %s raised in evaluate(); recording as crash',
                reconciler_id,
            )
            evaluation = ReconcilerEvaluation(
                state=ReconcilerState.REPAIR_STARTED,
                reconciler_id=reconciler_id,
                catalog_categories=tuple(getattr(reconciler, 'catalog_categories', ())),
                timestamp=utc_now(),
                correlation_id=str(uuid4()),
                detail=f'evaluate() raised {type(exc).__name__}: {exc}',
            )
        self._evaluations.append(evaluation)
        self._publish(evaluation)
        return evaluation

    def evaluate_all(self) -> list[ReconcilerEvaluation]:
        """Dispatch every registered reconciler once.

        Used by tests + the periodic daemon task. Returns the
        ReconcilerEvaluation list in registration order.
        """
        return [self.evaluate_one(rid) for rid in self.reconciler_ids()]

    def dispatch_event(self, event_name: str) -> list[ReconcilerEvaluation]:
        """Evaluate every reconciler subscribed to ``event_name`` (registration
        order). The event-name dispatch path for EVENT_DRIVEN/HYBRID
        reconcilers — the Bus filters by event_type/layer, not by free-form
        name, so this registry method is where a named host/engine event
        (e.g. ``salience.fired``) triggers the reconcilers that named it.
        PERIODIC reconcilers (no ``subscribed_event``) are never touched here,
        so an event can't double-evaluate the sweep-only set."""
        return [
            self.evaluate_one(rid)
            for rid, reconciler in self._registry.items()
            if getattr(reconciler, 'subscribed_event', None) == event_name
        ]

    def recent_evaluations(self, *, limit: int | None = None) -> list[ReconcilerEvaluation]:
        if limit is None:
            return list(self._evaluations)
        return list(self._evaluations[-limit:])

    def _publish(self, evaluation: ReconcilerEvaluation) -> None:
        if self._bus is None:
            return
        severity = (
            Severity.CRITICAL if evaluation.state is ReconcilerState.BREACH_SIGNAL
            else Severity.WARN if evaluation.state is ReconcilerState.DRIFT_DETECTED
            # NOT_OBSERVING is an advisory absence-of-observation, never a drift:
            # it rides INFO on the Bus; doctor applies the loud/skip mapping.
            else Severity.INFO
        )
        evt = LayerEvent(
            layer=LayerId.ARCHON,
            event_type=EventType.RECONCILER_STATE,
            severity=severity,
            payload=evaluation.to_payload(),
            timestamp=evaluation.timestamp,
            correlation_id=evaluation.correlation_id,
            project_id=evaluation.project_id,
            reconciler_id=evaluation.reconciler_id,
            event_name=f'archon.reconciler.{evaluation.state.value.lower()}',
        )
        self._bus.publish(evt)


# Public alias used by composition code.
DriftEvent = ReconcilerEvaluation


def subscribe_reconciler_audit(
    bus: ArchonBus,
    sink: Callable[[ReconcilerEvaluation], None],
) -> Callable[[], None]:
    """Subscribe ``sink`` to every RECONCILER_STATE event on the Bus."""

    def _on_event(evt: LayerEvent) -> None:
        payload = evt.payload or {}
        if 'state' not in payload or 'reconciler_id' not in payload:
            return
        try:
            state = ReconcilerState(payload['state'])
        except ValueError:
            return
        timestamp_str = payload.get('timestamp', '')
        from datetime import UTC
        from datetime import datetime as _dt
        try:
            ts = _dt.fromisoformat(timestamp_str.replace('Z', '+00:00'))
        except ValueError:
            ts = evt.timestamp
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=UTC)
        evaluation = ReconcilerEvaluation(
            state=state,
            reconciler_id=payload['reconciler_id'],
            catalog_categories=tuple(payload.get('catalog_categories') or ()),
            timestamp=ts,
            correlation_id=payload.get('correlation_id') or '',
            drift_evidence=payload.get('drift_evidence'),
            detail=payload.get('detail'),
            project_id=payload.get('project_id'),
        )
        sink(evaluation)

    return bus.subscribe(_on_event, event_type=EventType.RECONCILER_STATE)


__all__ = [
    'DriftEvent',
    'Reconciler',
    'ReconcilerBase',
    'ReconcilerCadence',
    'ReconcilerEvaluation',
    'ReconcilerRegistry',
    'ReconcilerState',
    'subscribe_reconciler_audit',
]
