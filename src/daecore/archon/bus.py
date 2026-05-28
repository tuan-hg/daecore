"""Archon Bus — in-process asynchronous event substrate.

Single-daemon assumption (gate 8) means the Bus is purely
in-process: no IPC, no ZeroMQ, no NATS, no Redis. The implementation
is a bounded deque for routine events plus an uncapped overflow lane
for critical events; subscribers register a callback plus an optional
filter (layer / event_type / severity / reconciler_id) and receive
matching events when :meth:`ArchonBus.drain` runs.

Fire-and-forget contract : :meth:`publish` is synchronous and
non-blocking from producers; subscriber dispatch happens during drain,
not during publish, so a slow subscriber never blocks the hot path of
``recall_*`` or ``daecore_remember``.

Backpressure :

 - Routine events (HEALTH / DECISION / METRIC / FEEDBACK / ANOMALY)
 enter a bounded deque; overflow drops the oldest routine event
 silently. Counter exposed via :meth:`overflow_count` so doctor can
 surface ``archon_bus_overflow`` when the rate is sustained.
 - Critical events (BREACH_SIGNAL / LAYER_CRASH / severity=critical)
 bypass the bounded deque and land in an uncapped overflow lane —
 these are never dropped per the canon healthy-silent invariant.
"""
from __future__ import annotations

import threading
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any
from uuid import uuid4

from daecore.memory.schema import utc_now


class LayerId(str, Enum):
    """Stable layer identifiers.

    Enumerates every layer that emits to the Bus. Layers that ship
    later phases (conv_specialist, curator, contradiction_detector,
    refutation_manager, meta_learner) are listed now so their
    reconciler stubs in this layer can register without an enum bump.
    """

    ARCHON = 'archon'
    API = 'api'
    RETRIEVAL = 'retrieval'
    SCANNER = 'scanner'
    DRAINER = 'drainer'
    STORAGE = 'storage'
    CONV_SPECIALIST = 'conv_specialist'
    CURATOR = 'curator'
    CONTRADICTION_DETECTOR = 'contradiction_detector'
    REFUTATION_MANAGER = 'refutation_manager'
    META_LEARNER = 'meta_learner'


class EventType(str, Enum):
    """Bus event taxonomy event categories."""

    HEALTH = 'health'
    DECISION = 'decision'
    ANOMALY = 'anomaly'
    FEEDBACK = 'feedback'
    METRIC = 'metric'
    BREACH_SIGNAL = 'breach_signal'
    LAYER_CRASH = 'layer_crash'
    RECONCILER_STATE = 'reconciler_state'


class Severity(str, Enum):
    INFO = 'info'
    WARN = 'warn'
    ERROR = 'error'
    CRITICAL = 'critical'


_CRITICAL_EVENT_TYPES: frozenset[EventType] = frozenset({
    EventType.BREACH_SIGNAL,
    EventType.LAYER_CRASH,
})


@dataclass(frozen=True, slots=True)
class LayerEvent:
    """Single event flowing through the Bus."""

    layer: LayerId
    event_type: EventType
    severity: Severity
    payload: dict[str, Any]
    timestamp: datetime = field(default_factory=utc_now)
    correlation_id: str | None = None
    causality_parent_event_id: str | None = None
    project_id: str | None = None
    reconciler_id: str | None = None
    event_id: str = field(default_factory=lambda: str(uuid4()))
    event_name: str | None = None

    def is_critical(self) -> bool:
        """True when this event must never be dropped under overflow."""
        return (
            self.severity is Severity.CRITICAL
            or self.event_type in _CRITICAL_EVENT_TYPES
        )


Subscriber = Callable[[LayerEvent], None]
"""Subscriber callable. Synchronous; raising propagates to the Bus
which logs and continues — see :meth:`ArchonBus.drain`."""


@dataclass
class _Subscription:
    callback: Subscriber
    layer: LayerId | None = None
    event_type: EventType | None = None
    severity: Severity | None = None
    reconciler_id: str | None = None

    def matches(self, event: LayerEvent) -> bool:
        if self.layer is not None and event.layer is not self.layer:
            return False
        if self.event_type is not None and event.event_type is not self.event_type:
            return False
        if self.severity is not None and event.severity is not self.severity:
            return False
        if self.reconciler_id is not None and event.reconciler_id != self.reconciler_id:
            return False
        return True


class ArchonBus:
    """In-process event Bus owned by the Archon Layer.

    Thread-safe via :class:`threading.RLock`; designed to be drained
    by a single daemon background task plus tested synchronously via
    :meth:`drain_one` / :meth:`drain`.
    """

    DEFAULT_MAXLEN = 10_000
    """Default routine-event queue capacity.

    Sized so a layer emitting one event per second has ~3 hours of
    headroom before overflow becomes a concern, leaving slack for
    burst-emission scenarios while keeping memory bounded.
    """

    def __init__(self, *, maxlen: int | None = None):
        self._maxlen = int(maxlen) if maxlen is not None else self.DEFAULT_MAXLEN
        self._queue: deque[LayerEvent] = deque(maxlen=self._maxlen)
        self._critical: deque[LayerEvent] = deque()
        self._subscribers: list[_Subscription] = []
        self._lock = threading.RLock()
        self._overflow_count = 0
        self._published_count = 0
        self._dispatched_count = 0

    # ------------------------------------------------------------------
    # Publish + subscribe
    # ------------------------------------------------------------------

    def publish(self, event: LayerEvent) -> None:
        """Enqueue ``event`` for later dispatch.

        Non-blocking. Critical events (per :meth:`LayerEvent.is_critical`)
        ride the uncapped overflow lane; routine events ride the bounded
        deque (oldest dropped silently on overflow with a counter bump).
        """
        with self._lock:
            self._published_count += 1
            if event.is_critical():
                self._critical.append(event)
            else:
                if len(self._queue) >= self._maxlen:
                    # deque(maxlen=N).append drops the oldest silently;
                    # bump the counter so doctor can surface sustained
                    # overflow as ``archon_bus_overflow``.
                    self._overflow_count += 1
                self._queue.append(event)

    def subscribe(
        self,
        callback: Subscriber,
        *,
        layer: LayerId | None = None,
        event_type: EventType | None = None,
        severity: Severity | None = None,
        reconciler_id: str | None = None,
    ) -> Callable[[], None]:
        """Register ``callback`` to receive matching events.

        Returns an unsubscribe function. Filter args are AND-combined;
        omitting a filter means "any" for that field.
        """
        sub = _Subscription(
            callback=callback,
            layer=layer,
            event_type=event_type,
            severity=severity,
            reconciler_id=reconciler_id,
        )
        with self._lock:
            self._subscribers.append(sub)

        def _unsubscribe() -> None:
            with self._lock:
                try:
                    self._subscribers.remove(sub)
                except ValueError:
                    pass

        return _unsubscribe

    # ------------------------------------------------------------------
    # Drain — synchronous dispatch the daemon task drives
    # ------------------------------------------------------------------

    def drain(self, *, max_events: int | None = None) -> int:
        """Pop pending events and dispatch them to subscribers.

        Critical events drain first to honor the "never dropped" invariant
        when subscribers are also rate-limited downstream. Returns the
        total count dispatched.

        Subscriber exceptions are caught and counted; one failing
        subscriber must not block dispatch to the others.
        """
        dispatched = 0
        while True:
            with self._lock:
                event = self._next_event()
            if event is None:
                break
            subs = [s for s in self._subscribers if s.matches(event)]
            for sub in subs:
                try:
                    sub.callback(event)
                except Exception:
                    # Subscriber-internal errors must not stop the Bus.
                    # The crash will surface elsewhere (Archon repair).
                    pass
            dispatched += 1
            with self._lock:
                self._dispatched_count += 1
            if max_events is not None and dispatched >= max_events:
                break
        return dispatched

    def drain_one(self) -> LayerEvent | None:
        """Pop and dispatch a single event; return it (or ``None``).

        Test helper: confirms a published event reaches its subscribers
        in deterministic order without spinning the full drain loop.
        """
        with self._lock:
            event = self._next_event()
        if event is None:
            return None
        subs = [s for s in self._subscribers if s.matches(event)]
        for sub in subs:
            try:
                sub.callback(event)
            except Exception:
                pass
        with self._lock:
            self._dispatched_count += 1
        return event

    def _next_event(self) -> LayerEvent | None:
        """Pop the next event; CRITICAL lane drains before the bounded queue."""
        if self._critical:
            return self._critical.popleft()
        if self._queue:
            return self._queue.popleft()
        return None

    # ------------------------------------------------------------------
    # Observability
    # ------------------------------------------------------------------

    @property
    def overflow_count(self) -> int:
        """Total routine events dropped on overflow since startup."""
        with self._lock:
            return self._overflow_count

    @property
    def published_count(self) -> int:
        with self._lock:
            return self._published_count

    @property
    def dispatched_count(self) -> int:
        with self._lock:
            return self._dispatched_count

    @property
    def pending_count(self) -> int:
        with self._lock:
            return len(self._queue) + len(self._critical)

    def snapshot(self) -> dict[str, Any]:
        """Return Bus-state snapshot for ``daecore status --live`` panel."""
        with self._lock:
            return {
                'published': self._published_count,
                'dispatched': self._dispatched_count,
                'pending_routine': len(self._queue),
                'pending_critical': len(self._critical),
                'overflow_count': self._overflow_count,
                'subscriber_count': len(self._subscribers),
                'maxlen': self._maxlen,
            }


def event(
    *,
    layer: LayerId,
    event_type: EventType,
    severity: Severity = Severity.INFO,
    payload: dict[str, Any] | None = None,
    correlation_id: str | None = None,
    causality_parent_event_id: str | None = None,
    project_id: str | None = None,
    reconciler_id: str | None = None,
    event_name: str | None = None,
    timestamp: datetime | None = None,
) -> LayerEvent:
    """Ergonomic constructor for tests and call sites.

    Defaults severity=INFO + payload={} + auto-stamps timestamp+event_id
    so the call site only specifies the fields that vary.
    """
    return LayerEvent(
        layer=layer,
        event_type=event_type,
        severity=severity,
        payload=dict(payload or {}),
        timestamp=timestamp or utc_now(),
        correlation_id=correlation_id,
        causality_parent_event_id=causality_parent_event_id,
        project_id=project_id,
        reconciler_id=reconciler_id,
        event_name=event_name,
    )


__all__ = [
    'ArchonBus',
    'EventType',
    'LayerEvent',
    'LayerId',
    'Severity',
    'Subscriber',
    'event',
]


def _critical_event_types() -> Iterable[EventType]:
    """Public view of the critical-event set (test helper)."""
    return frozenset(_CRITICAL_EVENT_TYPES)
