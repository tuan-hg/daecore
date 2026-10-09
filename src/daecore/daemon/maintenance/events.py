"""Best-effort lifecycle events for installation maintenance."""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Any


def emit_maintenance_event(kind: str, level: str = "info", **fields: Any) -> None:
    try:
        from daecore.observability.event_log import append_daemon_event

        append_daemon_event(kind, level, **fields)
    except Exception:  # noqa: BLE001 - maintenance events are best-effort telemetry
        pass


@contextmanager
def measure_update_phases(phase: str, *, update_id: str | None = None):
    """Time consecutive phases without assigning their durable outcomes.

    The update receipt and maintenance manifest remain authoritative. Each
    completed interval, including one interrupted by an error, is only a
    content-free observation in the existing daemon event stream.
    """
    started = time.perf_counter()

    def advance(next_phase: str | None) -> None:
        nonlocal phase, started
        now = time.perf_counter()
        if phase is not None:
            emit_maintenance_event(
                'update.phase_duration', phase=phase,
                duration_ms=max(0.0, (now - started) * 1000),
                **({'update_id': update_id} if update_id is not None else {}),
            )
        phase, started = next_phase, now

    try:
        yield advance
    finally:
        advance(None)


__all__ = ["emit_maintenance_event", "measure_update_phases"]
