"""Best-effort lifecycle events for installation maintenance."""

from __future__ import annotations

from typing import Any


def emit_maintenance_event(kind: str, level: str = "info", **fields: Any) -> None:
    try:
        from daecore.observability.event_log import append_daemon_event

        append_daemon_event(kind, level, **fields)
    except Exception:  # noqa: BLE001 - maintenance events are best-effort telemetry
        pass


__all__ = ["emit_maintenance_event"]
