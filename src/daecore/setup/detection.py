"""Host detection — probe each supported host's user configuration root.

The detector never prompts and never writes; it inspects the filesystem so
the planner can decide which hosts to default-enable. All supported
integration is user-scoped, so detection is a set of user-home probes owned
by the host inventory — there is no project-tree walk.
"""
from __future__ import annotations

from dataclasses import dataclass

from .hosts import HOST_INTEGRATIONS


@dataclass(frozen=True)
class HostSignal:
    """One host's detection result.

    `detected` is the boolean default-enable signal. `note` is surfaced in
    the interactive picker to explain why a host is on or off.
    """

    host: str
    detected: bool
    note: str


def detect_all() -> dict[str, HostSignal]:
    """Run every host probe and return a dict keyed by host id."""
    signals: dict[str, HostSignal] = {}
    for integration in HOST_INTEGRATIONS:
        try:
            detected, note = integration.detect()
        except OSError as exc:
            detected, note = False, f'detection failed: {exc}'
        signals[integration.key] = HostSignal(
            host=integration.key, detected=detected, note=note,
        )
    return signals
