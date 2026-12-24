"""Host detection — probe each supported host's user configuration root.

The detector never prompts and never writes; it inspects the filesystem so
the planner can decide which hosts to default-enable. All supported
integration is user-scoped, so detection is a set of user-home probes owned
by the host inventory — there is no project-tree walk.
"""
from __future__ import annotations

from dataclasses import dataclass

from daecore import exception_text

from .hosts import HOST_INTEGRATIONS


@dataclass(frozen=True)
class HostSignal:
    """One host's detection result. `detected` selects the agent by default; `failure` says why its settings could
    not be read."""

    host: str
    detected: bool
    failure: str | None = None

    @property
    def note(self) -> str:
        """The one line beside the agent in setup's wizard."""
        if self.failure is not None:
            return f'Settings could not be read: {self.failure}'
        return 'Settings found' if self.detected else 'No settings found'


def detect_all() -> dict[str, HostSignal]:
    """Run every host probe and return a dict keyed by host id."""
    signals: dict[str, HostSignal] = {}
    for integration in HOST_INTEGRATIONS:
        try:
            signal = HostSignal(integration.key, integration.detect())
        except OSError as exc:
            signal = HostSignal(integration.key, False, exception_text.reason(exc))
        signals[integration.key] = signal
    return signals
