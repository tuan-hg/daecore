"""Overall budget for daemon auto-spawn attempts."""
from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class SpawnBudget:
    """Track an overall launcher-spawn deadline across retry attempts."""

    total_seconds: float = 30.0
    started_at: float = field(default_factory=lambda: time.monotonic())

    @property
    def exceeded(self) -> bool:
        return self.remaining() <= 0.0

    def elapsed(self) -> float:
        return max(0.0, time.monotonic() - self.started_at)

    def remaining(self) -> float:
        return max(0.0, float(self.total_seconds) - self.elapsed())

    def cap_timeout(self, requested_seconds: float) -> float:
        """Return the lower of the per-attempt timeout and remaining budget."""
        return max(0.0, min(float(requested_seconds), self.remaining()))


def budget_exceeded_message(host: str, port: int) -> str:
    return (
        "LAUNCHER_SPAWN_BUDGET_EXCEEDED: Daecore daemon did not become "
        f"healthy at {host}:{port} within the overall launcher spawn budget. "
        "action_hint: pair daemon-kill with /mcp reconnect, then retry the MCP client."
    )


__all__ = ["SpawnBudget", "budget_exceeded_message"]
