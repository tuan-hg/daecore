"""Runtime-selection inputs for managed-model cache tests."""
import sys
from types import SimpleNamespace

from daecore.daemon import runtime


def protect_runtimes(monkeypatch, current, rollback=None):
    """Select only temporary runtimes through the collector's real inputs."""
    monkeypatch.setattr(sys, "prefix", str(current))
    monkeypatch.setattr(runtime, "health", lambda: SimpleNamespace(
        current_target=current, rollback_target=rollback, rollback_error=None,
    ))
