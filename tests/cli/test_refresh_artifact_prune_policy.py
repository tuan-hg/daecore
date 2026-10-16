"""Refresh artifact hygiene runs unless the emergency stop is set."""
from __future__ import annotations

from daecore.cli.commands.retrieval.refresh import _artifact_hygiene_enabled


def test_emergency_stop_disables_refresh_artifact_hygiene(monkeypatch) -> None:
    monkeypatch.setenv("DAECORE_ARTIFACT_PRUNE_DISABLED", "1")
    assert _artifact_hygiene_enabled() is False


def test_hygiene_runs_without_the_emergency_stop(monkeypatch) -> None:
    monkeypatch.delenv("DAECORE_ARTIFACT_PRUNE_DISABLED", raising=False)
    assert _artifact_hygiene_enabled() is True
