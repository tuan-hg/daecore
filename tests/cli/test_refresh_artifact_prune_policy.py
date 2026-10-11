"""Refresh artifact hygiene obeys normal policy and the emergency override."""
from __future__ import annotations

from types import SimpleNamespace

from daecore.cli.commands.retrieval.refresh import _artifact_hygiene_enabled


def _config(enabled: bool):
    return SimpleNamespace(
        maintenance=SimpleNamespace(artifact_prune_enabled=enabled),
    )


def test_authority_can_disable_refresh_artifact_hygiene(monkeypatch) -> None:
    monkeypatch.delenv("DAECORE_ARTIFACT_PRUNE_DISABLED", raising=False)
    assert _artifact_hygiene_enabled(_config(False)) is False


def test_emergency_override_can_disable_enabled_policy(monkeypatch) -> None:
    monkeypatch.setenv("DAECORE_ARTIFACT_PRUNE_DISABLED", "1")
    assert _artifact_hygiene_enabled(_config(True)) is False


def test_hygiene_runs_only_when_both_controls_allow_it(monkeypatch) -> None:
    monkeypatch.delenv("DAECORE_ARTIFACT_PRUNE_DISABLED", raising=False)
    assert _artifact_hygiene_enabled(_config(True)) is True
