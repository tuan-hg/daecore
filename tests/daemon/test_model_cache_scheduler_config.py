"""Configuration authority for automatic model-cache collection."""
from __future__ import annotations

from types import SimpleNamespace

from daecore.cli.daemon_commands.services import _start_scheduler


def test_configuration_can_disable_automatic_artifact_collection(
    monkeypatch, tmp_path,
) -> None:
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    monkeypatch.setenv("DAECORE_UPDATE_CHECK", "0")
    monkeypatch.delenv("DAECORE_ARTIFACT_PRUNE_DISABLED", raising=False)
    config = SimpleNamespace(
        maintenance=SimpleNamespace(
            synthesis_enabled=False,
            artifact_prune_enabled=False,
            interval_sec=86400,
        )
    )

    assert _start_scheduler(config=config) is None
    assert not (tmp_path / "scheduler_state.json").exists()
