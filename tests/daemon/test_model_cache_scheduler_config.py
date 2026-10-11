"""Configuration authority for automatic model-cache collection."""
from __future__ import annotations

from types import SimpleNamespace

from daecore.daemon.services import start_scheduler as _start_scheduler


def test_configuration_can_disable_automatic_artifact_collection(
    monkeypatch, tmp_path,
) -> None:
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    monkeypatch.setenv("DAECORE_UPDATE_CHECK", "0")
    monkeypatch.delenv("DAECORE_ARTIFACT_PRUNE_DISABLED", raising=False)
    config = SimpleNamespace(
        maintenance=SimpleNamespace(
            artifact_prune_enabled=False,
        )
    )

    assert _start_scheduler(config=config) is None
    assert not (tmp_path / "scheduler_state.json").exists()
