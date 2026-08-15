"""Drift-state capture must not provision a fresh home."""
from __future__ import annotations

from types import SimpleNamespace


def _fresh_config(tmp_path):
    return SimpleNamespace(index_path=tmp_path / "index.db", memory_root=None)


def test_cli_drift_capture_writes_nothing_on_fresh_home(tmp_path, monkeypatch) -> None:
    from daecore.daemon import drift_state

    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    result = drift_state.capture_cli_preamble(_fresh_config(tmp_path), environ={})
    assert result is None
    assert list(tmp_path.iterdir()) == []


def test_daemon_drift_capture_writes_nothing_on_fresh_home(tmp_path, monkeypatch) -> None:
    from daecore.daemon import drift_state

    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    result = drift_state.capture(
        _fresh_config(tmp_path),
        source="daemon",
        include_store_axis=True,
        environ={},
    )
    assert result is None
    assert list(tmp_path.iterdir()) == []
