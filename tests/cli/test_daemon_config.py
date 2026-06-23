"""Daemon config resolution: the daemon serves daecore's OWN global config +
index + index-matched embedder, ignoring the workspace-launch env, and the
singleton identity normalizes to the global registry in global mode.
"""
from __future__ import annotations

import pytest

from daecore import storage
from daecore.cli.common import _load_daemon_config, _read_index_embedder
from daecore.cli.daemon_commands import _effective_config_identity
from daecore.config import load_config
from daecore.paths import home
from daecore.workspace.registry import WorkspaceEntry, register_workspace


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "daecore-home"))
    (tmp_path / "daecore-home").mkdir()
    return tmp_path


def _make_registry():
    register_workspace(WorkspaceEntry(
        workspace_id="ws-a", display_name="repo-a", root_path="C:/p/repo-a",
    ))


def _seed_index_embedder(model: str) -> None:
    idx = home() / "index.db"
    conn = storage.open_db(str(idx))
    try:
        storage.set_meta(conn, "embedder_model", model)
        conn.commit()
    finally:
        conn.close()


class TestReadIndexEmbedder:
    def test_missing_index_returns_none(self, tmp_path):
        assert _read_index_embedder(tmp_path / "nope.db") is None

    def test_reads_stamped_embedder(self):
        _seed_index_embedder("gte-custom")
        assert _read_index_embedder(home() / "index.db") == "gte-custom"

    def test_index_without_meta_returns_none(self):
        idx = home() / "index.db"
        storage.open_db(str(idx)).close()  # create the db, no meta stamp
        assert _read_index_embedder(idx) is None


class TestLoadDaemonConfig:
    def test_no_registry_uses_global_index(self, tmp_path, monkeypatch):
        # No absorbed workspaces (empty registry) -> daemon config still uses
        # the global ~/.daecore/index.db; is_global is always True.
        monkeypatch.chdir(tmp_path)  # empty cwd -> package default
        daemon = _load_daemon_config()
        plain = load_config()
        assert daemon.index_path == plain.index_path
        assert daemon.embedder_model == plain.embedder_model
        assert daemon.is_global is True

    def test_global_ignores_workspace_env_and_uses_global_index(self, tmp_path, monkeypatch):
        _make_registry()
        # A workspace-launch env that points elsewhere must be IGNORED in global mode.
        monkeypatch.setenv("DAECORE_CONFIG", str(tmp_path / "ws" / "daecore.toml"))
        monkeypatch.setenv("DAECORE_INDEX", str(tmp_path / "ws" / ".daecore" / "index.db"))
        cfg = _load_daemon_config()
        assert cfg.is_global is True
        assert cfg.index_path == home() / "index.db"  # NOT the DAECORE_INDEX path
        # The launch env is restored after the load (pidfile/singleton still read it).
        import os
        assert os.environ["DAECORE_CONFIG"] == str(tmp_path / "ws" / "daecore.toml")
        assert os.environ["DAECORE_INDEX"] == str(tmp_path / "ws" / ".daecore" / "index.db")

    def test_global_pins_embedder_to_index_meta(self, tmp_path, monkeypatch):
        _make_registry()
        _seed_index_embedder("index-built-model")
        cfg = _load_daemon_config()
        assert cfg.embedder_model == "index-built-model"

    def test_global_empty_index_keeps_default_embedder(self, tmp_path):
        _make_registry()  # no index.db on disk -> no pin, no crash
        cfg = _load_daemon_config()
        assert cfg.embedder_model  # a real default, never None


class TestGetConfigComposition:
    def test_get_config_serves_daemon_config_in_global_mode(self, tmp_path, monkeypatch):
        # The SERVER's _get_config (which backs _INSTRUCTIONS + recall-tool
        # registration AND the searcher) must resolve daecore's OWN global config
        # in global mode, not the launching workspace — the seam the unit tests on
        # _load_daemon_config alone don't exercise.
        _make_registry()
        monkeypatch.setenv("DAECORE_CONFIG", str(tmp_path / "ws" / "daecore.toml"))
        from daecore.server import _state, lifecycle

        monkeypatch.setattr(_state, "_config", None, raising=False)
        try:
            cfg = lifecycle._get_config()
            assert cfg.is_global is True
            assert cfg.index_path == home() / "index.db"
        finally:
            _state._config = None  # don't leak the seeded singleton into other tests


class TestEffectiveConfigIdentity:
    def test_global_mode_is_registry_path_ignoring_env(self, tmp_path, monkeypatch):
        _make_registry()
        monkeypatch.setenv("DAECORE_CONFIG", str(tmp_path / "ws" / "daecore.toml"))
        # Both the daemon and launcher compute THIS, so they agree -> singleton reuse.
        assert _effective_config_identity() == str(home() / "config.toml")

    def test_single_repo_is_daecore_config_env(self, tmp_path, monkeypatch):
        monkeypatch.setenv("DAECORE_CONFIG", str(tmp_path / "ws" / "daecore.toml"))
        assert _effective_config_identity() == str(tmp_path / "ws" / "daecore.toml")

    def test_single_repo_no_env_is_none(self, monkeypatch):
        monkeypatch.delenv("DAECORE_CONFIG", raising=False)
        assert _effective_config_identity() is None
