"""Daemon resolution under the single installation authority."""
from __future__ import annotations

import pytest

from daecore.cli.common import _load_daemon_config
from daecore.cli.daemon_commands import _effective_config_identity
from daecore.cli.parser import build_parser
from daecore.config import load_config
from daecore.paths import home
from daecore.workspace.registry import WorkspaceEntry, register_workspace


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "daecore-home"))
    (tmp_path / "daecore-home").mkdir()
    return tmp_path


def _make_registry():
    from tests._authority_fixtures import sync_authority_with_registry

    register_workspace(WorkspaceEntry(
        workspace_id="ws-a", display_name="repo-a", root_path="C:/p/repo-a",
    ))
    sync_authority_with_registry()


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

    def test_global_uses_the_authority_index(self, tmp_path, monkeypatch):
        _make_registry()
        cfg = _load_daemon_config()
        assert cfg.is_global is True
        assert cfg.index_path == home() / "index.db"

    def test_global_empty_index_keeps_requested_embedder(self, tmp_path):
        _make_registry()
        cfg = _load_daemon_config()
        assert cfg.embedder_model  # a real default, never None

class TestGetConfigComposition:
    def test_get_config_serves_daemon_config_in_global_mode(self, tmp_path, monkeypatch):
        # The SERVER's _get_config (which backs _INSTRUCTIONS + recall-tool
        # registration AND the searcher) must resolve daecore's OWN global config
        # in global mode, not the launching workspace — the seam the unit tests on
        # _load_daemon_config alone don't exercise.
        _make_registry()
        from daecore.server import _state, lifecycle

        monkeypatch.setattr(_state, "_config", None, raising=False)
        try:
            cfg = lifecycle._get_config()
            assert cfg.is_global is True
            assert cfg.index_path == home() / "index.db"
        finally:
            _state._config = None  # don't leak the seeded singleton into other tests


class TestEffectiveConfigIdentity:
    def test_registered_installation_uses_authority_path(self):
        _make_registry()
        assert _effective_config_identity() == str(home() / "daecore.toml")

    def test_unregistered_installation_uses_same_authority_path(self):
        path = home() / 'daecore.toml'
        path.write_text('schema_version = 2\n', encoding='utf-8')
        assert _effective_config_identity() == str(path)

    def test_unprovisioned_installation_still_has_stable_home_identity(self):
        assert _effective_config_identity() == str(home() / 'daecore.toml')


@pytest.mark.parametrize('port', ['0', '65536', '-1'])
def test_serve_rejects_out_of_range_ports(port):
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(['serve', '--port', port])
    assert exc.value.code == 2


@pytest.mark.parametrize('port', ['1', '7424', '65535'])
def test_serve_accepts_publishable_ports(port):
    args = build_parser().parse_args(['serve', '--port', port])
    assert args.port == int(port)
