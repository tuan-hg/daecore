"""Tests for the global-only loader behaviour after single-repo mode removal.

Verifies:
  - No registry file -> is_global=True, index_path == home()/'index.db',
    registry_signature not None, default config valid (>=1 source).
  - corrupt + legacy [[projects]] files still raise even after the None->empty change.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path, monkeypatch):
    """Redirect DAECORE_HOME to an isolated temp dir for every test.

    home() reads DAECORE_HOME live from os.environ, so monkeypatching the env
    var is sufficient — no import-level memoisation to worry about.
    """
    home_dir = tmp_path / 'daecore-home'
    home_dir.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(home_dir))
    return home_dir


class TestNoRegistryGlobalOnly:
    """With no registry file, loader must still produce a global-only config."""

    def test_is_global_true(self, tmp_path):
        from daecore.config.loader import load_config
        cfg = load_config(repo_root=tmp_path)
        assert cfg.is_global is True

    def test_index_path_is_global_home(self, tmp_path):
        from daecore.config.loader import load_config
        from daecore.paths import home
        cfg = load_config(repo_root=tmp_path)
        assert cfg.index_path.resolve() == (home() / 'index.db').resolve()

    def test_registry_signature_not_none(self, tmp_path):
        from daecore.config.loader import load_config
        cfg = load_config(repo_root=tmp_path)
        assert cfg.registry_signature is not None

    def test_fresh_home_defaults_carry_no_sources(self, tmp_path):
        # Corpus sources live in workspace stanzas of the configuration
        # authority; the packaged template declares none — only the noise
        # ignore layer rides along.
        from daecore.config.loader import load_config
        cfg = load_config(repo_root=tmp_path)
        assert cfg.sources == ()
        assert 'node_modules/' in cfg.ignore_patterns


class TestRegistryErrorsStillRaise:
    """Corrupt / legacy [[projects]] files must still raise after None->empty change."""

    def test_corrupt_toml_raises(self, tmp_path):
        from daecore.workspace.registry import load_registry, registry_path
        registry_path().write_text('not [[[ valid toml', encoding='utf-8')
        with pytest.raises(ValueError):
            load_registry()

    def test_legacy_projects_key_raises(self, tmp_path):
        from daecore.workspace.registry import load_registry, registry_path
        registry_path().write_text(
            'registry_version = 1\n\n[[projects]]\n'
            'workspace_id = "ws-x"\nroot_path = "/x"\n',
            encoding='utf-8',
        )
        with pytest.raises(ValueError, match='legacy'):
            load_registry()

    def test_missing_required_field_raises(self, tmp_path):
        from daecore.workspace.registry import load_registry, registry_path
        registry_path().write_text(
            'registry_version = 1\n\n[[workspaces]]\ndisplay_name = "x"\n',
            encoding='utf-8',
        )
        with pytest.raises(ValueError):
            load_registry()
