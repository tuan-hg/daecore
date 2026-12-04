"""A destructive rebuild override grants no authority to refresh disabled workspaces."""
from contextlib import closing
from dataclasses import replace
from types import SimpleNamespace

import pytest

from daecore import exit_codes
from daecore.cli.commands.retrieval.refresh import cmd_refresh
from daecore.config import load_config
from daecore.retrieval.rebuild import rebuild_index
from daecore.storage.index import connections
from daecore.storage.index.pointer import read_pointer
from daecore.workspace.registry import (
    WorkspaceEntry,
    load_registry,
)
from tests._authority_fixtures import sync_authority_with_registry
from tests._helpers.workspace_registry import register_workspace, save_registry


@pytest.mark.usefixtures('isolated_daecore_home', 'index_and_store_write_authority', 'model_free_release')
def test_refresh_all_refuses_disabled_workspaces_even_with_the_loss_override(tmp_path, monkeypatch, capsys):
    root = tmp_path / 'project'
    root.mkdir()
    (root / 'guide.md').write_text('# Guide\n\nThis guide must survive disabling its workspace.\n')
    register_workspace(WorkspaceEntry('ws-guide', 'Guide', str(root)))
    sync_authority_with_registry()
    config = load_config(repo_root=root)
    rebuild_index(config, load_registry())

    def passages():
        with closing(connections.open_db(config.index_path)) as conn:
            return list(conn.execute("SELECT id FROM chunks WHERE workspace_id = 'ws-guide' ORDER BY id"))

    before, pointer = passages(), read_pointer(config.index_path)
    assert before and pointer
    registry = load_registry()
    save_registry(replace(registry, workspaces=tuple(replace(entry, disabled=True) for entry in registry.workspaces)))
    monkeypatch.setenv('DAECORE_ALLOW_EMPTY_REBUILD', '1')
    capsys.readouterr()
    assert cmd_refresh(SimpleNamespace(rebuild_global=True), config_override=config) == exit_codes.DISABLED
    assert 'every registered workspace is disabled' in capsys.readouterr().err.lower()
    assert read_pointer(config.index_path) == pointer
    assert passages() == before
