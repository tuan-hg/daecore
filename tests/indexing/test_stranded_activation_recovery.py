"""A scoped refresh repairs an activated index whose first generation pointer was never written."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.config import load_config
from daecore.retrieval import rebuild
from daecore.retrieval.build import workspace_build
from daecore.storage.index import pointer


def _stranded_config(tmp_path):
    """A home whose activation marker is durable but whose pointer never was."""
    config = replace(
        load_config(repo_root=tmp_path),
        index_path=tmp_path / 'index.db',
    )
    base = Path(config.index_path)
    pointer.generation_activation_marker(base).write_text(
        json.dumps({'schema': pointer._ACTIVATION_MARKER_SCHEMA, 'activated_at': 0.0}),
        encoding='utf-8',
    )
    with pytest.raises(pointer.GenerationActivationError):
        pointer.resolve_index_path(base)  # the state under test is really stranded
    return config


def test_workspace_refresh_projection_reports_global_instead_of_raising(tmp_path):
    config = _stranded_config(tmp_path)
    entries = [
        SimpleNamespace(workspace_id='ws-a', root_path=str(tmp_path), disabled=False),
    ]
    registry = SimpleNamespace(
        workspaces=entries, enabled_workspaces=lambda: entries,
    )

    assert workspace_build.workspace_refresh_requires_global(
        config, registry, 'ws-a',
    ) is True


def test_workspace_build_falls_back_to_the_global_rebuild_that_heals(
    tmp_path, isolated_daecore_home, index_and_store_write_authority, model_free_release,
):
    from contextlib import closing

    from daecore.storage.index import connections
    from daecore.workspace.registry import WorkspaceEntry, load_registry, register_workspace
    from tests._authority_fixtures import docs_source_stanza, sync_authority_with_registry

    for workspace_id in ('ws-a', 'ws-b'):
        root = tmp_path / workspace_id
        (root / 'docs').mkdir(parents=True)
        (root / 'docs' / 'guide.md').write_text(f'# Guide for {workspace_id}\n\nRepair keeps this passage.')
        register_workspace(WorkspaceEntry(workspace_id, workspace_id, str(root)))
    sync_authority_with_registry({key: docs_source_stanza(key) for key in ('ws-a', 'ws-b')})
    config = _stranded_config(tmp_path)

    result = rebuild.build_workspace_index(config, load_registry(), 'ws-a')

    assert not result.get('publication_incomplete')
    assert pointer.resolve_index_path(config.index_path).is_file()
    with closing(connections.open_db_readonly(config.index_path, allow_wal=True)) as conn:
        assert {row[0] for row in conn.execute('SELECT workspace_id FROM chunks WHERE memory_id IS NULL')} == {
            'ws-a', 'ws-b',
        }
