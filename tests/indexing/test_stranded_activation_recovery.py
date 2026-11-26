"""Rebuild entry points must survive an activated-but-pointerless home.

A first-ever generational build that crashes between publishing the
irreversible activation marker and the first pointer write leaves resolution
failing closed (``GenerationActivationError``) — correct for READERS, fatal
for the REBUILD that is the documented remedy: the build resolves the serving
path before it allocates a generation, and that resolution is the read that
raises. Allocation (``begin_generation``) already heals the state, and nothing
can have been warm-cached from an unreadable pointer, so the build entry
points substitute the bare base path and proceed.

The full-build entry point is drilled end to end in
``tests/e2e/test_crash_boundary_drills.py`` (a real child process killed at
the boundary, then healed by a real rebuild). These pin the scoped-build
route: ``daecore add`` enters through ``build_workspace_index`` and its
``workspace_refresh_requires_global`` projection, and both used to raise on
the same read — so the workspace route could not even reach the global
rebuild that heals.

Killing mutation: drop either ``except GenerationActivationError`` guard —
the corresponding test dies with that error instead of reaching the fallback.
"""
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
    tmp_path, monkeypatch,
):
    config = _stranded_config(tmp_path)
    entries = [
        SimpleNamespace(workspace_id='ws-a', root_path=str(tmp_path), disabled=False),
    ]
    registry = SimpleNamespace(
        workspaces=entries, enabled_workspaces=lambda: entries,
    )
    healed = {'called': False}

    def _global_build(cfg, reg, **_kwargs):
        healed['called'] = True
        return {'chunk_count': 1}

    monkeypatch.setattr(rebuild, 'build_global_index', _global_build)

    result = rebuild.build_workspace_index(config, registry, 'ws-a')

    assert healed['called'] is True, (
        'the scoped build must reach the global rebuild that heals the pointer'
    )
    assert result == {'chunk_count': 1}
