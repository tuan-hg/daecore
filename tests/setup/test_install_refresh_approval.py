"""Install refresh approval across Daecore's own project-file writes."""
from __future__ import annotations

import hashlib
from types import SimpleNamespace

import pytest

from daecore.setup import install, refresh_snapshot
from daecore.setup.refresh_snapshot import resolve_frozen_refresh_inputs
from daecore.workspace.identity import identify_workspace
from daecore.workspace.registry import Registry, WorkspaceEntry
from tests._authority_fixtures import docs_source_stanza, write_stanzas


def _frozen_markdown_workspace(tmp_path, monkeypatch):
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    existing = workspace / 'existing.md'
    existing.write_text('# Existing\n', encoding='utf-8')
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    identity = identify_workspace(workspace)
    registry = Registry(workspaces=(WorkspaceEntry(
        workspace_id=identity.workspace_id,
        display_name=identity.display_name,
        root_path=identity.root_path,
        git_remote=identity.git_remote,
    ),))
    write_stanzas({identity.workspace_id: docs_source_stanza(
        identity.workspace_id, path='.', glob='*.md',
    )})
    frozen = resolve_frozen_refresh_inputs(
        registry, (identity.workspace_id,), embedder_model='test-embedder',
    )
    return workspace, existing, identity, frozen


def test_rebase_accepts_only_the_exact_approved_setup_postimage(
    tmp_path, monkeypatch,
):
    workspace, _existing, identity, frozen = _frozen_markdown_workspace(
        tmp_path, monkeypatch,
    )
    target = workspace / 'AGENTS.md'
    postimage = b'# Approved agent context\n'
    original_root = frozen.root
    target.write_bytes(postimage)

    rebased = refresh_snapshot.rebase_frozen_refresh_inputs(
        frozen,
        approved_postimages=((target, hashlib.sha256(postimage).hexdigest()),),
    )
    try:
        assert not original_root.exists()
        store = rebased.workspace_configs[
            identity.workspace_id
        ].discovery_content_snapshot_store
        copy = store.snapshot_for(workspace, target)
        assert copy is not None and copy.read_bytes() == postimage
    finally:
        rebased.cleanup()


def test_rebase_rejects_an_unapproved_source_change(tmp_path, monkeypatch):
    workspace, existing, _identity, frozen = _frozen_markdown_workspace(
        tmp_path, monkeypatch,
    )
    target = workspace / 'AGENTS.md'
    postimage = b'# Approved agent context\n'
    target.write_bytes(postimage)
    existing.write_text('# Changed concurrently\n', encoding='utf-8')

    with pytest.raises(ValueError, match='unapproved source changes'):
        refresh_snapshot.rebase_frozen_refresh_inputs(
            frozen,
            approved_postimages=((target, hashlib.sha256(postimage).hexdigest()),),
        )
    frozen.cleanup()


def test_setup_postimages_cover_only_project_files_the_approved_plan_writes(
    tmp_path,
):
    from daecore.setup.merge import MergeAction

    project_payload = '# Project host context\n'
    project_target = tmp_path / 'AGENTS.md'
    user_target = tmp_path / 'user' / 'config.toml'
    setup_plan = SimpleNamespace(
        options=SimpleNamespace(refresh_templates=False, force=False),
        host_plans=(SimpleNamespace(
            enabled=True,
            items=(
                SimpleNamespace(
                    scope='project',
                    target_path=project_target,
                    merge_plan=SimpleNamespace(
                        action=MergeAction.CREATE,
                        payload=project_payload,
                    ),
                ),
                SimpleNamespace(
                    scope='user',
                    target_path=user_target,
                    merge_plan=SimpleNamespace(
                        action=MergeAction.CREATE,
                        payload='user config',
                    ),
                ),
            ),
        ),),
        migration=None,
    )

    assert install._approved_setup_source_postimages(setup_plan) == ((
        project_target.resolve(),
        hashlib.sha256(project_payload.encode('utf-8')).hexdigest(),
    ),)


def test_refresh_rebases_only_the_approved_setup_postimage(
    tmp_path, monkeypatch,
):
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    (workspace / 'existing.md').write_text('# Existing\n', encoding='utf-8')
    target = workspace / 'AGENTS.md'
    postimage = b'# Approved agent context\n'
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    identity = identify_workspace(workspace)
    registry = Registry(workspaces=(WorkspaceEntry(
        workspace_id=identity.workspace_id,
        display_name=identity.display_name,
        root_path=identity.root_path,
        git_remote=identity.git_remote,
    ),))
    write_stanzas({
        identity.workspace_id: docs_source_stanza(
            identity.workspace_id, path='.', glob='*.md',
        ),
    })
    frozen = resolve_frozen_refresh_inputs(
        registry,
        (identity.workspace_id,),
        embedder_model='test-embedder',
    )
    original_root = frozen.root
    target.write_bytes(postimage)
    plan = install.RefreshInstallPlan(
        root=workspace,
        workspace_id=identity.workspace_id,
        runtime_config=install.RuntimeConfigPlan(
            config=SimpleNamespace(is_global=False),
        ),
        registry=registry,
        workspace_configs=tuple(frozen.workspace_configs.items()),
        frozen_inputs=frozen,
        approved_source_postimages=(
            (target, hashlib.sha256(postimage).hexdigest()),
        ),
    )
    monkeypatch.setattr(install, '_validate_runtime_config_plan', lambda _plan: None)
    monkeypatch.setattr(
        'daecore.workspace.identity.identify_workspace', lambda _root: identity,
    )
    monkeypatch.setattr(
        'daecore.workspace.registry.load_registry', lambda: registry,
    )

    def run_refresh(_opts, **kwargs):
        config = kwargs['workspace_config_overrides'][identity.workspace_id]
        copy = config.discovery_content_snapshot_store.snapshot_for(workspace, target)
        assert copy is not None and copy.read_bytes() == postimage
        return 0

    monkeypatch.setattr(install, '_run_refresh', run_refresh)
    opts = install.InstallOptions(
        skip=frozenset(install.STEP_NAMES),
        yes=True,
        refresh_templates=False,
        project_root=workspace,
        host=('detected',),
        scope=None,
    )

    assert install._apply_refresh_install_plan(plan, opts) == 0
    assert not original_root.exists()
