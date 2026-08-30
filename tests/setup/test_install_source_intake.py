"""Workspace intake and native-consent installation boundaries."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest


def _install_options(tmp_path):
    from daecore.setup import install

    return install.InstallOptions(
        skip=frozenset(set(install.STEP_NAMES) - {'absorb'}),
        yes=True,
        refresh_templates=False,
        project_root=tmp_path,
        host=('detected',),
        force_virtualized_fs=True,
    )


def _isolate_install_resolution(monkeypatch, tmp_path):
    from daecore.setup import install

    source = SimpleNamespace(
        path=tmp_path / 'memory.md',
        consent_key='imported:codex',
        kind='codex',
        workspace_id=None,
        files=(),
        segment_key='',
        readable=True,
        scan_complete=True,
    )
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    monkeypatch.setenv('DAECORE_MEMORY_HOME', str(tmp_path / 'memory'))
    monkeypatch.setattr(
        install,
        '_resolve_fs_install_plan',
        lambda _opts: install.FsInstallPlan(
            finding=SimpleNamespace(kind='dropbox-fs'),
        ),
    )
    monkeypatch.setattr(install, '_adopt_orphaned_bundle', lambda: None)
    monkeypatch.setattr(install, '_detect_and_report_memory_store', lambda **_kw: None)
    monkeypatch.setattr(install, '_resolve_setup_plan', lambda _opts: (None, None))
    monkeypatch.setattr(
        install,
        '_resolve_native_memory_plan',
        lambda _opts, **_kwargs: install.NativeMemoryPlan(
            discovered=(source,),
            selected=(source,),
            newly_selected=(source,),
        ),
    )


def test_failed_workspace_preflight_blocks_native_consent(tmp_path, monkeypatch):
    from daecore.setup import install

    _isolate_install_resolution(monkeypatch, tmp_path)
    monkeypatch.setattr(
        install,
        '_resolve_workspace_intake_plan',
        lambda _opts: install.WorkspaceIntakePlan(
            'error',
            tmp_path,
            'workspace source plan is invalid',
        ),
    )
    monkeypatch.setattr(install, '_apply_fs_install_plan', lambda _plan: None)
    native_applied = False

    def apply_native(_plan, *, project_root):
        del project_root
        nonlocal native_applied
        native_applied = True
        return install.PlanApplyOutcome(True)

    monkeypatch.setattr(install, '_apply_native_memory_plan', apply_native)

    assert install.run_install(_install_options(tmp_path)) != 0
    assert native_applied is False


def test_install_never_imports_a_new_source_when_consent_did_not_persist(
    tmp_path, monkeypatch,
):
    from daecore.memory import native_import
    from daecore.setup import install

    source = SimpleNamespace(
        consent_key='imported:codex',
        path=tmp_path / 'memories',
        kind='codex',
        workspace_id=None,
        files=(),
        segment_key='',
        readable=True,
        scan_complete=True,
    )
    monkeypatch.setattr(
        'daecore.sync.consent.grant_install_sources',
        lambda *_a, **_kw: (_ for _ in ()).throw(OSError('consent unavailable')),
    )
    monkeypatch.setattr(
        native_import,
        'import_native_memory_sources',
        lambda *_a, **_kw: pytest.fail('unconsented source was imported'),
    )

    outcome = install._apply_native_memory_plan(
        install.NativeMemoryPlan(
            discovered=(source,),
            selected=(source,),
            newly_selected=(source,),
        ),
        project_root=tmp_path,
    )

    assert outcome.ok is False
    assert 'consent unavailable' in outcome.detail

def test_install_registers_an_empty_workspace_without_planning_a_refresh(
    tmp_path, monkeypatch,
):
    from daecore.setup import install
    from daecore.workspace.registry import load_registry

    workspace = tmp_path / 'empty-workspace'
    workspace.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    opts = install.InstallOptions(
        skip=frozenset(),
        yes=True,
        refresh_templates=False,
        project_root=workspace,
        host=('detected',),
    )

    plan = install._resolve_workspace_intake_plan(opts)

    assert plan.status == 'register'
    assert plan.indexable is False
    assert plan.entry is not None
    assert install._apply_workspace_intake_plan(plan) == 0
    assert load_registry().get(plan.entry.workspace_id) is not None
    assert install._install_corpus_applicability(
        SimpleNamespace(workspace_intake=plan, options=opts),
    ) is False


def test_workspace_intake_plan_refuses_leftover_then_detects_late_arrival(
    tmp_path, monkeypatch,
):
    """Leftover files refuse first intake; late arrival after approval is stale."""
    from daecore.setup import install

    workspace = tmp_path / 'prospective'
    docs = workspace / 'docs'
    docs.mkdir(parents=True)
    (docs / 'guide.md').write_text(
        '# Guide\n\nEnough durable documentation to admit this workspace.\n',
        encoding='utf-8',
    )
    leftover_toml = workspace / 'daecore.toml'
    leftover_toml.write_text(
        '[[sources]]\nname = "docs"\npath = "docs"\nglob = "*.md"\n',
        encoding='utf-8',
    )
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    opts = install.InstallOptions(
        skip=frozenset(),
        yes=True,
        refresh_templates=False,
        project_root=workspace,
        host=('detected',),
    )

    refused = install._resolve_workspace_intake_plan(opts)
    assert refused.status == 'error'
    assert 'repository-local source configuration is no longer read' in refused.detail

    leftover_toml.unlink()
    plan = install._resolve_workspace_intake_plan(opts)
    assert plan.status == 'register'
    assert plan.ignore_patterns == ()
    assert plan.config_exists is False
    assert install._validate_workspace_intake_plan(plan) is None

    leftover_toml.write_text('schema_version = 1\n', encoding='utf-8')
    assert 'daecore.toml changed after approval' in (
        install._validate_workspace_intake_plan(plan) or ''
    )


def test_install_confirm_detected_does_not_restore_disconnected_consent(
    tmp_path,
    monkeypatch,
):
    from unittest.mock import patch

    from daecore.memory.native_import import NativeMemorySource
    from daecore.setup import install
    from daecore.sync.consent import (
        apply_disconnect,
        grant_install_sources,
        plan_disconnect,
    )

    home = tmp_path / 'home'
    monkeypatch.setenv('DAECORE_HOME', str(home))
    source_root = tmp_path / 'codex' / 'memories'
    source_root.mkdir(parents=True)
    source = NativeMemorySource(
        kind='codex',
        path=source_root,
        files=(),
        consent_key='imported:codex',
    )
    registry = SimpleNamespace(workspaces=())
    monkeypatch.setattr('daecore.workspace.registry.load_registry', lambda: registry)
    grant_install_sources([source])
    with patch('daecore.sync.consent._mirror_record_ids', return_value=()):
        disconnect = plan_disconnect('codex')
    with (
        patch('daecore.sync.consent._mirror_record_ids', return_value=()),
        patch('daecore.sync.consent._delete_mirror'),
    ):
        assert apply_disconnect(disconnect).lifecycle == 'disconnected'

    opts = install.InstallOptions(
        skip=frozenset(),
        yes=True,
        refresh_templates=False,
        project_root=tmp_path,
        host=(),
        confirm_detected=True,
    )
    with (
        patch(
            'daecore.memory.native_import.discover_native_memory_sources',
            return_value=[source],
        ),
        patch('daecore.sync.discovery.persist_native_discovery'),
    ):
        plan = install._resolve_native_memory_plan(opts)

    assert plan.selected == ()
    assert plan.newly_selected == ()


def test_install_native_refresh_preserves_unscanned_sibling_routes(
    tmp_path,
    monkeypatch,
):
    from daecore.setup import install

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    source = SimpleNamespace(
        kind='claude-code',
        path=tmp_path / 'workspace' / 'memory',
        files=(),
        consent_key='imported:claude-code:workspace',
        workspace_id='ws-test',
        segment_key='',
        readable=True,
        scan_complete=True,
    )
    report = SimpleNamespace(
        records_imported=0,
        records_updated=0,
        records_withdrawn=0,
        records_pending_removal=0,
        skipped_unchanged=0,
        skipped_oversize=0,
        transient_unavailable_sources=0,
        errors=[],
    )
    with (
        patch('daecore.workspace.registry.load_registry', return_value=None),
        patch('daecore.sync.discovery.persist_native_discovery'),
        patch(
            'daecore.memory.native_import.import_native_memory_sources',
            return_value=report,
        ) as importer,
    ):
        outcome = install._apply_native_memory_plan(
            install.NativeMemoryPlan(selected=(source,), discovered=(source,)),
            project_root=tmp_path,
        )

    assert outcome.ok is True
    assert importer.call_args.kwargs['complete_source_set'] is False
