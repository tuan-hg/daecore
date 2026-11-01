"""Names use applied workspace policy and never block daemon readiness."""
from __future__ import annotations

import threading
from dataclasses import replace
from types import SimpleNamespace

import pytest

from daecore.config import SourceConfig, UpdatesConfig, load_authority, resolve_workspace_policy
from daecore.daemon import name_observation
from daecore.operations.contract import Initiator
from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES
from daecore.operations.runtime import operation_scope
from daecore.storage.index.connections import open_db_readonly
from daecore.storage.index.name_inventory import decode_tokens, inventory_files, read_scan
from daecore.workspace.registry import Registry, WorkspaceEntry, register_workspace, save_registry
from tests._authority_fixtures import write_authority
from tests.retrieval._workspace_manifest_support import persist_workspace_manifest


@pytest.fixture
def installed_workspace(tmp_path, monkeypatch, absorb_authority):
    home, root = tmp_path / 'home', tmp_path / 'workspace'
    home.mkdir()
    (root / 'docs').mkdir(parents=True)
    (root / 'docs' / 'guide.md').write_text('prose_only_name', encoding='utf-8')
    (root / 'code.py').write_text('code_only_name', encoding='utf-8')
    monkeypatch.setenv('DAECORE_HOME', str(home))
    entry = WorkspaceEntry(workspace_id='ws-names', display_name='Names', root_path=str(root))
    register_workspace(entry)
    write_authority(home, workspace_ids=(entry.workspace_id,))
    policy = resolve_workspace_policy(load_authority('ordinary'), entry.workspace_id)
    index = persist_workspace_manifest(root, entry.workspace_id,
                                       (SourceConfig(name='docs', path='docs', files=('*.md',)),),
                                       ignore_sha256=policy.policy_hash)
    yield SimpleNamespace(index_path=index, embedder_model='test'), home, entry


def run(config, **options):
    with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['name-observation'], initiator=Initiator.SCHEDULER):
        return name_observation.observe_names(config, boot_id='test-boot', **options)


def test_scan_reuses_published_policy_below_document_eligibility(installed_workspace, monkeypatch):
    from daecore.retrieval import workspace_resolution

    config, _, entry = installed_workspace
    monkeypatch.setattr(workspace_resolution, 'autodetect_workspace_config',
                        lambda *_a, **_k: pytest.fail('scan reran document admission'))
    (scan,) = run(config)
    assert scan.complete and scan.files_read == 1
    conn = open_db_readonly(config.index_path, allow_wal=True, metadata_only=True)
    try:
        conn.execute('BEGIN')
        rows = {item.path: item for item in inventory_files(conn, read_scan(conn, entry.workspace_id))}
        assert decode_tokens(rows['code.py'].tokens) == ('code_only_name',)
        assert decode_tokens(rows['docs/guide.md'].tokens) == ()
    finally:
        conn.close()


def test_policy_change_waits_for_a_matching_publication(installed_workspace):
    config, home, entry = installed_workspace
    assert run(config)[0].complete
    write_authority(home, workspace_ids=(entry.workspace_id,), global_ignore=('code.py',))
    (scan,) = run(config)
    assert not scan.complete and scan.coverage_hash is None


@pytest.mark.parametrize('state', ['removed', 'disabled', 'missing'])
def test_lost_registration_or_availability_invalidates_prior_coverage(installed_workspace, state):
    config, home, entry = installed_workspace
    assert run(config)[0].complete
    if state == 'removed':
        save_registry(Registry())
        write_authority(home)
    else:
        changed = replace(entry, disabled=True) if state == 'disabled' else replace(entry, availability='missing')
        save_registry(Registry((changed,)))
    (scan,) = run(config)
    assert not scan.complete
    task = name_observation.name_observation_task(config)
    with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['name-observation'], initiator=Initiator.SCHEDULER):
        assert task() is None  # Unavailable workspaces do not accelerate healthy scans.


def test_cancelled_observation_is_unknown(installed_workspace):
    config, _, _ = installed_workspace
    assert run(config)[0].complete
    stop = threading.Event()
    stop.set()
    assert not run(config, stop_event=stop)[0].complete


def test_each_scheduler_boot_binds_its_own_completed_scan(installed_workspace):
    config, _, entry = installed_workspace
    identities = []
    for _ in range(2):
        task = name_observation.name_observation_task(config)
        with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['name-observation'], initiator=Initiator.SCHEDULER):
            assert task() is None
        conn = open_db_readonly(config.index_path, allow_wal=True, metadata_only=True)
        try:
            identities.append(read_scan(conn, entry.workspace_id).boot_id)
        finally:
            conn.close()
    assert len(set(identities)) == 2


def test_long_name_scan_runs_after_startup_on_the_worker(monkeypatch, tmp_path):
    from daecore.daemon import resource_observation, services

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setenv('DAECORE_ARTIFACT_PRUNE_DISABLED', '1')
    started, release, done, stop = (threading.Event() for _ in range(4))
    threads = []

    def callback():
        threads.append(threading.current_thread().name)
        started.set()
        try:
            assert release.wait(5)
        finally:
            done.set()

    monkeypatch.setattr(name_observation, 'name_observation_task', lambda *_a, **_k: callback)
    monkeypatch.setattr(resource_observation, 'resource_observation_task', lambda *_a, **_k: lambda: None)
    try:
        services.start_scheduler(config=SimpleNamespace(updates=UpdatesConfig(check=False)), stop_event=stop)
        assert started.wait(5)
        assert threads == ['daecore-scheduler']
    finally:
        stop.set()
        release.set()
        assert done.wait(5)
