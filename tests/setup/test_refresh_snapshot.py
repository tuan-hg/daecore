"""An approved refresh carries its file list and rules across process boundaries."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys

import pytest

from daecore.operation_files import collection
from daecore.operation_files.work_area import WorkArea
from daecore.paths import home
from daecore.setup import refresh_snapshot
from daecore.storage.index import model_policy
from daecore.workspace.registry import Registry, WorkspaceEntry


@pytest.fixture
def install_work():
    with WorkArea(home()).allocate('install-refresh', reason='test plan is complete') as work:
        work.payload.mkdir()
        yield work


@pytest.mark.skipif(os.name != 'nt', reason='Windows worker executable')
def test_refresh_resolver_probe_uses_windowless_policy(tmp_path, monkeypatch):
    import _winapi

    events = []
    def start(*args):
        events.append(args[5])
        raise OSError('mocked worker start')

    def resolve(command, **kwargs):
        assert kwargs['creationflags'] == subprocess.CREATE_NO_WINDOW
        # Exercise the resolver entrypoint in-process; both process boundaries
        # are intercepted, so a baseline regression cannot open a window.
        refresh_snapshot.main(command[command.index('--request'):])

    monkeypatch.setattr(_winapi, 'CreateProcess', start)
    monkeypatch.setattr(subprocess, 'run', resolve)
    registry = Registry(workspaces=(WorkspaceEntry('ws-windowless', 'test', str(tmp_path / 'missing')),))
    with pytest.raises(OSError, match='mocked worker start'):
        refresh_snapshot.resolve_frozen_refresh_inputs(
            registry, ('ws-windowless',), embedder_model=model_policy.DEFAULT_EMBED_MODEL,
            authority_payload=b'schema_version = 2\n[workspace."ws-windowless".discovery]\nenabled = false\n',
        )
    assert events == [subprocess.CREATE_NO_WINDOW]


def test_source_less_resolution_uses_the_approved_authority_document(tmp_path):
    root = tmp_path / 'workspace'
    root.mkdir()
    (root / 'guide.md').write_text('# Guide\n\nUseful document.', encoding='utf-8')
    registry = Registry(workspaces=(WorkspaceEntry('ws-approved', 'docs', str(root)),))
    from tests._authority_fixtures import write_authority

    home().mkdir(parents=True, exist_ok=True)
    write_authority(home(), workspace_ids=('ws-approved',),
                    stanza_bodies={'ws-approved': '[workspace."ws-approved".discovery]\nenabled = false'})
    frozen = refresh_snapshot.resolve_frozen_refresh_inputs(
        registry, ('ws-approved',), embedder_model=model_policy.DEFAULT_EMBED_MODEL,
        authority_payload=b'schema_version = 2\n[workspace."ws-approved".discovery]\nenabled = true\n',
    )
    try:
        assert set(frozen.workspace_configs['ws-approved'].selection.files) == {'guide.md'}
    finally:
        frozen.cleanup()


def test_unavailable_root_is_an_explicit_frozen_exclusion(tmp_path, install_work):
    root = tmp_path / 'missing'
    registry = Registry(workspaces=(WorkspaceEntry('ws-missing', 'missing', str(root)),))
    frozen = refresh_snapshot.resolve_frozen_refresh_inputs(
        registry, ('ws-missing',), embedder_model=model_policy.DEFAULT_EMBED_MODEL,
        authority_payload=b'schema_version = 2\n[workspace."ws-missing".discovery]\nenabled = false\n',
    )
    try:
        assert frozen.workspace_configs == {'ws-missing': None}
        manifest = json.loads(frozen.manifest_path.read_text())
        assert manifest['workspaces'][0]['excluded'] == 'root-unavailable'
        assert 'snapshot' not in manifest['workspaces'][0]
    finally:
        frozen.cleanup()


def test_frozen_sources_preserve_the_resolved_discovery_options(tmp_path):
    root = tmp_path / 'workspace'
    root.mkdir()
    (root / 'guide.md').write_text('# Guide\n\nA retained statement with sufficient text to index.\n', encoding='utf-8')
    (root / 'unlisted.md').write_text('Only the declaration selects a file.')
    registry = Registry(workspaces=(WorkspaceEntry('ws-options', 'options', str(root)),))
    authority = b'''schema_version = 2
[workspace."ws-options".discovery]
enabled = false
[[workspace."ws-options".sources]]
name = "guide"
path = "guide.md"
'''
    frozen = refresh_snapshot.resolve_frozen_refresh_inputs(
        registry, ('ws-options',), embedder_model=model_policy.DEFAULT_EMBED_MODEL, authority_payload=authority,
    )
    try:
        selected = frozen.workspace_configs['ws-options'].selection
        assert selected.files == {'guide.md': ('declared', 'guide', '', ('guide',))}
    finally:
        frozen.cleanup()


def test_an_approved_file_list_survives_reopening_without_freezing_document_bytes(tmp_path, install_work):
    from tests._authority_fixtures import write_stanzas

    root = tmp_path / 'project'
    root.mkdir()
    from tests._helpers.git import run_git

    run_git(root, 'init', '-q')
    guide = root / 'guide.md'
    guide.write_text('# A guide with uniquely identifiable document content.')
    registry = Registry(workspaces=(WorkspaceEntry('ws-a', 'project', str(root)),))
    authority = write_stanzas({'ws-a': ''})
    prepared = refresh_snapshot.resolve_frozen_refresh_inputs(
        registry, ('ws-a',), embedder_model=model_policy.DEFAULT_EMBED_MODEL, authority_payload=authority.read_bytes())
    try:
        assert guide.read_bytes() not in prepared.manifest_path.read_bytes()
        assert {p.name for p in prepared.root.iterdir()} == {'manifest.json', 'request.json'}
        guide.write_text('# The new text is the one the build should read.')
        (root / 'late.md').write_text('# A file added after approval.')
        # A second process joins while the manifest still has a producing owner.
        manifest = install_work.payload / 'manifest.json'
        manifest.write_bytes(prepared.manifest_path.read_bytes())
        reopened = refresh_snapshot.load_frozen_refresh_inputs(manifest, expected_sha256=prepared.manifest_sha256)
        try:
            assert reopened.workspace_configs == prepared.workspace_configs
            assert set(reopened.workspace_configs['ws-a'].selection.files) == {'guide.md'}
            reopened.validate()
        finally:
            reopened.cleanup()
        (root / '.gitignore').write_text('guide.md\n')
        with pytest.raises(ValueError, match='ignore file changed'):
            prepared.validate()
    finally:
        prepared.cleanup()


def test_resolved_install_inputs_survive_their_producer_and_close_once():
    frozen = refresh_snapshot.resolve_frozen_refresh_inputs(
        Registry(), (), embedder_model='test-embedder', authority_payload=b'schema_version = 2\n',
    )
    root = frozen.root
    try:
        assert frozen.manifest_path.is_file()
        results = collection.collect(home())
        assert any(result.path == root.parent and result.status == 'deferred' for result in results)
        assert root.is_dir()
    finally:
        frozen.cleanup()
    assert not root.parent.exists()
    frozen.cleanup()


def test_install_work_is_collected_after_a_hard_exit():
    script = '''
import os
from daecore.setup.refresh_snapshot import resolve_frozen_refresh_inputs
from daecore.workspace.registry import Registry
store = resolve_frozen_refresh_inputs(Registry(), (), embedder_model='test', authority_payload=b'schema_version = 2\\n')
os._exit(57)
'''
    result = subprocess.run([sys.executable, '-c', script],
                            env=os.environ.copy(), capture_output=True, text=True, timeout=30)
    assert result.returncode == 57, result.stderr
    results = collection.collect(home())
    assert any(result.status == 'removed' for result in results), results
    assert not tuple((home() / 'work').glob('install-refresh-*/payload'))


def test_running_resolver_keeps_its_inputs_after_the_producing_scope_ends():
    script = '''
import sys
from daecore.setup import refresh_snapshot
def resolve(request, output):
    print('ready', flush=True)
    sys.stdin.readline()
    assert request.is_file() and output.is_dir()
refresh_snapshot._resolve_request = resolve
raise SystemExit(refresh_snapshot.main(sys.argv[1:]))
'''
    child = None
    try:
        with WorkArea(home()).allocate('install-refresh', reason='producer finished') as work:
            work.payload.mkdir()
            request = work.payload / 'request.json'
            request.write_text('{}')
            child = subprocess.Popen(
                [sys.executable, '-c', script, '--request', str(request), '--output', str(work.payload)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, env=os.environ.copy(),
            )
            assert child.stdout.readline().strip() == 'ready'
        assert request.is_file()
        assert any(row.path == work.path and row.status == 'deferred' for row in collection.collect(home()))
        _, error = child.communicate('\n', timeout=15)
        assert child.returncode == 0, error
        assert not work.path.exists()
    finally:
        if child is not None and child.poll() is None:
            child.kill()
            child.communicate(timeout=15)


@pytest.mark.parametrize('field,value', [
    ('root_identity', 'another directory'), ('workspace_id', 'ws-missing'), ('root_path', '/different-workspace'),
])
def test_frozen_workspace_identity_cannot_redirect_its_copies(tmp_path, install_work, field, value):
    import shutil

    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    registry = Registry(workspaces=(WorkspaceEntry(
        workspace_id='ws-empty', display_name='empty', root_path=str(workspace),
    ),))
    frozen = refresh_snapshot.resolve_frozen_refresh_inputs(
        registry, ('ws-empty',), embedder_model=model_policy.DEFAULT_EMBED_MODEL,
        authority_payload=b'schema_version = 2\n[workspace."ws-empty".discovery]\nenabled = false\n',
    )
    try:
        shutil.copytree(frozen.root, install_work.payload, dirs_exist_ok=True)
        manifest_path = install_work.payload / 'manifest.json'
        manifest = json.loads(manifest_path.read_bytes())
        manifest['workspaces'][0][field] = value
        payload = json.dumps(manifest).encode()
        manifest_path.write_bytes(payload)
        with pytest.raises(ValueError, match='workspace'):
            refresh_snapshot.load_frozen_refresh_inputs(
                manifest_path, expected_sha256=hashlib.sha256(payload).hexdigest(),
            )
    finally:
        frozen.cleanup()


@pytest.mark.parametrize('invalid_source_data', [
    {'schema_version': True, 'sources': []},
    {'schema_version': 999, 'sources': []},
    {'schema_version': 1, 'sources': None},
])
def test_an_empty_frozen_source_plan_still_requires_the_exact_source_format(tmp_path, install_work, invalid_source_data):
    import shutil

    root = tmp_path / 'empty-workspace'
    root.mkdir()
    registry = Registry(workspaces=(WorkspaceEntry(workspace_id='ws-empty', display_name='empty', root_path=str(root)),))
    frozen = refresh_snapshot.resolve_frozen_refresh_inputs(
        registry, ('ws-empty',), embedder_model=model_policy.DEFAULT_EMBED_MODEL,
        authority_payload=b'schema_version = 2\n[workspace."ws-empty".discovery]\nenabled = false\n',
    )
    try:
        assert not frozen.workspace_configs['ws-empty'].selection.files
        # A decoder joins a live producing owner, as it does during resolve.
        shutil.copytree(frozen.root, install_work.payload, dirs_exist_ok=True)
        manifest_path = install_work.payload / 'manifest.json'
        data = json.loads(manifest_path.read_bytes())
        data['workspaces'][0]['selection'] = invalid_source_data
        payload = json.dumps(data).encode()
        manifest_path.write_bytes(payload)
        with pytest.raises(ValueError, match='invalid workspace approval'):
            refresh_snapshot.load_frozen_refresh_inputs(
                manifest_path, expected_sha256=hashlib.sha256(payload).hexdigest(),
            )
    finally:
        frozen.cleanup()
