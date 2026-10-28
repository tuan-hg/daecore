"""Approved refresh snapshots retain admission evidence across processes."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from daecore.admission.cascade import AdmissionReport, FileVerdict
from daecore.admission.discovery import (
    CandidateFingerprint,
    DiscoveryContentSnapshotStore,
    DiscoveryInventory,
    ExcludedPath,
)
from daecore.admission.report_codec import report_from_payload, report_to_payload
from daecore.config import SourceConfig
from daecore.operation_files import WorkArea
from daecore.parsers.auto import parse_auto_outcome
from daecore.paths import home
from daecore.retrieval import workspace_resolution
from daecore.retrieval.build import ingest as build_ingest
from daecore.retrieval.workspace_resolution import sources_to_manifest_data
from daecore.setup import refresh_snapshot
from daecore.storage.index import chunk_projection, connections, ingestion_reports, model_policy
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
            authority_payload=b'schema_version = 2\n[workspace."ws-windowless".discovery]\ncascade = false\n',
        )
    assert events == [subprocess.CREATE_NO_WINDOW]


def test_source_less_resolution_uses_the_approved_authority_document(
    tmp_path, monkeypatch,
):
    """A frozen install resolve must not fill global fields from live disk."""
    from daecore.config import parse_authority_document
    from daecore.retrieval.workspace_resolution import resolve_workspace_config

    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    doc = parse_authority_document(
        (
            b'schema_version = 2\n'
            b'[daemon]\nkeep_running = true\n'
            b'[workspace."ws-approved"]\n'
        ),
        source=tmp_path / 'approved-authority.toml',
    )
    entry = WorkspaceEntry(
        workspace_id='ws-approved',
        display_name='approved',
        root_path=str(workspace),
    )
    seen = {}

    def autodetect(root, *, base_config, **_kwargs):
        seen['base'] = base_config
        return replace(base_config, repo_root=root, sources=())

    monkeypatch.setattr(workspace_resolution, 'autodetect_workspace_config', autodetect)

    resolved = resolve_workspace_config(
        entry,
        embedder_model=model_policy.DEFAULT_EMBED_MODEL,
        authority_doc=doc,
    )

    assert seen['base'].daemon.keep_running is True
    assert seen['base'].reranker_model == model_policy.DEFAULT_RERANKER_MODEL
    assert resolved.daemon.keep_running is True
    assert resolved.reranker_model == model_policy.DEFAULT_RERANKER_MODEL


def test_unavailable_root_is_an_explicit_frozen_exclusion(tmp_path, install_work):
    root = tmp_path / 'missing'
    registry = Registry(workspaces=(WorkspaceEntry('ws-missing', 'missing', str(root)),))
    frozen = refresh_snapshot.resolve_frozen_refresh_inputs(
        registry, ('ws-missing',), embedder_model=model_policy.DEFAULT_EMBED_MODEL,
        authority_payload=b'schema_version = 2\n[workspace."ws-missing".discovery]\ncascade = false\n',
    )
    try:
        assert frozen.workspace_configs == {'ws-missing': None}
        manifest = json.loads(frozen.manifest_path.read_text())
        assert manifest['workspaces'][0]['excluded'] == 'root-unavailable'
        assert 'snapshot' not in manifest['workspaces'][0]
    finally:
        frozen.cleanup()


def test_frozen_sources_preserve_the_resolved_discovery_and_archive_options(tmp_path):
    root = tmp_path / 'workspace'
    root.mkdir()
    (root / 'guide.md').write_text('# Guide\n\nA retained statement with sufficient text to index.\n', encoding='utf-8')
    registry = Registry(workspaces=(WorkspaceEntry('ws-options', 'options', str(root)),))
    authority = b'''schema_version = 2
[workspace."ws-options".discovery]
cascade = false
[workspace."ws-options".archive]
sealed_globs = ["guide.md"]
[[workspace."ws-options".sources]]
name = "guide"
path = "guide.md"
'''
    frozen = refresh_snapshot.resolve_frozen_refresh_inputs(
        registry, ('ws-options',), embedder_model=model_policy.DEFAULT_EMBED_MODEL, authority_payload=authority,
    )
    try:
        config = frozen.workspace_configs['ws-options']
        assert config.discovery.cascade is False
        assert config.discovery.cascade_explicit is True
        assert config.archive.sealed_globs == ('guide.md',)
    finally:
        frozen.cleanup()


def test_admission_codec_round_trips_content_free_refresh_evidence(tmp_path: Path):
    inventory = DiscoveryInventory(
        candidates=(CandidateFingerprint("docs/guide.md", "a" * 64),),
        ignore_sha256="b" * 64,
        directories_seen=4,
        files_seen=7,
    )
    admitted = FileVerdict(
        rel_path="docs/guide.md",
        verdict="admit",
        stage="stage2",
        reason="prototype margin accepted",
        confidence=0.25,
        discovered_by="cascade",
    )
    report = AdmissionReport(
        root=tmp_path,
        admitted=(admitted,),
        rejected=(),
        unsure=(admitted,),
        walker_excluded=(ExcludedPath("tests", "matched skip-dir 'tests'"),),
        discovery_inventory=inventory,
        prototype_fingerprint="prototype-set",
        embedder_fingerprint="embedder-model",
        student_fingerprint="student-model",
        student_error=None,
    )

    payload = report_to_payload(report)
    restored = report_from_payload(payload, root=tmp_path)

    assert restored is not None
    assert restored.root == tmp_path
    assert restored.admitted == report.admitted
    assert restored.rejected == report.rejected
    assert restored.unsure == report.unsure
    assert restored.walker_excluded == report.walker_excluded
    assert restored.discovery_inventory == inventory
    assert restored.prototype_fingerprint == "prototype-set"
    assert restored.embedder_fingerprint == "embedder-model"
    assert restored.student_fingerprint == "student-model"
    assert restored.content_snapshot_store is None
    assert "content" not in repr(payload).lower()


def test_frozen_manifest_restores_discovered_admission_for_finalization(tmp_path, install_work):
    workspace = tmp_path / "workspace"
    document = workspace / "docs" / "guide.md"
    document.parent.mkdir(parents=True)
    document.write_text(
        "# Guide\n\nOperational guidance with enough detail for retrieval.\n",
        encoding="utf-8",
    )
    source = SourceConfig(
        name="docs",
        path="docs",
        glob="*.md",
        parser="auto",
        origin="discovered",
        origin_subtype="convention",
    )
    snapshot_store = DiscoveryContentSnapshotStore()
    snapshot_store.freeze_source_plan(workspace, {"docs": (document,)})
    inventory = DiscoveryInventory(
        candidates=snapshot_store.source_inventory,
        ignore_sha256=None,
        directories_seen=2,
        files_seen=1,
    )
    verdict = FileVerdict(
        rel_path="docs/guide.md",
        verdict="admit",
        stage="stage1",
        reason="knowledge directory",
        confidence=1.0,
        discovered_by="convention",
    )
    report = AdmissionReport(
        root=workspace,
        admitted=(verdict,),
        rejected=(),
        unsure=(),
        discovery_inventory=inventory,
        prototype_fingerprint="prototype-set",
        embedder_fingerprint="test-embedder",
    )
    bundle = install_work.payload
    snapshot_dir = hashlib.sha256(b"ws-a").hexdigest()[:24]
    exported = snapshot_store.export_to(bundle / snapshot_dir)
    snapshot_store.close()
    registry = Registry(workspaces=(WorkspaceEntry(
        workspace_id="ws-a",
        display_name="workspace",
        root_path=str(workspace),
    ),))
    # Schema 3 pins the authority policy hash instead of a repo-toml preimage.
    from daecore.config import (
        load_authority_document,
        workspace_policy_hash,
    )
    from tests._authority_fixtures import write_stanzas

    authority_path = write_stanzas({"ws-a": ""})
    policy_hash = workspace_policy_hash(load_authority_document(), "ws-a")
    manifest = {
        "schema_version": refresh_snapshot._SCHEMA_VERSION,
        "embedder_model": "test-embedder",
        "authority": authority_path.read_text(encoding="utf-8"),
        "registry": asdict(registry),
        "workspaces": [{
            "workspace_id": "ws-a",
            "root_path": str(workspace),
            "policy_hash": policy_hash,
            "index_options": {"discovery": {"cascade": True, "cascade_explicit": False},
                              "archive": {"sealed_globs": [], "live_globs": []}},
            "sources": sources_to_manifest_data((source,)),
            "discovery_inventory": report_to_payload(report)[
                "discovery_inventory"
            ],
            "admission_report": report_to_payload(report),
            "snapshot_dir": snapshot_dir,
            "snapshot": exported,
        }],
    }
    manifest_path = bundle / "manifest.json"
    payload = json.dumps(manifest, sort_keys=True).encode("utf-8")
    manifest_path.write_bytes(payload)
    frozen = refresh_snapshot.load_frozen_refresh_inputs(
        manifest_path,
        expected_sha256=hashlib.sha256(payload).hexdigest(),
    )
    try:
        config = frozen.workspace_configs["ws-a"]
        assert config.admission_report is not None
        parsed = parse_auto_outcome(document, source.name, {}, workspace)
        entries = tuple(build_ingest.ingestion_report_seed_entries(config)) + tuple(
            build_ingest.ingestion_entries_for_parse(
                config,
                config.sources[0],
                document,
                parsed,
                parsed.chunks,
            )
        )
        conn = connections.open_db(workspace / "index.db", encryption_key=b"r" * 32)
        try:
            chunk_projection.init_schema(conn, embed_dim=3)
            ingestion_reports.begin_ingestion_report(
                conn,
                **build_ingest.ingestion_report_header(config),
            )
            ingestion_reports.upsert_ingestion_entries(conn, entries)
            summary = ingestion_reports.finalize_ingestion_report(conn, "ws-a")
        finally:
            conn.close()
        assert summary.complete is True
        assert summary.admitted_files == 1
        assert summary.parser_files == 1
    finally:
        frozen.cleanup()


def test_resolved_install_inputs_survive_their_producer_and_close_once():
    frozen = refresh_snapshot.resolve_frozen_refresh_inputs(
        Registry(), (), embedder_model='test-embedder', authority_payload=b'schema_version = 2\n',
    )
    root = frozen.root
    try:
        assert frozen.manifest_path.is_file()
        results = WorkArea(home()).collect()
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
    results = WorkArea(home()).collect()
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
        assert any(row.path == work.path and row.status == 'deferred' for row in WorkArea(home()).collect())
        _, error = child.communicate('\n', timeout=15)
        assert child.returncode == 0, error
        assert not work.path.exists()
    finally:
        if child is not None and child.poll() is None:
            child.kill()
            child.communicate(timeout=15)


@pytest.mark.parametrize('field,value', [
    ('snapshot_dir', '..'), ('workspace_id', 'ws-missing'), ('root_path', '/different-workspace'),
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
        authority_payload=b'schema_version = 2\n[workspace."ws-empty".discovery]\ncascade = false\n',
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
        authority_payload=b'schema_version = 2\n[workspace."ws-empty".discovery]\ncascade = false\n',
    )
    try:
        assert frozen.workspace_configs['ws-empty'].sources == ()
        # A decoder joins a live producing owner, as it does during resolve.
        shutil.copytree(frozen.root, install_work.payload, dirs_exist_ok=True)
        manifest_path = install_work.payload / 'manifest.json'
        data = json.loads(manifest_path.read_bytes())
        data['workspaces'][0]['sources'] = invalid_source_data
        payload = json.dumps(data).encode()
        manifest_path.write_bytes(payload)
        with pytest.raises(ValueError, match='source declarations'):
            refresh_snapshot.load_frozen_refresh_inputs(
                manifest_path, expected_sha256=hashlib.sha256(payload).hexdigest(),
            )
    finally:
        frozen.cleanup()
