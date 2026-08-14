"""Approved refresh snapshots retain admission evidence across processes."""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

from daecore import storage
from daecore.admission.cascade import AdmissionReport, FileVerdict
from daecore.auto_init.walker import (
    CandidateFingerprint,
    DiscoveryContentSnapshotStore,
    DiscoveryInventory,
    ExcludedPath,
)
from daecore.config import SourceConfig
from daecore.parsers.auto import parse_auto_outcome
from daecore.retrieval import indexer
from daecore.retrieval.workspace_resolution import _sources_to_manifest_data
from daecore.setup import refresh_snapshot
from daecore.workspace.registry import Registry, WorkspaceEntry


def test_source_less_resolution_uses_the_approved_authority_document(
    tmp_path, monkeypatch,
):
    """A frozen install resolve must not fill global fields from live disk."""
    from daecore.config.authority import parse_authority_document
    from daecore.retrieval.workspace_resolution import _resolve_workspace_config

    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    approved_index = (tmp_path / 'approved-index.db').as_posix()
    doc = parse_authority_document(
        (
            'schema_version = 2\n'
            f'[index]\npath = "{approved_index}"\n'
            '[fusion]\nalpha = 0.37\n'
            '[reranker]\nmodel = "approved-reranker"\n'
            '[workspace."ws-approved"]\n'
        ).encode(),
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

    monkeypatch.setattr(indexer, '_autodetect_workspace_config', autodetect)

    resolved = _resolve_workspace_config(
        entry,
        embedder_model='approved-embedder',
        authority_doc=doc,
    )

    assert seen['base'].index_path == Path(approved_index)
    assert seen['base'].fusion.alpha == 0.37
    assert seen['base'].reranker_model == 'approved-reranker'
    assert resolved.index_path == Path(approved_index)
    assert resolved.fusion.alpha == 0.37
    assert resolved.reranker_model == 'approved-reranker'


def test_admission_report_payload_round_trips_content_free_evidence(tmp_path: Path):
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

    payload = refresh_snapshot._admission_payload(report)
    restored = refresh_snapshot._admission_from_payload(payload, root=tmp_path)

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


def test_frozen_manifest_restores_discovered_admission_for_finalization(tmp_path):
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
    bundle = tmp_path / "bundle"
    snapshot_dir = "workspace-snapshot"
    exported = snapshot_store.export_to(bundle / snapshot_dir)
    snapshot_store.close()
    registry = Registry(workspaces=(WorkspaceEntry(
        workspace_id="ws-a",
        display_name="workspace",
        root_path=str(workspace),
    ),))
    # Schema 3 pins the authority policy hash instead of a repo-toml preimage.
    from daecore.config.authority import (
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
        "registry": refresh_snapshot._registry_payload(registry),
        "workspaces": [{
            "workspace_id": "ws-a",
            "root_path": str(workspace),
            "policy_hash": policy_hash,
            "sources": _sources_to_manifest_data((source,)),
            "discovery_inventory": refresh_snapshot._admission_payload(report)[
                "discovery_inventory"
            ],
            "admission_report": refresh_snapshot._admission_payload(report),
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
        entries = tuple(indexer._ingestion_report_seed_entries(config)) + tuple(
            indexer._ingestion_entries_for_parse(
                config,
                config.sources[0],
                document,
                parsed,
                parsed.chunks,
            )
        )
        conn = storage.open_db(":memory:", encryption_key=b"r" * 32)
        try:
            storage.init_schema(conn, embed_dim=3)
            storage.begin_ingestion_report(
                conn,
                **indexer._ingestion_report_header(config),
            )
            storage.upsert_ingestion_entries(conn, entries)
            summary = storage.finalize_ingestion_report(conn, "ws-a")
        finally:
            conn.close()
        assert summary.complete is True
        assert summary.admitted_files == 1
        assert summary.parser_files == 1
    finally:
        frozen.cleanup()


def test_fresh_workspace_snapshot_uses_projected_authority_without_writing_it(
    tmp_path, monkeypatch,
):
    """A pre-approval refresh can freeze a stanza that intake has not written."""
    from daecore.setup import install

    workspace = tmp_path / 'fresh-workspace'
    docs = workspace / 'docs'
    docs.mkdir(parents=True)
    document = docs / 'guide.md'
    document.write_text('# Guide\n\nApproved source bytes.\n', encoding='utf-8')
    (workspace / 'daecore.toml').write_text(
        '[[sources]]\n'
        'name = "docs"\n'
        'path = "docs"\n'
        'glob = "*.md"\n'
        '\n[discovery]\n'
        'cascade = false\n',
        encoding='utf-8',
    )
    install_home = tmp_path / 'home'
    monkeypatch.setenv('DAECORE_HOME', str(install_home))
    plan = install._resolve_workspace_intake_plan(install.InstallOptions(
        skip=frozenset(),
        yes=True,
        refresh_templates=False,
        project_root=workspace,
        host=('detected',),
        scope=None,
    ))
    assert plan.status == 'register'
    assert plan.entry is not None
    registry = Registry(workspaces=(plan.entry,))

    frozen = refresh_snapshot.resolve_frozen_refresh_inputs(
        registry,
        (plan.entry.workspace_id,),
        embedder_model='test-embedder',
        authority_payload=plan.projected_authority_payload,
    )
    try:
        config = frozen.workspace_configs[plan.entry.workspace_id]
        assert [source.name for source in config.sources] == ['docs']
        store = config.discovery_content_snapshot_store
        assert store.snapshot_for(workspace, document) is not None
        assert not (install_home / 'daecore.toml').exists()
    finally:
        frozen.cleanup()
