"""Approved refresh snapshots retain admission evidence across processes."""
from __future__ import annotations

import hashlib
import json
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
        sources_origin="autodetect",
    ),))
    manifest = {
        "schema_version": refresh_snapshot._SCHEMA_VERSION,
        "embedder_model": "test-embedder",
        "registry": refresh_snapshot._registry_payload(registry),
        "workspaces": [{
            "workspace_id": "ws-a",
            "root_path": str(workspace),
            "config_path": str(workspace / "daecore.toml"),
            "config_exists": False,
            "config_sha256": None,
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
