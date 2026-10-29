"""Pre-flip reconciliation of discovery-owned admission evidence."""

from __future__ import annotations

import hashlib
import os
from dataclasses import replace
from unittest import mock

import numpy as np
import pytest

import daecore.admission.cascade as admission
from daecore.admission.prototypes import RELEASE_BANDS
from daecore.chunk_identity import canonical_json
from daecore.config import load_config
from daecore.retrieval import delta as delta_module
from daecore.retrieval import embedders, workspace_resolution
from daecore.retrieval.build import discovery, global_build
from daecore.retrieval.build import pipeline as pipeline_mod
from daecore.storage.index import connections, ingestion_reports
from daecore.workspace.registry import (
    WorkspaceEntry,
    load_registry,
    register_workspace,
)

pytestmark = pytest.mark.usefixtures(
    'index_and_store_write_authority',
    'isolated_daecore_home',
    'controlled_embedder_assets',
)


class _FakeEmbedder:
    def embed(self, texts, batch_size=None, parallel=None):  # noqa: ARG002
        return [np.ones(768, dtype=np.float32) for _ in texts]

    def close(self):
        """This test embedder owns no native allocation."""


def test_discovered_edit_is_readmitted_before_candidate_publication(tmp_path):
    repo = tmp_path / "repo"
    document = repo / "docs" / "guide.md"
    companion = repo / "docs" / "operations.md"
    retired = repo / "docs" / "retired.md"
    document.parent.mkdir(parents=True)
    document.write_text(
        "# Guide\n\nOriginal operating guidance with enough prose to index.\n",
        encoding="utf-8",
    )
    companion.write_text(
        "# Operations\n\nOriginal operating procedure with enough prose to index.\n",
        encoding="utf-8",
    )
    retired.write_text(
        "# Retired\n\nGuidance that is removed before publication.\n",
        encoding="utf-8",
    )
    (repo / "ROOT.md").write_text(
        "# Root note\n\nUseful project guidance outside a named knowledge directory.\n",
        encoding="utf-8",
    )
    register_workspace(WorkspaceEntry(
        workspace_id="ws-discovered",
        display_name="discovered",
        root_path=str(repo),
        added_at="2026-08-03T00:00:00Z",
    ))
    from tests._authority_fixtures import sync_authority_with_registry
    sync_authority_with_registry()
    config = load_config(repo_root=repo)
    real_pipeline = pipeline_mod.run_candidate_pipeline

    def pipeline_then_edit(*args, **kwargs):
        result = real_pipeline(*args, **kwargs)
        document.write_text(
            "# Guide\n\nREADMITTED-BYTES changed before the publication flip.\n",
            encoding="utf-8",
        )
        companion.write_text(
            "# Operations\n\nSECOND-READMISSION also changed before publication.\n",
            encoding="utf-8",
        )
        retired.unlink()
        return result

    with mock.patch.dict(os.environ), mock.patch.object(
        embedders,
        "make_embedder",
        return_value=_FakeEmbedder(),
    ), mock.patch.object(
        pipeline_mod,
        "run_candidate_pipeline",
        pipeline_then_edit,
    ):
        os.environ.pop("DAECORE_CLASSIFIER_DIR", None)
        global_build.build_global_index(config, load_registry())

    conn = connections.open_db(config.index_path)
    try:
        content = "\n".join(
            conn.payloads.read([bytes.fromhex(row[0])])[0].decode('utf-8')
            for row in conn.execute(
                "SELECT content_ref FROM chunks WHERE memory_id IS NULL"
            )
        )
        report = ingestion_reports.verify_ingestion_report(conn, "ws-discovered")
    finally:
        conn.close()

    assert "READMITTED-BYTES" in content
    assert "SECOND-READMISSION" in content
    assert "Guidance that is removed" not in content
    assert report.complete
    assert report.student_fingerprint is not None

    from daecore.config import (
        load_authority_document,
        resolve_workspace_policy,
    )
    from daecore.ignore_policy import WorkspaceIgnore

    policy = resolve_workspace_policy(load_authority_document(), "ws-discovered")
    current_admission = admission.classify_workspace(
        repo,
        embed_fn=None,
        embedder_fingerprint=config.embedder_model,
        ignore_rules=WorkspaceIgnore(repo, policy.ignore_patterns),
        policy_hash=policy.policy_hash, bands=RELEASE_BANDS,
    )
    identity_payload = discovery.discovery_inventory_identity_payload(
        current_admission.discovery_inventory
    )
    expected_snapshot = hashlib.sha256(
        canonical_json(identity_payload).encode("utf-8")
    ).hexdigest()
    assert report.admission_snapshot_sha256 == expected_snapshot

    watcher_config = workspace_resolution.autodetect_workspace_config(
        repo,
        embedder_model=config.embedder_model,
        embed_for_admission=False,
        ignore_rules=WorkspaceIgnore(repo, policy.ignore_patterns),
        policy_hash=policy.policy_hash,
    )
    assert watcher_config is not None
    watcher_config = replace(
        watcher_config,
        index_path=config.index_path,
        workspace_id="ws-discovered",
        ignore_patterns=policy.ignore_patterns,
        policy_hash=policy.policy_hash,
    )
    new_document = repo / "wiki" / "new-guide.md"
    new_document.parent.mkdir()
    new_document.write_text(
        "# New guide\n\nA newly created convention document.\n",
        encoding="utf-8",
    )
    with mock.patch.object(
        embedders,
        "make_embedder",
        return_value=_FakeEmbedder(),
    ):
        delta, watcher_config = delta_module.delta_update_discovered_file(
            watcher_config,
            new_document,
        )
    assert delta["action"] == "created"
    conn = connections.open_db(config.index_path)
    try:
        assert conn.execute(
            "SELECT COUNT(*) FROM chunks WHERE source_path = ?",
            ("wiki/new-guide.md",),
        ).fetchone()[0] > 0
        ingestion_reports.verify_ingestion_report(conn, "ws-discovered")
    finally:
        conn.close()

    new_document.write_text("", encoding="utf-8")
    delta, watcher_config = delta_module.delta_update_discovered_file(
        watcher_config,
        new_document,
    )
    assert delta["action"] == "no_chunks"
    assert delta["deleted"] > 0
    conn = connections.open_db(config.index_path)
    try:
        assert conn.execute(
            "SELECT COUNT(*) FROM chunks WHERE source_path = ?",
            ("wiki/new-guide.md",),
        ).fetchone()[0] == 0
        ingestion_reports.verify_ingestion_report(conn, "ws-discovered")
    finally:
        conn.close()

    document.unlink()
    with pytest.raises(ingestion_reports.IngestionReportIntegrityError):
        delta_module.delta_update_for_file(watcher_config, document)
