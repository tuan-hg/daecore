"""Generation-scoped ingestion evidence from a global workspace build."""
from __future__ import annotations

import pytest

from daecore.config import load_config
from daecore.storage.index import connections, ingestion_reports
from daecore.workspace.registry import load_registry, register_workspace
from tests.indexing.test_global_build import (
    _build_global,
    _chunks_by_workspace,
    _entry,
    _make_workspace,
    _sync_stanzas,
)

pytestmark = pytest.mark.usefixtures('controlled_embedder_assets')


def test_global_build_persists_complete_report_for_each_workspace(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    a, b = tmp_path / "repo-a", tmp_path / "repo-b"
    _make_workspace(
        a,
        doc_name="a.md",
        body="# Alpha\n\nThe alpha workspace documentation has enough body "
        "content for the section parser to index a real chunk.\n",
    )
    _make_workspace(
        b,
        doc_name="b.md",
        body="# Bravo\n\nThe bravo workspace documentation has enough body "
        "content for the section parser to index a real chunk.\n",
    )
    register_workspace(_entry("ws-a", a, "repo-a"))
    register_workspace(_entry("ws-b", b, "repo-b"))
    _sync_stanzas()
    config = load_config(repo_root=a)

    stats = _build_global(config, load_registry())

    assert stats["workspaces"] == 2
    by_workspace = _chunks_by_workspace(config.index_path)
    assert by_workspace.get("ws-a", 0) >= 1
    assert by_workspace.get("ws-b", 0) >= 1
    conn = connections.open_db(config.index_path)
    try:
        reports = ingestion_reports.read_ingestion_report_summaries(conn, verify=True)
    finally:
        conn.close()
    assert [report.workspace_id for report in reports] == ["ws-a", "ws-b"]
    assert all(report.complete for report in reports)
    assert all(report.parser_files == 1 for report in reports)
    assert all(report.emitted_chunks >= 1 for report in reports)


@pytest.fixture(autouse=True)
def _ambient_operation_authority(index_and_store_write_authority):
    yield
