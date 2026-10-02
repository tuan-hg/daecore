"""Ingestion evidence produced by TOML-less absorb."""
from __future__ import annotations

import pytest

from daecore.storage.index import connections, ingestion_reports
from daecore.workspace.registry import load_registry
from tests.cli.test_absorb_command import _absorb

pytestmark = pytest.mark.usefixtures("absorb_authority")


def test_toml_less_absorb_persists_discovery_and_parser_evidence(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK", "1")
    root = tmp_path / "repo"
    docs = root / "docs"
    docs.mkdir(parents=True)
    (docs / "guide.md").write_text(
        "# Guide\n\nA practical operating guide with enough explanatory "
        "content for admission and parsing.\n",
        encoding="utf-8",
    )

    assert _absorb(root) == 0

    registry = load_registry()
    assert registry is not None and len(registry.workspaces) == 1
    workspace_id = registry.workspaces[0].workspace_id
    conn = connections.open_db(str(tmp_path / "home" / "index.db"))
    try:
        ingestion_reports.verify_ingestion_report(conn, workspace_id)
        entries = ingestion_reports.read_ingestion_report_entries(
            conn,
            workspace_id=workspace_id,
            source_path="docs/guide.md",
        )
    finally:
        conn.close()

    assert any(
        entry.entry_kind == "admission"
        and entry.origin == "discovered"
        and entry.stage in {"stage1", "stage2", "fail-open"}
        for entry in entries
    )
    assert any(
        entry.entry_kind == "parser" and entry.origin == "discovered"
        for entry in entries
    )
