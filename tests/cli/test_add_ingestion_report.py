"""Ingestion evidence produced by TOML-less absorb."""
from __future__ import annotations

import hashlib

import pytest

from daecore.storage.index import connections, file_ledger
from daecore.workspace.registry import load_registry
from tests.cli._adding import add_folder

pytestmark = pytest.mark.usefixtures("absorb_authority")


def test_toml_less_add_persists_discovery_and_parser_evidence(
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

    assert add_folder(root) == 0

    registry = load_registry()
    assert registry is not None and len(registry.workspaces) == 1
    workspace_id = registry.workspaces[0].workspace_id
    conn = connections.open_db(str(tmp_path / "home" / "index.db"))
    try:
        row = file_ledger.read_file(conn, workspace_id, 'docs/guide.md')
        assert row.lane == 'discovered' and row.source_name is None
        assert row.verdict == 'indexed' and row.stored_reader
        assert row.stored_fingerprint == hashlib.sha256((docs / 'guide.md').read_bytes()).hexdigest()
        assert row.passage_count == conn.execute(
            'SELECT count(*) FROM chunks WHERE workspace_id=? AND source_path=?',
            (workspace_id, row.source_path),
        ).fetchone()[0] > 0
    finally:
        conn.close()
