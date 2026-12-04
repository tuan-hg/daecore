"""Generation-scoped ingestion evidence from a global workspace build."""
from __future__ import annotations

import hashlib

import pytest

from daecore.config import load_config
from daecore.storage.index import connections, file_ledger
from daecore.workspace.registry import load_registry
from tests._helpers.workspace_registry import register_workspace
from tests.indexing.test_global_build import (
    _build_global,
    _chunks_by_workspace,
    _entry,
    _make_workspace,
    _sync_stanzas,
)

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority', 'controlled_embedder_assets')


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
        for wsid, root, name in (('ws-a', a, 'a.md'), ('ws-b', b, 'b.md')):
            assert file_ledger.read_workspace(conn, wsid).policy_sha256
            rows = file_ledger.read_files(conn, wsid)
            row, = (value for key, value in rows.items() if key.rsplit('/', 1)[-1] == name)
            assert row.verdict == 'indexed' and row.stored_reader
            assert row.stored_fingerprint == hashlib.sha256((root / row.source_path).read_bytes()).hexdigest()
            assert sum(value.passage_count for value in rows.values()) == by_workspace[wsid]
    finally:
        conn.close()
