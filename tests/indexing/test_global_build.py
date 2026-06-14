"""End-to-end build of the shared global multi-workspace index.

Exercises `build_global_index` over real sqlite-vec with a patched
deterministic embedder + no classifier (unit builds must never load a real
model). The load-bearing invariant: a full rebuild reconstructs every
registered workspace, so absorbing B can never drop A.
"""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from daecore.config import load_config
from daecore.workspace.registry import (
    WorkspaceEntry,
    load_registry,
    register_workspace,
)
from daecore.retrieval import indexer

_DIM = 768


class _FakeEmbedder:
    def embed(self, texts, batch_size=None, parallel=None):
        return [np.ones(_DIM, dtype=np.float32) for _ in texts]


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    return tmp_path


def _make_workspace(root: Path, *, doc_name: str, body: str) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "daecore.toml").write_text(
        'schema_version = 1\n\n[[sources]]\nname = "docs"\npath = "docs"\n'
        'recursive = true\nglob = "*.md"\nparser = "markdown_section"\n',
        encoding="utf-8",
    )
    docs = root / "docs"
    docs.mkdir(exist_ok=True)
    (docs / doc_name).write_text(body, encoding="utf-8")


def _entry(wsid: str, root: Path, name: str) -> WorkspaceEntry:
    return WorkspaceEntry(
        workspace_id=wsid,
        display_name=name,
        root_path=str(root),
        sources_origin="toml",
        added_at="2026-06-13T00:00:00Z",
    )


def _chunks_by_workspace(index_path: Path) -> dict[str, int]:
    conn = sqlite3.connect(str(index_path))
    try:
        return {
            wsid: n
            for wsid, n in conn.execute(
                "SELECT workspace_id, COUNT(*) FROM chunks "
                "WHERE memory_class='corpus' GROUP BY workspace_id"
            )
        }
    finally:
        conn.close()


def _build_global(global_config, registry):
    with mock.patch.dict(os.environ), mock.patch.object(
        indexer, "make_embedder", return_value=_FakeEmbedder()
    ):
        os.environ.pop("DAECORE_COMPREHENSION_CLASSIFIER_DIR", None)
        return indexer.build_global_index(global_config, registry)


def test_global_build_tags_both_workspaces(tmp_path):
    a, b = tmp_path / "repo-a", tmp_path / "repo-b"
    _make_workspace(
        a, doc_name="a.md",
        body="# Alpha\n\nThe alpha workspace documentation, with enough body "
             "content for the section parser to index it as a real chunk.\n",
    )
    _make_workspace(
        b, doc_name="b.md",
        body="# Bravo\n\nThe bravo workspace documentation, with enough body "
             "content for the section parser to index it as a real chunk.\n",
    )
    register_workspace(_entry("ws-a", a, "repo-a"))
    register_workspace(_entry("ws-b", b, "repo-b"))

    cfg = load_config(a / "daecore.toml", repo_root=a)
    assert cfg.is_global is True
    assert cfg.index_path == (tmp_path / "home" / "index.db")

    stats = _build_global(cfg, load_registry())
    assert stats["workspaces"] == 2
    by_wsid = _chunks_by_workspace(cfg.index_path)
    assert by_wsid.get("ws-a", 0) >= 1
    assert by_wsid.get("ws-b", 0) >= 1


def test_a_survives_b_absorb(tmp_path):
    a, b = tmp_path / "repo-a", tmp_path / "repo-b"
    _make_workspace(
        a, doc_name="a.md",
        body="# Alpha\n\nThe alpha workspace documentation, with enough body "
             "content for the section parser to index it as a real chunk.\n",
    )
    _make_workspace(
        b, doc_name="b.md",
        body="# Bravo\n\nThe bravo workspace documentation, with enough body "
             "content for the section parser to index it as a real chunk.\n",
    )

    register_workspace(_entry("ws-a", a, "repo-a"))
    cfg = load_config(a / "daecore.toml", repo_root=a)
    _build_global(cfg, load_registry())
    assert _chunks_by_workspace(cfg.index_path).get("ws-a", 0) >= 1

    # Absorb B: a full rebuild from the registry-with-B. A must survive.
    register_workspace(_entry("ws-b", b, "repo-b"))
    _build_global(cfg, load_registry())
    by_wsid = _chunks_by_workspace(cfg.index_path)
    assert by_wsid.get("ws-a", 0) >= 1, "A's chunks must survive B's absorb"
    assert by_wsid.get("ws-b", 0) >= 1


def test_identical_docs_across_workspaces_do_not_collide(tmp_path):
    a, b = tmp_path / "repo-a", tmp_path / "repo-b"
    body = "# Same\n\nIdentical README content across both repos.\n"
    _make_workspace(a, doc_name="README.md", body=body)
    _make_workspace(b, doc_name="README.md", body=body)
    register_workspace(_entry("ws-a", a, "repo-a"))
    register_workspace(_entry("ws-b", b, "repo-b"))

    cfg = load_config(a / "daecore.toml", repo_root=a)
    _build_global(cfg, load_registry())
    by_wsid = _chunks_by_workspace(cfg.index_path)
    # Workspace-scoped chunk_id keeps both identical docs instead of collapsing
    # them to one row (a content-only id would collide).
    assert by_wsid.get("ws-a", 0) >= 1
    assert by_wsid.get("ws-b", 0) >= 1


def test_single_repo_index_is_not_global(tmp_path):
    # No registry file → single-repo mode, per-repo index path, is_global False.
    a = tmp_path / "solo"
    _make_workspace(a, doc_name="x.md", body="# X\n\nSolo content.\n")
    assert load_registry() is None
    cfg = load_config(a / "daecore.toml", repo_root=a)
    assert cfg.is_global is False
    assert cfg.registry_signature is None
    assert cfg.index_path == (a / ".daecore" / "index.db")
