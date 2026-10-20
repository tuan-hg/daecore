"""Fresh-from-disk source inventory capture -- the reconcile authority.

``capture_current_inventory`` re-walks and re-hashes the CURRENT on-disk state
of every configured source, byte-for-byte comparable to the ``build_sources``
rows sealed at build start. These tests prove:

  - the capture equals the INDEPENDENTLY-sealed build_sources content for an
    unchanged tree (apples-to-apples oracle -- the sealed rows come from the
    real freeze/source-revision/initialize path, not a second call to capture);
  - created / changed / deleted files are each detected by ``diff_inventories``;
  - unreadable and mid-hash-unstable files fail closed with typed errors that
    name the path (never a silent drop);
  - empty workspaces, multi-workspace attribution, and Windows path
    normalization behave as required.
"""
from __future__ import annotations

import hashlib
import os
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.retrieval.build import inventory as inv_mod
from daecore.retrieval.build.contract import (
    ArtifactDigest,
    BuildSemanticContract,
    SourceRevision,
    SourceSnapshotItem,
)
from daecore.retrieval.build.discovery import freeze_build_source_plan
from daecore.retrieval.build.identity import source_revision_from_configs
from daecore.retrieval.build.inventory import (
    InventoryUnreadableError,
    capture_current_inventory,
    diff_inventories,
)
from daecore.retrieval.build.state import initialize_build_state
from tests._helpers.build_contract import make_build_semantic_contract


def _source(
    name,
    *,
    path=None,
    path_glob=None,
    glob=None,
    recursive=False,
    exclude_globs=(),
    parser="markdown",
):
    return SimpleNamespace(
        name=name,
        path=path,
        path_glob=path_glob,
        glob=glob,
        recursive=recursive,
        exclude_globs=tuple(exclude_globs),
        parser=parser,
    )


def _config(workspace_id, repo_root, sources, store=None):
    return SimpleNamespace(
        workspace_id=workspace_id,
        repo_root=Path(repo_root),
        sources=tuple(sources),
        discovery_content_snapshot_store=store,
    )


def _contract() -> BuildSemanticContract:
    return make_build_semantic_contract(
        embedder_artifacts=(ArtifactDigest("model.onnx", "2" * 64),),
        tokenizer_artifacts=(ArtifactDigest("tokenizer.json", "3" * 64),),
    )


def _seed_tree(repo: Path) -> None:
    docs = repo / "docs"
    docs.mkdir(parents=True)
    (docs / "a.md").write_text("alpha body", encoding="utf-8")
    (docs / "b.md").write_text("bravo body", encoding="utf-8")
    (repo / "README.md").write_text("readme body", encoding="utf-8")


# ---------------------------------------------------------------------------
# Apples-to-apples oracle: capture == independently-sealed build_sources
# ---------------------------------------------------------------------------

def test_capture_equals_independently_sealed_build_sources(tmp_path):
    from daecore.admission.discovery import DiscoveryContentSnapshotStore

    repo = tmp_path / "repo"
    _seed_tree(repo)
    sources = (
        _source("docs", path="docs", recursive=True),
        _source("readme", path="README.md"),
    )
    store = DiscoveryContentSnapshotStore()
    config = _config("ws-1", repo, sources, store=store)

    # Seal build_sources through the REAL production path (freeze the source
    # plan -> derive the source revision -> write it into a candidate DB), then
    # read the sealed rows straight back out via SQL. This is the independent
    # oracle: none of it goes through capture_current_inventory.
    freeze_build_source_plan(config)
    revision = source_revision_from_configs([config])
    conn = sqlite3.connect(":memory:")
    try:
        initialize_build_state(
            conn,
            contract=_contract(),
            source_revision=revision,
            build_id="build-1",
            started_at="2026-07-18T12:00:00Z",
        )
        conn.commit()
        sealed = {
            (str(r[0]), str(r[1]), str(r[2]), str(r[3]))
            for r in conn.execute(
                "SELECT workspace_id, source_name, normalized_path, content_sha256 "
                "FROM build_sources"
            )
        }
    finally:
        conn.close()

    captured = {
        (i.workspace_id, i.source_name, i.normalized_path, i.content_sha256)
        for i in capture_current_inventory([config]).items
    }

    assert sealed  # guard: the fixture actually produced rows
    assert captured == sealed
    # Anchor the hashing convention to the canonical raw-bytes sha256, so the
    # oracle is not merely "two hashers happen to agree".
    expected_a = hashlib.sha256((repo / "docs" / "a.md").read_bytes()).hexdigest()
    assert ("ws-1", "docs", "docs/a.md", expected_a) in captured


# ---------------------------------------------------------------------------
# diff: created / changed / deleted each detected
# ---------------------------------------------------------------------------

def test_diff_detects_created_changed_and_deleted(tmp_path):
    repo = tmp_path / "repo"
    docs = repo / "docs"
    docs.mkdir(parents=True)
    (docs / "keep.md").write_text("keep v1", encoding="utf-8")
    (docs / "gone.md").write_text("gone", encoding="utf-8")
    config = _config("ws", repo, (_source("docs", path="docs", recursive=True),))

    before = capture_current_inventory([config])

    (docs / "keep.md").write_text("keep v2 with more bytes", encoding="utf-8")
    (docs / "gone.md").unlink()
    (docs / "new.md").write_text("new file", encoding="utf-8")
    after = capture_current_inventory([config])

    diff = diff_inventories(before, after)
    assert not diff.is_empty
    assert {i.normalized_path for i in diff.created} == {"docs/new.md"}
    assert {i.normalized_path for i in diff.deleted} == {"docs/gone.md"}
    assert {i.normalized_path for i in diff.changed} == {"docs/keep.md"}
    # The changed item carries the NEW content hash (independently computed).
    changed = diff.changed[0]
    assert changed.content_sha256 == hashlib.sha256(
        b"keep v2 with more bytes"
    ).hexdigest()


def test_diff_of_unchanged_tree_is_empty(tmp_path):
    repo = tmp_path / "repo"
    _seed_tree(repo)
    config = _config("ws", repo, (_source("docs", path="docs", recursive=True),))
    inv = capture_current_inventory([config])
    assert diff_inventories(inv, inv).is_empty


# ---------------------------------------------------------------------------
# Ordinary file activity never fails a capture; an unreadable file does
# ---------------------------------------------------------------------------

def test_a_file_removed_after_it_was_listed_is_absent_like_any_deleted_file(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    (repo / "docs").mkdir(parents=True)
    config = _config("ws", repo, (_source("docs", path="docs", recursive=True),))
    ghost = repo / "docs" / "ghost.md"
    monkeypatch.setattr(inv_mod, "paths_for_source", lambda *a, **k: [ghost])

    assert capture_current_inventory([config]).items == ()


def test_capture_fails_closed_on_a_file_that_cannot_be_read(tmp_path, monkeypatch):
    # Unlike a removed file, one that exists but cannot be read must abort with
    # a typed error naming the path -- never be silently omitted.
    repo = tmp_path / "repo"
    (repo / "docs").mkdir(parents=True)
    (repo / "docs" / "locked.md").write_text("locked", encoding="utf-8")
    config = _config("ws", repo, (_source("docs", path="docs", recursive=True),))

    def denied(path, **_kwargs):
        raise PermissionError(13, "access denied", str(path))

    monkeypatch.setattr(inv_mod, "capture_source", denied)
    with pytest.raises(InventoryUnreadableError, match="locked.md"):
        capture_current_inventory([config])


def test_a_file_that_keeps_changing_keeps_its_settled_state(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    docs = repo / "docs"
    docs.mkdir(parents=True)
    (docs / "churny.md").write_text("in flux", encoding="utf-8")
    config = _config("ws", repo, (_source("docs", path="docs", recursive=True),))
    settled = capture_current_inventory([config])

    from daecore import source_capture

    real_read = os.read
    calls = {"n": 0}

    def changing_read(fd, size):
        block = real_read(fd, size)
        calls["n"] += 1
        with (docs / 'churny.md').open('ab') as changed:
            changed.write(b'x')
        return block

    monkeypatch.setattr(source_capture.os, 'read', changing_read)
    current = capture_current_inventory([config], previous=settled)
    assert calls['n'] == inv_mod._STABILITY_RETRIES + 1
    assert current.items == settled.items and current.unsettled == ("docs/churny.md",)
    # Never settled before: nothing to keep, so the file waits for the next sync.
    fresh = capture_current_inventory([config])
    assert fresh.items == () and fresh.unsettled == ("docs/churny.md",)


def test_capture_retries_then_succeeds_when_file_settles(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    docs = repo / "docs"
    docs.mkdir(parents=True)
    (docs / "settles.md").write_text("settled bytes", encoding="utf-8")
    config = _config("ws", repo, (_source("docs", path="docs", recursive=True),))

    from daecore import source_capture

    real_read = os.read
    calls = {"n": 0}

    def changing_read(fd, size):
        block = real_read(fd, size)
        calls["n"] += 1
        if calls['n'] == 1:
            with (docs / 'settles.md').open('ab') as changed:
                changed.write(b'x')
        return block

    monkeypatch.setattr(source_capture.os, 'read', changing_read)
    captured = capture_current_inventory([config])
    assert not captured.is_empty
    assert {i.normalized_path for i in captured.items} == {"docs/settles.md"}
    assert calls['n'] == 2


# ---------------------------------------------------------------------------
# Declared roots and anchors are validated: absence is never authorization
# ---------------------------------------------------------------------------

def test_a_missing_workspace_root_fails_closed_naming_the_path(tmp_path):
    # THE silent-deletion oracle. A root that unmounted, moved, or lost
    # permissions expands every source to an EMPTY list without raising; a
    # capture that returns empty for it hands reconciliation an authorized-
    # looking deletion of the whole workspace.
    missing = tmp_path / "vanished-root"
    assert not missing.exists()
    config = _config(
        "ws", missing, (_source("docs", path="docs", recursive=True),),
    )

    with pytest.raises(InventoryUnreadableError, match="vanished-root"):
        capture_current_inventory([config])


def test_a_missing_declared_anchor_fails_closed_naming_the_path(tmp_path):
    # The per-source half: the root is fine but one declared `path` anchor is
    # gone. Only that anchor's absence is a failure — the sibling source still
    # resolving proves nothing about it.
    repo = tmp_path / "repo"
    (repo / "docs").mkdir(parents=True)
    (repo / "docs" / "a.md").write_text("alpha", encoding="utf-8")
    config = _config(
        "ws",
        repo,
        (
            _source("docs", path="docs", recursive=True),
            _source("notes", path="notes-dir", recursive=True),
        ),
    )

    with pytest.raises(InventoryUnreadableError, match="notes-dir"):
        capture_current_inventory([config])


def test_a_removed_single_file_source_is_a_deletion_but_a_removed_directory_still_refuses(tmp_path):
    repo = tmp_path / "repo"
    (repo / "docs").mkdir(parents=True)
    (repo / "docs" / "a.md").write_text("alpha", encoding="utf-8")
    (repo / "guide.md").write_text("guide", encoding="utf-8")
    config = _config(
        "ws", repo, (_source("docs", path="docs", recursive=True), _source("guide", path="guide.md")),
    )
    settled = capture_current_inventory([config])
    assert {item.normalized_path for item in settled.items} == {"docs/a.md", "guide.md"}

    (repo / "guide.md").unlink()
    current = capture_current_inventory([config], previous=settled)
    assert [item.normalized_path for item in current.items] == ["docs/a.md"]

    (repo / "docs" / "a.md").unlink()
    (repo / "docs").rmdir()
    with pytest.raises(InventoryUnreadableError, match="docs"):
        capture_current_inventory([config], previous=settled)


def test_partial_workspace_loss_fails_closed_despite_live_content_elsewhere(
    tmp_path,
):
    # The case the global empty-index guard cannot see: one of two workspaces
    # vanishes, the capture still carries the survivor's items, so nothing
    # downstream reads as "everything disappeared" — only per-root validation
    # can refuse here.
    live = tmp_path / "live"
    (live / "docs").mkdir(parents=True)
    (live / "docs" / "keep.md").write_text("keep body", encoding="utf-8")
    gone = tmp_path / "gone"
    assert not gone.exists()
    cfg_live = _config("ws-live", live, (_source("docs", path="docs", recursive=True),))
    cfg_gone = _config("ws-gone", gone, (_source("docs", path="docs", recursive=True),))

    with pytest.raises(InventoryUnreadableError, match="gone"):
        capture_current_inventory([cfg_live, cfg_gone])


def test_a_present_anchor_matching_zero_files_is_empty_not_a_failure(tmp_path):
    # The boundary the validation must not cross: an anchor that EXISTS and
    # legitimately matches nothing (an emptied directory, a glob with no hits)
    # is an empty capture, not an error — otherwise every emptied workspace
    # would wedge its own reconcile.
    repo = tmp_path / "repo"
    (repo / "docs").mkdir(parents=True)
    config = _config(
        "ws",
        repo,
        (
            _source("docs", path="docs", glob="*.md", recursive=True),
            _source("logs", path_glob="logs/**/*.md"),
        ),
    )

    inv = capture_current_inventory([config])
    assert inv.is_empty


def test_the_destructive_override_authorizes_missing_roots_and_anchors(tmp_path):
    # With the caller's explicit destructive authorization the same shapes
    # capture as reduced (not failed): the vanished root and the vanished
    # anchor contribute nothing, the survivors still capture.
    live = tmp_path / "live"
    (live / "docs").mkdir(parents=True)
    (live / "docs" / "keep.md").write_text("keep body", encoding="utf-8")
    gone = tmp_path / "gone"
    cfg_live = _config(
        "ws-live",
        live,
        (
            _source("docs", path="docs", recursive=True),
            _source("notes", path="notes-dir", recursive=True),
        ),
    )
    cfg_gone = _config("ws-gone", gone, (_source("docs", path="docs", recursive=True),))

    inv = capture_current_inventory([cfg_live, cfg_gone], allow_missing_roots=True)

    assert {(i.workspace_id, i.normalized_path) for i in inv.items} == {
        ("ws-live", "docs/keep.md"),
    }


# ---------------------------------------------------------------------------
# Empty / multi-workspace / normalization
# ---------------------------------------------------------------------------

def test_capture_of_empty_workspace_is_empty(tmp_path):
    repo = tmp_path / "repo"
    (repo / "docs").mkdir(parents=True)  # dir exists but holds no files
    config = _config("ws", repo, (_source("docs", path="docs", recursive=True),))
    inv = capture_current_inventory([config])
    assert inv.is_empty
    assert inv.items == ()


def test_capture_of_no_configs_is_empty():
    inv = capture_current_inventory([])
    assert inv.is_empty


def test_capture_attributes_items_to_each_workspace(tmp_path):
    repo_a = tmp_path / "a"
    repo_b = tmp_path / "b"
    (repo_a / "docs").mkdir(parents=True)
    (repo_b / "docs").mkdir(parents=True)
    (repo_a / "docs" / "x.md").write_text("in a", encoding="utf-8")
    (repo_b / "docs" / "y.md").write_text("in b", encoding="utf-8")
    config_a = _config("ws-a", repo_a, (_source("docs", path="docs", recursive=True),))
    config_b = _config("ws-b", repo_b, (_source("docs", path="docs", recursive=True),))

    inv = capture_current_inventory([config_a, config_b])
    by_ws = {(i.workspace_id, i.normalized_path) for i in inv.items}
    assert by_ws == {("ws-a", "docs/x.md"), ("ws-b", "docs/y.md")}


def test_capture_normalizes_nested_windows_paths_to_forward_slashes(tmp_path):
    repo = tmp_path / "repo"
    nested = repo / "docs" / "sub"
    nested.mkdir(parents=True)
    (nested / "deep.md").write_text("deep", encoding="utf-8")
    config = _config("ws", repo, (_source("docs", path="docs", recursive=True),))

    inv = capture_current_inventory([config])
    paths = {i.normalized_path for i in inv.items}
    assert "docs/sub/deep.md" in paths
    assert all("\\" not in p for p in paths)


# ---------------------------------------------------------------------------
# SourceInventory surface: revision items + stable digest
# ---------------------------------------------------------------------------

def test_source_inventory_exposes_revision_items_and_content_sensitive_digest(
    tmp_path,
):
    repo = tmp_path / "repo"
    _seed_tree(repo)
    config = _config(
        "ws",
        repo,
        (_source("docs", path="docs", recursive=True), _source("readme", path="README.md")),
    )

    inv = capture_current_inventory([config])
    rev_items = inv.as_source_revision_items()
    assert rev_items
    assert all(isinstance(item, SourceSnapshotItem) for item in rev_items)
    # The revision items round-trip into a canonical SourceRevision.
    assert len(SourceRevision.from_items(rev_items).items) == len(inv.items)

    # The digest is stable across re-captures of an unchanged tree...
    assert inv.sha256 == capture_current_inventory([config]).sha256
    # ...and moves when any source content changes.
    (repo / "docs" / "a.md").write_text("mutated content", encoding="utf-8")
    assert capture_current_inventory([config]).sha256 != inv.sha256
