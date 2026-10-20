"""Pre-flip reconciliation wired into the published global build.

The window these cover is the one the publication-drift note could only
*report*: a source file created, deleted, or edited AFTER the candidate was
built but BEFORE the pointer flip. Reconciliation closes it -- the candidate is
brought to the current on-disk bytes and re-sealed, or publication aborts with
the candidate retained.

Every mutation here is injected between the candidate pipeline and the flip by
wrapping ``run_candidate_pipeline``, which is exactly the drift window. Only the
global leased build reconciles; scoped/delta paths are untouched.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from daecore.config import load_config
from daecore.retrieval import embedders
from daecore.retrieval.build import discovery, global_build, workspace_build
from daecore.retrieval.build import pipeline as pipeline_mod
from daecore.retrieval.build import reconcile as reconcile_mod
from daecore.retrieval.build.state import read_publication_state
from daecore.storage.index import connections, metadata, profiles
from daecore.storage.index.pointer import generation_path, read_pointer
from daecore.workspace.registry import (
    WorkspaceEntry,
    load_registry,
    register_workspace,
)

pytestmark = pytest.mark.usefixtures(
    # Index builds reach guarded writers that refuse without an admitted operation.
    'index_and_store_write_authority',
    'isolated_daecore_home',
    'controlled_embedder_assets',
)

_DIM = 768


class _FakeEmbedder:
    def embed(self, texts, batch_size=None, parallel=None):
        return [np.ones(_DIM, dtype=np.float32) for _ in texts]

    def close(self):
        """This test embedder owns no native allocation."""


def _make_workspace(root: Path, *, doc_name: str, body: str) -> None:
    root.mkdir(parents=True, exist_ok=True)
    docs = root / "docs"
    docs.mkdir(exist_ok=True)
    (docs / doc_name).write_text(body, encoding="utf-8")


def _entry(wsid: str, root: Path, name: str) -> WorkspaceEntry:
    return WorkspaceEntry(
        workspace_id=wsid,
        display_name=name,
        root_path=str(root),
        added_at="2026-06-13T00:00:00Z",
    )


def _sync_stanzas() -> None:
    """One declared-docs stanza per registered workspace."""
    from daecore.workspace.registry import load_registry as _load_registry
    from tests._authority_fixtures import (
        docs_source_stanza,
        sync_authority_with_registry,
    )
    sync_authority_with_registry({
        entry.workspace_id: docs_source_stanza(entry.workspace_id)
        for entry in _load_registry().workspaces
    })


def _write_doc(root: Path, name: str, body: str) -> Path:
    path = root / "docs" / name
    path.write_text(body, encoding="utf-8")
    return path


def _build(cfg, *, after_pipeline=None, **kwargs):
    """Build globally, optionally mutating sources in the pre-flip window."""
    real_pipeline = pipeline_mod.run_candidate_pipeline

    def _wrapped(*args, **kw):
        result = real_pipeline(*args, **kw)
        if after_pipeline is not None:
            after_pipeline()
        return result

    with mock.patch.dict(os.environ), \
            mock.patch.object(
                embedders, "make_embedder", return_value=_FakeEmbedder()
            ), \
            mock.patch.object(
                pipeline_mod, "run_candidate_pipeline", _wrapped
            ):
        os.environ.pop("DAECORE_CLASSIFIER_DIR", None)
        os.environ.pop("DAECORE_ALLOW_EMPTY_REBUILD", None)
        return global_build.build_global_index(cfg, load_registry(), **kwargs)


def _published_sources(index_path: Path) -> set[str]:
    conn = connections.open_db(index_path)
    try:
        return {
            str(row[0])
            for row in conn.execute(
                "SELECT DISTINCT source_path FROM chunks "
                "WHERE memory_id IS NULL"
            )
        }
    finally:
        conn.close()


def _published_content(index_path: Path) -> str:
    conn = connections.open_db(index_path)
    try:
        return "\n".join(
            conn.payloads.read([bytes.fromhex(row[0])])[0].decode('utf-8')
            for row in conn.execute(
                "SELECT content_ref FROM chunks WHERE memory_id IS NULL "
                "ORDER BY source_path"
            )
        )
    finally:
        conn.close()


def _one_workspace(tmp_path) -> tuple:
    root = tmp_path / "repo-a"
    _make_workspace(
        root,
        doc_name="a.md",
        body="# Alpha\n\nThe alpha document with enough body content for the "
             "section parser to index it as a real chunk.\n",
    )
    register_workspace(_entry("ws-a", root, "repo-a"))
    _sync_stanzas()
    return root, load_config(repo_root=root)


# ---------------------------------------------------------------------------
# The drift window is closed
# ---------------------------------------------------------------------------

def test_a_file_created_before_the_flip_is_published(tmp_path):
    # Fault model: publishing the admitted snapshot (today's drift NOTE) would
    # ship an index missing a file that existed at flip time.
    root, cfg = _one_workspace(tmp_path)

    result = _build(
        cfg,
        after_pipeline=lambda: _write_doc(
            root,
            "late.md",
            "# Late\n\nCreated after the candidate was built but before the "
            "pointer flip, so it must still be published.\n",
        ),
    )

    sources = _published_sources(cfg.index_path)
    assert any(s.endswith("late.md") for s in sources), sources
    assert any(s.endswith("a.md") for s in sources)
    # `add` reports these counts, so they describe what was published.
    conn = connections.open_db(cfg.index_path)
    try:
        assert result["workspace_chunks"] == profiles.get_workspace_chunk_counts(conn)
        assert result["chunk_count"] == profiles.get_chunk_count(conn)
    finally:
        conn.close()


def test_a_file_deleted_before_the_flip_does_not_reach_the_index(tmp_path):
    root, cfg = _one_workspace(tmp_path)
    _write_doc(
        root,
        "doomed.md",
        "# Doomed\n\nThis document is removed while the build runs and must "
        "not appear in the published generation.\n",
    )

    _build(
        cfg,
        after_pipeline=lambda: (root / "docs" / "doomed.md").unlink(),
    )

    sources = _published_sources(cfg.index_path)
    assert not any(s.endswith("doomed.md") for s in sources), sources
    assert any(s.endswith("a.md") for s in sources)


def test_a_backdated_edit_before_the_flip_is_reconciled(tmp_path):
    # THE killing oracle for the whole wave. The edit carries an OLD mtime, so
    # only a content-hash inventory can see it. Comparing timestamps instead of
    # bytes publishes the stale body and fails here.
    root, cfg = _one_workspace(tmp_path)

    def _backdated_rewrite():
        target = root / "docs" / "a.md"
        stale = os.stat(target).st_mtime - 86_400
        target.write_text(
            "# Alpha\n\nRECONCILEDBODY: the bytes changed while the build ran, "
            "but the modification time was set into the past.\n",
            encoding="utf-8",
        )
        os.utime(target, (stale, stale))

    _build(cfg, after_pipeline=_backdated_rewrite)

    assert "RECONCILEDBODY" in _published_content(cfg.index_path), (
        "a backdated pre-flip edit must be reconciled into the published index"
    )


# ---------------------------------------------------------------------------
# Publication state + evidence
# ---------------------------------------------------------------------------

def test_a_quiescent_build_seals_its_settled_inventory_and_reports_no_drift(
    tmp_path, capsys,
):
    _root, cfg = _one_workspace(tmp_path)

    _build(cfg)

    pointer = read_pointer(cfg.index_path)
    assert pointer is not None
    conn = connections.open_db(pointer.path)
    try:
        state = read_publication_state(conn)
    finally:
        conn.close()
    assert state is not None
    # Publication runs on past the flip (see test_publication_completion.py),
    # so a quiescent build lands on the terminal phase. What this test pins is
    # the pre-flip half's own product: the settled inventory it attested, bound
    # to the generation that earned it.
    assert state.phase == "complete"
    assert state.inventory_sha256 is not None
    assert state.generation == pointer.generation

    assert "census change" not in capsys.readouterr().err, (
        "with reconciliation running first, the drift note has nothing to add "
        "on a stable tree"
    )


def test_a_watcher_absent_build_still_reconciles_and_records_evidence(
    tmp_path, monkeypatch,
):
    # Watcher absence is missing EVIDENCE, never a gate: with no observer at all
    # the build must still reconcile a pre-flip change and publish. The memory
    # store watermark is likewise observed, never consumed.

    monkeypatch.setitem(sys.modules, "watchdog.observers", None)
    root, cfg = _one_workspace(tmp_path)
    snapshot = {
        "semantic_sha256": "b" * 64,
        "schema_version": "9",
        "record_count": 7,
        "projection_outbox_count": 2,
        "projection_outbox_max_seq": 41,
    }
    from daecore.memory.store import MemoryStore

    store = MemoryStore(cfg)
    store.remember("A durable memory makes the watermark subject real.")
    store.close()

    with mock.patch.object(
        MemoryStore, "read_identity_snapshot", return_value=dict(snapshot)
    ):
        _build(
            cfg,
            after_pipeline=lambda: _write_doc(
                root,
                "unwatched.md",
                "# Unwatched\n\nNo file-system event could possibly have been "
                "observed for this document, yet it must still be published.\n",
            ),
        )

    assert any(s.endswith("unwatched.md") for s in _published_sources(cfg.index_path))

    conn = connections.open_db(cfg.index_path)
    try:
        raw = metadata.get_meta(conn, "publication_evidence")
    finally:
        conn.close()
    assert raw is not None
    evidence = json.loads(raw)
    assert evidence["memory"]["record_count"] == 7
    assert evidence["memory"]["projection_outbox_count"] == 2
    assert evidence["memory"]["projection_outbox_max_seq"] == 41
    assert evidence["hint_coverage"] is False
    assert evidence["rounds"] >= 1
    assert evidence["applied_created"] == 1


def test_publication_evidence_tolerates_an_unavailable_memory_watermark(tmp_path):
    # A store that cannot report identity must not fail publication -- the
    # watermark is evidence, not a gate.
    _root, cfg = _one_workspace(tmp_path)
    from daecore.memory.store import MemoryStore

    store = MemoryStore(cfg)
    store.remember("A durable memory makes the watermark subject real.")
    store.close()

    with mock.patch.object(
        MemoryStore,
        "read_identity_snapshot",
        side_effect=RuntimeError("semantic identity is available only for the "
                                "encrypted store"),
    ):
        _build(cfg)

    conn = connections.open_db(cfg.index_path)
    try:
        evidence = json.loads(metadata.get_meta(conn, "publication_evidence"))
    finally:
        conn.close()
    assert evidence["memory"]["unavailable"]


# ---------------------------------------------------------------------------
# Abort before the flip, candidate retained
# ---------------------------------------------------------------------------

def test_never_settling_sources_abort_the_flip_and_keep_an_adoptable_candidate(
    tmp_path,
):
    # Non-quiescence must never destroy the candidate: the completed parse /
    # classify / embed work has to survive for the next build to adopt.
    root, cfg = _one_workspace(tmp_path)
    _build(cfg)
    pointer_before = read_pointer(cfg.index_path)
    assert pointer_before is not None

    churn = {"n": 0}
    real_capture = reconcile_mod.capture_current_inventory

    def _churning_capture(configs, **kwargs):
        configs = list(configs)
        churn["n"] += 1
        _write_doc(
            root,
            f"churn-{churn['n']}.md",
            f"# Churn {churn['n']}\n\nA new document lands on every single "
            "inventory capture, so the tree never settles.\n",
        )
        return real_capture(configs, **kwargs)

    with mock.patch.object(
        reconcile_mod, "capture_current_inventory", _churning_capture
    ):
        with pytest.raises(reconcile_mod.NonQuiescentSourcesError):
            _build(cfg)

    # The flip never happened.
    pointer_after = read_pointer(cfg.index_path)
    assert pointer_after is not None
    assert pointer_after.generation == pointer_before.generation

    # The candidate survives and the next build adopts it rather than paying
    # for the completed work again.
    candidate = generation_path(cfg.index_path, pointer_before.generation + 1)
    assert candidate.exists(), "non-quiescence must never discard the candidate"

    resumed = _build(cfg)
    assert resumed["metrics"]["candidate_adopted"] is True
    assert read_pointer(cfg.index_path).generation == pointer_before.generation + 1


def test_reconciling_away_every_chunk_still_refuses_to_wipe_the_index(tmp_path):
    # Reconciliation runs AFTER the destructive-publish refusal already passed on
    # the pre-reconcile candidate, so it can empty a candidate that was checked
    # while it was still populated. The refusal has to be re-evaluated on what
    # will actually be published, or deleting every source mid-build silently
    # wipes a populated index.
    root, cfg = _one_workspace(tmp_path)
    _build(cfg)
    pointer_before = read_pointer(cfg.index_path)
    assert pointer_before is not None
    live_bytes = pointer_before.path.read_bytes()

    with pytest.raises(discovery.EmptyRebuildError):
        _build(
            cfg,
            after_pipeline=lambda: (root / "docs" / "a.md").unlink(),
        )

    pointer_after = read_pointer(cfg.index_path)
    assert pointer_after is not None
    assert pointer_after.generation == pointer_before.generation
    assert pointer_after.path.read_bytes() == live_bytes, (
        "a reconcile that empties the candidate must not wipe a populated index"
    )


def test_an_unreadable_capture_aborts_the_flip_and_keeps_the_candidate(tmp_path):
    from daecore.retrieval.build.inventory import InventoryUnreadableError

    _root, cfg = _one_workspace(tmp_path)
    _build(cfg)
    pointer_before = read_pointer(cfg.index_path)
    assert pointer_before is not None

    def _unreadable(_configs, **_kwargs):
        raise InventoryUnreadableError("source file is not readable: docs/a.md")

    with mock.patch.object(
        reconcile_mod, "capture_current_inventory", _unreadable
    ):
        with pytest.raises(InventoryUnreadableError, match="not readable"):
            _build(cfg)

    assert read_pointer(cfg.index_path).generation == pointer_before.generation
    assert generation_path(cfg.index_path, pointer_before.generation + 1).exists()


# ---------------------------------------------------------------------------
# Scope boundary
# ---------------------------------------------------------------------------

def test_the_scoped_workspace_path_never_re_attests_publication(tmp_path):
    # Only the global leased build reconciles. The scoped path snapshots the
    # served generation (so it inherits that generation's publication row) but
    # must never run the loop or mint a fresh attestation of its own -- it is
    # not the publication authority. A carried-over attestation is exactly what
    # the post-flip wave has to distinguish from one this generation earned.
    root, cfg = _one_workspace(tmp_path)
    second = tmp_path / "repo-b"
    _make_workspace(
        second,
        doc_name="b.md",
        body="# Bravo\n\nA second workspace so the scoped path is not simply "
             "promoted to a full global rebuild.\n",
    )
    register_workspace(_entry("ws-b", second, "repo-b"))
    _sync_stanzas()
    _build(cfg)

    def _publication_state():
        pointer = read_pointer(cfg.index_path)
        assert pointer is not None
        conn = connections.open_db(pointer.path)
        try:
            return read_publication_state(conn)
        finally:
            conn.close()

    before = _publication_state()
    assert before is not None

    _write_doc(root, "extra.md", "# Extra\n\nAdded before the scoped update.\n")
    with mock.patch.dict(os.environ), mock.patch.object(
        embedders, "make_embedder", return_value=_FakeEmbedder()
    ):
        os.environ.pop("DAECORE_CLASSIFIER_DIR", None)
        workspace_build.build_workspace_index(cfg, load_registry(), "ws-a")

    after = _publication_state()
    assert after == before, (
        "a scoped update must carry the copied attestation forward untouched, "
        "never mint a new one"
    )
