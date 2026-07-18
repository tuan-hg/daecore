"""End-to-end build of the shared global multi-workspace index.

Exercises `build_global_index` over real sqlite-vec with a patched
deterministic embedder + no classifier (unit builds must never load a real
model). The load-bearing invariant: a full rebuild reconstructs every
registered workspace, so absorbing B can never drop A.
"""
from __future__ import annotations

import os
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from daecore import storage
from daecore.config import load_config
from daecore.retrieval import indexer
from daecore.storage.index_generations import (
    generation_path,
    read_pointer,
)
from daecore.workspace.registry import (
    WorkspaceEntry,
    load_registry,
    register_workspace,
)

_TEST_FACETS = ('trap', 'decision', 'constraint', 'mechanism', 'procedure')

def _remember_typed(store, content, types, **kw):
    """Write a record with EXACTLY `types` as its facet set, deterministically."""
    posteriors = {f: (0.95 if f in types else 0.02) for f in _TEST_FACETS}
    return store.remember(
        content, types=list(types), facet_posteriors=posteriors,
        classifier_version='test-clf', tau_version='test-tau', **kw,
    )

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
        'recursive = true\nglob = "*.md"\n',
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
    # build_global_index installs generationally (index.db.gen-NNNN + pointer
    # flip) and encrypts fresh installs. The storage boundary resolves both the
    # pointer and the installation-global index key.
    conn = storage.open_db(index_path)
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


def test_no_registry_is_global_not_single_repo(tmp_path):
    # Global-only: with no absorbed workspaces the config is STILL global -- the
    # single-repo / per-repo-index mode is gone. is_global True, signature set.
    a = tmp_path / "solo"
    _make_workspace(a, doc_name="x.md", body="# X\n\nSolo content.\n")
    assert load_registry().workspaces == ()
    cfg = load_config(a / "daecore.toml", repo_root=a)
    assert cfg.is_global is True
    assert cfg.registry_signature is not None


def test_warm_global_rebuild_reuses_facet_and_memory_caches(tmp_path):
    # A warm global rebuild (N=1 workspace) reuses classifier facet stamps +
    # memory vectors — the global core mirror of
    # test_facet_ingest::test_warm_rebuild_reuses_facet_cache_skips_classifier
    # and test_warm_rebuild_reuses_memory_embed_cache, but via build_global_index.
    #
    # The facet cache is keyed by the STORED,
    # workspace-SCOPED chunk id, so the warm hit only lands if the per-workspace
    # classify threads workspace_id into its chunk_id lookup. A bare port (3-arg
    # key) silently dead-caches → the classifier re-runs on the warm build.
    from daecore.inference.comprehension_classifier import FacetStamps
    from daecore.memory import MemoryStore

    a = tmp_path / "repo-a"
    # An unlabeled note (no frontmatter type:) → has no deterministic facet, so
    # it routes to the classifier; that makes it the cacheable probe.
    _make_workspace(
        a, doc_name="freeform.md",
        body="# Notes\n\nSome free-form notes about a decision reached during "
             "the meeting today, with enough body to index as a real chunk.\n",
    )
    register_workspace(_entry("ws-a", a, "repo-a"))
    cfg = load_config(a / "daecore.toml", repo_root=a)
    assert cfg.is_global is True

    # A memory record exercises the memory-embed cache half.
    store = MemoryStore(cfg)
    mem_text = ("Durable note: webhook retries need idempotency keys to avoid "
                "duplicate ledger writes.")
    _remember_typed(store, mem_text, ["observation"])

    calls = {"n": 0}
    seen: list[str] = []

    class _CountingClassifier:
        version = "stub@1"
        tau_version = "stub-tau"

        def classify_batch(self, texts, *, on_progress=None):
            calls["n"] += len(texts)
            return [
                FacetStamps(content_types=("mechanism",), posteriors={"mechanism": 0.7},
                            classifier_version="stub@1", tau_version="stub-tau")
                for _ in texts
            ]

    class _RecordingEmbedder:
        def embed(self, texts, batch_size=None, parallel=None):
            seen.extend(texts)
            return [np.ones(_DIM, dtype=np.float32) for _ in texts]

    def _build():
        with mock.patch.dict(os.environ), \
             mock.patch.object(indexer, "make_embedder",
                               return_value=_RecordingEmbedder()), \
             mock.patch.object(indexer, "_load_ingest_classifier",
                               return_value=_CountingClassifier()):
            os.environ.pop("DAECORE_COMPREHENSION_CLASSIFIER_DIR", None)
            return indexer.build_global_index(cfg, load_registry())

    # Cold build: classifier runs, memory content is embedded.
    _build()
    assert calls["n"] > 0, "cold global build must invoke the classifier"
    assert mem_text in seen, "cold global build must embed the memory content"
    rows = _chunks_by_workspace(cfg.index_path)
    assert rows.get("ws-a", 0) >= 1

    # Warm build (no content change): both caches must hit.
    calls["n"] = 0
    seen.clear()
    _build()
    assert calls["n"] == 0, (
        "warm global rebuild must reuse cached facets (workspace-scoped key), "
        "not re-invoke the classifier"
    )
    assert mem_text not in seen, (
        "warm global rebuild must reuse the cached memory vector, not re-embed it"
    )
    # Defense-in-depth: the cache must not just be HIT, the stamp must LAND —
    # a warm rebuild that skips the classifier but drops the facet stamp would
    # pass the skip assertions above with a null-faceted index.
    conn = storage.open_db(cfg.index_path)
    try:
        cts = {
            r[0]
            for r in conn.execute(
                "SELECT content_type FROM chunks "
                "WHERE workspace_id='ws-a' AND memory_class='corpus'"
            )
        }
    finally:
        conn.close()
    assert "mechanism" in cts, (
        "warm rebuild must re-apply the cached classifier stamp, not leave NULL"
    )


def test_clamp_change_invalidates_warm_cache_but_same_geometry_still_reuses(
    tmp_path, monkeypatch,
):
    # Regression for the self-defeating staleness detector (Tier-1 finding): a
    # dense sequence-budget/clamp change (embedder model id + dim UNCHANGED)
    # flips `index_signature()` (it folds `embedder_max_seq` -- see
    # test_index_signature_geometry.py), so the index correctly reads STALE.
    # But `_read_existing_embeddings` used to key ONLY on model-id/dim, so a
    # PLAIN rebuild (`build_global_index`, the `daecore refresh` entry point --
    # NOT `--reembed-only`) warm-reused the old-clamp vectors for every
    # unchanged chunk, then unconditionally overwrote `config_hash` to the new
    # signature -- silently re-hiding the drift and permanently mixing
    # truncation geometries on the deep tail. This pins:
    #   1. a clamp-only change forces every existing chunk back through the
    #      embedder on the very next PLAIN rebuild (no more silent reuse);
    #   2. a rebuild at the SAME clamp still warm-reuses -- the shipped
    #      warm-rebuild perf optimization must not regress.
    from daecore.config import schema as _schema

    a = tmp_path / "repo-a"
    _make_workspace(
        a, doc_name="a.md",
        body="# Alpha\n\nThe alpha workspace documentation, with enough body "
             "content for the section parser to index it as a real chunk.\n",
    )
    register_workspace(_entry("ws-a", a, "repo-a"))
    cfg = load_config(a / "daecore.toml", repo_root=a)

    seen: list[str] = []

    class _RecordingEmbedder:
        def embed(self, texts, batch_size=None, parallel=None):
            seen.extend(texts)
            return [np.ones(_DIM, dtype=np.float32) for _ in texts]

    def _build():
        with mock.patch.dict(os.environ), mock.patch.object(
            indexer, "make_embedder", return_value=_RecordingEmbedder()
        ):
            os.environ.pop("DAECORE_COMPREHENSION_CLASSIFIER_DIR", None)
            return indexer.build_global_index(cfg, load_registry())

    # Cold build at clamp=512 (no live index yet -- nothing to warm-reuse from).
    monkeypatch.setattr(_schema, "_effective_embedder_max_seq", lambda _m: 512)
    result_cold = _build()
    assert result_cold["cached"] == 0
    assert result_cold["embedded"] >= 1
    cold_embedded = result_cold["embedded"]
    assert any("Alpha" in t for t in seen), "cold build must embed the real content"

    # --- Control: a SAME-geometry rebuild must still warm-reuse (no regression
    # of the shipped warm-rebuild optimization). ---
    seen.clear()
    result_same = _build()
    assert result_same["embedded"] == 0, (
        "a same-geometry rebuild must not re-embed any unchanged chunk"
    )
    assert result_same["cached"] >= 1, (
        "a same-geometry rebuild must warm-reuse the existing vectors"
    )
    assert seen == [], "a same-geometry rebuild must never invoke the embedder"

    # --- The fix under test: a clamp-ONLY change (embedder model id + dim
    # unchanged) must fully invalidate the warm cache on the next PLAIN
    # rebuild, not silently reuse the old-clamp vectors. ---
    monkeypatch.setattr(_schema, "_effective_embedder_max_seq", lambda _m: 1024)
    seen.clear()
    result_clamped = _build()
    assert result_clamped["cached"] == 0, (
        "a dense sequence-budget/clamp change must fully invalidate the warm "
        "embedding cache -- reusing old-clamp vectors here is exactly the "
        "self-defeating staleness-detector bug this test pins"
    )
    assert result_clamped["embedded"] == cold_embedded, (
        "every previously-embedded chunk must be RE-EMBEDDED at the new clamp"
    )
    assert any("Alpha" in t for t in seen), (
        "the embedder must actually run over the pre-existing content again, "
        "not just report a re-embed count"
    )


# ---------------------------------------------------------------------------
# Build-core contracts re-homed from the deleted single-repo `_build_index_core`.
# These pinned snapshot/restore + empty-guard on the old in-place core; the
# SOLE core (`build_global_index` / `build_index`) now uses the generational
# build-then-pointer-flip install (`daecore.storage.index_generations`),
# strictly safer than a temp-build + rename-swap, so the same contracts —
# "a failed or empty rebuild never destroys a working index" — are re-pinned
# here on the global path.
# ---------------------------------------------------------------------------


def test_build_global_raise_mid_build_leaves_live_index_untouched(tmp_path):
    # Atomicity: a mid-build failure (embedder raises) must NOT touch the
    # serving generation. The global core builds into a fresh GENERATION file
    # (index.db.gen-NNNN) and only installs it via an atomic pointer flip on
    # success (daecore.storage.index_generations); a failure discards the
    # generation and never writes the serving file at all, so the serving
    # generation is byte-identical and the pointer still names it.
    a = tmp_path / "repo-a"
    _make_workspace(
        a, doc_name="a.md",
        body="# Alpha\n\nThe alpha workspace documentation, with enough body "
             "content for the section parser to index it as a real chunk.\n",
    )
    register_workspace(_entry("ws-a", a, "repo-a"))
    cfg = load_config(a / "daecore.toml", repo_root=a)

    # Seed a populated live index via a clean build.
    _build_global(cfg, load_registry())
    assert _chunks_by_workspace(cfg.index_path).get("ws-a", 0) >= 1
    ptr_before = read_pointer(cfg.index_path)
    assert ptr_before is not None
    live_bytes = ptr_before.path.read_bytes()

    class _RaisingEmbedder:
        def embed(self, texts, batch_size=None, parallel=None):
            raise RuntimeError("simulated mid-build embed failure")

    # Edit the doc so the warm cache misses → the embedder is invoked → raises.
    (a / "docs" / "a.md").write_text(
        "# Alpha v2\n\nCompletely different body content so no cached embedding "
        "is reused and the embedder must run, then explode mid-build.\n",
        encoding="utf-8",
    )
    with mock.patch.dict(os.environ), mock.patch.object(
        indexer, "make_embedder", return_value=_RaisingEmbedder()
    ):
        os.environ.pop("DAECORE_COMPREHENSION_CLASSIFIER_DIR", None)
        with pytest.raises(RuntimeError):
            indexer.build_global_index(cfg, load_registry())

    # The pointer must still name the pre-failure generation, byte-identical —
    # the failed build's target was never installed.
    ptr_after = read_pointer(cfg.index_path)
    assert ptr_after is not None
    assert ptr_after.generation == ptr_before.generation, (
        "a mid-build failure must leave the serving generation installed unchanged"
    )
    assert ptr_after.path.read_bytes() == live_bytes, (
        "a mid-build failure must leave the serving generation byte-identical"
    )
    # No orphan generation left behind from the failed build — begin_generation
    # reserved gen N+1 as the target; a failure must discard it, not orphan it.
    orphan = generation_path(cfg.index_path, ptr_before.generation + 1)
    assert not orphan.exists(), "the failed generation must be discarded, not orphaned"


def test_build_global_zero_chunks_over_populated_raises_and_preserves(tmp_path):
    # Empty-rebuild guard: a rebuild that yields 0 chunks over a populated index
    # must raise EmptyRebuildError and leave the live index intact.
    a = tmp_path / "repo-a"
    _make_workspace(
        a, doc_name="a.md",
        body="# Alpha\n\nThe alpha workspace documentation, with enough body "
             "content for the section parser to index it as a real chunk.\n",
    )
    register_workspace(_entry("ws-a", a, "repo-a"))
    cfg = load_config(a / "daecore.toml", repo_root=a)
    _build_global(cfg, load_registry())
    assert _chunks_by_workspace(cfg.index_path).get("ws-a", 0) >= 1
    ptr_before = read_pointer(cfg.index_path)
    assert ptr_before is not None
    live_bytes = ptr_before.path.read_bytes()

    # Empty the workspace's sources so the rebuild parses 0 chunks.
    (a / "docs" / "a.md").unlink()

    with mock.patch.dict(os.environ), mock.patch.object(
        indexer, "make_embedder", return_value=_FakeEmbedder()
    ):
        os.environ.pop("DAECORE_COMPREHENSION_CLASSIFIER_DIR", None)
        os.environ.pop("DAECORE_ALLOW_EMPTY_REBUILD", None)
        with pytest.raises(indexer.EmptyRebuildError):
            indexer.build_global_index(cfg, load_registry())

    ptr_after = read_pointer(cfg.index_path)
    assert ptr_after is not None
    assert ptr_after.generation == ptr_before.generation
    assert ptr_after.path.read_bytes() == live_bytes, (
        "a 0-chunk rebuild must not wipe a populated index"
    )


def test_build_global_zero_chunks_allowed_with_override(tmp_path):
    # DAECORE_ALLOW_EMPTY_REBUILD=1 lets a 0-chunk rebuild swap in over a
    # populated index (explicit operator opt-out).
    a = tmp_path / "repo-a"
    _make_workspace(
        a, doc_name="a.md",
        body="# Alpha\n\nThe alpha workspace documentation, with enough body "
             "content for the section parser to index it as a real chunk.\n",
    )
    register_workspace(_entry("ws-a", a, "repo-a"))
    cfg = load_config(a / "daecore.toml", repo_root=a)
    _build_global(cfg, load_registry())
    (a / "docs" / "a.md").unlink()

    with mock.patch.dict(os.environ), mock.patch.object(
        indexer, "make_embedder", return_value=_FakeEmbedder()
    ):
        os.environ.pop("DAECORE_COMPREHENSION_CLASSIFIER_DIR", None)
        os.environ["DAECORE_ALLOW_EMPTY_REBUILD"] = "1"
        result = indexer.build_global_index(cfg, load_registry())
    assert result["chunk_count"] == 0


def test_build_index_wrapper_raises_without_registry(tmp_path):
    # The `build_index` convenience wrapper requires an absorbed workspace.
    # With no registry it raises (the deliberate-intake contract: absorb first).
    a = tmp_path / "solo"
    _make_workspace(a, doc_name="x.md", body="# X\n\nSolo content.\n")
    assert load_registry().workspaces == ()
    cfg = load_config(a / "daecore.toml", repo_root=a)
    with pytest.raises(indexer.EmptyRebuildError):
        indexer.build_index(cfg)


def test_build_index_into_builds_dest_and_warm_caches(tmp_path):
    # build_index_into is the out-of-place sibling of build_global_index (the
    # daemon warmup-swap path): it routes the SOLE core into dest_path, warm-
    # caching embeddings from the live index. Pin the SUCCESS path (the raise
    # path is covered in test_indexer_scanner_unavailable): chunks land in dest,
    # duration is recorded, and a second build into a fresh dest reuses the warm
    # cache from the live index instead of cold re-embedding.
    a = tmp_path / "repo-a"
    _make_workspace(
        a, doc_name="a.md",
        body="# Alpha\n\nThe alpha workspace documentation, with enough body "
             "content for the section parser to index it as a real chunk.\n",
    )
    register_workspace(_entry("ws-a", a, "repo-a"))
    cfg = load_config(a / "daecore.toml", repo_root=a)

    # Seed the live index so the out-of-place build has a warm cache to read.
    _build_global(cfg, load_registry())
    assert _chunks_by_workspace(cfg.index_path).get("ws-a", 0) >= 1

    dest = tmp_path / "home" / "warm.db"
    with mock.patch.dict(os.environ), mock.patch.object(
        indexer, "make_embedder", return_value=_FakeEmbedder()
    ):
        os.environ.pop("DAECORE_COMPREHENSION_CLASSIFIER_DIR", None)
        result = indexer.build_index_into(cfg, str(dest))

    # Chunks landed in dest (NOT the live index path), tagged ws-a.
    assert dest.exists()
    assert _chunks_by_workspace(dest).get("ws-a", 0) >= 1
    assert indexer.LAST_INDEX_DURATION_MS_META in result
    # Warm cache from the live index was reused (no cold re-embed of every chunk).
    assert result.get("cached", 0) >= 1, (
        "out-of-place build must reuse the live index's warm embedding cache"
    )


def test_build_index_wrapper_records_duration(tmp_path):
    # The wrapper records last-index duration metadata for health, same as the
    # old single-repo build_index did.
    from daecore import storage

    a = tmp_path / "repo-a"
    _make_workspace(
        a, doc_name="a.md",
        body="# Alpha\n\nThe alpha workspace documentation, with enough body "
             "content for the section parser to index it as a real chunk.\n",
    )
    register_workspace(_entry("ws-a", a, "repo-a"))
    cfg = load_config(a / "daecore.toml", repo_root=a)
    with mock.patch.dict(os.environ), mock.patch.object(
        indexer, "make_embedder", return_value=_FakeEmbedder()
    ):
        os.environ.pop("DAECORE_COMPREHENSION_CLASSIFIER_DIR", None)
        result = indexer.build_index(cfg)
    assert indexer.LAST_INDEX_DURATION_MS_META in result
    conn = storage.open_db(str(cfg.index_path))
    try:
        stored = storage.get_meta(conn, indexer.LAST_INDEX_DURATION_MS_META)
    finally:
        conn.close()
    assert stored is not None


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _ambient_operation_authority(index_and_store_write_authority):
    """Run every test in this module under the registered store+index
    write capability; index builds and store seeding reach guarded
    writers that refuse without an admitted operation."""
    yield
