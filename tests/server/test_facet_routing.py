"""Facet-routed recall — unit + composition tests.

Coverage:
  - SemanticSearcher._rowids_for_facets: content_types set-membership filters,
    AND-combined lifecycle/authority filters, relaxed no-filter guard.
  - hybrid_search(facet_rowids=...): result set restricted to allowed facet
    chunks.
  - recall_risks routes by content_types set-membership (∋ 'trap'), a
    stamped pre-filter — no query-time discriminator.
  - the 5 facet tools (decisions/constraints/mechanism/procedure/risks)
    register by default (no flag).

All DB tests use the real sqlite-vec extension and a patched deterministic
embedder, mirroring the harness in tests/indexing/test_facet_ingest.py.
"""
from __future__ import annotations

import inspect
import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from daecore import storage
from daecore.config import (
    Config,
    FusionConfig,
    GraphConfig,
    LiveReindexConfig,
    SourceConfig,
)
from daecore.retrieval import indexer
from daecore.retrieval.searcher import SemanticSearcher
from daecore.storage.index_generations import resolve_index_path

# ---------------------------------------------------------------------------
# Deterministic 768-d embedder — same as test_facet_ingest.py
# ---------------------------------------------------------------------------

_DIM = 768
_AXIS = {"decision": 0, "rule": 1, "trap": 2, "pattern": 3, "other": 4}
_EMBEDDER_LABEL = "BAAI/bge-base-en-v1.5"


def _vec_for(text: str) -> np.ndarray:
    v = np.zeros(_DIM, dtype=np.float32)
    t = text.lower()
    if "decision" in t or "choice" in t or "choos" in t:
        v[_AXIS["decision"]] = 1.0
    elif "rule" in t or "must" in t:
        v[_AXIS["rule"]] = 1.0
    elif "incident" in t or "error" in t or "root cause" in t:
        v[_AXIS["trap"]] = 1.0
    elif "pattern" in t:
        v[_AXIS["pattern"]] = 1.0
    else:
        v[_AXIS["other"]] = 1.0
    return v


class _FakeEmbedder:
    def embed(self, texts, batch_size=None, parallel=None):
        return [_vec_for(t) for t in texts]


def _make_config(repo: Path) -> Config:
    return Config(
        repo_root=repo,
        config_path=None,
        index_path=repo / "index.db",
        embedder_model=_EMBEDDER_LABEL,
        reranker_model="jinaai/jina-reranker-v1-turbo-en",
        fusion=FusionConfig(),
        sources=(
            SourceConfig(
                name="docs",
                path_glob="docs/**/*.md",
                parser="auto",
                recursive=True,
            ),
        ),
        graph=GraphConfig(),
        live_reindex=LiveReindexConfig(),
        overrides=(),
        # The composition test seeds via the SOLE global core, which tags
        # chunks with this id; the facet/source readers are workspace-agnostic.
        workspace_id="ws-a",
    )


# ---------------------------------------------------------------------------
# Shared DB builder: inserts chunks with explicit facet columns via raw SQL
# (bypassing the full indexer pipeline to control facet values precisely).
# ---------------------------------------------------------------------------

def _build_facet_db(db_path: Path) -> None:
    """Create a schema-v12 DB with four chunks with distinct facet tags."""
    conn = storage.open_db(str(db_path))
    try:
        storage.init_schema(conn, embed_dim=_DIM)
        storage.set_meta(conn, "embedder_model", _EMBEDDER_LABEL)
        storage.set_meta(conn, "embedder_dim", str(_DIM))
        storage.set_meta(conn, "schema_version", str(storage.SCHEMA_VERSION))
        storage.set_meta(conn, "indexed_at", str(int(time.time())))

        now = int(time.time())
        _chunks = [
            # (content_type, lifecycle_state, authority, content_keyword)
            ("decision", "active",   "team-a", "decision choice"),
            ("constraint", "active", "team-a", "rule must follow"),
            ("trap",     "resolved", "team-b", "incident error root cause fix"),
            ("trap",     "active",   "team-b", "pattern reuse"),
        ]
        for ct, lc, auth, kw in _chunks:
            chunk = {
                "source": "docs",
                "source_path": f"docs/{ct}-{kw[:6]}.md",
                "section_path": f"## {ct.title()}",
                "content": f"Content for {kw}.",
                "date": None,
                "type": None,
                "title": ct.title(),
                "content_type": ct,
                "content_types": [ct],
                "lifecycle_state": lc,
                "authority": auth,
            }
            storage.insert_chunk(conn, chunk=chunk, embedding=_vec_for(kw), now_epoch=now)
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Helper: open SemanticSearcher on the test DB
# ---------------------------------------------------------------------------

def _open_searcher(db_path: Path) -> SemanticSearcher:
    # Resolve the logical base path to its currently-served generation file
    # first: SemanticSearcher._load() gates on Path(db_path).exists() BEFORE
    # calling storage.open_db (which self-resolves the pointer), so passing
    # the unresolved base path leaves conn=None once a build has moved to
    # the generational index.db.gen-NNNN + pointer layout. A no-op when no
    # pointer exists yet (the raw _build_facet_db/_build_authority_db
    # fixtures write directly to the bare path).
    return SemanticSearcher(
        str(resolve_index_path(db_path)), embedder_model=_EMBEDDER_LABEL
    )


# ===========================================================================
# _rowids_for_facets — filter semantics
# ===========================================================================

class RowidsForFacetsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "index.db"
        _build_facet_db(self.db_path)
        self.s = _open_searcher(self.db_path)

    def tearDown(self) -> None:
        self.s.close()
        self._tmp.cleanup()

    def test_single_content_type_returns_matching_rowids(self) -> None:
        rowids = self.s._rowids_for_facets(["decision"])
        # Only the decision chunk should be in the result set.
        self.assertEqual(len(rowids), 1)
        # Verify those rowids actually have content_type='decision'.
        for rid in rowids:
            row = self.s.conn.execute(
                "SELECT content_type FROM chunks WHERE rowid = ?", (rid,)
            ).fetchone()
            self.assertEqual(row["content_type"], "decision")

    def test_multiple_content_types_returns_union(self) -> None:
        rowids = self.s._rowids_for_facets(["decision", "constraint"])
        self.assertEqual(len(rowids), 2)

    def test_lifecycle_filter_narrows_result(self) -> None:
        # One trap chunk is "resolved", the other is "active"; decision/rule are
        # also "active".  Filtering trap+rule+decision by lifecycle="resolved"
        # returns only the one resolved trap chunk — the lifecycle filter narrows.
        rowids = self.s._rowids_for_facets(["trap", "constraint", "decision"], lifecycle="resolved")
        self.assertEqual(len(rowids), 1)

    def test_lifecycle_filter_matches(self) -> None:
        rowids = self.s._rowids_for_facets(["trap"], lifecycle="resolved")
        self.assertEqual(len(rowids), 1)

    def test_authority_filter_narrows_result(self) -> None:
        # decision and rule are team-a; both trap chunks are team-b.
        rowids = self.s._rowids_for_facets(["decision", "constraint", "trap"], authority="team-a")
        self.assertEqual(len(rowids), 2)

    def test_lifecycle_and_authority_and_combined(self) -> None:
        # trap: resolved + team-b → 1 hit.
        rowids = self.s._rowids_for_facets(["trap"], lifecycle="resolved", authority="team-b")
        self.assertEqual(len(rowids), 1)

    def test_lifecycle_and_authority_mismatch(self) -> None:
        # trap: resolved but team-a → 0 hits (authority mismatch).
        rowids = self.s._rowids_for_facets(["trap"], lifecycle="resolved", authority="team-a")
        self.assertEqual(len(rowids), 0)

    def test_empty_content_types_returns_empty(self) -> None:
        rowids = self.s._rowids_for_facets([])
        self.assertEqual(rowids, set())

    def test_no_filters_at_all_returns_empty(self) -> None:
        # Relaxed guard: no content_types AND no lifecycle/authority/memory_classes
        # → empty set (never return the whole corpus as a "facet").
        self.assertEqual(self.s._rowids_for_facets(None), set())
        self.assertEqual(self.s._rowids_for_facets([]), set())

    def test_result_is_cached(self) -> None:
        rowids1 = self.s._rowids_for_facets(["constraint"])
        rowids2 = self.s._rowids_for_facets(["constraint"])
        self.assertIs(rowids1, rowids2)

    def test_cache_key_includes_lifecycle_and_authority(self) -> None:
        r1 = self.s._rowids_for_facets(["trap"], lifecycle="resolved")
        r2 = self.s._rowids_for_facets(["trap"], lifecycle="active")
        self.assertIsNot(r1, r2)
        self.assertNotEqual(r1, r2)

    def test_invalidate_caches_clears_facet_cache(self) -> None:
        self.s._rowids_for_facets(["decision"])
        self.assertGreater(len(self.s._facet_rowids_cache), 0)
        self.s.invalidate_caches()
        self.assertEqual(len(self.s._facet_rowids_cache), 0)


def _build_authority_db(db_path: Path) -> None:
    """Schema DB with three pattern chunks differing only by authority:
    one NULL (unstamped — the default no-roots case), one 'local', one
    'canonical'. Used to pin the NULL-as-canonical filter semantics.
    """
    conn = storage.open_db(str(db_path))
    try:
        storage.init_schema(conn, embed_dim=_DIM)
        storage.set_meta(conn, "embedder_model", _EMBEDDER_LABEL)
        storage.set_meta(conn, "embedder_dim", str(_DIM))
        storage.set_meta(conn, "schema_version", str(storage.SCHEMA_VERSION))
        storage.set_meta(conn, "indexed_at", str(int(time.time())))
        now = int(time.time())
        _rows = [
            ("docs/null.md", None),
            ("docs/local.md", "local"),
            ("docs/canonical.md", "canonical"),
        ]
        for path, auth in _rows:
            storage.insert_chunk(
                conn,
                chunk={
                    "source": "docs",
                    "source_path": path,
                    "section_path": "## P",
                    "content": "A pattern note.",
                    "date": None,
                    "type": None,
                    "title": path,
                    "content_type": "trap",
                    "content_types": ["trap"],
                    "lifecycle_state": "active",
                    "authority": auth,
                },
                embedding=_vec_for("pattern"),
                now_epoch=now,
            )
        conn.commit()
    finally:
        conn.close()


class RowidsForFacetsCanonicalNullTests(unittest.TestCase):
    """authority='canonical' must also match NULL-authority chunks (the
    epistemic bridge treats None as canonical), while authority='local'
    keeps the strict exact-match semantics.
    """

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "auth.db"
        _build_authority_db(self.db_path)
        self.s = _open_searcher(self.db_path)

    def tearDown(self) -> None:
        self.s.close()
        self._tmp.cleanup()

    def _authorities(self, rowids) -> set:
        out = set()
        for rid in rowids:
            row = self.s.conn.execute(
                "SELECT authority FROM chunks WHERE rowid = ?", (rid,)
            ).fetchone()
            out.add(row["authority"])
        return out

    def test_canonical_includes_null_rows(self) -> None:
        rowids = self.s._rowids_for_facets(["trap"], authority="canonical")
        # The NULL chunk AND the explicit-canonical chunk both match; the
        # 'local' chunk does not.
        self.assertEqual(len(rowids), 2)
        self.assertEqual(self._authorities(rowids), {None, "canonical"})

    def test_local_excludes_null_and_canonical(self) -> None:
        rowids = self.s._rowids_for_facets(["trap"], authority="local")
        self.assertEqual(len(rowids), 1)
        self.assertEqual(self._authorities(rowids), {"local"})

    def test_canonical_and_local_have_distinct_cache_entries(self) -> None:
        r_canon = self.s._rowids_for_facets(["trap"], authority="canonical")
        r_local = self.s._rowids_for_facets(["trap"], authority="local")
        self.assertIsNot(r_canon, r_local)
        self.assertNotEqual(r_canon, r_local)


# ===========================================================================
# hybrid_search(facet_rowids=...) — result restricted to facet set
# ===========================================================================

class HybridSearchFacetRowidsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "index.db"
        _build_facet_db(self.db_path)
        self.s = _open_searcher(self.db_path)

    def tearDown(self) -> None:
        self.s.close()
        self._tmp.cleanup()

    def test_facet_rowids_restricts_results_to_allowed_set(self) -> None:
        # Restrict to the decision chunk only.
        decision_rowids = self.s._rowids_for_facets(["decision"])
        query_emb = _vec_for("decision choice")
        results = self.s.hybrid_search(
            "decision choice",
            query_emb,
            top_k=10,
            top_n=20,
            dense_threshold=-1.0,
            facet_rowids=decision_rowids,
        )
        for r in results:
            self.assertEqual(
                r.get("content_type"), "decision",
                f"Unexpected content_type in facet-filtered result: {r}",
            )

    def test_facet_rowids_none_returns_all_chunks(self) -> None:
        query_emb = _vec_for("decision")
        results = self.s.hybrid_search(
            "decision",
            query_emb,
            top_k=10,
            top_n=20,
            dense_threshold=-1.0,
            facet_rowids=None,
        )
        # All 4 chunks should be reachable with no filter.
        self.assertGreater(len(results), 1)

    def test_facet_rowids_intersects_with_source_filter(self) -> None:
        # source_filter="docs" (all chunks) AND facet=rule → only rule chunk.
        rule_rowids = self.s._rowids_for_facets(["constraint"])
        query_emb = _vec_for("rule must follow")
        results = self.s.hybrid_search(
            "rule must follow",
            query_emb,
            source_filter="docs",
            top_k=10,
            top_n=20,
            dense_threshold=-1.0,
            facet_rowids=rule_rowids,
        )
        self.assertGreater(len(results), 0)
        for r in results:
            self.assertEqual(r.get("content_type"), "constraint")

    def test_empty_facet_rowids_returns_empty(self) -> None:
        query_emb = _vec_for("decision")
        results = self.s.hybrid_search(
            "decision",
            query_emb,
            top_k=10,
            top_n=20,
            dense_threshold=-1.0,
            facet_rowids=set(),
        )
        self.assertEqual(list(results), [])

    def test_facet_restriction_survives_adaptive_expansion(self) -> None:
        # Regression: the adaptive top-k ladder must not leak non-facet chunks.
        #
        # Restrict to the lone decision chunk, but query on the RULE axis so
        # the decision chunk's dense cosine is 0.0 (< the 0.55 low_confidence
        # threshold) — the adaptive ladder fires and re-runs the search wider.
        # If that re-run drops facet_rowids it runs unfiltered, and the rule
        # chunk (dense 1.0 against this query) leaks into the result set.
        # dense_threshold=-1.0 keeps the weak decision hit so the first pass
        # under-fills with a low top score rather than returning empty.
        decision_rowids = self.s._rowids_for_facets(["decision"])
        query_emb = _vec_for("rule must follow")
        os.environ.pop("DAECORE_ADAPTIVE_TOPK", None)  # default-on
        results = self.s.hybrid_search(
            "rule must follow",
            query_emb,
            top_k=3,
            top_n=20,
            dense_threshold=-1.0,
            facet_rowids=decision_rowids,
        )
        # The ladder must actually have fired (otherwise the test is vacuous —
        # it would pass even with the bug present because no expansion ran).
        self.assertIsNotNone(
            results.expansion_metadata,
            "adaptive expansion did not fire; test cannot prove the leak fix",
        )
        self.assertIn("low_confidence", results.expansion_metadata["triggers"])
        # Non-empty AND every surviving chunk is inside the facet set. Under the
        # bug the unfiltered re-run leaks the rule chunk here.
        self.assertGreater(len(results), 0)
        for r in results:
            self.assertEqual(
                r.get("content_type"), "decision",
                f"facet leak under adaptive expansion: {r.get('content_type')}",
            )

    def test_facet_restriction_survives_expansion_on_plain_build_path(self) -> None:
        # The same leak, but forced down the results-found / no-routing branch
        # (the build->expand path) rather than the paraphrase-routed branch.
        # Disabling the paraphrase router (rerank is off by default) bypasses
        # the routed early-returns so the flow reaches the final expand call —
        # the most common production path and the one the live facet-recall
        # leak traversed. Each hybrid_search expand call site threads
        # facet_rowids independently, so this path needs its own coverage.
        prev = os.environ.get("DAECORE_PARAPHRASE_ROUTE")
        os.environ.pop("DAECORE_ADAPTIVE_TOPK", None)  # default-on
        os.environ["DAECORE_PARAPHRASE_ROUTE"] = "0"
        try:
            decision_rowids = self.s._rowids_for_facets(["decision"])
            query_emb = _vec_for("rule must follow")
            results = self.s.hybrid_search(
                "rule must follow",
                query_emb,
                top_k=3,
                top_n=20,
                dense_threshold=-1.0,
                facet_rowids=decision_rowids,
            )
        finally:
            if prev is None:
                os.environ.pop("DAECORE_PARAPHRASE_ROUTE", None)
            else:
                os.environ["DAECORE_PARAPHRASE_ROUTE"] = prev
        self.assertIsNotNone(
            results.expansion_metadata,
            "adaptive expansion did not fire on the build path",
        )
        self.assertIn("low_confidence", results.expansion_metadata["triggers"])
        self.assertGreater(len(results), 0)
        for r in results:
            self.assertEqual(
                r.get("content_type"), "decision",
                f"facet leak on build->expand path: {r.get('content_type')}",
            )


# ===========================================================================
# Build-pipeline composition: real indexer + patched embedder stamps facets
# that _rowids_for_facets can then query.
# ===========================================================================

class FacetIngestAndSearchCompositionTests(unittest.TestCase):
    """End-to-end: build_index (patched embedder) → _rowids_for_facets → hybrid_search."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self._tmp.name).resolve()
        docs = self.repo / "docs"
        docs.mkdir(parents=True, exist_ok=True)
        (docs / "decisions").mkdir(parents=True, exist_ok=True)
        (docs / "rules").mkdir(parents=True, exist_ok=True)
        # Two docs: one decision, one rule. Frontmatter `type:` is the surviving
        # deterministic content_type tier (file-path shape no longer seeds a facet).
        (docs / "decisions" / "0001-choice.md").write_text(
            "---\ntype: decision\n---\n\n## Heading\n\n"
            "We made the decision to choose approach X for latency reasons.\n",
            encoding="utf-8",
        )
        (docs / "rules" / "coding.md").write_text(
            "---\ntype: rule\n---\n\n## Heading\n\n"
            "This rule must always be followed when posting to the ledger.\n",
            encoding="utf-8",
        )
        self.cfg = _make_config(self.repo)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _build(self) -> None:
        # Seed via the SOLE global build core: register one
        # workspace and patch the resolver to return this in-memory cfg, so the
        # core collects the test's real on-disk fixtures and builds into
        # cfg.index_path. Chunks carry workspace_id; the facet readers ignore it.
        from daecore.workspace.registry import (
            WorkspaceEntry,
            load_registry,
            register_workspace,
        )
        if load_registry() is None or load_registry().get(self.cfg.workspace_id) is None:
            register_workspace(
                WorkspaceEntry(
                    workspace_id=self.cfg.workspace_id,
                    display_name=self.cfg.workspace_id,
                    root_path=str(self.cfg.repo_root),
                    sources_origin="toml",
                    added_at="2026-06-20T00:00:00Z",
                )
            )
        with mock.patch.object(indexer, "make_embedder", return_value=_FakeEmbedder()), \
                mock.patch.object(indexer, "_resolve_workspace_config", return_value=self.cfg):
            indexer.build_global_index(self.cfg, load_registry())

    def test_rowids_for_facets_after_build(self) -> None:
        self._build()
        s = _open_searcher(self.cfg.index_path)
        try:
            decision_rowids = s._rowids_for_facets(["decision"])
            # Legacy frontmatter `type: rule` folded to constraint at ingest.
            rule_rowids = s._rowids_for_facets(["constraint"])
            self.assertEqual(len(decision_rowids), 1)
            self.assertEqual(len(rule_rowids), 1)
            self.assertTrue(decision_rowids.isdisjoint(rule_rowids))
        finally:
            s.close()

    def test_hybrid_search_with_facet_rowids_after_build(self) -> None:
        self._build()
        s = _open_searcher(self.cfg.index_path)
        try:
            # Legacy frontmatter `type: rule` folded to constraint at ingest.
            rule_rowids = s._rowids_for_facets(["constraint"])
            query_emb = _vec_for("rule must follow")
            results = s.hybrid_search(
                "rule must follow",
                query_emb,
                top_k=5,
                top_n=10,
                dense_threshold=-1.0,
                facet_rowids=rule_rowids,
            )
            self.assertGreater(len(results), 0)
            for r in results:
                self.assertEqual(
                    r.get("content_type"), "constraint",
                    f"Expected only constraint chunks; got: {r.get('content_type')}",
                )
        finally:
            s.close()


# ===========================================================================
# Server-namespace reachability: _search_corpus_by_facets must be re-exported
# from daecore.server (the facet recall tool calls it as
# `daecore.server._search_corpus_by_facets`). Without the re-export this raises
# AttributeError at call time — invisible to the searcher-level tests above.
# Exercises REAL searcher + real hybrid_search + real attach_evidence.
# ===========================================================================

class SearchCorpusByFacetsNamespaceTests(unittest.TestCase):
    def setUp(self) -> None:
        from tests._server_test_helpers import (
            _BASIC_TOML,
            _load_server_with_config,
            _stub_deps,
        )
        _stub_deps()
        self._server, self._toml = _load_server_with_config(_BASIC_TOML)
        self.addCleanup(lambda: os.unlink(self._toml))

        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.db_path = Path(self._tmp.name) / "index.db"
        _build_facet_db(self.db_path)
        self._searcher = _open_searcher(self.db_path)
        self.addCleanup(self._searcher.close)

        from daecore.config import FusionConfig

        self._real_get_config = self._server._get_config
        self._real_get_searcher = self._server._get_searcher
        self._real_get_model = self._server._get_model

        # Point the server singletons at the real test searcher + a real
        # FusionConfig. _get_model().embed must be a no-op iterator so the
        # query-variant machinery adds no extra variants (proven pattern from
        # test_server.test_search_source_attaches_evidence_contract).
        from types import SimpleNamespace
        self._server._get_config = lambda: SimpleNamespace(
            fusion=FusionConfig(),
            index_signature=lambda: "facet-sig",
        )
        self._server._get_searcher = lambda: self._searcher
        self._server._get_model = lambda: SimpleNamespace(
            embed=lambda texts: iter([])
        )

        def _restore() -> None:
            self._server._get_config = self._real_get_config
            self._server._get_searcher = self._real_get_searcher
            self._server._get_model = self._real_get_model

        self.addCleanup(_restore)

    def test_search_corpus_by_facets_is_reachable_via_server_namespace(self) -> None:
        # The load-bearing assertion: the symbol must exist on the package.
        self.assertTrue(
            hasattr(self._server, "_search_corpus_by_facets"),
            "daecore.server._search_corpus_by_facets is missing — the facet "
            "recall tool calls it through the server namespace and would raise "
            "AttributeError at runtime.",
        )

    def test_search_corpus_by_facets_returns_only_decision_facet(self) -> None:
        results = self._server._search_corpus_by_facets(
            "decision choice",
            _vec_for("decision choice"),
            content_types=["decision"],
            top_k=10,
            top_n=20,
            dense_threshold=-1.0,
        )
        self.assertGreater(len(results), 0)
        for r in results:
            self.assertEqual(r.get("content_type"), "decision")
            # attach_evidence ran with the facet pipeline tag.
            self.assertEqual(r["evidence"]["retrieval_pipeline"], "facet_rerank")

    def test_full_pool_profile_facet_includes_non_facet_chunks(self) -> None:
        # Full-pool membership-monotonicity: the operation default path ranks the
        # FULL pool weighted by a soft profile facet — it does NOT hard-filter
        # to the facet's stamp. A query that matches the constraint chunk, run
        # under profile_facet='decision', still surfaces the (non-decision)
        # constraint chunk: membership is monotone, the facet only re-orders.
        results = self._server._search_corpus_by_facets(
            "rule must follow",
            _vec_for("rule must follow"),
            profile_facet="decision",
            top_k=10,
            top_n=20,
            dense_threshold=-1.0,
        )
        self.assertGreater(len(results), 0)
        content_types = {r.get("content_type") for r in results}
        self.assertIn(
            "constraint", content_types,
            "full-pool profile facet must not hard-filter non-facet chunks",
        )

    def test_per_op_lambda_reaches_ranker_on_rerank_path(self) -> None:
        # End-to-end: the per-op facet weight must reach the OCI ranker on
        # the PRODUCTION rerank path (DAECORE_RERANK_MODE defaults to 'replace'),
        # not only the cheap fused path — else the feature ships inert while unit
        # tests that run rerank-off pass. And the reflex source path must carry
        # an EMPTY per_tool so the shared `recall_decisions` name can't cross-wire
        # the reflex regime to operation weights.
        from daecore.retrieval import oci_ranker

        captured: list = []
        real_rank = oci_ranker.rank

        def _spy_rank(rows, *, config, context, now=None):
            captured.append((config, context))
            return real_rank(rows, config=config, context=context, now=now)

        prev_mode = os.environ.get("DAECORE_RERANK_MODE")
        os.environ["DAECORE_RERANK_MODE"] = "replace"  # the production default
        try:
            # Passthrough reranker so _apply_rerank_path actually builds results
            # (proving the rerank branch forwards oci_config), independent of a
            # real cross-encoder being loaded in the test harness.
            with mock.patch.object(oci_ranker, "rank", _spy_rank), \
                    mock.patch.object(
                        self._searcher, "_rerank",
                        side_effect=lambda q, fused, top_k=None: list(fused),
                    ):
                self._server._search_corpus_by_facets(
                    "decision choice", _vec_for("decision choice"),
                    profile_facet="decision", tool_name="recall_decisions",
                    top_k=5, top_n=20, dense_threshold=-1.0,
                )
                self.assertTrue(
                    captured, "oci_ranker.rank never ran on the operation path"
                )
                op_config, op_ctx = captured[-1]
                self.assertEqual(op_ctx.tool, "recall_decisions")
                self.assertEqual(
                    op_config.coefficients_for("recall_decisions").facet_match, 0.05,
                    "per-op lambda did not reach the ranker on the rerank path "
                    "(inert feature)",
                )

                # Reflex source path: same colliding tool name, but it must NOT
                # inherit operation weights — its config carries an empty per_tool.
                captured.clear()
                self._server._search_source(
                    "decision choice", _vec_for("decision choice"),
                    source_filter="docs", top_k=5, top_n=20,
                    dense_threshold=-1.0, reconstitute=False,
                )
                self.assertTrue(
                    captured, "oci_ranker.rank never ran on the reflex path"
                )
                reflex_config, _ = captured[-1]
                self.assertEqual(
                    reflex_config.per_tool, {},
                    "reflex source path carried operation per-op weights — the "
                    "name-collision guard regressed",
                )
        finally:
            if prev_mode is None:
                os.environ.pop("DAECORE_RERANK_MODE", None)
            else:
                os.environ["DAECORE_RERANK_MODE"] = prev_mode

    def test_search_corpus_by_facets_empty_facet_returns_empty(self) -> None:
        # No chunk has content_type 'nonexistent' → empty facet set → [].
        results = self._server._search_corpus_by_facets(
            "anything",
            _vec_for("anything"),
            content_types=["nonexistent_type"],
            top_k=10,
            top_n=20,
            dense_threshold=-1.0,
        )
        self.assertEqual(results, [])

    def test_search_corpus_by_facets_lifecycle_filter_flows_through(self) -> None:
        # Neither trap chunk has lifecycle_state='superseded'; the lifecycle
        # filter produces an empty facet set and therefore no results.
        results = self._server._search_corpus_by_facets(
            "incident root cause",
            _vec_for("incident root cause"),
            content_types=["trap"],
            lifecycle="superseded",
            top_k=10,
            top_n=20,
            dense_threshold=-1.0,
        )
        self.assertEqual(results, [])

    def test_recall_risks_tool_full_pool_and_explicit_filter_end_to_end(self) -> None:
        """Drive the REAL generated recall_risks tool (the closure in
        _make_facet_recall_tool with profile facet 'trap'). Under the
        full-pool contract the default ranks the WHOLE pool
        with 'trap' as a soft weight (no content_types hard gate), so a two-chunk
        corpus (one trap, one decision, same embedding) surfaces BOTH chunks; an
        explicit content_type= is the sanctioned hard filter that narrows to one.
        """
        from types import SimpleNamespace as _NS

        from daecore import storage
        from daecore.config import FusionConfig
        from daecore.server.tools import recall as _recall

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        db2 = Path(tmp.name) / "trap_decision.db"
        conn = storage.open_db(str(db2))
        try:
            storage.init_schema(conn, embed_dim=_DIM)
            storage.set_meta(conn, "embedder_model", _EMBEDDER_LABEL)
            storage.set_meta(conn, "embedder_dim", str(_DIM))
            storage.set_meta(conn, "schema_version", str(storage.SCHEMA_VERSION))
            now = int(time.time())
            for path, ct in (
                ("docs/trap.md", "trap"),
                ("docs/decision.md", "decision"),
            ):
                storage.insert_chunk(
                    conn,
                    chunk={
                        "source": "docs",
                        "source_path": path,
                        "section_path": "## Note",
                        "content": "Incident error root cause note for routing.",
                        "date": None,
                        "type": None,
                        "title": path,
                        "content_type": ct,
                        "content_types": [ct],
                        "lifecycle_state": "active",
                        "authority": None,
                    },
                    embedding=_vec_for("incident error root cause"),
                    now_epoch=now,
                )
            conn.commit()
        finally:
            conn.close()

        searcher2 = _open_searcher(db2)
        self.addCleanup(searcher2.close)
        self._server._get_searcher = lambda: searcher2
        self._real_embed = self._server._embed
        self._server._embed = lambda text: _vec_for(text)
        self.addCleanup(
            lambda: setattr(self._server, "_embed", self._real_embed)
        )
        self._server._get_model = lambda: _NS(embed=lambda texts: iter([]))
        self._server._get_config = lambda: _NS(
            fusion=FusionConfig(),
            index_path=str(db2),
            index_signature=lambda: "facet-sig",
            scope=_NS(mode="all", _auto_detected=False),
            cross_workspace=_NS(default="all"),
        )

        tool = _recall._make_facet_recall_tool(
            "recall_risks", ["trap"], reconstitute=True,
        )
        out = tool("incident error root cause", threshold=-1.0, ctx=None)

        # Full pool (default): trap (the profile facet) AND decision both
        # surface — the facet is a soft re-rank weight, not a membership gate.
        self.assertIsInstance(out, str)
        self.assertIn("docs/trap.md", out)
        self.assertIn("docs/decision.md", out)

        # The operation identity already carries intent; storage-axis filters
        # are not part of the public agent surface.
        with self.assertRaises(TypeError):
            tool(
                "incident error root cause",
                threshold=-1.0,
                content_type="trap",
                ctx=None,
            )

    def test_recall_risks_covers_retired_lessons_source_content(self) -> None:
        """A trap from the legacy `lessons` source remains reachable through
        recall_risks, which is now the sole public trap recall surface.
        """
        from types import SimpleNamespace as _NS

        from daecore import storage
        from daecore.config import FusionConfig
        from daecore.server.tools import recall as _recall

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        db2 = Path(tmp.name) / "lessons_trap.db"
        conn = storage.open_db(str(db2))
        try:
            storage.init_schema(conn, embed_dim=_DIM)
            storage.set_meta(conn, "embedder_model", _EMBEDDER_LABEL)
            storage.set_meta(conn, "embedder_dim", str(_DIM))
            storage.set_meta(conn, "schema_version", str(storage.SCHEMA_VERSION))
            now = int(time.time())
            for source, path, ct in (
                ("lessons", "docs/agents/logs/lessons.md", "trap"),
                ("decisions", "docs/decisions/0001.md", "decision"),
            ):
                storage.insert_chunk(
                    conn,
                    chunk={
                        "source": source,
                        "source_path": path,
                        "section_path": None,
                        "content": "TRAP: retry storm caused duplicate ledger writes.",
                        "date": None,
                        "type": "TRAP" if ct == "trap" else "ADR",
                        "title": path,
                        "content_type": ct,
                        "content_types": [ct],
                        "lifecycle_state": "active",
                        "authority": None,
                    },
                    embedding=_vec_for("retry storm duplicate ledger writes"),
                    now_epoch=now,
                )
            conn.commit()
        finally:
            conn.close()

        searcher2 = _open_searcher(db2)
        self.addCleanup(searcher2.close)
        self._server._get_searcher = lambda: searcher2
        self._real_embed = self._server._embed
        self._server._embed = lambda text: _vec_for(text)
        self.addCleanup(
            lambda: setattr(self._server, "_embed", self._real_embed)
        )
        self._server._get_model = lambda: _NS(embed=lambda texts: iter([]))
        self._server._get_config = lambda: _NS(
            fusion=FusionConfig(),
            index_path=str(db2),
            index_signature=lambda: "facet-sig",
            scope=_NS(mode="all", _auto_detected=False),
            cross_workspace=_NS(default="all"),
        )

        tool = _recall._make_facet_recall_tool(
            "recall_risks", ["trap"], reconstitute=True,
        )
        out = tool("retry storm duplicate ledger writes", threshold=-1.0, ctx=None)

        # The legacy lessons-source trap stays reachable through the sole public
        # trap recall surface; full pool also admits the decision chunk (the
        # facet is a soft re-rank weight, not a membership gate).
        self.assertIn("docs/agents/logs/lessons.md", out)
        self.assertIn("docs/decisions/0001.md", out)


def _build_timeline_db(db_path: Path) -> None:
    """Schema-v10 DB with dated chunks (+ one undated) for timeline ordering.

    All chunks share the same query keyword so dense affinity is uniform; the
    test asserts purely on corpus_date order, not relevance ranking.
    """
    conn = storage.open_db(str(db_path))
    try:
        storage.init_schema(conn, embed_dim=_DIM)
        storage.set_meta(conn, "embedder_model", _EMBEDDER_LABEL)
        storage.set_meta(conn, "embedder_dim", str(_DIM))
        storage.set_meta(conn, "schema_version", str(storage.SCHEMA_VERSION))
        storage.set_meta(conn, "indexed_at", str(int(time.time())))
        now = int(time.time())
        _rows = [
            ("docs/old.md", "2024-01-01"),
            ("docs/mid.md", "2025-06-15"),
            ("docs/new.md", "2026-05-31"),
            ("docs/undated.md", None),  # dropped by timeline (no date)
        ]
        for path, corpus_date in _rows:
            storage.insert_chunk(
                conn,
                chunk={
                    "source": "docs",
                    "source_path": path,
                    "section_path": "## Note",
                    "content": "A mechanism note for timeline ordering.",
                    "date": None,
                    "type": None,
                    "title": path,
                    "content_type": "mechanism",
                    "corpus_date": corpus_date,
                },
                embedding=_vec_for("pattern"),
                now_epoch=now,
            )
        conn.commit()
    finally:
        conn.close()


class RecallTimelineToolTests(unittest.TestCase):
    """Drive the REAL recall_timeline closure + _search_corpus_timeline through
    the server namespace: ordering, since/until windowing, undated-drop, and
    the re-export reachability that an AttributeError-on-flag-flip would break.
    """

    def setUp(self) -> None:
        from types import SimpleNamespace

        from daecore.config import FusionConfig
        from tests._server_test_helpers import (
            _BASIC_TOML,
            _load_server_with_config,
            _stub_deps,
        )
        _stub_deps()
        self._server, self._toml = _load_server_with_config(_BASIC_TOML)
        self.addCleanup(lambda: os.unlink(self._toml))

        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.db_path = Path(self._tmp.name) / "timeline.db"
        _build_timeline_db(self.db_path)
        self._searcher = _open_searcher(self.db_path)
        self.addCleanup(self._searcher.close)

        self._real_get_config = self._server._get_config
        self._real_get_searcher = self._server._get_searcher
        self._real_get_model = self._server._get_model
        self._real_embed = self._server._embed

        self._server._get_searcher = lambda: self._searcher
        # Deterministic embed; iter([]) model adds no query variants.
        self._server._embed = lambda text: _vec_for(text)
        self._server._get_model = lambda: SimpleNamespace(embed=lambda texts: iter([]))
        # Tool body stat()s index_path for cache mtime and reads .scope in the
        # audit block; supply both on the stub config.
        # _search_corpus_timeline delegates to _search_corpus, which reads
        # config.sources to decide reconstitution; the real Config has it, so
        # the stub must too (empty → no reconstitution, fine for this corpus).
        self._server._get_config = lambda: SimpleNamespace(
            fusion=FusionConfig(),
            index_path=str(self.db_path),
            index_signature=lambda: "timeline-sig",
            scope=SimpleNamespace(mode="all", _auto_detected=False),
            cross_workspace=SimpleNamespace(default="all"),
            sources=(),
        )

        def _restore() -> None:
            self._server._get_config = self._real_get_config
            self._server._get_searcher = self._real_get_searcher
            self._server._get_model = self._real_get_model
            self._server._embed = self._real_embed

        self.addCleanup(_restore)

    def test_search_corpus_timeline_reachable_via_server_namespace(self) -> None:
        # Re-export gate: a missing symbol here is the AttributeError-on-flag-flip
        # class the facet increment hit. Assert the package exposes it.
        self.assertTrue(
            hasattr(self._server, "_search_corpus_timeline"),
            "daecore.server._search_corpus_timeline is missing — recall_timeline "
            "calls it through the server namespace and would raise AttributeError.",
        )

    def test_timeline_orders_desc_and_drops_undated(self) -> None:
        results = self._server._search_corpus_timeline(
            "pattern",
            _vec_for("pattern"),
            max_results=10,
            dense_threshold=-1.0,
        )
        dates = [r["corpus_date"] for r in results]
        # Newest-first default; the undated chunk is absent.
        self.assertEqual(dates, ["2026-05-31", "2025-06-15", "2024-01-01"])
        self.assertNotIn(None, dates)

    def test_timeline_orders_asc(self) -> None:
        results = self._server._search_corpus_timeline(
            "pattern", _vec_for("pattern"),
            order="asc", max_results=10, dense_threshold=-1.0,
        )
        self.assertEqual(
            [r["corpus_date"] for r in results],
            ["2024-01-01", "2025-06-15", "2026-05-31"],
        )

    def test_timeline_since_until_window_inclusive(self) -> None:
        results = self._server._search_corpus_timeline(
            "pattern", _vec_for("pattern"),
            since="2025-06-15", until="2026-05-31",
            order="asc", max_results=10, dense_threshold=-1.0,
        )
        # Inclusive bounds keep both the mid and new docs; old is excluded.
        self.assertEqual(
            [r["corpus_date"] for r in results],
            ["2025-06-15", "2026-05-31"],
        )

    def test_timeline_tool_closure_orders_and_windows(self) -> None:
        # Drive the actual generated tool function end-to-end (banner string).
        from daecore.server.tools import recall as _recall
        tool = _recall._make_timeline_recall_tool()
        out = tool("pattern", since="2025-01-01", max_results=10, ctx=None)
        self.assertIsInstance(out, str)
        # new + mid are in-window and dated; old (2024) and undated are excluded.
        self.assertIn("docs/new.md", out)
        self.assertIn("docs/mid.md", out)
        self.assertNotIn("docs/old.md", out)
        self.assertNotIn("docs/undated.md", out)


# ===========================================================================
# Timeline memory merge: recall_timeline unifies corpus corpus_date hits with
# memory records ordered on their bi-temporal axis (valid_at -> observed_at ->
# created_at). Memory records live ONLY in the store (never as corpus chunks),
# so the merge cannot double-count. Superseded records are included because a
# timeline is historical, which means the merge MUST bypass search_memory (it
# drops terminal states) and must NOT activate (a browse is non-mutating).
# ===========================================================================

def _seed_timeline_memory_store(server, repo_root: Path) -> dict[str, str]:
    """Seed a real JSONL store under repo_root with dated 'timeline' records.

    repo_root drives JsonlBackend's memory_dir (<repo_root>/.daecore/memory),
    so the store is fully isolated from the live ~/.daecore home — no
    DAECORE_HOME redirect needed. Returns {label: record_id} for assertions.

    Records share the corpus query keyword ('timeline') so the token-overlap
    topic filter admits them; their valid_at dates interleave with the corpus
    fixture's corpus_dates (2024 / 2025 / 2026) to prove cross-surface ordering.
    """
    from datetime import UTC, datetime

    from daecore.memory import MemoryStore, MemoryTier
    from daecore.memory.schema import MemoryRecord, MemoryState

    store = MemoryStore(SimpleNamespace(repo_root=repo_root))
    ids: dict[str, str] = {}

    active = MemoryRecord(
        id="mem_timeline_active",
        content="An active timeline note about ledger posting.",
        tier=MemoryTier.LONG,
        state=MemoryState.ACTIVE,
        valid_at=datetime(2025, 3, 1, tzinfo=UTC),
    )
    store.save_record(active)
    ids["active"] = active.id

    # Superseded record: a terminal state that search_memory / the default
    # list_records() filter would HIDE. It must still appear on the timeline.
    superseded = MemoryRecord(
        id="mem_timeline_superseded",
        content="A superseded timeline note about ledger posting.",
        tier=MemoryTier.LONG,
        state=MemoryState.SUPERSEDED,
        valid_at=datetime(2023, 7, 1, tzinfo=UTC),
    )
    store.save_record(superseded)
    ids["superseded"] = superseded.id

    # Off-topic record: no token overlap with the query → must be filtered out.
    offtopic = MemoryRecord(
        id="mem_offtopic",
        content="Completely unrelated grocery shopping reminder.",
        tier=MemoryTier.LONG,
        state=MemoryState.ACTIVE,
        valid_at=datetime(2025, 9, 9, tzinfo=UTC),
    )
    store.save_record(offtopic)
    ids["offtopic"] = offtopic.id
    return ids


class TimelineMemoryMergeTests(unittest.TestCase):
    """Drive _memory_timeline_* helpers + the merged orchestrator + the tool
    closure with a REAL store and the REAL corpus searcher through the server
    namespace.
    """

    def setUp(self) -> None:
        from daecore.config import FusionConfig
        from tests._server_test_helpers import (
            _BASIC_TOML,
            _load_server_with_config,
            _stub_deps,
        )
        _stub_deps()
        self._server, self._toml = _load_server_with_config(_BASIC_TOML)
        self.addCleanup(lambda: os.unlink(self._toml))

        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self._root = Path(self._tmp.name).resolve()
        self.db_path = self._root / "timeline.db"
        _build_timeline_db(self.db_path)
        self._searcher = _open_searcher(self.db_path)
        self.addCleanup(self._searcher.close)

        self._ids = _seed_timeline_memory_store(self._server, self._root)

        self._real_get_config = self._server._get_config
        self._real_get_searcher = self._server._get_searcher
        self._real_get_model = self._server._get_model
        self._real_embed = self._server._embed
        self._real_state_config = self._server._state._config

        self._server._get_searcher = lambda: self._searcher
        self._server._embed = lambda text: _vec_for(text)
        self._server._get_model = lambda: SimpleNamespace(embed=lambda texts: iter([]))
        # repo_root is what JsonlBackend reads to locate the seeded store; the
        # other fields satisfy the cache mtime stat, audit-block scope read, and
        # reconstitution check inside _search_corpus.
        self._config = SimpleNamespace(
            fusion=FusionConfig(),
            index_path=str(self.db_path),
            index_signature=lambda: "timeline-merge-sig",
            scope=SimpleNamespace(mode="all", _auto_detected=False),
            cross_workspace=SimpleNamespace(default="all"),
            sources=(),
            repo_root=self._root,
        )
        self._server._get_config = lambda: self._config
        # _get_memory_store is owned by server.lifecycle and reads the shared
        # state config, not a test-side rebinding of server._get_config. Keep
        # both surfaces aligned exactly as the production singleton is.
        with self._server._state._singleton_lock:
            self._server._state._config = self._config
            self._server._state._memory_store = None

        def _restore() -> None:
            self._server._get_config = self._real_get_config
            self._server._get_searcher = self._real_get_searcher
            self._server._get_model = self._real_get_model
            self._server._embed = self._real_embed
            with self._server._state._singleton_lock:
                self._server._state._memory_store = None
                self._server._state._config = self._real_state_config

        self.addCleanup(_restore)

    # ----- pure date resolver -------------------------------------------------

    def test_memory_timeline_date_prefers_valid_at(self) -> None:
        from datetime import UTC, datetime

        from daecore.memory import MemoryTier
        from daecore.memory.schema import MemoryRecord

        rec = MemoryRecord(
            id="m", content="x", tier=MemoryTier.SHORT,
            valid_at=datetime(2025, 1, 2, 3, 4, tzinfo=UTC),
            observed_at=datetime(2020, 1, 1, tzinfo=UTC),
        )
        self.assertEqual(self._server._memory_timeline_date(rec), "2025-01-02")

    def test_memory_timeline_date_falls_back_to_observed_then_created(self) -> None:
        from datetime import UTC, datetime

        from daecore.memory import MemoryTier
        from daecore.memory.schema import MemoryRecord

        observed_only = MemoryRecord(
            id="m", content="x", tier=MemoryTier.SHORT,
            observed_at=datetime(2021, 6, 6, tzinfo=UTC),
            created_at=datetime(2019, 1, 1, tzinfo=UTC),
        )
        self.assertEqual(
            self._server._memory_timeline_date(observed_only), "2021-06-06"
        )
        created_only = MemoryRecord(
            id="m2", content="x", tier=MemoryTier.SHORT,
            created_at=datetime(2018, 12, 31, tzinfo=UTC),
        )
        # Direct construction leaves valid_at and observed_at None (the
        # observed_at<-created_at default lives in from_dict, not __post_init__),
        # so the resolver falls all the way through to created_at.
        self.assertEqual(
            self._server._memory_timeline_date(created_only), "2018-12-31"
        )

    # ----- store-side memory item extraction ---------------------------------

    def test_memory_items_include_superseded_and_filter_offtopic(self) -> None:
        items = self._server._memory_timeline_items(
            "timeline ledger", since=None, until=None, max_results=20,
        )
        ids = {it["memory_id"] for it in items}
        self.assertIn(self._ids["active"], ids)
        # Superseded (terminal) record is present — the whole point of the
        # include_inactive=True path.
        self.assertIn(self._ids["superseded"], ids)
        # Off-topic record (no token overlap) is filtered out.
        self.assertNotIn(self._ids["offtopic"], ids)
        # Every item carries a YYYY-MM-DD corpus_date string and memory provenance.
        for it in items:
            self.assertRegex(it["corpus_date"], r"^\d{4}-\d{2}-\d{2}$")
            self.assertEqual(it["source"], "generated_memory")
            self.assertEqual(it["authority"], "generated_memory")
            self.assertIn(it["memory_class"], {"written", "imported", "derived"})

    def test_memory_items_window_applies_to_memory(self) -> None:
        # active=2025-03-01, superseded=2023-07-01. A 2024+ lower bound keeps
        # only the active record.
        items = self._server._memory_timeline_items(
            "timeline ledger", since="2024-01-01", until=None, max_results=20,
        )
        ids = {it["memory_id"] for it in items}
        self.assertIn(self._ids["active"], ids)
        self.assertNotIn(self._ids["superseded"], ids)

    def test_memory_items_does_not_activate_records(self) -> None:
        # A timeline browse must be non-mutating: recall_count stays 0 even
        # though the records matched and were returned.
        from daecore.memory import MemoryStore

        self._server._memory_timeline_items(
            "timeline ledger", since=None, until=None, max_results=20,
        )
        store = MemoryStore(SimpleNamespace(repo_root=self._root))
        by_id = {r.id: r for r in store.list_records(include_inactive=True)}
        self.assertEqual(by_id[self._ids["active"]].recall_count, 0)
        self.assertEqual(by_id[self._ids["superseded"]].recall_count, 0)

    # ----- merged orchestrator: reachability + ordering + no double-count -----

    def test_search_timeline_merged_reachable_via_server_namespace(self) -> None:
        self.assertTrue(
            hasattr(self._server, "_search_timeline_merged"),
            "daecore.server._search_timeline_merged is missing — recall_timeline "
            "calls it through the server namespace and would raise AttributeError.",
        )

    def test_merged_desc_interleaves_corpus_and_memory(self) -> None:
        results = self._server._search_timeline_merged(
            "timeline ledger", _vec_for("pattern timeline ledger"),
            order="desc", max_results=20, dense_threshold=-1.0,
        )
        dates = [r["corpus_date"] for r in results]
        # Strictly non-increasing (newest first) across the unified stream.
        self.assertEqual(dates, sorted(dates, reverse=True))
        # Both surfaces are represented: corpus 2026-05-31 + memory 2025-03-01.
        self.assertIn("2026-05-31", dates)  # corpus new.md
        self.assertIn("2025-03-01", dates)  # memory active
        self.assertIn("2023-07-01", dates)  # memory superseded

    def test_merged_asc_orders_oldest_first_across_surfaces(self) -> None:
        results = self._server._search_timeline_merged(
            "timeline ledger", _vec_for("pattern timeline ledger"),
            order="asc", max_results=20, dense_threshold=-1.0,
        )
        dates = [r["corpus_date"] for r in results]
        self.assertEqual(dates, sorted(dates))
        # The memory superseded record (2023) is the global oldest, ahead of the
        # oldest corpus doc (2024-01-01).
        self.assertEqual(dates[0], "2023-07-01")

    def test_merged_no_double_count_surfaces_are_disjoint(self) -> None:
        results = self._server._search_timeline_merged(
            "timeline ledger", _vec_for("pattern timeline ledger"),
            order="desc", max_results=20, dense_threshold=-1.0,
        )
        memory_items = [r for r in results if r.get("source") == "generated_memory"]
        corpus_items = [r for r in results if r.get("source") != "generated_memory"]
        # Each seeded on-topic memory record appears exactly once.
        mem_ids = [r["memory_id"] for r in memory_items]
        self.assertEqual(len(mem_ids), len(set(mem_ids)))
        self.assertIn(self._ids["active"], mem_ids)
        self.assertIn(self._ids["superseded"], mem_ids)
        # Corpus chunk identifiers and memory ids never collide — disjoint
        # surfaces, so a record cannot be counted on both sides.
        corpus_keys = {r.get("chunk_id") for r in corpus_items}
        self.assertTrue(corpus_keys.isdisjoint(set(mem_ids)))

    def test_merged_degrades_to_corpus_only_when_store_unreadable(self) -> None:
        # Honest degradation: a config whose repo_root cannot back a store
        # makes the memory contribution raise; the merge swallows it and the
        # corpus side still returns. Point repo_root at a file (not a dir) so
        # JsonlBackend's mkdir fails inside the try/except.
        bad_file = self._root / "not_a_dir"
        bad_file.write_text("x", encoding="utf-8")
        from daecore.config import FusionConfig
        bad_config = SimpleNamespace(
            fusion=FusionConfig(),
            index_path=str(self.db_path),
            index_signature=lambda: "timeline-merge-sig",
            scope=SimpleNamespace(mode="all", _auto_detected=False),
            cross_workspace=SimpleNamespace(default="all"),
            sources=(),
            repo_root=bad_file,
        )
        self._server._get_config = lambda: bad_config
        with self._server._state._singleton_lock:
            self._server._state._config = bad_config
            self._server._state._memory_store = None
        results = self._server._search_timeline_merged(
            "timeline ledger", _vec_for("pattern timeline ledger"),
            order="desc", max_results=20, dense_threshold=-1.0,
        )
        # Corpus dates survive; no memory items contributed.
        self.assertIn("2026-05-31", [r["corpus_date"] for r in results])
        self.assertEqual(
            [r for r in results if r.get("source") == "generated_memory"], []
        )

    # ----- end-to-end tool closure -------------------------------------------

    def test_timeline_tool_closure_merges_memory(self) -> None:
        from daecore.server.tools import recall as _recall
        tool = _recall._make_timeline_recall_tool()
        # The closure hardcodes the default dense threshold (0.20), so the query
        # must land on the corpus chunks' deterministic 'pattern' dense axis to
        # retrieve them; 'timeline'/'ledger' tokens then overlap the memory
        # records so the store side contributes too.
        out = tool("pattern timeline ledger", max_results=20, order="desc", ctx=None)
        self.assertIsInstance(out, str)
        # Memory provenance + a corpus doc both render in the unified body.
        self.assertIn(self._ids["active"], out)
        self.assertIn(self._ids["superseded"], out)
        self.assertIn("docs/new.md", out)

    def test_timeline_tool_not_cached_against_mutable_store(self) -> None:
        # A remember() between two identical timeline queries must surface in
        # the second result. The result cache invalidates on the corpus DB
        # mtime only; a memory write never bumps it, so caching here would
        # serve a stale hit that omits the new record. The tool therefore
        # bypasses the cache (like recall_memory). Without that bypass this
        # test fails — the second call returns the first call's cached body.
        from datetime import UTC, datetime

        from daecore.memory import MemoryStore, MemoryTier
        from daecore.server.tools import recall as _recall

        # Ensure the result cache is actually live for this process so the
        # assertion exercises the bypass, not a globally-disabled cache.
        os.environ.pop("DAECORE_RESULT_CACHE", None)
        self._server._cache_clear()

        tool = _recall._make_timeline_recall_tool()
        first = tool("pattern timeline ledger", max_results=20, order="desc", ctx=None)
        self.assertNotIn("mem_timeline_fresh", first)

        store = MemoryStore(SimpleNamespace(repo_root=self._root))
        fresh = store.remember(
            "A freshly remembered timeline note about ledger posting.",
            tier=MemoryTier.LONG,
            valid_at=datetime(2025, 12, 25, tzinfo=UTC),
        )
        # Re-query identical args; the fresh record must appear.
        second = tool("pattern timeline ledger", max_results=20, order="desc", ctx=None)
        self.assertIn(fresh.id, second)


# ===========================================================================
# recall_timeline memory policy: store-owned memory remains installation-global
# under every corpus posture. Superseded records remain included.
# ===========================================================================

class TimelineGlobalMemoryTests(unittest.TestCase):
    """Drive `_memory_timeline_items` through the server namespace with two
    same-token records under DIFFERENT workspaces, plus a superseded and an
    unattributed record. Every record must remain eligible regardless of the
    corpus posture; workspace ids are audit provenance only.
    """

    _CURRENT_WS = "ws-currentproj01"
    _OTHER_WS = "ws-otherproj0002"

    def setUp(self) -> None:
        from datetime import UTC, datetime

        from daecore.config import FusionConfig
        from daecore.memory import MemoryStore, MemoryTier
        from daecore.memory.schema import MemoryRecord, MemoryState
        from tests._server_test_helpers import (
            _BASIC_TOML,
            _load_server_with_config,
            _stub_deps,
        )
        _stub_deps()
        self._server, self._toml = _load_server_with_config(_BASIC_TOML)
        self.addCleanup(lambda: os.unlink(self._toml))

        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self._root = Path(self._tmp.name).resolve()

        store = MemoryStore(SimpleNamespace(repo_root=self._root))
        self._ids: dict[str, str] = {}

        current = MemoryRecord(
            id="mem_scope_current",
            content="A scoped timeline note about ledger posting.",
            tier=MemoryTier.LONG,
            state=MemoryState.ACTIVE,
            workspace_id=self._CURRENT_WS,
            valid_at=datetime(2025, 3, 1, tzinfo=UTC),
        )
        store.save_record(current)
        self._ids["current"] = current.id

        other = MemoryRecord(
            id="mem_scope_other",
            content="A scoped timeline note about ledger posting.",
            tier=MemoryTier.LONG,
            state=MemoryState.ACTIVE,
            workspace_id=self._OTHER_WS,
            valid_at=datetime(2025, 4, 1, tzinfo=UTC),
        )
        store.save_record(other)
        self._ids["other"] = other.id

        # Superseded record in the CURRENT workspace — must still appear under
        # default containment (timeline is historical / include_inactive).
        superseded = MemoryRecord(
            id="mem_scope_superseded",
            content="A superseded scoped timeline note about ledger posting.",
            tier=MemoryTier.LONG,
            state=MemoryState.SUPERSEDED,
            workspace_id=self._CURRENT_WS,
            valid_at=datetime(2024, 1, 1, tzinfo=UTC),
        )
        store.save_record(superseded)
        self._ids["superseded"] = superseded.id

        # An UNATTRIBUTED record (no workspace_id set). relaxed mode must
        # surface it alongside the current workspace; strict must hide it (no
        # workspace to match).
        unscoped = MemoryRecord(
            id="mem_scope_unscoped",
            content="An unscoped timeline note about ledger posting.",
            tier=MemoryTier.LONG,
            state=MemoryState.ACTIVE,
            workspace_id=None,
            valid_at=datetime(2025, 5, 1, tzinfo=UTC),
        )
        store.save_record(unscoped)
        self._ids["unscoped"] = unscoped.id

        # A corpus index + searcher so the tool closure (which routes through
        # _search_timeline_merged -> _search_corpus) has something to call.
        # The corpus side is irrelevant to the scope assertions; only the
        # memory side carries workspace_id, so the dated chunks just need to
        # exist.
        self.db_path = self._root / "timeline.db"
        _build_timeline_db(self.db_path)
        self._searcher = _open_searcher(self.db_path)
        self.addCleanup(self._searcher.close)

        self._real_get_config = self._server._get_config
        self._real_resolve_active_workspace = self._server._resolve_active_workspace
        self._real_get_searcher = self._server._get_searcher
        self._real_get_model = self._server._get_model
        self._real_embed = self._server._embed
        self._real_state_config = self._server._state._config

        # A tmp repo has no registered workspace, so _resolve_active_workspace
        # would return None and strict filtering against None would be
        # meaningless. Pin it to the current workspace so strict mode binds to
        # a real value.
        self._server._resolve_active_workspace = lambda *a, **kw: self._CURRENT_WS
        self._server._get_searcher = lambda: self._searcher
        self._server._embed = lambda text: _vec_for(text)
        self._server._get_model = lambda: SimpleNamespace(embed=lambda texts: iter([]))

        def _restore() -> None:
            self._server._get_config = self._real_get_config
            self._server._resolve_active_workspace = self._real_resolve_active_workspace
            self._server._get_searcher = self._real_get_searcher
            self._server._get_model = self._real_get_model
            self._server._embed = self._real_embed
            with self._server._state._singleton_lock:
                self._server._state._memory_store = None
                self._server._state._config = self._real_state_config

        self.addCleanup(_restore)
        self._FusionConfig = FusionConfig

    def _set_posture(self, posture: str) -> None:
        config = SimpleNamespace(
            fusion=self._FusionConfig(),
            repo_root=self._root,
            index_path=str(self.db_path),
            index_signature=lambda: "scope-sig",
            sources=(),
            cross_workspace=SimpleNamespace(default=posture),
        )
        self._server._get_config = lambda: config
        with self._server._state._singleton_lock:
            self._server._state._config = config

    def test_memory_membership_and_order_are_posture_invariant(self) -> None:
        observed = []
        for posture in ("active", "global", "all"):
            self._set_posture(posture)
            items = self._server._memory_timeline_items(
                "ledger posting", since=None, until=None, max_results=20,
            )
            observed.append([it["memory_id"] for it in items])
        self.assertEqual(observed[0], observed[1])
        self.assertEqual(observed[1], observed[2])
        self.assertEqual(set(observed[0]), set(self._ids.values()))

    # ----- end-to-end tool closure: containment plumbed through the real tool -

    def test_tool_closure_keeps_global_memory_under_strict_corpus(self) -> None:
        from daecore.server.tools import recall as _recall
        self._set_posture("active")
        tool = _recall._make_timeline_recall_tool()
        out = tool("ledger posting", max_results=20, order="desc", ctx=None)
        self.assertIsInstance(out, str)
        self.assertIn(self._ids["current"], out)
        self.assertIn(self._ids["superseded"], out)
        self.assertIn(self._ids["other"], out)
        self.assertIn(self._ids["unscoped"], out)
        for memory_id in self._ids.values():
            self.assertIn(f"memory_id={memory_id}", out)


# ===========================================================================
# Tool registration: the 5 fixed facet tools + recall_timeline register by
# DEFAULT (facet routing is the built-in default, no flag).
# ===========================================================================

_FACET_TOOL_NAMES = {
    "recall_decisions", "recall_constraints", "recall_mechanism",
    "recall_procedure", "recall_risks",
}


class FacetToolRegistrationTests(unittest.TestCase):
    def _load(self):
        from tests._server_test_helpers import (
            _BASIC_TOML,
            _load_server_with_config,
            _stub_deps,
        )
        _stub_deps()
        server, toml = _load_server_with_config(_BASIC_TOML)
        self.addCleanup(lambda: os.unlink(toml))
        return server

    def test_facet_tools_registered_by_default(self) -> None:
        server = self._load()
        names = list(server.mcp._tools)
        for tool in _FACET_TOOL_NAMES:
            self.assertIn(tool, names, f"{tool} not registered (facet is the default)")

    def test_timeline_tool_registered_by_default(self) -> None:
        server = self._load()
        self.assertIn("recall_timeline", list(server.mcp._tools))

    def test_operation_recall_public_surface_has_no_retired_hard_filters(self) -> None:
        from daecore.server.tools import recall as recall_tools

        tool = recall_tools._make_facet_recall_tool(
            "recall_decisions", ["decision"], reconstitute=True,
        )
        parameters = set(inspect.signature(tool).parameters)
        self.assertTrue(
            {
                "query", "threshold", "max_results", "workspaces",
                "include_memory", "include_superseded", "as_of", "ctx",
            } <= parameters
        )
        self.assertTrue(
            {
                "content_type", "memory_class", "authority", "lifecycle",
                "include_derived",
            }.isdisjoint(parameters)
        )
        doc = tool.__doc__ or ''
        for retired in (
            'content_type:', 'memory_class:', 'authority:', 'lifecycle:',
            'include_derived:',
        ):
            self.assertNotIn(retired, doc)
        self.assertIn('workspaces: corpus-only selector', doc)
        self.assertIn('installation-global', doc)

    def test_registration_does_not_crash_import(self) -> None:
        # The facet registration runs at module import; assert the reload
        # completes and the server module is usable (no import-time crash).
        server = self._load()
        self.assertTrue(hasattr(server, "mcp"))
        self.assertTrue(hasattr(server, "_search_corpus_by_facets"))


# ---------------------------------------------------------------------------
# corpus_workspace_unresolved end-to-end: recall_timeline + a facet tool.
#
# `_search_timeline_merged` / `_search_corpus` resolve scoping internally and
# stay silent about it — but the REGISTERED tools (`_make_timeline_recall_tool`,
# `_make_facet_recall_tool`) independently re-derive the same scoping decision
# at the tool level and append the notice to the rendered body, so the
# condition is already observable end-to-end without any change to search.py.
# ---------------------------------------------------------------------------

class RecallToolsUnresolvedNoticeTests(unittest.TestCase):
    def setUp(self) -> None:
        from tests._server_test_helpers import _BASIC_TOML, _load_server_with_config
        self._server, self._toml = _load_server_with_config(_BASIC_TOML)
        self.addCleanup(lambda: os.unlink(self._toml))

    def test_timeline_tool_no_active_workspace_surfaces_notice(self) -> None:
        from daecore.server.tools import recall as _recall
        tool = _recall._make_timeline_recall_tool()
        body = tool("anything", ctx=None)
        self.assertIn("corpus_workspace_unresolved", body)

    def test_facet_tool_no_active_workspace_surfaces_notice(self) -> None:
        from daecore.server.tools import recall as _recall
        tool = _recall._make_facet_recall_tool("recall_decisions", ["decision"])
        body = tool("anything", ctx=None)
        self.assertIn("corpus_workspace_unresolved", body)

    def test_timeline_tool_registered_active_workspace_omits_notice(self) -> None:
        from daecore.workspace.registry import (
            WorkspaceEntry,
            register_workspace,
            write_active_workspace,
        )
        register_workspace(WorkspaceEntry(
            workspace_id="ws-a", display_name="repo-a",
            root_path=str(self._server._get_config().repo_root),
            sources_origin="toml", added_at="2026-06-14T00:00:00Z",
        ))
        write_active_workspace("ws-a")
        # _TestEmptySearcher is a minimal no-I/O stub without
        # _rowids_for_workspace (never exercised on the 'unresolved' path,
        # which short-circuits before reaching the searcher); a resolved
        # 'pinned' selection DOES reach it, so supply a trivial stand-in.
        self._server._get_searcher()._rowids_for_workspace = lambda ids: set()

        from daecore.server.tools import recall as _recall
        tool = _recall._make_timeline_recall_tool()
        body = tool("anything", ctx=None)
        self.assertNotIn("corpus_workspace_unresolved", body)


def _build_lifecycle_db(db_path: Path) -> None:
    """Four decision chunks differing only in lifecycle_state, for the
    recall-leaning default-exclusion semantics."""
    conn = storage.open_db(str(db_path))
    try:
        storage.init_schema(conn, embed_dim=_DIM)
        storage.set_meta(conn, "embedder_model", _EMBEDDER_LABEL)
        storage.set_meta(conn, "embedder_dim", str(_DIM))
        storage.set_meta(conn, "schema_version", str(storage.SCHEMA_VERSION))
        storage.set_meta(conn, "indexed_at", str(int(time.time())))
        now = int(time.time())
        for i, lc in enumerate(("active", "superseded", None, "refuted")):
            chunk = {
                "source": "docs",
                "source_path": f"docs/d{i}.md",
                "section_path": f"## D{i}",
                "content": f"Content for decision choice {i}.",
                "date": None,
                "type": None,
                "title": f"D{i}",
                "content_type": "decision",
                "content_types": ["decision"],
                "lifecycle_state": lc,
                "authority": None,
            }
            storage.insert_chunk(
                conn, chunk=chunk, embedding=_vec_for("decision choice"), now_epoch=now,
            )
        conn.commit()
    finally:
        conn.close()


class RowidsForFacetsLifecycleDefaultTests(unittest.TestCase):
    """With no explicit lifecycle filter, terminal-state chunks are excluded
    and NULL-lifecycle chunks are kept; an explicit lifecycle= value
    overrides the default (including selecting a terminal state)."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "index.db"
        _build_lifecycle_db(self.db_path)
        self.s = _open_searcher(self.db_path)

    def tearDown(self) -> None:
        self.s.close()
        self._tmp.cleanup()

    def _states(self, rowids) -> set:
        out = set()
        for rid in rowids:
            row = self.s.conn.execute(
                "SELECT lifecycle_state FROM chunks WHERE rowid = ?", (rid,)
            ).fetchone()
            out.add(row["lifecycle_state"])
        return out

    def test_default_excludes_terminal_keeps_null(self) -> None:
        rowids = self.s._rowids_for_facets(["decision"])
        self.assertEqual(self._states(rowids), {"active", None})

    def test_explicit_terminal_state_still_selectable(self) -> None:
        rowids = self.s._rowids_for_facets(["decision"], lifecycle="superseded")
        self.assertEqual(self._states(rowids), {"superseded"})

    def test_explicit_active_unchanged(self) -> None:
        rowids = self.s._rowids_for_facets(["decision"], lifecycle="active")
        self.assertEqual(self._states(rowids), {"active"})


if __name__ == "__main__":  # pragma: no cover
    unittest.main()


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _ambient_operation_authority(index_and_store_write_authority):
    """Direct store/index writes in this module reach guarded writers that
    refuse without an admitted operation."""
    yield
