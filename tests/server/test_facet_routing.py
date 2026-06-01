"""Facet-routed recall — unit + composition tests.

Coverage:
  - SemanticSearcher._rowids_for_facets: content_type filter, AND-combined
    lifecycle/authority filters.
  - hybrid_search(facet_rowids=...): result set restricted to allowed facet
    chunks.
  - _has_resolution_evidence: true/false boundary cases.
  - Discriminator: a trap-with-"Root Cause:" is kept by errors_mode and
    dropped by lessons_mode.
  - _facet_routing_enabled: reflects DAECORE_FACET_ROUTING env flag.

All DB tests use the real sqlite-vec extension and a patched deterministic
embedder, mirroring the harness in tests/indexing/test_facet_ingest.py.
"""
from __future__ import annotations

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
                parser="markdown_section",
                recursive=True,
            ),
        ),
        graph=GraphConfig(),
        prepare_context_patterns=(),
        live_reindex=LiveReindexConfig(),
        overrides=(),
    )


# ---------------------------------------------------------------------------
# Shared DB builder: inserts chunks with explicit facet columns via raw SQL
# (bypassing the full indexer pipeline to control facet values precisely).
# ---------------------------------------------------------------------------

def _build_facet_db(db_path: Path) -> None:
    """Create a schema-v9 DB with four chunks with distinct facet tags."""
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
            ("rule",     "active",   "team-a", "rule must follow"),
            ("trap",     "resolved", "team-b", "incident error root cause fix"),
            ("pattern",  "active",   "team-b", "pattern reuse"),
        ]
        for ct, lc, auth, kw in _chunks:
            chunk = {
                "source": "docs",
                "source_path": f"docs/{ct}.md",
                "section_path": f"## {ct.title()}",
                "content": f"Content for {kw}.",
                "date": None,
                "type": None,
                "title": ct.title(),
                "content_type": ct,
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
    return SemanticSearcher(str(db_path), embedder_model=_EMBEDDER_LABEL)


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
        rowids = self.s._rowids_for_facets(["decision", "rule"])
        self.assertEqual(len(rowids), 2)

    def test_lifecycle_filter_narrows_result(self) -> None:
        # "trap" has lifecycle_state="resolved"; querying "active" should return 0.
        rowids = self.s._rowids_for_facets(["trap"], lifecycle="active")
        self.assertEqual(len(rowids), 0)

    def test_lifecycle_filter_matches(self) -> None:
        rowids = self.s._rowids_for_facets(["trap"], lifecycle="resolved")
        self.assertEqual(len(rowids), 1)

    def test_authority_filter_narrows_result(self) -> None:
        # decision and rule are team-a; trap and pattern are team-b.
        rowids = self.s._rowids_for_facets(["decision", "rule", "trap"], authority="team-a")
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

    def test_result_is_cached(self) -> None:
        rowids1 = self.s._rowids_for_facets(["rule"])
        rowids2 = self.s._rowids_for_facets(["rule"])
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
                    "content_type": "pattern",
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
        rowids = self.s._rowids_for_facets(["pattern"], authority="canonical")
        # The NULL chunk AND the explicit-canonical chunk both match; the
        # 'local' chunk does not.
        self.assertEqual(len(rowids), 2)
        self.assertEqual(self._authorities(rowids), {None, "canonical"})

    def test_local_excludes_null_and_canonical(self) -> None:
        rowids = self.s._rowids_for_facets(["pattern"], authority="local")
        self.assertEqual(len(rowids), 1)
        self.assertEqual(self._authorities(rowids), {"local"})

    def test_canonical_and_local_have_distinct_cache_entries(self) -> None:
        r_canon = self.s._rowids_for_facets(["pattern"], authority="canonical")
        r_local = self.s._rowids_for_facets(["pattern"], authority="local")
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
        rule_rowids = self.s._rowids_for_facets(["rule"])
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
            self.assertEqual(r.get("content_type"), "rule")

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
        # the most common production path and the one the live recall_rules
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
# _has_resolution_evidence — boundary cases
# ===========================================================================

class HasResolutionEvidenceTests(unittest.TestCase):
    def _check(self, content: str) -> bool:
        from daecore.server.search import _has_resolution_evidence
        return _has_resolution_evidence(content)

    def test_root_cause_lowercase(self) -> None:
        self.assertTrue(self._check("root cause was a missing index"))

    def test_root_cause_mixed_case(self) -> None:
        self.assertTrue(self._check("Root Cause: the lock was held too long"))

    def test_fix_bracket(self) -> None:
        self.assertTrue(self._check("Some note. [Fix] applied here."))

    def test_root_cause_bracket(self) -> None:
        self.assertTrue(self._check("[Root Cause] timeout in retry loop"))

    def test_resolution_heading(self) -> None:
        self.assertTrue(self._check("## Resolution\nWe patched the service."))

    def test_fix_bold(self) -> None:
        self.assertTrue(self._check("**Fix:** restart the process."))

    def test_no_evidence(self) -> None:
        self.assertFalse(self._check("General pattern notes without any fix details."))

    def test_empty_string(self) -> None:
        self.assertFalse(self._check(""))

    def test_partial_match_does_not_trigger(self) -> None:
        # "causality" does not contain "root cause" as a substring.
        self.assertFalse(self._check("causality analysis of the problem"))


# ===========================================================================
# Discriminator: trap + resolution evidence → errors_mode keep / lessons_mode drop
# ===========================================================================

class DiscriminatorTests(unittest.TestCase):
    """Drive the REAL `_apply_facet_discriminator` (which calls the real
    `_has_resolution_evidence`), not a local re-implementation.

    A trap chunk containing 'Root Cause:' satisfies _has_resolution_evidence:
    errors_mode keeps it (it has a fix); lessons_mode drops it (resolved traps
    belong in the errors domain, not lessons).
    """

    _TRAP_WITH_RESOLUTION = {
        "content_type": "trap",
        "content": (
            "An incident occurred last week. Root Cause: missing index on the FK "
            "column. [Fix] was applied in migration 0042."
        ),
    }
    _TRAP_WITHOUT_RESOLUTION = {
        "content_type": "trap",
        "content": (
            "Recurring issue: service occasionally crashes under load. "
            "Investigation ongoing."
        ),
    }
    _PATTERN_WITH_RESOLUTION_MARKERS = {
        "content_type": "pattern",
        "content": (
            "Reusable approach. Root Cause analysis taught us to always batch "
            "the writes. [Fix] documented for reuse."
        ),
    }

    def _discriminate(self, results, *, errors_mode=False, lessons_mode=False):
        from daecore.server.tools.recall import _apply_facet_discriminator
        return _apply_facet_discriminator(
            results, errors_mode=errors_mode, lessons_mode=lessons_mode,
        )

    def test_errors_mode_keeps_trap_with_resolution(self) -> None:
        kept = self._discriminate([self._TRAP_WITH_RESOLUTION], errors_mode=True)
        self.assertEqual(kept, [self._TRAP_WITH_RESOLUTION])

    def test_errors_mode_drops_trap_without_resolution(self) -> None:
        kept = self._discriminate([self._TRAP_WITHOUT_RESOLUTION], errors_mode=True)
        self.assertEqual(kept, [])

    def test_lessons_mode_drops_trap_with_resolution(self) -> None:
        kept = self._discriminate([self._TRAP_WITH_RESOLUTION], lessons_mode=True)
        self.assertEqual(kept, [])

    def test_lessons_mode_keeps_trap_without_resolution(self) -> None:
        kept = self._discriminate([self._TRAP_WITHOUT_RESOLUTION], lessons_mode=True)
        self.assertEqual(kept, [self._TRAP_WITHOUT_RESOLUTION])

    def test_lessons_mode_keeps_non_trap_with_resolution_markers(self) -> None:
        # A 'pattern' chunk that mentions root cause is NOT dropped by lessons_mode.
        kept = self._discriminate(
            [self._PATTERN_WITH_RESOLUTION_MARKERS], lessons_mode=True,
        )
        self.assertEqual(kept, [self._PATTERN_WITH_RESOLUTION_MARKERS])

    def test_no_mode_returns_unchanged(self) -> None:
        results = [self._TRAP_WITH_RESOLUTION, self._TRAP_WITHOUT_RESOLUTION]
        self.assertEqual(self._discriminate(results), results)

    def test_errors_mode_mixed_batch_keeps_only_resolved(self) -> None:
        kept = self._discriminate(
            [self._TRAP_WITH_RESOLUTION, self._TRAP_WITHOUT_RESOLUTION],
            errors_mode=True,
        )
        self.assertEqual(kept, [self._TRAP_WITH_RESOLUTION])


# ===========================================================================
# _facet_routing_enabled — reflects DAECORE_FACET_ROUTING env flag
# ===========================================================================

class FacetRoutingEnabledTests(unittest.TestCase):
    def _call(self) -> bool:
        # Re-import each time so the envconf read is fresh.
        from daecore.server.search import _facet_routing_enabled
        return _facet_routing_enabled()

    def test_disabled_by_default(self) -> None:
        os.environ.pop("DAECORE_FACET_ROUTING", None)
        self.assertFalse(self._call())

    def test_enabled_when_set_to_1(self) -> None:
        os.environ["DAECORE_FACET_ROUTING"] = "1"
        try:
            self.assertTrue(self._call())
        finally:
            os.environ.pop("DAECORE_FACET_ROUTING", None)

    def test_enabled_when_set_to_true(self) -> None:
        os.environ["DAECORE_FACET_ROUTING"] = "true"
        try:
            self.assertTrue(self._call())
        finally:
            os.environ.pop("DAECORE_FACET_ROUTING", None)

    def test_disabled_when_set_to_empty(self) -> None:
        os.environ["DAECORE_FACET_ROUTING"] = ""
        try:
            self.assertFalse(self._call())
        finally:
            os.environ.pop("DAECORE_FACET_ROUTING", None)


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
        # Two docs: one decision, one rule (deterministic path-based facets).
        (docs / "decisions" / "0001-choice.md").write_text(
            "## Heading\n\nWe made the decision to choose approach X for latency reasons.\n",
            encoding="utf-8",
        )
        (docs / "rules" / "coding.md").write_text(
            "## Heading\n\nThis rule must always be followed when posting to the ledger.\n",
            encoding="utf-8",
        )
        self.cfg = _make_config(self.repo)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _build(self) -> None:
        with mock.patch.object(indexer, "make_embedder", return_value=_FakeEmbedder()):
            indexer.build_index(self.cfg)

    def test_rowids_for_facets_after_build(self) -> None:
        self._build()
        s = _open_searcher(self.cfg.index_path)
        try:
            decision_rowids = s._rowids_for_facets(["decision"])
            rule_rowids = s._rowids_for_facets(["rule"])
            self.assertEqual(len(decision_rowids), 1)
            self.assertEqual(len(rule_rowids), 1)
            self.assertTrue(decision_rowids.isdisjoint(rule_rowids))
        finally:
            s.close()

    def test_hybrid_search_with_facet_rowids_after_build(self) -> None:
        self._build()
        s = _open_searcher(self.cfg.index_path)
        try:
            rule_rowids = s._rowids_for_facets(["rule"])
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
                    r.get("content_type"), "rule",
                    f"Expected only rule chunks; got: {r.get('content_type')}",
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
        os.environ.pop("DAECORE_FACET_ROUTING", None)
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
        # The trap chunk is lifecycle_state='resolved'; asking for 'active'
        # yields an empty facet set and therefore no results.
        results = self._server._search_corpus_by_facets(
            "incident root cause",
            _vec_for("incident root cause"),
            content_types=["trap"],
            lifecycle="active",
            top_k=10,
            top_n=20,
            dense_threshold=-1.0,
        )
        self.assertEqual(results, [])

    def test_recall_errors_tool_invokes_errors_mode_end_to_end(self) -> None:
        """Drive the REAL generated recall_errors tool function (the closure in
        _make_facet_recall_tool), pinning the _tool_specs mapping
        recall_errors->errors_mode=True. A two-trap corpus (one resolved, one
        open) must surface only the resolved trap through the tool.
        """
        from types import SimpleNamespace as _NS

        from daecore import storage
        from daecore.config import FusionConfig
        from daecore.server.tools import recall as _recall

        # Build a dedicated corpus with two traps: one with resolution
        # evidence, one without. Point the wired server at it.
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        db2 = Path(tmp.name) / "two_traps.db"
        conn = storage.open_db(str(db2))
        try:
            storage.init_schema(conn, embed_dim=_DIM)
            storage.set_meta(conn, "embedder_model", _EMBEDDER_LABEL)
            storage.set_meta(conn, "embedder_dim", str(_DIM))
            storage.set_meta(conn, "schema_version", str(storage.SCHEMA_VERSION))
            now = int(time.time())
            for path, body in (
                ("docs/resolved.md",
                 "Incident error. Root Cause: missing index. [Fix] shipped."),
                ("docs/open.md",
                 "Incident error still under investigation, no fix yet."),
            ):
                storage.insert_chunk(
                    conn,
                    chunk={
                        "source": "docs",
                        "source_path": path,
                        "section_path": "## Trap",
                        "content": body,
                        "text": body,
                        "date": None,
                        "type": None,
                        "title": path,
                        "content_type": "trap",
                        "lifecycle_state": "resolved",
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
        # The tool computes the query embedding via `_s._embed(query)` (a
        # daecore.server re-export). Patch it directly to the deterministic
        # vector — patching `_get_model` is insufficient because the underlying
        # `_embed` lives in lifecycle.py and binds its own module-local
        # `_get_model`, not the server-namespace one we override here.
        self._real_embed = self._server._embed
        self._server._embed = lambda text: _vec_for(text)
        self.addCleanup(
            lambda: setattr(self._server, "_embed", self._real_embed)
        )
        # Query-variant generation also routes through the model; the setUp
        # iter([]) model yields no extra variants, which is what we want.
        self._server._get_model = lambda: _NS(embed=lambda texts: iter([]))
        # The full tool body hits the result cache, which stat()s
        # _get_config().index_path for mtime invalidation, and reads .scope in
        # the (best-effort) audit block. The setUp config lacks both.
        self._server._get_config = lambda: _NS(
            fusion=FusionConfig(),
            index_path=str(db2),
            index_signature=lambda: "facet-sig",
            scope=_NS(mode="all", _auto_detected=False),
        )

        tool = _recall._make_facet_recall_tool(
            "recall_errors", ["trap"], errors_mode=True,
        )
        out = tool("incident error root cause", threshold=-1.0, ctx=None)

        # Tool returns the banner-wrapped string. The resolved trap survives;
        # the open trap is dropped by errors_mode.
        self.assertIsInstance(out, str)
        self.assertIn("docs/resolved.md", out)
        self.assertNotIn("docs/open.md", out)

    def _ranked_trap_corpus(self, resolved_rank: int) -> list[dict]:
        """A ranked trap list (rank 0 = best). Every slot except
        `resolved_rank` is an UNRESOLVED trap (dropped by errors_mode / kept by
        lessons_mode); the slot at `resolved_rank` is the lone RESOLVED trap.
        """
        out = []
        for i in range(resolved_rank + 1):
            if i == resolved_rank:
                out.append({
                    "content_type": "trap",
                    "source_path": "docs/resolved.md",
                    "content": "Incident. Root Cause: bad index. [Fix] shipped.",
                    "title": "resolved",
                    "score": 1.0 - i * 0.01,
                })
            else:
                out.append({
                    "content_type": "trap",
                    "source_path": f"docs/open_{i}.md",
                    "content": "Incident still under investigation, no fix yet.",
                    "title": f"open_{i}",
                    "score": 1.0 - i * 0.01,
                })
        return out

    def _install_ranked_searcher(self, resolved_rank: int):
        """Patch _search_corpus_by_facets to return the ranked corpus sliced to
        the `top_k` it is asked for — exactly how a real searcher behaves
        (returns the top-`top_k` by rank). The resolved trap sits at
        `resolved_rank`, so it is only present when top_k > resolved_rank.
        """
        full = self._ranked_trap_corpus(resolved_rank)

        def _fake(query, q, *, content_types, lifecycle=None, authority=None,
                  top_k, top_n, dense_threshold):
            return [dict(r) for r in full[:top_k]]

        self._real_facets = self._server._search_corpus_by_facets
        self._server._search_corpus_by_facets = _fake
        self.addCleanup(
            lambda: setattr(
                self._server, "_search_corpus_by_facets", self._real_facets,
            )
        )

    def _wire_tool_config(self) -> None:
        from types import SimpleNamespace as _NS

        from daecore.config import FusionConfig
        # The result-cache get/put stat()s index_path for mtime invalidation;
        # point it at a real (empty) file so the cache path doesn't error.
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        idx = Path(tmp.name) / "fix3-index.db"
        idx.write_text("", encoding="utf-8")
        self._server._embed = lambda text: _vec_for(text)
        self._server._get_model = lambda: _NS(embed=lambda texts: iter([]))
        self._server._get_config = lambda: _NS(
            fusion=FusionConfig(),
            index_path=str(idx),
            index_signature=lambda: "fix3-sig",
            scope=_NS(mode="all", _auto_detected=False),
        )

    def test_recall_errors_overfetches_past_max_results_for_discriminator(self) -> None:
        # The lone resolved trap is ranked at index 4, beyond a max_results=2
        # slice. A top_k=max_results fetch (the pre-fix behavior) would never
        # see it and recall_errors would return ZERO results. The over-fetch
        # pulls it in, the discriminator keeps it, and the trim preserves it.
        from daecore.server.tools import recall as _recall

        self._wire_tool_config()
        self._install_ranked_searcher(resolved_rank=4)
        tool = _recall._make_facet_recall_tool(
            "recall_errors", ["trap"], errors_mode=True,
        )
        out = tool("incident", threshold=-1.0, max_results=2, ctx=None)
        self.assertIsInstance(out, str)
        self.assertIn("docs/resolved.md", out)

    def test_recall_lessons_overfetches_to_keep_unresolved_past_cap(self) -> None:
        # Inverse direction: the only UNRESOLVED trap (kept by lessons_mode) is
        # ranked beyond the max_results=2 slice; the first slots are resolved
        # traps that lessons_mode drops. Without the over-fetch, lessons would
        # return nothing for a query whose top hits are all resolved.
        from daecore.server.tools import recall as _recall

        self._wire_tool_config()
        # Rank 0-3 resolved (dropped by lessons), rank 4 the unresolved keeper.
        full = []
        for i in range(5):
            if i == 4:
                full.append({
                    "content_type": "trap",
                    "source_path": "docs/open_keeper.md",
                    "content": "Incident still under investigation, no fix yet.",
                    "title": "open_keeper",
                    "score": 1.0 - i * 0.01,
                })
            else:
                full.append({
                    "content_type": "trap",
                    "source_path": f"docs/resolved_{i}.md",
                    "content": "Incident. Root Cause: bad index. [Fix] shipped.",
                    "title": f"resolved_{i}",
                    "score": 1.0 - i * 0.01,
                })

        def _fake(query, q, *, content_types, lifecycle=None, authority=None,
                  top_k, top_n, dense_threshold):
            return [dict(r) for r in full[:top_k]]

        self._real_facets = self._server._search_corpus_by_facets
        self._server._search_corpus_by_facets = _fake
        self.addCleanup(
            lambda: setattr(
                self._server, "_search_corpus_by_facets", self._real_facets,
            )
        )
        tool = _recall._make_facet_recall_tool(
            "recall_lessons", ["trap"], lessons_mode=True,
        )
        out = tool("incident", threshold=-1.0, max_results=2, ctx=None)
        self.assertIsInstance(out, str)
        self.assertIn("docs/open_keeper.md", out)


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
                    "content": "A pattern note for timeline ordering.",
                    "date": None,
                    "type": None,
                    "title": path,
                    "content_type": "pattern",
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
        os.environ.pop("DAECORE_FACET_ROUTING", None)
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
        os.environ.pop("DAECORE_FACET_ROUTING", None)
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

        self._server._get_searcher = lambda: self._searcher
        self._server._embed = lambda text: _vec_for(text)
        self._server._get_model = lambda: SimpleNamespace(embed=lambda texts: iter([]))
        # repo_root is what JsonlBackend reads to locate the seeded store; the
        # other fields satisfy the cache mtime stat, audit-block scope read, and
        # reconstitution check inside _search_corpus.
        self._server._get_config = lambda: SimpleNamespace(
            fusion=FusionConfig(),
            index_path=str(self.db_path),
            index_signature=lambda: "timeline-merge-sig",
            scope=SimpleNamespace(mode="all", _auto_detected=False),
            sources=(),
            repo_root=self._root,
        )

        def _restore() -> None:
            self._server._get_config = self._real_get_config
            self._server._get_searcher = self._real_get_searcher
            self._server._get_model = self._real_get_model
            self._server._embed = self._real_embed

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
        self._server._get_config = lambda: SimpleNamespace(
            fusion=FusionConfig(),
            index_path=str(self.db_path),
            index_signature=lambda: "timeline-merge-sig",
            scope=SimpleNamespace(mode="all", _auto_detected=False),
            sources=(),
            repo_root=bad_file,
        )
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
# recall_timeline scope policy: by default the memory side honors
# config.scope.mode (strict → current scope only); an explicit scope='all'
# opt-in spans every scope. Superseded records remain included either way.
# ===========================================================================

class TimelineScopeFilteringTests(unittest.TestCase):
    """Drive `_memory_timeline_items` through the server namespace with two
    same-token records under DIFFERENT scopes, plus a superseded one in the
    current scope. Strict mode (default) must hide the foreign-scope record;
    scope='all' must surface both. Superseded inclusion is never regressed.
    """

    _CURRENT_SCOPE = "git@github.com:acme/current.git"
    _OTHER_SCOPE = "git@github.com:acme/other.git"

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
        os.environ.pop("DAECORE_FACET_ROUTING", None)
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
            scope=self._CURRENT_SCOPE,
            valid_at=datetime(2025, 3, 1, tzinfo=UTC),
        )
        store.save_record(current)
        self._ids["current"] = current.id

        other = MemoryRecord(
            id="mem_scope_other",
            content="A scoped timeline note about ledger posting.",
            tier=MemoryTier.LONG,
            state=MemoryState.ACTIVE,
            scope=self._OTHER_SCOPE,
            valid_at=datetime(2025, 4, 1, tzinfo=UTC),
        )
        store.save_record(other)
        self._ids["other"] = other.id

        # Superseded record in the CURRENT scope — must still appear under both
        # default and all-scopes (timeline is historical / include_inactive).
        superseded = MemoryRecord(
            id="mem_scope_superseded",
            content="A superseded scoped timeline note about ledger posting.",
            tier=MemoryTier.LONG,
            state=MemoryState.SUPERSEDED,
            scope=self._CURRENT_SCOPE,
            valid_at=datetime(2024, 1, 1, tzinfo=UTC),
        )
        store.save_record(superseded)
        self._ids["superseded"] = superseded.id

        # An UNSCOPED record (no scope set). relaxed mode must surface it
        # alongside the current scope; strict must hide it (no scope to match).
        unscoped = MemoryRecord(
            id="mem_scope_unscoped",
            content="An unscoped timeline note about ledger posting.",
            tier=MemoryTier.LONG,
            state=MemoryState.ACTIVE,
            scope=None,
            valid_at=datetime(2025, 5, 1, tzinfo=UTC),
        )
        store.save_record(unscoped)
        self._ids["unscoped"] = unscoped.id

        # A corpus index + searcher so the tool closure (which routes through
        # _search_timeline_merged -> _search_corpus) has something to call.
        # The corpus side is irrelevant to the scope assertions; only the
        # memory side carries scope, so the dated chunks just need to exist.
        self.db_path = self._root / "timeline.db"
        _build_timeline_db(self.db_path)
        self._searcher = _open_searcher(self.db_path)
        self.addCleanup(self._searcher.close)

        self._real_get_config = self._server._get_config
        self._real_detect_scope = self._server._detect_scope
        self._real_get_searcher = self._server._get_searcher
        self._real_get_model = self._server._get_model
        self._real_embed = self._server._embed

        # A tmp repo has no git remote, so _detect_scope would return None and
        # strict filtering against None would be meaningless. Pin it to the
        # current scope so strict mode binds to a real value.
        self._server._detect_scope = lambda p: self._CURRENT_SCOPE
        self._server._get_searcher = lambda: self._searcher
        self._server._embed = lambda text: _vec_for(text)
        self._server._get_model = lambda: SimpleNamespace(embed=lambda texts: iter([]))

        def _restore() -> None:
            self._server._get_config = self._real_get_config
            self._server._detect_scope = self._real_detect_scope
            self._server._get_searcher = self._real_get_searcher
            self._server._get_model = self._real_get_model
            self._server._embed = self._real_embed

        self.addCleanup(_restore)
        self._FusionConfig = FusionConfig

    def _set_mode(self, mode: str) -> None:
        self._server._get_config = lambda: SimpleNamespace(
            fusion=self._FusionConfig(),
            repo_root=self._root,
            index_path=str(self.db_path),
            index_signature=lambda: "scope-sig",
            sources=(),
            scope=SimpleNamespace(mode=mode, _auto_detected=False),
        )

    def test_strict_default_returns_only_current_scope(self) -> None:
        self._set_mode("strict")
        items = self._server._memory_timeline_items(
            "ledger posting", since=None, until=None, max_results=20,
        )
        ids = {it["memory_id"] for it in items}
        self.assertIn(self._ids["current"], ids)
        # The foreign-scope record is hidden under strict default.
        self.assertNotIn(self._ids["other"], ids)
        # Superseded current-scope record is still present (not regressed).
        self.assertIn(self._ids["superseded"], ids)

    def test_all_scopes_optin_returns_both(self) -> None:
        self._set_mode("strict")
        items = self._server._memory_timeline_items(
            "ledger posting", since=None, until=None, max_results=20,
            scope="all",
        )
        ids = {it["memory_id"] for it in items}
        self.assertIn(self._ids["current"], ids)
        # The explicit all-scopes opt-in surfaces the foreign-scope record.
        self.assertIn(self._ids["other"], ids)
        self.assertIn(self._ids["superseded"], ids)

    def test_explicit_scope_filters_to_that_scope(self) -> None:
        # An explicit non-'all' scope ignores config mode and filters to it.
        self._set_mode("all")
        items = self._server._memory_timeline_items(
            "ledger posting", since=None, until=None, max_results=20,
            scope=self._OTHER_SCOPE,
        )
        ids = {it["memory_id"] for it in items}
        self.assertIn(self._ids["other"], ids)
        self.assertNotIn(self._ids["current"], ids)

    def test_relaxed_returns_current_and_unscoped_excludes_foreign(self) -> None:
        # relaxed (no explicit scope) admits the CURRENT scope OR unscoped
        # records, and EXCLUDES the foreign scope. The prior buggy
        # `else: filter_scope=None` treated relaxed as span-all and would have
        # returned the foreign record — this asserts the leak is closed.
        self._set_mode("relaxed")
        items = self._server._memory_timeline_items(
            "ledger posting", since=None, until=None, max_results=20,
        )
        ids = {it["memory_id"] for it in items}
        self.assertIn(self._ids["current"], ids)
        self.assertIn(self._ids["unscoped"], ids)
        # The foreign-scope record must NOT leak under relaxed (no scope='all').
        self.assertNotIn(self._ids["other"], ids)
        # Superseded current-scope record still included (include_inactive).
        self.assertIn(self._ids["superseded"], ids)

    def test_relaxed_all_optin_still_surfaces_foreign_scope(self) -> None:
        # Under relaxed config, the explicit scope='all' opt-in is the ONLY way
        # to span foreign scopes — confirms relaxed itself is not span-all.
        self._set_mode("relaxed")
        items = self._server._memory_timeline_items(
            "ledger posting", since=None, until=None, max_results=20,
            scope="all",
        )
        ids = {it["memory_id"] for it in items}
        self.assertIn(self._ids["other"], ids)

    # ----- end-to-end tool closure: scope plumbed through both seams ---------

    def test_tool_closure_strict_default_hides_foreign_scope(self) -> None:
        # Drives the REAL recall_timeline closure (tool -> _search_timeline_merged
        # -> _memory_timeline_items). A regression dropping `scope=scope` at
        # EITHER pass-through seam would resurface the foreign-scope record here.
        from daecore.server.tools import recall as _recall
        self._set_mode("strict")
        tool = _recall._make_timeline_recall_tool()
        out = tool("ledger posting", max_results=20, order="desc", ctx=None)
        self.assertIsInstance(out, str)
        self.assertIn(self._ids["current"], out)
        self.assertIn(self._ids["superseded"], out)
        self.assertNotIn(self._ids["other"], out)

    def test_tool_closure_all_scopes_optin_surfaces_foreign_scope(self) -> None:
        from daecore.server.tools import recall as _recall
        self._set_mode("strict")
        tool = _recall._make_timeline_recall_tool()
        out = tool("ledger posting", max_results=20, order="desc",
                   scope="all", ctx=None)
        self.assertIsInstance(out, str)
        self.assertIn(self._ids["current"], out)
        # The all-scopes opt-in, plumbed through both seams, surfaces it.
        self.assertIn(self._ids["other"], out)


# ===========================================================================
# Tool registration gating: the 4 fixed facet tools register ONLY when
# DAECORE_FACET_ROUTING is set. Default-off leaves the source-routing tools.
# ===========================================================================

_FACET_TOOL_NAMES = {"recall_decisions", "recall_rules", "recall_lessons", "recall_errors"}


class FacetToolRegistrationTests(unittest.TestCase):
    def tearDown(self) -> None:
        os.environ.pop("DAECORE_FACET_ROUTING", None)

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

    def test_facet_tools_not_registered_when_flag_off(self) -> None:
        os.environ.pop("DAECORE_FACET_ROUTING", None)
        server = self._load()
        names = list(server.mcp._tools)
        # _BASIC_TOML defines sources 'lessons' and 'errors' only, so the
        # only recall_decisions/recall_rules names that could appear would be
        # the facet ones — confirm they are absent with the flag off.
        self.assertNotIn("recall_decisions", names)
        self.assertNotIn("recall_rules", names)

    def test_timeline_tool_not_registered_when_flag_off(self) -> None:
        # recall_timeline is a NEW name (no source-routing tool shares it), so
        # its absence with the flag off is an unambiguous gating signal.
        os.environ.pop("DAECORE_FACET_ROUTING", None)
        server = self._load()
        self.assertNotIn("recall_timeline", list(server.mcp._tools))

    def test_facet_tools_registered_when_flag_on(self) -> None:
        os.environ["DAECORE_FACET_ROUTING"] = "1"
        server = self._load()
        names = list(server.mcp._tools)
        for tool in _FACET_TOOL_NAMES:
            self.assertIn(tool, names, f"{tool} not registered under flag-on")

    def test_timeline_tool_registered_when_flag_on(self) -> None:
        os.environ["DAECORE_FACET_ROUTING"] = "1"
        server = self._load()
        self.assertIn("recall_timeline", list(server.mcp._tools))

    def test_flag_on_does_not_crash_import(self) -> None:
        # Registration runs at module import under the flag; assert the reload
        # completes and the server module is usable (no import-time crash).
        os.environ["DAECORE_FACET_ROUTING"] = "1"
        server = self._load()
        self.assertTrue(hasattr(server, "mcp"))
        self.assertTrue(hasattr(server, "_search_corpus_by_facets"))


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
