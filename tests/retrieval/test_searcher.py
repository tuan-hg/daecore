"""searcher.py — fusion math, helpers, _build_results filter-then-slice contract."""
import sys
import types
import unittest
from pathlib import Path


def _stub_deps():
    if 'sqlite_vec' not in sys.modules:
        m = types.ModuleType('sqlite_vec')
        m.load = lambda _c: None
        m.serialize_float32 = lambda v: v
        sys.modules['sqlite_vec'] = m


_stub_deps()
from daecore.retrieval import searcher  # noqa: E402


class SearcherLifecycleTests(unittest.TestCase):
    def test_missing_index_reload_clears_prior_drift_report(self):
        instance = searcher.SemanticSearcher.__new__(searcher.SemanticSearcher)
        instance.db_path = str(Path("definitely-missing-index.db"))
        instance.conn = None
        instance._drift = object()

        instance._load()

        self.assertIsNone(instance.drift_report)


class RrfFuseTests(unittest.TestCase):
    def test_basic(self):
        fused = searcher.SemanticSearcher._rrf_fuse([[0, 1, 2], [0, 2, 1]], k=60)
        self.assertEqual(fused[0], 0)
        self.assertEqual(set(fused[1:]), {1, 2})

    def test_head_agreement(self):
        fused = searcher.SemanticSearcher._rrf_fuse([[5, 3, 1], [5, 2, 4]], k=60)
        self.assertEqual(fused[0], 5)
        self.assertEqual(set(fused), {1, 2, 3, 4, 5})

    def test_union_of_singletons(self):
        fused = searcher.SemanticSearcher._rrf_fuse([[1], [2]], k=60)
        self.assertEqual(set(fused), {1, 2})

    def test_k_canonical(self):
        self.assertEqual(searcher.RRF_K_DEFAULT, 60)

    def test_empty(self):
        self.assertEqual(searcher.SemanticSearcher._rrf_fuse([[], []], k=60), [])
        self.assertEqual(searcher.SemanticSearcher._rrf_fuse([[5]], k=60), [5])


class FilterHelperTests(unittest.TestCase):
    def test_filter_pairs_by_allowed(self):
        pairs = [(1, 0.9), (2, 0.3)]
        filt = searcher.SemanticSearcher._filter_pairs_by_allowed
        self.assertEqual(filt(pairs, {2}), [(2, 0.3)])
        self.assertEqual(filt(pairs, None), pairs)


class DenseRetrieveTests(unittest.TestCase):
    def test_null_distance_is_omitted_without_synthetic_similarity(self):
        class _Result:
            def fetchall(self):
                return [
                    {'rowid': 1, 'distance': None},
                    {'rowid': 2, 'distance': 0.25},
                ]

        class _Connection:
            def execute(self, _sql, _params):
                return _Result()

        instance = searcher.SemanticSearcher.__new__(searcher.SemanticSearcher)
        instance.conn = _Connection()
        instance._drift = None

        pairs = instance._dense_retrieve([1.0], top_n=2)

        self.assertEqual(pairs, [(2, 0.75)])

    def test_tiny_negative_distance_is_preserved_as_the_closest_match(self):
        class _Result:
            def fetchall(self):
                return [
                    {'rowid': 1, 'distance': -1e-6},
                    {'rowid': 2, 'distance': 0.25},
                ]

        class _Connection:
            def __init__(self):
                self.sql = ''

            def execute(self, sql, _params):
                self.sql = sql
                return _Result()

        connection = _Connection()
        instance = searcher.SemanticSearcher.__new__(searcher.SemanticSearcher)
        instance.conn = connection
        instance._drift = None

        pairs = instance._dense_retrieve([1.0], top_n=2)

        self.assertEqual(pairs, [(1, 1.0), (2, 0.75)])
        self.assertIn('distance < 3.4028235e38', connection.sql)
        self.assertNotIn('distance >= 0', connection.sql)


class BuildResultsTests(unittest.TestCase):
    """Guards the filter-then-slice contract — top_k is only counted AFTER
    threshold filtering, so callers actually receive up to N above-threshold rows."""

    def setUp(self):
        self.s = searcher.SemanticSearcher.__new__(searcher.SemanticSearcher)
        # `id` mirrors what the production `_fetch_rows` SELECT returns
        # (chunks.id is the TEXT primary key; rowid is sqlite-implicit).
        # `_to_result` reads row['id'] for the chunk_id field — fixture
        # must supply both keys to round-trip cleanly.
        self.s._fetch_rows = lambda rowids: [
            {
                'rowid': r,
                'id': f'c-{r}',
                'content': f'chunk-{r}',
                'source': 'lessons',
                'source_path': f'file-{r}.md',
                'section_path': None,
                'date': None,
                'type': None,
                'title': None,
            }
            for r in rowids
        ]

    def test_threshold_filters_before_slice(self):
        # Two below threshold (0.2, 0.1), three above (0.9, 0.7, 0.5). top_k=2
        # must return the two highest above threshold, NOT the first two slots
        # (which would have been a 1:1 with rowids before the fix).
        rowids = [1, 2, 3, 4, 5]
        scores = {1: 0.9, 2: 0.2, 3: 0.7, 4: 0.1, 5: 0.5}
        out = self.s._build_results(rowids, scores, top_k=2, dense_threshold=0.3)
        self.assertEqual(len(out), 2)
        self.assertEqual({r['score'] for r in out}, {0.9, 0.7})

    def test_no_threshold_passes_all(self):
        rowids = [1, 2, 3]
        scores = {1: 0.5, 2: 0.4, 3: 0.3}
        out = self.s._build_results(rowids, scores, top_k=10, dense_threshold=None)
        self.assertEqual(len(out), 3)

class VocabPreflightTests(unittest.TestCase):
    """`_query_definitely_misses` is the cheap front-door gate.

    Failure mode it prevents: short queries with NO corpus-term overlap
    burn the full pipeline (~100-250ms) only to return nothing.

    Failure mode the gate must NOT introduce: false-positives on real
    queries — failing open is mandatory whenever the vocab table is
    missing or the query is long.
    """
    def _searcher_with_vocab(self, vocab: set[str]):
        s = searcher.SemanticSearcher.__new__(searcher.SemanticSearcher)
        s._vocab_cache = vocab
        s.conn = object()  # non-None so the property doesn't shortcut
        return s

    def test_short_query_with_missing_token_misses(self):
        s = self._searcher_with_vocab({"webhook", "idempotency", "ledger"})
        self.assertTrue(s._query_definitely_misses("nonexistentterm"))
        self.assertTrue(s._query_definitely_misses("webhook nonexistentterm"))

    def test_short_query_all_tokens_present_does_not_miss(self):
        s = self._searcher_with_vocab({"webhook", "idempotency", "ledger"})
        self.assertFalse(s._query_definitely_misses("webhook ledger"))
        self.assertFalse(s._query_definitely_misses("Webhook"))  # case insensitive

    def test_long_query_always_passes(self):
        """Off-topic noise words in long queries shouldn't gate the search.

        A 6+ token query with one absent token is the typical natural-
        language question; gating on it would block real recall.
        """
        s = self._searcher_with_vocab({"webhook", "idempotency"})
        long_q = "what is the rule for handling enqueue failure when foo is bar"
        self.assertFalse(s._query_definitely_misses(long_q))

    def test_empty_vocab_fails_open(self):
        """Missing vocab table = no preflight, full pipeline runs."""
        s = self._searcher_with_vocab(set())
        self.assertFalse(s._query_definitely_misses("nonexistentterm"))

    def test_empty_query_fails_open(self):
        s = self._searcher_with_vocab({"webhook"})
        self.assertFalse(s._query_definitely_misses(""))
        self.assertFalse(s._query_definitely_misses("   "))


class RerankerInvocationTests(unittest.TestCase):
    def test_vocab_preflight_token_cap_is_exactly_five(self):
        self.assertEqual(searcher._VOCAB_PREFLIGHT_MAX_TOKENS, 5)

    def test_weak_candidates_still_reach_the_reranker(self):
        import os

        instance = searcher.SemanticSearcher.__new__(searcher.SemanticSearcher)
        reranked: list[str] = []
        instance._rerank = lambda query, rows, top_k=None: (
            reranked.append(query) or list(rows)
        )
        instance._build_results = (
            lambda rows, _scores, *, top_k, **_kwargs: [
                {'rowid': rowid} for rowid in rows[:top_k]
            ]
        )
        previous = os.environ.get('DAECORE_RERANK_MODE')
        os.environ['DAECORE_RERANK_MODE'] = 'replace'
        try:
            result = instance._apply_rerank_path(
                query_text='stale index rollback',
                fused=[1, 2, 3],
                dense_score_by_rowid={},
                top_k=3,
                dense_threshold=0.0,
            )
        finally:
            if previous is None:
                os.environ.pop('DAECORE_RERANK_MODE', None)
            else:
                os.environ['DAECORE_RERANK_MODE'] = previous

        self.assertEqual(reranked, ['stale index rollback'])
        self.assertEqual([row['rowid'] for row in result], [1, 2, 3])


class FtsQueryTests(unittest.TestCase):
    def test_drops_short_tokens_and_punct(self):
        # `_fts_query` keeps tokens whose word-only length is >= 2.
        self.assertEqual(searcher._fts_query('a! b?'), '""')  # both 1-char post-strip
        self.assertEqual(searcher._fts_query('foo bar'), '"foo" OR "bar"')
        # Hyphenated identifiers must split into both halves so each
        # part can match the FTS5-tokenized index. The naïve form
        # concatenates `idr-007` → `idr007`, which never matches `idr`
        # / `007` as separate tokens in the index.
        self.assertEqual(searcher._fts_query('idr-007'), '"idr" OR "007"')

    def test_fts_query_quotes_reserved_operators(self):
        self.assertEqual(
            searcher._fts_query('why not this'),
            '"why" OR "not" OR "this"',
        )

    def test_caps_oversized_query(self):
        # Cap to prevent unbounded FTS expressions DoSing the engine.
        big = ' '.join(f't{i}' for i in range(100))
        out = searcher._fts_query(big)
        self.assertEqual(len(out.split(' OR ')), 32)


class QueryVariantTests(unittest.TestCase):
    def test_simple_query_returns_original_only(self):
        q = "How do webhook retries work?"
        self.assertEqual(searcher.query_variants(q), [q])

    def test_splits_multiple_wh_clauses_around_and(self):
        # max_variants=3 pins the SPLITTING mechanics; the default cap is a
        # separate (budget) decision pinned below.
        q = "What caused webhook retries and how should workers handle idempotency?"
        self.assertEqual(
            searcher.query_variants(q, max_variants=3),
            [
                q,
                "What caused webhook retries",
                "How should workers handle idempotency",
            ],
        )

    def test_splits_question_mark_sequences(self):
        q = "What caused webhook retries? How should workers fix them?"
        self.assertEqual(
            searcher.query_variants(q, max_variants=3),
            [
                q,
                "What caused webhook retries",
                "How should workers fix them",
            ],
        )

    def test_default_cap_is_two_variants_for_the_dense_budget(self):
        # Each variant runs a dense pass per lane (corpus + memory), so the
        # default cap bounds worst-case dense work to 4 exact scans per query
        # alongside DAECORE_DENSE_EXACT_MAX_ROWS. Raising it is a latency
        # decision, not a tweak.
        self.assertEqual(searcher._QUERY_VARIANT_MAX, 2)
        q = "What caused webhook retries? How should workers fix them?"
        self.assertEqual(
            searcher.query_variants(q),
            [q, "What caused webhook retries"],
        )

    def test_does_not_split_single_question_with_conjoined_nouns(self):
        q = "How do webhook retries and idempotency interact?"
        self.assertEqual(searcher.query_variants(q), [q])

    def test_does_not_duplicate_original_when_only_punctuation_differs(self):
        q = "How did we patch the directory escape vulnerability when storing files?"
        self.assertEqual(searcher.query_variants(q), [q])

class _VariantSearcher(searcher.SemanticSearcher):
    @property
    def chunk_count(self):
        return 10


class MultiQueryHybridSearchTests(unittest.TestCase):
    """`hybrid_search` runs every admitted query variant through dense+BM25,
    fuses the union via RRF, and reranks by default. The test pins the
    configured mode so it verifies the fused union covers all variant hits
    AND rerank fires. Admission is
    capped at `_QUERY_VARIANT_MAX` even for caller-supplied pairs — the
    dense-time budget must hold no matter who built the list.
    """

    def test_hybrid_search_retrieves_from_query_variants(self):
        import os as _os
        _prev_mode = _os.environ.get('DAECORE_RERANK_MODE')
        _os.environ['DAECORE_RERANK_MODE'] = 'replace'
        try:
            self._run_variant_test()
        finally:
            if _prev_mode is None:
                _os.environ.pop('DAECORE_RERANK_MODE', None)
            else:
                _os.environ['DAECORE_RERANK_MODE'] = _prev_mode

    def _run_variant_test(self):
        s = _VariantSearcher.__new__(_VariantSearcher)
        s.conn = object()
        s._query_definitely_misses = lambda _q: False

        dense_by_embedding = {
            "full-emb": [(1, 0.91)],
            "cause-emb": [(2, 0.82)],
            "fix-emb": [(3, 0.84)],
        }
        bm25_by_query = {
            "What caused webhook retries and how should workers handle idempotency?": [(1, -1.0)],
            "What caused webhook retries": [(2, -1.0)],
            "How should workers handle idempotency": [(3, -1.0)],
        }

        s._dense_retrieve = lambda emb, top_n: dense_by_embedding[emb]
        s._bm25_retrieve_scored = lambda q, top_n: bm25_by_query[q]

        rerank_calls = []

        def _rerank(q, rowids, top_k=None):
            rerank_calls.append((q, list(rowids)))
            return list(rowids)

        s._rerank = _rerank
        s._build_results = lambda rowids, scores, *, top_k, dense_threshold, local_workspace_ids=None, foreign_floor=None: [
            {"rowid": rid, "score": round(scores[rid], 4)}
            for rid in rowids[:top_k]
        ]

        query = "What caused webhook retries and how should workers handle idempotency?"
        results = s.hybrid_search(
            query,
            "full-emb",
            top_k=3,
            top_n=5,
            dense_threshold=0.0,
            query_variants=[
                (query, "full-emb"),
                ("What caused webhook retries", "cause-emb"),
                # A third pair exceeds the dense-time budget and is dropped
                # by `_normalize_query_variant_pairs` (_QUERY_VARIANT_MAX).
                ("How should workers handle idempotency", "fix-emb"),
            ],
        )

        self.assertEqual({r["rowid"] for r in results}, {1, 2})
        self.assertEqual(len(rerank_calls), 1)
        self.assertEqual(set(rerank_calls[0][1]), {1, 2})
        self.assertEqual(
            {r["rowid"]: r["score"] for r in results},
            {1: 0.91, 2: 0.82},
        )


class HybridSearchRerankTests(unittest.TestCase):
    """Production `hybrid_search` always reranks the fused list. DML
    acceleration brings cap=20 cross-encoder p50 from ~1200ms (CPU) to
    ~145ms — interactive enough for the MCP path. `_rerank` applies
    scores the fixed 50-candidate head; the cross-encoder order replaces the
    fused order for the candidates it scored.
    """

    def _build_searcher(self):
        s = _VariantSearcher.__new__(_VariantSearcher)
        s.conn = object()
        s._query_definitely_misses = lambda _q: False
        s._dense_retrieve = lambda emb, top_n: [(1, 0.91), (2, 0.5)]
        s._bm25_retrieve_scored = lambda q, top_n: [(2, -1.0)]
        self.rerank_calls = []
        def _rerank(q, rowids, top_k=None):
            self.rerank_calls.append((q, list(rowids)))
            return list(reversed(list(rowids)))
        s._rerank = _rerank
        s._build_results = lambda rowids, scores, *, top_k, dense_threshold, local_workspace_ids=None, foreign_floor=None: [
            {"rowid": rid} for rid in rowids[:top_k]
        ]
        return s

    def setUp(self):
        import os
        # Rerank is default-on (mode 'replace'); set it explicitly so this
        # class stays robust to any future default change.
        self._prev_mode = os.environ.get('DAECORE_RERANK_MODE')
        os.environ['DAECORE_RERANK_MODE'] = 'replace'

    def tearDown(self):
        import os
        if self._prev_mode is None:
            os.environ.pop('DAECORE_RERANK_MODE', None)
        else:
            os.environ['DAECORE_RERANK_MODE'] = self._prev_mode

    def test_hybrid_search_invokes_rerank(self):
        s = self._build_searcher()
        s.hybrid_search('q', 'full-emb', top_k=2, top_n=5, dense_threshold=0.0)
        self.assertEqual(len(self.rerank_calls), 1)
        self.assertEqual(self.rerank_calls[0][0], 'q')

    def test_hybrid_search_off_mode_skips_rerank(self):
        # Rerank is default-on; DAECORE_RERANK_MODE=off falls back to the cheap
        # fused order (no cross-encoder call). Pins the disable path.
        import os
        prev = os.environ.get('DAECORE_RERANK_MODE')
        os.environ['DAECORE_RERANK_MODE'] = 'off'
        try:
            s = self._build_searcher()
            self.rerank_calls.clear()
            s.hybrid_search('q', 'full-emb', top_k=2, top_n=5, dense_threshold=0.0)
            self.assertEqual(len(self.rerank_calls), 0)
        finally:
            if prev is None:
                os.environ.pop('DAECORE_RERANK_MODE', None)
            else:
                os.environ['DAECORE_RERANK_MODE'] = prev


class RerankerWarmupTests(unittest.TestCase):
    def test_warm_reranker_executes_representative_batch(self):
        s = searcher.SemanticSearcher.__new__(searcher.SemanticSearcher)
        calls = []

        class _Stub:
            def rerank(self, query, passages, batch_size=16):
                passages = list(passages)
                calls.append((query, passages, batch_size))
                return [0.0] * len(passages)

        s._reranker = _Stub()
        s._reranker_warmed = False
        s._init_reranker = lambda: None

        self.assertTrue(s._warm_reranker())
        self.assertTrue(s._reranker_warmed)
        self.assertEqual(len(calls), 1)
        query, passages, batch_size = calls[0]
        self.assertEqual(query, 'warmup retrieval query')
        self.assertEqual(len(passages), 16)
        self.assertEqual(batch_size, 16)

    def test_warm_reranker_failure_tears_down_into_backoff(self):
        """A session whose probe failed must not stay installed: `_rerank`
        invokes any non-None session, so the next recall would pay the
        deferred first-inference work inline. The failed/backoff state also
        reads as serve-fusion-only to the warm-admission gate."""
        s = searcher.SemanticSearcher.__new__(searcher.SemanticSearcher)

        class _Broken:
            def rerank(self, query, passages, batch_size=16):
                raise RuntimeError('probe failed')

        s._reranker = _Broken()
        s._reranker_warmed = False
        s._reranker_failed_at = None
        s._init_reranker = lambda: None

        self.assertFalse(s._warm_reranker())
        self.assertFalse(s._reranker_warmed)
        self.assertIsNone(s._reranker)
        self.assertIsNotNone(s._reranker_failed_at)

    def test_warm_reranker_wrong_shape_probe_is_a_failed_probe(self):
        s = searcher.SemanticSearcher.__new__(searcher.SemanticSearcher)

        class _Truncated:
            def rerank(self, query, passages, batch_size=16):
                return [0.0]  # wrong shape: one score for sixteen passages

        s._reranker = _Truncated()
        s._reranker_warmed = False
        s._reranker_failed_at = None
        s._init_reranker = lambda: None

        self.assertFalse(s._warm_reranker())
        self.assertFalse(s._reranker_warmed)
        self.assertIsNone(s._reranker)
        self.assertIsNotNone(s._reranker_failed_at)


class RerankReplaceModeTests(unittest.TestCase):
    """`_rerank` writes the cross-encoder order over the fused order."""

    def _searcher_with_stub_reranker(self, scores_by_passage):
        s = searcher.SemanticSearcher.__new__(searcher.SemanticSearcher)
        s.conn = object()
        s._reranker_init_attempted = True
        s._reranker_failed_at = None
        s._reranker_warmed = False

        class _Stub:
            def rerank(self, _q, passages):
                return [scores_by_passage[p] for p in passages]
        s._reranker = _Stub()
        s._init_reranker = lambda: None
        s._fetch_rows = lambda rowids: [
            {'rowid': r, 'content': f'p{r}'} for r in rowids
        ]
        return s

    def test_replace_uses_rerank_order_only(self):
        s = self._searcher_with_stub_reranker({'p10': 0.1, 'p20': 0.5, 'p30': 0.9})
        out = s._rerank('q', [10, 20, 30])
        self.assertEqual(out, [30, 20, 10])
        self.assertTrue(s._reranker_warmed)

    def test_disable_short_circuits_rerank(self):
        import os
        previous = os.environ.get('DAECORE_RERANK_MODE')
        os.environ['DAECORE_RERANK_MODE'] = 'off'
        try:
            s = self._searcher_with_stub_reranker({})
            out = s._rerank('q', [10, 20, 30])
            self.assertEqual(out, [10, 20, 30])
        finally:
            if previous is None:
                os.environ.pop('DAECORE_RERANK_MODE', None)
            else:
                os.environ['DAECORE_RERANK_MODE'] = previous


class VocabPreflightLaneTests(unittest.TestCase):
    """An out-of-vocab short query skips ONLY the BM25 lane; the dense lane
    still runs and can return results. (The preflight previously
    short-circuited the whole variant to an empty result, silently killing
    legitimate semantic matches for vocabulary the corpus phrases
    differently.)"""

    def test_oov_query_still_returns_dense_results(self):
        s = _VariantSearcher.__new__(_VariantSearcher)
        s.conn = object()
        s._query_definitely_misses = lambda _q: True

        def _bm25_must_not_run(q, top_n):
            raise AssertionError("BM25 lane must be skipped on vocab miss")

        s._dense_retrieve = lambda emb, top_n: [(7, 0.93)]
        s._bm25_retrieve_scored = _bm25_must_not_run
        s._rerank = lambda q, rowids, top_k=None: list(rowids)
        s._build_results = lambda rowids, scores, *, top_k, dense_threshold, local_workspace_ids=None, foreign_floor=None: [
            {"rowid": rid, "score": round(scores[rid], 4)}
            for rid in rowids[:top_k]
        ]

        results = s.hybrid_search(
            "zzqx", "emb", top_k=3, top_n=5, dense_threshold=0.0,
            query_variants=[("zzqx", "emb")],
        )
        rows = list(results)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["rowid"], 7)


if __name__ == '__main__':
    unittest.main()
