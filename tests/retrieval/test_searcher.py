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


class OciRankIntegrationTests(unittest.TestCase):
    """Coordinate-conditioned ranking hooks `_build_results` — the single
    funnel all hybrid paths flow through. The reorder runs on the FULL
    fetched pool BEFORE the threshold/slice mechanics, so coordinate-strong
    rows can enter the visible top_k window; the per-row feature layer rides
    each result under 'oci'."""

    def _searcher_with_rows(self, corpus_dates):
        s = searcher.SemanticSearcher.__new__(searcher.SemanticSearcher)
        s._fetch_rows = lambda rowids: [
            {
                'rowid': r,
                'id': f'c-{r}',
                'content': f'chunk-{r}',
                'source': 'decisions',
                'source_path': f'file-{r}.md',
                'section_path': None,
                'date': None,
                'type': None,
                'title': None,
                'corpus_date': corpus_dates.get(r),
            }
            for r in rowids
        ]
        return s

    @staticmethod
    def _today() -> str:
        from datetime import UTC, datetime
        return datetime.now(UTC).date().isoformat()

    def test_default_mode_is_on_with_layers_attached(self):
        # DAECORE_OCI_RANK_MODE unset → 'on': coordinate ranking is not
        # opt-in. With the conservative entry coefficients the fused anchor
        # still dominates an adjacent pair, so this order holds — and every
        # result carries its feature layer.
        s = self._searcher_with_rows({1: None, 2: self._today()})
        self.assertEqual(s._oci_rank_config().mode, 'on')
        out = s._build_results([1, 2], {}, top_k=5, dense_threshold=None)
        self.assertEqual([r['chunk_id'] for r in out], ['c-1', 'c-2'])
        self.assertIn('oci', out[0])
        self.assertIn('features', out[0]['oci'])
        self.assertEqual(out[0]['oci']['features']['fused'], 1.0)
        self.assertGreater(out[1]['oci']['features']['recency'], 0.5)

    def test_shadow_mode_attaches_layers_without_reordering(self):
        from daecore.retrieval.oci_ranker import Coefficients, OciRankConfig
        s = self._searcher_with_rows({1: None, 2: self._today()})
        # Coefficients that WOULD flip the pair in 'on' mode...
        s._oci_rank_config = lambda: OciRankConfig(
            mode='shadow',
            default=Coefficients(fused=0.0, facet_match=0.0, recency=1.0),
        )
        out = s._build_results([1, 2], {}, top_k=5, dense_threshold=None)
        # ...must not move anything in shadow; layers still ride along.
        self.assertEqual([r['chunk_id'] for r in out], ['c-1', 'c-2'])
        self.assertIn('oci', out[0])

    def test_on_mode_reorders_the_pool_before_the_slice(self):
        # top_k=1 with the coordinate-strong (recent) row at the WORSE fused
        # position: only a pre-slice reorder can put it in the returned window.
        from daecore.retrieval.oci_ranker import Coefficients, OciRankConfig
        s = self._searcher_with_rows({1: None, 2: self._today()})
        s._oci_rank_config = lambda: OciRankConfig(
            mode='on',
            default=Coefficients(fused=0.0, facet_match=0.0, recency=1.0),
        )
        out = s._build_results([1, 2], {}, top_k=1, dense_threshold=None)
        self.assertEqual([r['chunk_id'] for r in out], ['c-2'])

    def test_off_mode_emits_no_layer(self):
        from daecore.retrieval.oci_ranker import OciRankConfig
        s = self._searcher_with_rows({1: None})
        s._oci_rank_config = lambda: OciRankConfig(mode='off')
        out = s._build_results([1], {}, top_k=5, dense_threshold=None)
        self.assertNotIn('oci', out[0])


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


class RerankerEarlyExitTests(unittest.TestCase):
    """The early-exit constant + threshold semantics.

    The actual gate fires inside `hybrid_search` (integration-tested
    against the in-tree golden set via `daecore eval`), but the
    constant's value and the comparison shape are worth locking
    independently.
    """
    def test_threshold_below_typical_dense_floor(self):
        """The DEFAULT early-exit floor stays at/under the dense threshold
        callers commonly pass (0.30). Since the early-exit now returns None
        (skip rerank, keep the fused order) instead of [], a higher floor no
        longer DROPS candidates — it only skips the cross-encoder more often —
        but the default stays conservative so rerank still fires on borderline
        queries under the bge-calibrated default. (Per-embedder floors live in
        `_DENSE_THRESHOLDS_BY_PREFIX` and may exceed this, e.g. gte at 0.64.)"""
        self.assertLessEqual(searcher._RERANKER_EARLY_EXIT_THRESHOLD, 0.30)
        self.assertGreater(searcher._RERANKER_EARLY_EXIT_THRESHOLD, 0.0)

    def test_vocab_preflight_token_cap_is_exactly_five(self):
        """Defect killed: a `>=5`-only check passes a regression to e.g.
        500, which would silently defeat the cap's purpose (gating
        long, legitimately-noisy queries again -- see the module
        comment above `_VOCAB_PREFLIGHT_MAX_TOKENS`). Pin the exact,
        currently-justified value instead of a one-sided bound: below 5
        risks blocking normal `recall_*` MCP queries (4-8 token
        average); at/above ~10 the cap stops doing its job. Mirrors the
        exact-pin idiom `test_k_canonical` already uses in this file."""
        self.assertEqual(searcher._VOCAB_PREFLIGHT_MAX_TOKENS, 5)

    def test_early_exit_falls_through_to_fusion_never_empty(self):
        """Regression (default-on rerank): when the top-3 fused candidates
        all sit below the early-exit floor — e.g. a strong-BM25/weak-dense
        query whose top candidates are BM25-driven and carry no dense score
        (0.0) — `_apply_rerank_path` SKIPS the cross-encoder and returns None
        (fall through to the fused order), NEVER [] (which `hybrid_search`
        would surface as EMPTY results, dropping a real BM25 hit)."""
        import os
        s = searcher.SemanticSearcher.__new__(searcher.SemanticSearcher)
        s._early_exit_threshold = 0.64
        reranked = []
        s._rerank = lambda q, fused, top_k=None: (reranked.append(1), list(fused))[1]
        s._build_results = lambda rowids, scores, *, top_k, dense_threshold, oci_context=None, oci_config=None, oci_limit=None, local_workspace_ids=None, foreign_floor=None: [
            {"rowid": r} for r in rowids[:top_k]
        ]
        prev = os.environ.get('DAECORE_RERANK_MODE')
        os.environ['DAECORE_RERANK_MODE'] = 'replace'
        try:
            # top-3 fused carry NO dense score -> .get(.,0.0)=0.0, all < 0.64.
            weak = s._apply_rerank_path(
                query_text='q', fused=[1, 2, 3], dense_score_by_rowid={},
                top_k=5, dense_threshold=0.0,
            )
            self.assertIsNone(weak)          # fall through to fusion, NOT []
            self.assertEqual(reranked, [])   # cross-encoder skipped
            # A strong-dense query DOES reach the reranker.
            strong = s._apply_rerank_path(
                query_text='q', fused=[1, 2, 3],
                dense_score_by_rowid={1: 0.9, 2: 0.9, 3: 0.9},
                top_k=5, dense_threshold=0.0,
            )
            self.assertIsNotNone(strong)
            self.assertEqual(reranked, [1])  # reranker fired exactly once
        finally:
            if prev is None:
                os.environ.pop('DAECORE_RERANK_MODE', None)
            else:
                os.environ['DAECORE_RERANK_MODE'] = prev


class ClassifyQueryShapeTests(unittest.TestCase):
    """`_classify_query_shape` feeds the rerank gate: the cross-encoder LoRA
    was trained on question-passage pairs and degrades on bag-of-keyword
    input (paired eval: covers_all@10 -3.40pp on keyword form). No test
    previously asserted the classifier's actual return value, so a
    regression collapsing both branches to one constant, or silently
    dropping one of the three OR'd signals ('?' present / wh-aux start /
    function-word ratio), would pass unnoticed. Each test below isolates
    ONE signal (the other two must be absent) so a mutant that deletes a
    single branch is caught by a dedicated test, not masked by the other
    two signals firing anyway.
    """

    def setUp(self):
        import os
        self._prev_threshold = os.environ.get('DAECORE_RERANK_FUNCWORD_THRESHOLD')
        # Pin to the documented default (0.20) so the ratio-boundary tests
        # are deterministic regardless of ambient env or test ordering.
        os.environ['DAECORE_RERANK_FUNCWORD_THRESHOLD'] = '0.20'

    def tearDown(self):
        import os
        if self._prev_threshold is None:
            os.environ.pop('DAECORE_RERANK_FUNCWORD_THRESHOLD', None)
        else:
            os.environ['DAECORE_RERANK_FUNCWORD_THRESHOLD'] = self._prev_threshold

    def test_clear_question_with_all_signals_classifies_as_question(self):
        # A natural-language question trips all three signals at once
        # ('?', wh-start "what", ratio 0.6). Defect killed: classifier
        # broken across the board (e.g. always returning 'keyword', or
        # raising).
        self.assertEqual(
            searcher._classify_query_shape("what is the ledger flow?"),
            "question",
        )

    def test_clear_keyword_query_classifies_as_keyword(self):
        # No '?', no wh/aux start, ratio 0/3. Defect killed: classifier
        # defaulting to 'question' for everything (e.g. an inverted
        # return or an always-true signal) -- the reranker would then
        # apply the question-tuned cap to bag-of-keyword input,
        # reproducing the -3.40pp covers_all@10 regression the gate
        # exists to prevent.
        self.assertEqual(
            searcher._classify_query_shape("ledger flow reconciliation"),
            "keyword",
        )

    def test_question_mark_signal_alone_classifies_as_question(self):
        # Isolates signal 1: no wh/aux start ("ledger"), ratio 0/3 (well
        # under threshold) -- ONLY the trailing '?' can fire. Defect
        # killed: the `"?" in text` branch deleted or short-circuited
        # (this case would silently fall through to 'keyword' since
        # neither other signal fires).
        self.assertEqual(
            searcher._classify_query_shape("ledger flow reconciliation?"),
            "question",
        )

    def test_wh_word_start_signal_alone_classifies_as_question(self):
        # Isolates signal 2: no '?', ratio 1/6 = 0.1667 < 0.20 (the
        # wh-word "which" is itself the only function-word token, but
        # the ratio still sits under threshold) -- ONLY the
        # tokens[0]-in-stems check can fire. Defect killed: the wh/aux
        # start-word branch deleted (this case would silently fall
        # through to 'keyword' since neither other signal fires).
        self.assertEqual(
            searcher._classify_query_shape(
                "which ledger reconciliation flow diagram fails"),
            "question",
        )

    def test_funcword_ratio_at_threshold_classifies_as_question(self):
        # Isolates signal 3: no '?', first token "ledger" is not a
        # wh/aux stem. 5 tokens, 1 function word ("with") -> ratio ==
        # 1/5 == 0.20 == threshold exactly. Defect killed: `>=` regressed
        # to `>` (or the ratio comparison direction flipped) would
        # misclassify this boundary case as 'keyword'.
        self.assertEqual(
            searcher._classify_query_shape(
                "ledger flow reconciliation issue with"),
            "question",
        )

    def test_funcword_ratio_just_below_threshold_classifies_as_keyword(self):
        # Same function-word count (1: "with"), one more content token ->
        # ratio == 1/6 ~= 0.1667 < 0.20 threshold. Defect killed: the
        # threshold check ignored or the comparison always-true (e.g.
        # `>=` regressed to a no-op), which would misclassify a genuine
        # keyword query as 'question'.
        self.assertEqual(
            searcher._classify_query_shape(
                "ledger flow reconciliation issue tracker with"),
            "keyword",
        )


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
    fuses the union via RRF. Rerank is opt-in via `DAECORE_RERANK_MODE`.
    The test enables rerank explicitly so it verifies the fused union
    covers all variant hits AND rerank fires when enabled. Admission is
    capped at `_QUERY_VARIANT_MAX` even for caller-supplied pairs — the
    dense-time budget must hold no matter who built the list.
    """

    def test_hybrid_search_retrieves_from_query_variants(self):
        import os as _os
        _prev_mode = _os.environ.get('DAECORE_RERANK_MODE')
        _prev_route = _os.environ.get('DAECORE_PARAPHRASE_ROUTE')
        _os.environ['DAECORE_RERANK_MODE'] = 'replace'
        # Test stubs use synthetic BM25 = -1.0 which trips the paraphrase
        # router (real FTS5 scores are -10 to -50; -1.0 looks like
        # "weak BM25" by the production threshold). Opt out so the test
        # exercises the variant + rerank path it was written to verify.
        _os.environ['DAECORE_PARAPHRASE_ROUTE'] = '0'
        try:
            self._run_variant_test()
        finally:
            if _prev_mode is None:
                _os.environ.pop('DAECORE_RERANK_MODE', None)
            else:
                _os.environ['DAECORE_RERANK_MODE'] = _prev_mode
            if _prev_route is None:
                _os.environ.pop('DAECORE_PARAPHRASE_ROUTE', None)
            else:
                _os.environ['DAECORE_PARAPHRASE_ROUTE'] = _prev_route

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
        s._build_results = lambda rowids, scores, *, top_k, dense_threshold, oci_context=None, oci_config=None, oci_limit=None, local_workspace_ids=None, foreign_floor=None: [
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
    DAECORE_RERANK_CAP (default 20) internally; the cross-encoder order
    replaces the fused order for the candidates it scored.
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
        s._build_results = lambda rowids, scores, *, top_k, dense_threshold, oci_context=None, oci_config=None, oci_limit=None, local_workspace_ids=None, foreign_floor=None: [
            {"rowid": rid} for rid in rowids[:top_k]
        ]
        return s

    def setUp(self):
        import os
        os.environ.pop('DAECORE_DISABLE_RERANKER', None)
        # Rerank is default-on (mode 'replace'); set it explicitly so this
        # class stays robust to any future default change.
        self._prev_mode = os.environ.get('DAECORE_RERANK_MODE')
        os.environ['DAECORE_RERANK_MODE'] = 'replace'
        # Stub BM25 scores are synthetic and look "weak" by the paraphrase
        # router's calibrated threshold (real FTS5 scores are -10 to -50).
        # Opt out of the router so this test exercises the rerank path
        # it was written for.
        self._prev_route = os.environ.get('DAECORE_PARAPHRASE_ROUTE')
        os.environ['DAECORE_PARAPHRASE_ROUTE'] = '0'

    def tearDown(self):
        import os
        os.environ.pop('DAECORE_DISABLE_RERANKER', None)
        if self._prev_mode is None:
            os.environ.pop('DAECORE_RERANK_MODE', None)
        else:
            os.environ['DAECORE_RERANK_MODE'] = self._prev_mode
        if self._prev_route is None:
            os.environ.pop('DAECORE_PARAPHRASE_ROUTE', None)
        else:
            os.environ['DAECORE_PARAPHRASE_ROUTE'] = self._prev_route

    def test_hybrid_search_invokes_rerank(self):
        s = self._build_searcher()
        s.hybrid_search('q', 'full-emb', top_k=2, top_n=5, dense_threshold=0.0)
        self.assertEqual(len(self.rerank_calls), 1)
        self.assertEqual(self.rerank_calls[0][0], 'q')

    def test_hybrid_search_explicit_rerank_false_skips_default_reranker(self):
        s = self._build_searcher()

        results = s.hybrid_search(
            'q',
            'full-emb',
            top_k=2,
            top_n=5,
            dense_threshold=0.0,
            rerank=False,
        )

        self.assertEqual(self.rerank_calls, [])
        self.assertEqual(len(results), 2)

    def test_hybrid_search_off_mode_skips_rerank(self):
        # Rerank is default-on; DAECORE_RERANK_MODE=off falls back to the cheap
        # fused order (no cross-encoder call). Pins the disable path.
        import os
        prev = os.environ.get('DAECORE_RERANK_MODE')
        os.environ['DAECORE_RERANK_MODE'] = 'off'
        # Disable the paraphrase router too — stub BM25 scores trip it, which
        # would short-circuit before the rerank gate this test is verifying.
        prev_route = os.environ.get('DAECORE_PARAPHRASE_ROUTE')
        os.environ['DAECORE_PARAPHRASE_ROUTE'] = '0'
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
            if prev_route is None:
                os.environ.pop('DAECORE_PARAPHRASE_ROUTE', None)
            else:
                os.environ['DAECORE_PARAPHRASE_ROUTE'] = prev_route


class ParaphraseRouterTests(unittest.TestCase):
    """Adaptive router (Win #2): when BM25 finds nothing strong (top-1 score
    > _PARAPHRASE_BM25_WEAK_THRESHOLD = -15.0) but dense does (top-1 > 0.30),
    `hybrid_search` returns the dense order directly, skipping fusion + the
    rerank gate. Recovers the +11pp paraphrase hit@20 lift the 2026-05-08
    evaluation surfaced. Disabled via `DAECORE_PARAPHRASE_ROUTE=0`.
    """

    def _build_searcher(self, dense_top1_score, bm25_top1_score):
        class _ParaphraseSearcher(searcher.SemanticSearcher):
            @property
            def chunk_count(self):
                return 10

        s = _ParaphraseSearcher.__new__(_ParaphraseSearcher)
        s.conn = object()
        s._query_definitely_misses = lambda _q: False
        # `chunk_count > 0` so `hybrid_search`'s empty-corpus guard skips.
        s._dense_retrieve = lambda _emb, top_n: [
            (1, dense_top1_score), (2, dense_top1_score - 0.10),
        ]
        s._bm25_retrieve_scored = lambda _q, top_n: [
            (3, bm25_top1_score), (4, bm25_top1_score - 1.0),
        ]
        s._filter_pairs_by_allowed = lambda pairs, _allowed: pairs
        s._filter_rowids = lambda rowids, _allowed: rowids
        s._build_results = lambda rowids, _scores, *, top_k, dense_threshold, oci_context=None, oci_config=None, oci_limit=None, local_workspace_ids=None, foreign_floor=None: [
            {"rowid": rid} for rid in rowids[:top_k]
        ]
        # Sentinel: rerank should NOT fire when router catches the query.
        self.rerank_calls = []
        s._rerank = lambda q, rowids, top_k=None: (self.rerank_calls.append((q, rowids)) or list(rowids))
        return s

    def setUp(self):
        import os
        os.environ.pop('DAECORE_PARAPHRASE_ROUTE', None)
        # Rerank is default-on; disable it here so these tests isolate the
        # router decision — the rerank_calls==[] assertions verify the router
        # path, not the cross-encoder.
        self._prev_mode = os.environ.get('DAECORE_RERANK_MODE')
        os.environ['DAECORE_RERANK_MODE'] = 'off'

    def tearDown(self):
        import os
        if self._prev_mode is None:
            os.environ.pop('DAECORE_RERANK_MODE', None)
        else:
            os.environ['DAECORE_RERANK_MODE'] = self._prev_mode

    def test_router_fires_on_paraphrase_signal_returns_dense_order(self):
        # bm25_top1 = -5.0 > -15.0 (weak); dense_top1 = 0.55 > 0.30.
        s = self._build_searcher(dense_top1_score=0.55, bm25_top1_score=-5.0)
        results = s.hybrid_search('q', 'emb', top_k=2, top_n=5, dense_threshold=0.0)
        # Dense top-1 was rowid=1; paraphrase router returns dense order.
        self.assertEqual([r["rowid"] for r in results], [1, 2])
        self.assertEqual(self.rerank_calls, [])

    def test_router_skipped_when_bm25_strong(self):
        # bm25_top1 = -25.0 < -15.0 (strong lexical match); router skips.
        # Test reaches the fused path; rerank disabled in setUp, so no
        # rerank either. Returns RRF fusion order.
        s = self._build_searcher(dense_top1_score=0.55, bm25_top1_score=-25.0)
        results = s.hybrid_search('q', 'emb', top_k=2, top_n=5, dense_threshold=0.0)
        # Both lanes contributed; first chunk by RRF is BM25's top-1 (rowid=3)
        # tied with dense's top-1 (rowid=1) at rank 1 — dict insertion order
        # in `_rrf_fuse` puts BM25 first (rankings list = [bm25, dense]).
        self.assertEqual(self.rerank_calls, [])  # rerank still off
        self.assertEqual(len(results), 2)

    def test_router_skipped_when_dense_weak(self):
        # bm25_top1 = -5.0 > -15.0 but dense_top1 = 0.20 < 0.30. Router
        # declines (dense floor failed), falls through to fused. Rerank
        # off by default → no early-exit (early-exit is only applied
        # when rerank is requested, since without the cross-encoder
        # there's no expensive op to short-circuit and the historical
        # empty return spuriously dropped weak-dense queries the K=20
        # agent-consumption metric would have credited).
        s = self._build_searcher(dense_top1_score=0.20, bm25_top1_score=-5.0)
        results = s.hybrid_search('q', 'emb', top_k=2, top_n=5, dense_threshold=0.0)
        self.assertEqual(self.rerank_calls, [])
        # Returns fused order (non-empty) — rerank's empty-on-weak gate
        # is gone for the rerank-off path.
        self.assertEqual(len(results), 2)

    def test_opt_out_disables_router(self):
        import os
        os.environ['DAECORE_PARAPHRASE_ROUTE'] = '0'
        try:
            s = self._build_searcher(dense_top1_score=0.55, bm25_top1_score=-5.0)
            results = s.hybrid_search('q', 'emb', top_k=2, top_n=5, dense_threshold=0.0)
            # Router disabled → falls through to fused path. With router off
            # and rerank off, returns RRF fusion of (dense top1=1, bm25 top1=3).
            self.assertEqual(len(results), 2)
        finally:
            os.environ.pop('DAECORE_PARAPHRASE_ROUTE', None)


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
    """`_rerank` writes the cross-encoder order over the fused order
    (replace semantics). The earlier `DAECORE_RERANK_MODE=merge` path
    and its weight knobs were removed — paired evaluation showed merge
    strictly dominated by replace on adversarial paraphrase.
    """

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
        os.environ['DAECORE_DISABLE_RERANKER'] = '1'
        try:
            s = self._searcher_with_stub_reranker({})
            out = s._rerank('q', [10, 20, 30])
            self.assertEqual(out, [10, 20, 30])
        finally:
            os.environ.pop('DAECORE_DISABLE_RERANKER', None)


class VocabPreflightLaneTests(unittest.TestCase):
    """An out-of-vocab short query skips ONLY the BM25 lane; the dense lane
    still runs and can return results. (The preflight previously
    short-circuited the whole variant to an empty result, silently killing
    legitimate semantic matches for vocabulary the corpus phrases
    differently.)"""

    def test_oov_query_still_returns_dense_results(self):
        import os as _os
        _prev_route = _os.environ.get('DAECORE_PARAPHRASE_ROUTE')
        _os.environ['DAECORE_PARAPHRASE_ROUTE'] = '0'
        try:
            s = _VariantSearcher.__new__(_VariantSearcher)
            s.conn = object()
            s._query_definitely_misses = lambda _q: True

            def _bm25_must_not_run(q, top_n):
                raise AssertionError("BM25 lane must be skipped on vocab miss")

            s._dense_retrieve = lambda emb, top_n: [(7, 0.93)]
            s._bm25_retrieve_scored = _bm25_must_not_run
            s._rerank = lambda q, rowids, top_k=None: list(rowids)
            s._build_results = lambda rowids, scores, *, top_k, dense_threshold, oci_context=None, oci_config=None, oci_limit=None, local_workspace_ids=None, foreign_floor=None: [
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
        finally:
            if _prev_route is None:
                _os.environ.pop('DAECORE_PARAPHRASE_ROUTE', None)
            else:
                _os.environ['DAECORE_PARAPHRASE_ROUTE'] = _prev_route


if __name__ == '__main__':
    unittest.main()
