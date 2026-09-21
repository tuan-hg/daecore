"""searcher.py — fusion math, helpers, _build_results filter-then-slice contract."""
import threading
import unittest
from pathlib import Path

from daecore.retrieval import searcher  # noqa: E402


class SearcherLifecycleTests(unittest.TestCase):
    def test_missing_index_reload_clears_prior_drift_report(self):
        instance = searcher.SemanticSearcher.__new__(searcher.SemanticSearcher)
        instance._reranker_lock = threading.RLock()
        instance._reranker_warm_lock = threading.Lock()
        instance._reranker_active = 0
        instance.db_path = str(Path("definitely-missing-index.db"))
        instance.conn = None
        instance._drift = object()

        instance._load()

        self.assertIsNone(instance.drift_report)


def _fuse(rankings, k=60):
    return list(searcher.SemanticSearcher._rrf_scores([[(atom, rank) for rank, atom in enumerate(rows, 1)] for rows in rankings], k))


class RrfFuseTests(unittest.TestCase):
    def test_basic(self):
        fused = _fuse([[0, 1, 2], [0, 2, 1]], k=60)
        self.assertEqual(fused[0], 0)
        self.assertEqual(set(fused[1:]), {1, 2})

    def test_head_agreement(self):
        fused = _fuse([[5, 3, 1], [5, 2, 4]], k=60)
        self.assertEqual(fused[0], 5)
        self.assertEqual(set(fused), {1, 2, 3, 4, 5})

    def test_union_of_singletons(self):
        fused = _fuse([[1], [2]], k=60)
        self.assertEqual(set(fused), {1, 2})

    def test_k_canonical(self):
        self.assertEqual(searcher.RRF_K_DEFAULT, 60)

    def test_empty(self):
        self.assertEqual(_fuse([[], []], k=60), [])
        self.assertEqual(_fuse([[5]], k=60), [5])




class QueryVariantTests(unittest.TestCase):
    def test_simple_query_returns_original_only(self):
        q = "How do webhook retries work?"
        self.assertEqual(searcher.query_variants(q), [q])

    def test_splits_multiple_wh_clauses_around_and(self):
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

    def test_default_keeps_original_and_two_subqueries(self):
        q = "What caused webhook retries? How should workers fix them?"
        self.assertEqual(
            searcher.query_variants(q),
            [q, "What caused webhook retries", "How should workers fix them"],
        )

    def test_does_not_split_single_question_with_conjoined_nouns(self):
        q = "How do webhook retries and idempotency interact?"
        self.assertEqual(searcher.query_variants(q), [q])

    def test_does_not_duplicate_original_when_only_punctuation_differs(self):
        q = "How did we patch the directory escape vulnerability when storing files?"
        self.assertEqual(searcher.query_variants(q), [q])







class RerankerWarmupTests(unittest.TestCase):
    def test_warm_reranker_executes_representative_batch(self):
        s = searcher.SemanticSearcher.__new__(searcher.SemanticSearcher)
        s._reranker_lock = threading.RLock()
        s._reranker_warm_lock = threading.Lock()
        s._reranker_active = 0
        calls = []

        class _Stub:
            def rerank(self, query, passages, batch_size=16):
                passages = list(passages)
                calls.append((query, passages, batch_size))
                return [0.0] * len(passages)

        s._reranker = _Stub()
        s._reranker_warmed = False
        s.prepare_reranker = lambda: None

        self.assertTrue(s.warm_reranker())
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
        s._reranker_lock = threading.RLock()
        s._reranker_warm_lock = threading.Lock()
        s._reranker_active = 0

        class _Broken:
            def rerank(self, query, passages, batch_size=16):
                raise RuntimeError('probe failed')

        s._reranker = _Broken()
        s._reranker_warmed = False
        s._reranker_failed_at = None
        s.prepare_reranker = lambda: None

        self.assertFalse(s.warm_reranker())
        self.assertFalse(s._reranker_warmed)
        self.assertIsNone(s._reranker)
        self.assertIsNotNone(s._reranker_failed_at)

    def test_warm_reranker_wrong_shape_probe_is_a_failed_probe(self):
        s = searcher.SemanticSearcher.__new__(searcher.SemanticSearcher)
        s._reranker_lock = threading.RLock()
        s._reranker_warm_lock = threading.Lock()
        s._reranker_active = 0

        class _Truncated:
            def rerank(self, query, passages, batch_size=16):
                return [0.0]  # wrong shape: one score for sixteen passages

        s._reranker = _Truncated()
        s._reranker_warmed = False
        s._reranker_failed_at = None
        s.prepare_reranker = lambda: None

        self.assertFalse(s.warm_reranker())
        self.assertFalse(s._reranker_warmed)
        self.assertIsNone(s._reranker)
        self.assertIsNotNone(s._reranker_failed_at)






if __name__ == '__main__':
    unittest.main()
