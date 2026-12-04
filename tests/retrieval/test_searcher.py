"""searcher.py — fusion math, helpers, _build_results filter-then-slice contract."""
import unittest
from pathlib import Path

from daecore.retrieval import searcher  # noqa: E402


class SearcherLifecycleTests(unittest.TestCase):
    def test_missing_index_reload_clears_prior_generation_state(self):
        instance = searcher.SemanticSearcher.__new__(searcher.SemanticSearcher)
        instance.db_path = str(Path("definitely-missing-index.db"))
        instance.conn = None
        instance.index_config_hash = "a previous generation's hash"

        instance._load()

        self.assertIsNone(instance.conn)
        self.assertIsNone(instance.index_config_hash)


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

    def test_shared_questions_keep_both_needs_attached_to_the_event(self):
        for question in (
            "When and why didn't the workers retry on Tuesday?",
            "Why and when did retries change?",
            "When did webhook retries change and why?",
            "Why did webhook retries change and when?",
            "When did webhook retries change? Why?",
            "Why?",
        ):
            for limit in (1, 2, 3):
                with self.subTest(question=question, limit=limit):
                    self.assertEqual(searcher.query_variants(question, max_variants=limit), [question])

    def test_an_independent_question_still_splits_beside_a_shared_one(self):
        q = "What is the cache size? When and why did webhook retries change?"
        self.assertEqual(
            searcher.query_variants(q),
            [q, "What is the cache size", "When and why did webhook retries change"],
        )
        self.assertEqual(searcher.query_variants("How was it fixed; when?"), ["How was it fixed; when?"])

    def test_does_not_duplicate_original_when_only_punctuation_differs(self):
        q = "How did we patch the directory escape vulnerability when storing files?"
        self.assertEqual(searcher.query_variants(q), [q])


if __name__ == '__main__':
    unittest.main()
