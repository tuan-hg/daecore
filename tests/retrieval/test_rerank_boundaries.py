"""Registered reranker warmup and query-overflow behavior."""
from __future__ import annotations

import io
import unittest
from unittest import mock

from daecore.inference.sequence_budget import RerankQueryOverflow
from tests.retrieval.test_searcher import searcher


class RegisteredRerankerBoundaryTests(unittest.TestCase):
    @staticmethod
    def _searcher_with_overflow(action: str):
        instance = searcher.SemanticSearcher.__new__(searcher.SemanticSearcher)

        class _Bounded:
            def rerank(self, query, passages, batch_size=16):
                raise RerankQueryOverflow(
                    actual_tokens=129,
                    limit=128,
                    action=action,
                )

        instance._reranker = _Bounded()
        instance._fetch_rows = lambda rowids: [
            {'rowid': 7, 'content': 'passage body', 'id': 'chunk-7'}
        ]
        return instance

    def test_registered_warmup_inputs_reach_the_searcher_probe(self):
        instance = searcher.SemanticSearcher.__new__(searcher.SemanticSearcher)
        calls = []

        class _Registered:
            batch_size = 4

            def warmup_inputs(self, batch_size=16):
                return (
                    'registered long-shape query',
                    ['registered long-shape passage'] * batch_size,
                )

            def rerank(self, query, passages, batch_size=16):
                passages = list(passages)
                calls.append((query, passages, batch_size))
                return [0.0] * len(passages)

        instance._reranker = _Registered()
        instance._reranker_warmed = False
        instance._init_reranker = lambda: None

        self.assertTrue(instance._warm_reranker())
        query, passages, batch_size = calls[0]
        self.assertEqual(query, 'registered long-shape query')
        self.assertEqual(passages, ['registered long-shape passage'] * 4)
        self.assertEqual(batch_size, 4)

    def test_cuda_unavailable_warns_and_keeps_fusion_order(self):
        from daecore.inference.lora_reranker import RerankerProviderUnavailable

        instance = searcher.SemanticSearcher.__new__(searcher.SemanticSearcher)
        instance._reranker = None
        instance._reranker_warmed = False
        instance._reranker_init_attempted = False
        instance._reranker_failed_at = None
        instance._effective_reranker_model = (
            lambda: 'daecore/gte-reranker-modernbert'
        )

        with mock.patch(
            'daecore.inference.lora_reranker.make_reranker',
            side_effect=RerankerProviderUnavailable(
                'CUDAExecutionProvider is unavailable'
            ),
        ), mock.patch(
            'daecore.inference.providers.rerank_providers',
            return_value=['CPUExecutionProvider'],
        ), mock.patch('sys.stderr', new_callable=io.StringIO) as stderr:
            instance._init_reranker()

        self.assertIsNone(instance._reranker)
        self.assertIn('reranker skipped', stderr.getvalue())
        self.assertIn('fusion-only', stderr.getvalue())

    def test_query_overflow_bypasses_only_the_reranker(self):
        instance = self._searcher_with_overflow('bypass')
        with mock.patch.object(searcher, '_profile_recall') as profile, \
                mock.patch('sys.stderr', new_callable=io.StringIO) as stderr:
            scores, chunk_ids = instance._score_passages(
                'private query body', [7],
            )

        self.assertIsNone(scores)
        self.assertEqual(chunk_ids, {})
        profile.assert_called_once_with('search_rerank_query_overflow')
        message = stderr.getvalue()
        self.assertIn('129 content tokens', message)
        self.assertIn('fusion-order candidates', message)
        self.assertNotIn('private query body', message)

    def test_query_overflow_refusal_is_not_converted_to_bypass(self):
        instance = self._searcher_with_overflow('refuse')
        with self.assertRaises(RerankQueryOverflow):
            instance._score_passages('private query body', [7])
