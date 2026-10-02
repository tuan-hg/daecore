"""Registered reranker warmup and query-overflow behavior."""
from __future__ import annotations

import hashlib
import io
import threading
import unittest
from unittest import mock

import pytest

from daecore.inference.sequence_budget import RerankQueryOverflow
from daecore.storage.index import chunk_projection, connections
from tests.retrieval.test_searcher import searcher


class RegisteredRerankerBoundaryTests(unittest.TestCase):
    @pytest.fixture(autouse=True)
    def _index_directory(self, tmp_path):
        self.db_path = tmp_path / 'index.db'

    def _searcher_with_overflow(self, action: str):
        instance = searcher.SemanticSearcher.__new__(searcher.SemanticSearcher)
        instance._reranker_lock = threading.RLock()
        instance._reranker_warm_lock = threading.Lock()
        instance._reranker_active = 0

        class _Bounded:
            def rerank(self, query, passages, batch_size=16):
                raise RerankQueryOverflow(
                    actual_tokens=129,
                    limit=128,
                    action=action,
                )

        instance._reranker = _Bounded()
        instance.conn = connections.open_db(self.db_path, encryption_key=b'x' * 32)
        chunk_projection.init_schema(instance.conn, embed_dim=3)
        atom, digest = instance.conn.payloads.text_atom('passage body')
        assert atom == 1
        assert digest == hashlib.sha256(b'passage body').hexdigest()
        instance.conn.execute('INSERT INTO search_atoms VALUES(?, ?, ?)', (atom, bytes.fromhex(digest), len('passage body')))
        instance.conn.commit()
        return instance

    def test_registered_warmup_inputs_reach_the_searcher_probe(self):
        instance = searcher.SemanticSearcher.__new__(searcher.SemanticSearcher)
        instance._reranker_lock = threading.RLock()
        instance._reranker_warm_lock = threading.Lock()
        instance._reranker_active = 0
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
        instance.prepare_reranker = lambda: None

        self.assertTrue(instance.warm_reranker())
        query, passages, batch_size = calls[0]
        self.assertEqual(query, 'registered long-shape query')
        self.assertEqual(passages, ['registered long-shape passage'] * 4)
        self.assertEqual(batch_size, 4)

    def test_query_overflow_bypasses_only_the_reranker(self):
        instance = self._searcher_with_overflow('bypass')
        self.addCleanup(instance.close)
        with mock.patch.object(searcher, '_profile_recall') as profile, \
                mock.patch('sys.stderr', new_callable=io.StringIO) as stderr:
            scores, degradation = instance._score_passages(
                'private query body', [1], reranker=instance._reranker,
            )

        self.assertIsNone(scores)
        self.assertEqual(degradation.code, 'rerank-query-overflow')
        profile.assert_called_once_with('search_rerank_query_overflow')
        message = stderr.getvalue()
        self.assertIn('129 content tokens', message)
        self.assertIn('fusion-order candidates', message)
        self.assertNotIn('private query body', message)

    def test_query_overflow_refusal_is_not_converted_to_bypass(self):
        instance = self._searcher_with_overflow('refuse')
        self.addCleanup(instance.close)
        with self.assertRaises(RerankQueryOverflow):
            instance._score_passages('private query body', [1], reranker=instance._reranker)
