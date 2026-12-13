"""Registered reranker warmup and query-overflow behavior."""
from __future__ import annotations

import hashlib
import io
from unittest import mock

import pytest

from daecore.inference.sequence_budget import QueryWindowExceeded, RerankQueryOverflow
from daecore.storage.index import chunk_projection, connections
from tests._helpers.reranking import RerankerSession, serving_reranker
from tests.retrieval.test_searcher import searcher


class _Counted(RerankerSession):
    """A serving session that reports a fixed query count and must never score."""

    def __init__(self, tokens):
        self.tokens = tokens

    def query_window(self, _query):
        return self.tokens, 128

    def rerank(self, *_args, **_kwargs):  # pragma: no cover - counting never scores
        raise AssertionError('the window check scored passages')


@pytest.mark.parametrize('tokens', [128, 129])
def test_a_serving_reranker_counts_the_query_before_search(monkeypatch, tokens):
    lifetime = serving_reranker(monkeypatch, _Counted(tokens))
    if tokens <= 128:
        lifetime.check_query('a question it reads whole')
        return
    with pytest.raises(QueryWindowExceeded) as caught:
        lifetime.check_query('a question it would cut')
    assert (caught.value.model, caught.value.tokens, caught.value.limit) == ('reranker', 129, 128)


def test_a_count_that_fails_degrades_to_fusion_order_like_scoring(monkeypatch):
    class _Failing(_Counted):
        def query_window(self, _query):
            raise RuntimeError('tokenizer unavailable')

    lifetime = serving_reranker(monkeypatch, _Failing(0))
    # No refusal and no index fault: the search goes on and keeps fusion order.
    lifetime.check_query('a question')
    assert lifetime.degradation is not None and 'tokenizer unavailable' in lifetime.degradation.reason


def test_a_reranker_that_will_not_score_counts_nothing(monkeypatch):
    class _Uncountable(_Counted):
        def query_window(self, _query):  # pragma: no cover - must not be asked
            raise AssertionError('counted a query no reranker will read')

    lifetime = serving_reranker(monkeypatch, _Uncountable(500))
    monkeypatch.setenv('DAECORE_RERANK_MODE', 'off')
    lifetime.check_query('the operator turned reranking off')


def test_the_window_is_checked_before_any_search_work(monkeypatch):
    from daecore.server.lifecycle import get_context
    from daecore.server.reads import recall as recall_reads

    snapshots = []

    class _Refusing:
        def check_query(self, _query):
            raise QueryWindowExceeded(model='reranker', tokens=141, limit=128)

    class _Searcher:
        reranker = _Refusing()

        def read_snapshot(self, **_kwargs):  # pragma: no cover - must not be reached
            snapshots.append(True)
            raise AssertionError('searched before the window check')

    monkeypatch.setattr(get_context(), 'query_searcher', lambda: _Searcher())
    with pytest.raises(QueryWindowExceeded):
        recall_reads.search_channels('a long question', [('a long question', [.1])], corpus=False)
    assert snapshots == []


class RegisteredRerankerBoundaryTests:
    @pytest.fixture(autouse=True)
    def _index_directory(self, tmp_path):
        self.db_path = tmp_path / 'index.db'

    def _searcher_with_overflow(self, action: str):
        instance = searcher.SemanticSearcher(self.db_path)

        class _Bounded:
            def rerank(self, query, passages, batch_size=16):
                raise RerankQueryOverflow(
                    actual_tokens=129,
                    limit=128,
                    action=action,
                )

        instance.conn = connections.open_db(self.db_path, encryption_key=b'x' * 32)
        chunk_projection.init_schema(instance.conn, embed_dim=3)
        atom, digest = instance.conn.payloads.text_atom('passage body')
        assert atom == 1
        assert digest == hashlib.sha256(b'passage body').hexdigest()
        instance.conn.execute('INSERT INTO search_atoms VALUES(?, ?, ?)', (atom, bytes.fromhex(digest), len('passage body')))
        instance.conn.commit()
        return instance, _Bounded()

    @pytest.mark.parametrize(('provider', 'width', 'expected'), [
        ('CUDAExecutionProvider', 4, 4),
        ('WebGpuExecutionProvider', 8, 8),
        ('CPUExecutionProvider', 4, 2),
        ('CPUExecutionProvider', 1, 1),
    ])
    def test_registered_warmup_inputs_reach_the_warmup_probe(self, monkeypatch, provider, width, expected):
        calls = []

        class _Registered(RerankerSession):
            batch_size = width

            def warmup_inputs(self, batch_size=16):
                return (
                    'registered long-shape query',
                    ['registered long-shape passage'] * batch_size,
                )

            def rerank(self, query, passages, batch_size=16):
                passages = list(passages)
                calls.append((query, passages, batch_size))
                return [0.0] * len(passages)

        session = _Registered()
        session.provider = provider
        lifetime = serving_reranker(monkeypatch, session)
        assert lifetime.warm()
        assert lifetime.warm()
        assert session.batch_size == width
        [(query, passages, batch_size)] = calls
        assert query == 'registered long-shape query'
        assert passages == ['registered long-shape passage'] * expected
        assert batch_size == expected

    def test_reranking_waits_its_turn_on_a_busy_model_queue(self, request):
        """Like the query embedding, reranking takes its turn on the shared queue
        instead of giving up once the request's two-second allowance is spent."""
        from daecore.inference.execution import inference_wait_policy

        instance, _ = self._searcher_with_overflow('refuse')
        request.addfinalizer(instance.close)
        policies = []

        class _Recording:
            def rerank(self, query, passages, batch_size=16):
                policies.append(inference_wait_policy())
                return [0.5 for _ in passages]

        scores, degradation = instance._score_passages(
            'a question', [1], texts=instance.result_rows.read_texts([1]), reranker=_Recording())
        assert (scores, degradation, policies) == ({1: 0.5}, None, ['required'])

    @pytest.mark.parametrize('action', ['bypass', 'refuse'])
    def test_query_overflow_refuses_the_query_instead_of_ranking_part_of_it(self, request, action):
        instance, session = self._searcher_with_overflow(action)
        request.addfinalizer(instance.close)
        with mock.patch.object(searcher, '_profile_recall') as profile, \
                mock.patch('sys.stderr', new_callable=io.StringIO) as stderr, \
                pytest.raises(QueryWindowExceeded) as caught:
            instance._score_passages('private query body', [1], texts=instance.result_rows.read_texts([1]), reranker=session)

        assert (caught.value.model, caught.value.tokens, caught.value.limit) == ('reranker', 129, 128)
        assert isinstance(caught.value.__cause__, RerankQueryOverflow)
        profile.assert_called_once_with('search_rerank_query_overflow')
        assert 'private query body' not in stderr.getvalue()
