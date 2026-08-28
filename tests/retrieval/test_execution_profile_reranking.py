"""Reranking distinguishes designed absence from runtime degradation."""
import io
from unittest import mock

import pytest

from daecore.inference.directml_worker import DirectMLWorkerCrashed
from daecore.inference.lora_reranker import RerankerProviderUnavailable
from daecore.inference.profile import circuit
from daecore.inference.profile.registry import CUDA_V1, DML_V1
from tests._helpers.evidence_ids import corp_ref
from tests.retrieval.test_searcher import searcher


@pytest.fixture(autouse=True)
def _reset_circuit():
    circuit.reset_all_for_tests()
    yield
    circuit.reset_all_for_tests()


def _empty_searcher():
    instance = searcher.SemanticSearcher.__new__(searcher.SemanticSearcher)
    instance._reranker = None
    instance._reranker_warmed = False
    instance._reranker_init_attempted = False
    instance._reranker_failed_at = None
    instance._effective_reranker_model = lambda: 'daecore/gte-reranker-modernbert'
    return instance


def test_provider_failure_warns_and_keeps_fusion_order():
    instance = _empty_searcher()
    with mock.patch(
        'daecore.inference.profile.placement', CUDA_V1.placement,
    ), mock.patch(
        'daecore.inference.lora_reranker.make_reranker',
        side_effect=RerankerProviderUnavailable(
            'CUDAExecutionProvider is unavailable',
        ),
    ), mock.patch(
        'daecore.inference.providers.rerank_providers',
        return_value=['CPUExecutionProvider'],
    ), mock.patch('sys.stderr', new_callable=io.StringIO) as stderr:
        instance._init_reranker()

    assert instance._reranker is None
    assert 'reranker skipped' in stderr.getvalue()
    assert 'fusion-only' in stderr.getvalue()
    assert instance.rerank_degradation.code == 'rerank-failed'


def test_fusion_only_profile_is_designed_posture_not_degradation():
    instance = _empty_searcher()
    with mock.patch('sys.stderr', new_callable=io.StringIO) as stderr:
        instance._init_reranker()

    assert instance._reranker is None
    assert 'not served by the active execution profile' in stderr.getvalue()
    assert instance.rerank_degradation is None
    assert circuit.snapshot_all() == {}


def test_directml_worker_crash_keeps_recall_on_fusion_order():
    instance = _empty_searcher()
    with mock.patch(
        'daecore.inference.profile.placement', DML_V1.placement,
    ), mock.patch(
        'daecore.inference.lora_reranker.make_reranker',
        side_effect=DirectMLWorkerCrashed(
            exit_code=-1073741819,
            operation='create_session',
        ),
    ), mock.patch('sys.stderr', new_callable=io.StringIO) as stderr:
        instance._init_reranker()

    assert instance._reranker is None
    assert 'fusion-only' in stderr.getvalue()
    assert instance.rerank_degradation.code == 'rerank-failed'


def test_mid_rerank_worker_crash_returns_the_existing_fusion_order():
    instance = _empty_searcher()
    instance._reranker = mock.Mock()
    instance._reranker_warmed = True
    instance._reranker.rerank.side_effect = DirectMLWorkerCrashed(
        exit_code=-1073741819,
        operation='run_session',
    )
    instance._fetch_rows = lambda _rowids: [
        {'rowid': 1, 'id': corp_ref('one'), 'content': 'first'},
        {'rowid': 2, 'id': corp_ref('two'), 'content': 'second'},
    ]

    with mock.patch('sys.stderr', new_callable=io.StringIO) as stderr:
        scores, chunk_ids = instance._score_passages('query', [1, 2])

    assert scores is None
    assert chunk_ids == {}
    assert instance._reranker is None
    assert instance.rerank_degradation.code == 'rerank-failed'
    assert 'returning fusion-order candidates' in stderr.getvalue()
