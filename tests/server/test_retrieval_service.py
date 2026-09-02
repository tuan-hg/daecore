from __future__ import annotations

from types import SimpleNamespace

from daecore.memory.evidence_inspection import INSPECTION_SCHEMA_VERSION
from daecore.retrieval.contracts import RetrievalRequest
from daecore.server.search.service import _ranking_identity
from tests._helpers.evidence_ids import corp_ref


def _config():
    return SimpleNamespace(
        index_path='missing-index',
        fusion=SimpleNamespace(mode='rrf'),
        embedder_model='embedder',
        reranker_model='reranker',
        index_signature=lambda: 'index-signature',
    )


def test_ranking_identity_reports_a_served_rerank_when_only_tail_items_deliver() -> None:
    """Store-side filtering can remove every scored row after model use.

    The response must describe the operation that ran, not infer model use
    from whichever unscored tail row happened to survive delivery policy.
    """
    ranking = _ranking_identity(
        _config(),
        result_type=None,
        items=[{'reference': 'mem_' + 'a' * 64, 'fused_rank': None}],
        query_embedding=[0.1],
        rerank_served=True,
        rerank_degradation=None,
        memory_context={'ranking_pipeline': 'memory_hybrid'},
        served_generation=7,
        served_index_signature='served-signature',
    )

    assert ranking['pipeline'] == 'hybrid_rerank'
    assert ranking['reranker_state'] == 'served'
    assert ranking['generation'] == 7
    assert ranking['index_signature'] == 'served-signature'
    assert len(ranking['identity']) == 64


def test_ranking_identity_distinguishes_operator_off_from_model_unavailable(
    monkeypatch,
) -> None:
    monkeypatch.setenv('DAECORE_RERANK_MODE', 'off')

    ranking = _ranking_identity(
        _config(),
        result_type=None,
        items=[{'reference': 'corp_' + 'b' * 64}],
        query_embedding=[0.1],
        rerank_served=False,
        rerank_degradation=None,
        memory_context={'ranking_pipeline': None},
        served_generation=7,
        served_index_signature='served-signature',
    )

    assert ranking['pipeline'] == 'hybrid_fusion'
    assert ranking['reranker_state'] == 'operator_off'


def test_corpus_inspection_never_constructs_the_active_searcher(monkeypatch) -> None:
    from daecore.server.search import service

    reference = corp_ref('read-only-inspection')
    monkeypatch.setattr(
        'daecore.server._get_searcher',
        lambda: (_ for _ in ()).throw(AssertionError('searcher construction mutates')),
    )
    monkeypatch.setattr(
        'daecore.server._get_config',
        lambda: SimpleNamespace(index_path='missing-index'),
    )
    monkeypatch.setattr(
        'daecore.storage.index_generations.index_exists',
        lambda _path: False,
    )
    monkeypatch.setattr(
        'daecore.memory.evidence_inspection.inspect_memory',
        lambda value, **_kwargs: {
            'schema_version': INSPECTION_SCHEMA_VERSION,
            'kind': 'evidence_inspection',
            'reference': value,
            'lane': 'source_projection',
            'occurrence': {},
            'context': {},
        },
    )

    response = service.execute_inspection(
        RetrievalRequest.inspect(reference),
    ).response

    assert response.ok is True
    assert response.inspection['reference'] == reference


def test_memory_only_search_survives_an_unreadable_derived_index(monkeypatch) -> None:
    from daecore.server.search import service

    reference = 'mem_' + 'c' * 64
    config = _config()
    monkeypatch.setattr('daecore.server._get_config', lambda: config)
    monkeypatch.setattr('daecore.server._get_memory_store', lambda: object())
    monkeypatch.setattr(
        'daecore.server._search_recall_channels',
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            RuntimeError('index passage geometry is not current'),
        ),
    )
    monkeypatch.setattr(
        service,
        '_embed_query_or_degrade',
        lambda _query, **_kwargs: ([0.1], None),
    )
    monkeypatch.setattr(
        'daecore.retrieval.context_composer.retrieve_memory_context',
        lambda *_args, **_kwargs: {
            'items': [{
                'memory_id': reference,
                'score': 1.0,
                'score_kind': 'lexical_overlap',
                'excerpt': 'quoralis survives derived-index drift',
                'channel': 'generated_memory',
            }],
            'ranking_pipeline': 'memory_lexical_fallback',
            'score_kind': 'lexical_overlap',
            'degraded': True,
            'degradation_reason': 'no_memory_index_rows',
            'dropped': [],
            'filtered_total': 0,
            'filtered_reasons': {},
        },
    )
    monkeypatch.setattr(
        'daecore.retrieval.context_composer.compose_context_bundle',
        lambda _query, _corpus, memory, **_kwargs: {
            'items': list(memory['items']),
        },
    )

    response = service.execute_search(
        RetrievalRequest.search('quoralis', result_type='memory'),
    ).response

    assert response.ok is True
    assert [item['reference'] for item in response.items] == [reference]
    assert response.ranking['pipeline'] == 'lexical_fallback'
    assert response.ranking['reranker_state'] == 'not_run_lexical_fallback'
    assert response.ranking['generation'] is None
    assert response.ranking['index_signature'] is None
    assert response.channels['corpus']['attempted'] is False
    assert response.channels['memory'] == {
        'attempted': True,
        'delivered': 1,
        'degraded': True,
        'reason': 'memory_index_unavailable',
    }
    assert response.notices[-1]['reason'] == 'memory_index_unavailable'


def test_combined_search_keeps_memory_when_the_corpus_index_is_unreadable(
    monkeypatch,
) -> None:
    from daecore.server.search import service

    reference = 'mem_' + 'e' * 64
    monkeypatch.setattr('daecore.server._get_config', _config)
    monkeypatch.setattr('daecore.server._get_memory_store', lambda: object())
    monkeypatch.setattr(
        'daecore.server._resolve_scoping',
        lambda *_args, **_kwargs: (SimpleNamespace(state='resolved'),),
    )
    monkeypatch.setattr(
        'daecore.server._search_recall_channels',
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            RuntimeError('no verified generation'),
        ),
    )
    monkeypatch.setattr(
        service,
        '_embed_query_or_degrade',
        lambda _query, **_kwargs: ([0.1], None),
    )
    monkeypatch.setattr(
        'daecore.retrieval.context_composer.retrieve_memory_context',
        lambda *_args, **_kwargs: {
            'items': [{
                'memory_id': reference,
                'score': 1.0,
                'score_kind': 'lexical_overlap',
                'excerpt': 'canonical memory remains searchable',
                'channel': 'generated_memory',
            }],
            'ranking_pipeline': 'memory_lexical_fallback',
            'score_kind': 'lexical_overlap',
            'degraded': False,
            'degradation_reason': None,
            'dropped': [],
            'filtered_total': 0,
            'filtered_reasons': {},
        },
    )
    monkeypatch.setattr(
        'daecore.retrieval.context_composer.compose_context_bundle',
        lambda _query, _corpus, memory, **_kwargs: {
            'items': list(memory['items']),
        },
    )

    response = service.execute_search(RetrievalRequest.search('quoralis')).response

    assert response.ok is True
    assert [item['reference'] for item in response.items] == [reference]
    assert response.ranking['pipeline'] == 'lexical_fallback'
    assert response.ranking['reranker_state'] == 'not_run_lexical_fallback'
    assert response.ranking['generation'] is None
    assert response.channels['corpus'] == {
        'attempted': True,
        'delivered': 0,
        'degraded': True,
        'reason': 'corpus_index_unavailable',
    }
    assert response.channels['memory'] == {
        'attempted': True,
        'delivered': 1,
        'degraded': False,
        'reason': None,
    }
    assert any(
        notice['code'] == 'corpus_index_unavailable'
        for notice in response.notices
    )


def test_corpus_search_returns_an_empty_degraded_lane_without_an_index(
    monkeypatch,
) -> None:
    from daecore.server.search import service

    monkeypatch.setattr('daecore.server._get_config', _config)
    monkeypatch.setattr(
        'daecore.server._resolve_scoping',
        lambda *_args, **_kwargs: (SimpleNamespace(state='resolved'),),
    )
    monkeypatch.setattr(
        'daecore.server._search_recall_channels',
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            RuntimeError('no verified generation'),
        ),
    )
    monkeypatch.setattr(
        service,
        '_embed_query_or_degrade',
        lambda _query, **_kwargs: ([0.1], None),
    )
    monkeypatch.setattr(
        'daecore.retrieval.context_composer.compose_context_bundle',
        lambda *_args, **_kwargs: {'items': []},
    )

    response = service.execute_search(
        RetrievalRequest.search('quoralis', result_type='corpus'),
    ).response

    assert response.ok is True
    assert response.items == ()
    assert response.channels['corpus'] == {
        'attempted': True,
        'delivered': 0,
        'degraded': True,
        'reason': 'corpus_index_unavailable',
    }
    assert response.channels['memory'] == {
        'attempted': False,
        'delivered': 0,
        'degraded': False,
        'reason': None,
    }


def test_memory_only_search_uses_lexical_fallback_while_models_are_staging(
    monkeypatch,
) -> None:
    from daecore.inference.model.registry import ModelStagingInProgress
    from daecore.server.search import service

    reference = 'mem_' + 'd' * 64
    monkeypatch.setattr('daecore.server._get_config', _config)
    monkeypatch.setattr('daecore.server._get_memory_store', lambda: object())
    monkeypatch.setattr(
        'daecore.server._embed',
        lambda _query: (_ for _ in ()).throw(ModelStagingInProgress('staging')),
    )
    monkeypatch.setattr(
        'daecore.server._search_recall_channels',
        lambda *_args, **_kwargs: ([], None, {}),
    )
    monkeypatch.setattr(
        'daecore.retrieval.context_composer.retrieve_memory_context',
        lambda *_args, **_kwargs: {
            'items': [{
                'memory_id': reference,
                'score': 1.0,
                'score_kind': 'lexical_overlap',
                'excerpt': 'available while the model finishes staging',
                'channel': 'generated_memory',
            }],
            'ranking_pipeline': 'memory_lexical_fallback',
            'score_kind': 'lexical_overlap',
            'degraded': False,
            'degradation_reason': None,
            'dropped': [],
            'filtered_total': 0,
            'filtered_reasons': {},
        },
    )
    monkeypatch.setattr(
        'daecore.retrieval.context_composer.compose_context_bundle',
        lambda _query, _corpus, memory, **_kwargs: {
            'items': list(memory['items']),
        },
    )

    response = service.execute_search(
        RetrievalRequest.search('query', result_type='memory'),
    ).response

    assert response.ok is True
    assert [item['reference'] for item in response.items] == [reference]
    assert response.ranking['reranker_state'] == 'not_run_lexical_fallback'
    assert response.channels['memory']['reason'] == 'memory_embedder_unavailable'
    assert any(
        notice['code'] == 'memory_embedder_unavailable'
        for notice in response.notices
    )


def test_search_binds_ranking_to_the_generation_that_served(monkeypatch) -> None:
    from daecore.server.search import service
    from daecore.server.search.recall import RecallCorpusResults

    reference = corp_ref('served-generation')
    results = RecallCorpusResults(
        [{'fused_rank': 1}],
        rerank_degradation=SimpleNamespace(code='old-failure'),
        served_generation=41,
        served_index_signature='served-config-hash',
    )
    monkeypatch.setenv('DAECORE_RERANK_MODE', 'replace')
    monkeypatch.setattr('daecore.server._get_config', _config)
    monkeypatch.setattr(
        'daecore.server._resolve_scoping',
        lambda *_args, **_kwargs: (SimpleNamespace(state='resolved'),),
    )
    monkeypatch.setattr(
        'daecore.server._search_recall_channels',
        lambda *_args, **_kwargs: (results, None, {}),
    )
    monkeypatch.setattr(
        service,
        '_embed_query_or_degrade',
        lambda _query, **_kwargs: ([0.1], None),
    )
    monkeypatch.setattr(
        'daecore.retrieval.context_composer.compose_context_bundle',
        lambda *_args, **_kwargs: {
            'items': [{
                'chunk_id': reference,
                'channel': 'corpus',
                'excerpt': 'served result',
                'score': 0.9,
                'score_kind': 'reranker',
                'fused_rank': 1,
            }],
        },
    )

    response = service.execute_search(
        RetrievalRequest.search('query', result_type='corpus'),
    ).response

    assert response.ranking['generation'] == 41
    assert response.ranking['index_signature'] == 'served-config-hash'
    assert response.ranking['reranker_state'] == 'served'
    assert not any(notice['code'] == 'old-failure' for notice in response.notices)


def test_reranker_failure_marks_each_attempted_ranking_channel(monkeypatch) -> None:
    from daecore.server.search import service
    from daecore.server.search.recall import RecallCorpusResults

    reference = corp_ref('rerank-degraded')
    results = RecallCorpusResults(
        [{'fused_rank': None}],
        rerank_degradation=SimpleNamespace(
            code='rerank-failed',
            message='reranking failed; fused order served',
        ),
    )
    monkeypatch.setenv('DAECORE_RERANK_MODE', 'replace')
    monkeypatch.setattr('daecore.server._get_config', _config)
    monkeypatch.setattr(
        'daecore.server._resolve_scoping',
        lambda *_args, **_kwargs: (SimpleNamespace(state='resolved'),),
    )
    monkeypatch.setattr(
        'daecore.server._search_recall_channels',
        lambda *_args, **_kwargs: (results, [], {}),
    )
    monkeypatch.setattr(
        service,
        '_embed_query_or_degrade',
        lambda _query, **_kwargs: ([0.1], None),
    )
    monkeypatch.setattr(
        service,
        '_memory_context',
        lambda *_args, **_kwargs: {
            'items': [],
            'ranking_pipeline': 'memory_hybrid',
            'degraded': False,
            'degradation_reason': None,
        },
    )
    monkeypatch.setattr(
        'daecore.retrieval.context_composer.compose_context_bundle',
        lambda *_args, **_kwargs: {
            'items': [{
                'chunk_id': reference,
                'channel': 'corpus',
                'excerpt': 'fused-order result',
                'score': 0.5,
                'score_kind': 'fusion',
            }],
        },
    )

    response = service.execute_search(RetrievalRequest.search('query')).response

    assert response.ranking['reranker_state'] == 'degraded'
    assert response.channels['corpus']['reason'] == 'rerank-failed'
    assert response.channels['memory']['reason'] == 'rerank-failed'
