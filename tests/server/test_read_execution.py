from __future__ import annotations

from types import SimpleNamespace

import pytest

from daecore.inference.failures import AcceleratorError
from daecore.memory.canonical.errors import MemoryQueryChanged
from daecore.retrieval.contracts import RetrievalRequest
from daecore.retrieval.searcher import RetrievalStateChanged
from daecore.server.lifecycle import ServingWarming, get_context
from daecore.storage.database import ReadPoolRetired
from daecore.storage.index.errors import EmbedderMismatchError, SchemaMismatchError
from tests._helpers.evidence_ids import corp_ref, doc_ref, mem_ref
from tests._helpers.memory_revisions import ABSENT_REVISION
from tests._helpers.memory_store import store_config
from tests._helpers.recall_packet import with_recording_dates
from tests._helpers.search_membership import memory_store_stub


def _config():
    return SimpleNamespace(
        index_path='missing-index',
        embedder_model='embedder',
        reranker_model='reranker',
        index_signature=lambda: 'index-signature',
    )


@pytest.mark.parametrize('served', [True, False], ids=['filtered-ranked-memory', 'operator-off'])
def test_ranking_describes_the_operation_after_scored_memory_is_filtered(monkeypatch, served):
    from daecore.server.reads import execution as read_execution
    from daecore.server.reads.recall import RecallCorpusResults

    # The only delivered row is an unscored corpus tail. A ranked memory row
    # existed before the live store policy removed it.
    results = RecallCorpusResults(
        [{'chunk_id': corp_ref('tail'), 'text': 'unscored source tail', 'fused_rank': None}],
        served_generation=7, served_index_signature='served-signature',
    )
    monkeypatch.setenv('DAECORE_RERANK_MODE', 'replace' if served else 'off')
    monkeypatch.setattr(get_context(), 'config', _config)
    monkeypatch.setattr(get_context(), 'memory_store', lambda **_kwargs: memory_store_stub())
    monkeypatch.setattr(get_context(), 'embed', lambda query: [(query, [.1])])
    monkeypatch.setattr(read_execution, 'resolve_workspace_selection',
                        lambda *_a, **_kw: SimpleNamespace(state='pinned', workspace_ids=('test',)))
    monkeypatch.setattr(read_execution, 'search_channels', lambda *_a, **_kw: (
        results, [], {'filtered-memory': {'fused_rank': 1}} if served else {},
    ))
    monkeypatch.setattr('daecore.retrieval.context_composer.prepare_memory_context',
                        lambda *_a, **_kw: {'items': [], 'ranking_pipeline': 'memory_hybrid'})

    response = read_execution.execute_search(RetrievalRequest.search('query')).response

    assert [item['reference'] for item in response.items] == [corp_ref('tail')]
    ranking = response.ranking
    assert ranking['pipeline'] == ('hybrid_rerank' if served else 'hybrid_fusion')
    assert ranking['fusion'] == 'rrf'
    assert ranking['reranker_state'] == ('served' if served else 'operator_off')
    assert ranking['generation'] == 7
    assert ranking['index_signature'] == 'served-signature'
    assert len(ranking['identity']) == 64


def _search_ranked(monkeypatch, results):
    from daecore.server.reads import execution as read_execution

    monkeypatch.setenv('DAECORE_RERANK_MODE', 'replace')
    monkeypatch.setattr(get_context(), 'config', _config)
    monkeypatch.setattr(get_context(), 'memory_store', lambda **_kwargs: memory_store_stub())
    monkeypatch.setattr(get_context(), 'embed', lambda query: [(query, [.1])])
    monkeypatch.setattr(read_execution, 'resolve_workspace_selection',
                        lambda *_a, **_kw: SimpleNamespace(state='pinned', workspace_ids=('test',)))
    monkeypatch.setattr(read_execution, 'search_channels', lambda *_a, **_kw: (results, [], {}))
    monkeypatch.setattr('daecore.retrieval.context_composer.prepare_memory_context',
                        lambda *_a, **_kw: {'items': [], 'ranking_pipeline': 'memory_hybrid'})
    return read_execution.execute_search(RetrievalRequest.search('query')).response


def test_a_reply_ranked_from_part_of_the_head_says_how_much_was_read(monkeypatch):
    from daecore.server.reads.recall import RecallCorpusResults

    response = _search_ranked(monkeypatch, RecallCorpusResults(
        [{'chunk_id': corp_ref('top'), 'text': 'reranked top', 'fused_rank': 0, 'rerank_score': 2.0}],
        ranking_read=(30, 50),
    ))

    assert response.ranking['reranker_state'] == 'partial'
    [notice] = [notice for notice in response.notices if notice['code'] == 'ranking_partial']
    assert notice['count'] == 30 and 'top 30 of 50 candidates' in notice['message']
    assert 'retry' not in notice['message'].lower()


def test_a_partial_read_whose_scored_candidates_all_failed_to_read_still_says_ranking_ran(monkeypatch):
    """No ranked candidate survived the read, but ranking ran on the top: the state agrees with the notice."""
    from daecore.server.reads.recall import RecallCorpusResults

    response = _search_ranked(monkeypatch, RecallCorpusResults([], ranking_read=(30, 50)))

    assert response.ranking['reranker_state'] == 'partial'
    assert [notice['code'] for notice in response.notices if notice['code'] == 'ranking_partial'] == ['ranking_partial']


def test_a_reply_too_slow_to_rerank_is_told_apart_from_a_failed_reranker(monkeypatch):
    from daecore.retrieval.reranking import RerankDegradation
    from daecore.server.reads.recall import RecallCorpusResults

    response = _search_ranked(monkeypatch, RecallCorpusResults(
        [{'chunk_id': corp_ref('first'), 'text': 'search order', 'fused_rank': None}],
        rerank_degradation=RerankDegradation(code='rerank_time_limited', reason='out of time',
                                             provider='CPUExecutionProvider'),
    ))

    assert response.ranking['reranker_state'] == 'time_limited'
    assert response.selection['status'] == 'ranking_degraded'
    [notice] = [notice for notice in response.notices if notice['code'] == 'rerank_time_limited']
    assert 'time limit' in notice['message'] and 'retry' not in notice['message'].lower()


def test_corpus_inspection_never_constructs_the_active_searcher(monkeypatch) -> None:
    from daecore.server.reads import execution as read_execution

    reference = corp_ref('read-only-inspection')
    monkeypatch.setattr(
        get_context(), 'searcher',
        lambda: (_ for _ in ()).throw(AssertionError('searcher construction mutates')),
    )
    monkeypatch.setattr(
        get_context(), 'config',
        lambda: SimpleNamespace(index_path='missing-index'),
    )
    monkeypatch.setattr(
        'daecore.storage.index.generations.index_exists',
        lambda _path: False,
    )
    monkeypatch.setattr(
        'daecore.memory.evidence_inspection.inspect_evidence',
        lambda value, **_kwargs: {
            'kind': 'evidence_inspection',
            'id': value,
            'lane': 'source_projection',
            'occurrence': {},
            'context': {},
        },
    )

    response = read_execution.execute_inspection(
        RetrievalRequest.inspect(reference),
    ).response

    assert response.ok is True
    assert response.inspection['id'] == reference


@pytest.mark.parametrize(('global_config', 'row_workspace', 'registered', 'expected'), [
    (False, 'local', None, '/work/local'),
    (False, 'other', None, None),
    (True, 'other', 'available', '/work/other'),
    (True, 'other', 'disabled', None),
    (True, 'other', None, None),
])
def test_corpus_inspection_routes_relative_paths_to_their_own_workspace(
    monkeypatch, global_config, row_workspace, registered, expected,
):
    from daecore.server.reads import execution as read_execution
    from daecore.workspace.registry import Registry, WorkspaceEntry

    reference = corp_ref('workspace-source-route')
    monkeypatch.setattr(get_context(), 'config', lambda: SimpleNamespace(
        index_path='missing-index', is_global=global_config,
        repo_root='/work/local', workspace_id='local',
    ))

    def load_registry():
        return Registry(workspaces=(WorkspaceEntry(
            workspace_id='other', display_name='Other', root_path='/work/other',
            disabled=registered == 'disabled', availability='available',
        ),) if registered else ())

    monkeypatch.setattr('daecore.workspace.registry.load_registry_cached', load_registry)
    monkeypatch.setattr('daecore.storage.index.generations.index_exists', lambda _path: False)
    # This fixture isolates location enrichment after evidence lookup. The
    # tool tests cover access refusal and recovery with persisted passages.
    monkeypatch.setattr('daecore.memory.evidence_inspection.inspect_evidence', lambda value, **_kw: {
        'kind': 'evidence_inspection',
        'id': value, 'lane': 'source_projection', 'context': {},
        'occurrence': {'id': value, 'source_path': 'docs/same.md', 'workspace_id': row_workspace},
    })
    response = read_execution.execute_inspection(RetrievalRequest.inspect(reference)).response
    assert response.ok
    assert response.inspection['occurrence']['source_path'] == 'docs/same.md'
    assert response.inspection['occurrence']['workspace_root'] == expected


@pytest.mark.parametrize('id_prefix', [None, ['mem_', 'imp_']])
def test_index_failure_keeps_pending_write_without_a_store_scan(
    tmp_path, monkeypatch, canonical_store_authority, id_prefix,
):
    from daecore.memory.store import MemoryStore
    from daecore.server.reads import execution as read_execution

    store = MemoryStore(store_config(tmp_path), encryption_key=b'N' * 32)
    try:
        record = store.remember('quoralis acknowledged pending evidence').record
        monkeypatch.setattr(get_context(), 'config', _config)
        monkeypatch.setattr(get_context(), 'memory_store', lambda: store)
        monkeypatch.setattr('daecore.server.reads.execution.resolve_workspace_selection',
                            lambda *_a, **_kw: SimpleNamespace(state='pinned', workspace_ids=('test',)))

        def broken_index(*args, **kwargs):
            raise RuntimeError('no verified generation')

        def refuse_scan(*args, **kwargs):
            raise AssertionError('index failure must not scan all canonical memory')

        monkeypatch.setattr('daecore.server.reads.execution.search_channels', broken_index)
        monkeypatch.setattr(store, 'list_records', refuse_scan)
        monkeypatch.setattr(get_context(), 'embed', lambda query: [(query, [.1])])
        response = read_execution.execute_search(RetrievalRequest.search('quoralis', id_prefix=id_prefix)).response
        assert response.ok
        assert response.items == ()
        assert [item['reference'] for item in response.pending] == [record.id]
        assert response.ranking['memory_pipeline'] == 'memory_unavailable'
        assert response.ranking['reranker_state'] == 'not_run_no_candidates'
        assert response.channels['memory'] == {
            'attempted': True, 'delivered': 0, 'degraded': True, 'reason': 'memory_index_unavailable',
        }
        assert response.channels['corpus']['attempted'] is (id_prefix is None)
        assert ('corpus_index_unavailable' in _codes(response)) is (id_prefix is None)
    finally:
        store.close()


def test_cli_keeps_whole_selected_passages_and_pending_memory(monkeypatch, capsys):
    import time

    from daecore.cli.commands.retrieval.search import cmd_search
    from daecore.retrieval.contracts import RetrievalResponse
    from daecore.retrieval.prefix_selection import Calibration, CalibrationBinding
    from daecore.server.packets import PendingToolResult, recall_packet
    from daecore.server.reads import execution as read_execution
    from daecore.server.reads.recall import RecallCorpusResults
    from tests._helpers.evidence_ids import mem_ref

    text = 'Useful source words with exact spacing.\n' * 2_000
    pending = 'A pending memory with its final qualification.\n' * 100
    binding = CalibrationBinding('a' * 64, 'b' * 64, 'c' * 64)
    calibration = Calibration(binding=binding, data_sha256='d' * 64, coefficients=(1., 0.))
    results = RecallCorpusResults(with_recording_dates([
        {'chunk_id': corp_ref(f'whole-cli-{i}'), 'text': f'Passage {i}.\n' + text,
         'score': 2., 'rerank_score': 2., 'fused_rank': i + 1} for i in range(12)
    ]), calibration_binding=binding)
    monkeypatch.setattr('daecore.retrieval.prefix_selection.registered_calibration', lambda _binding: calibration)
    monkeypatch.setattr(get_context(), 'config', _config)
    monkeypatch.setattr(get_context(), 'memory_store', lambda **_kwargs: memory_store_stub())
    monkeypatch.setattr(read_execution, 'resolve_workspace_selection',
                        lambda *_a, **_kw: SimpleNamespace(state='pinned', workspace_ids=('test',)))
    monkeypatch.setattr(read_execution, 'search_channels', lambda *_a, **_kw: (results, [], {}))
    monkeypatch.setattr(get_context(), 'embed', lambda query: [(query, [.1])])
    monkeypatch.setattr('daecore.retrieval.context_composer.prepare_memory_context', lambda *_a, **_kw: {
        'items': [], 'pending': with_recording_dates([{'memory_id': mem_ref('pending-cli'), 'text': pending,
                                                       'memory_revision': ABSENT_REVISION}]),
        'attempted': True, 'ranking_pipeline': 'memory_hybrid', 'degraded': False, 'degradation_reason': None,
    })
    request = RetrievalRequest.search('query')
    response = RetrievalResponse.from_payload(read_execution.execute_retrieval(request).response.to_payload())
    assert len(response.items) == 10
    assert [row['excerpt'] for row in response.items] == [row['text'] for row in results[:10]]
    assert all(row['truncated'] is False for row in response.items)
    assert response.pending[0]['excerpt'] == pending
    monkeypatch.setattr('daecore.daemon.retrieval_client.execute_daemon_retrieval',
                        lambda _request, **_waits: response)
    assert cmd_search(SimpleNamespace(query='query', inspect=None, focus='general', workspace=None,
                                     all_workspaces=False, result_type=None, verbose=False, json=False,
                                     include_bodies=False, cursor=None)) == 0
    rendered = capsys.readouterr().out
    # Captured cards read like a wide terminal: each whole passage is one
    # reflowed row with every word, and no pointer to text left out.
    for passage in [row['text'] for row in results[:10]] + [pending]:
        assert rendered.count('    ' + ' '.join(passage.splitlines()) + '\n') == 1
    assert 'more line' not in rendered
    assert 'Shortened' not in rendered

    mcp = read_execution.execute_search(request)
    packet = recall_packet(response=mcp.response, bundle=mcp.bundle, duration_ms=0)
    result = PendingToolResult(packet).serialize(time.perf_counter())
    assert len(result.model_dump_json(by_alias=True, exclude_none=True).encode('utf-8')) <= 40_000
    assert len(packet['items']) == 12
    assert packet['items'][0]['shortened'] and results[0]['text'].startswith(packet['items'][0]['content'])
    assert packet['pending'][0]['shortened'] and pending.startswith(packet['pending'][0]['content'])


def test_corpus_search_returns_an_empty_degraded_lane_without_an_index(
    monkeypatch,
) -> None:
    from daecore.server.reads import execution as read_execution

    monkeypatch.setattr(get_context(), 'config', _config)
    monkeypatch.setattr(
        'daecore.server.reads.execution.resolve_workspace_selection',
        lambda *_args, **_kwargs: SimpleNamespace(state='pinned', workspace_ids=('test',)),
    )
    monkeypatch.setattr(
        'daecore.server.reads.execution.search_channels',
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            RuntimeError('no verified generation'),
        ),
    )
    monkeypatch.setattr(
        get_context(), 'embed', lambda _query: [(_query, [0.1])],
    )

    response = read_execution.execute_search(
        RetrievalRequest.search('quoralis', id_prefix=['corp_']),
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


def test_memory_only_search_discloses_staging_and_keeps_pending_write(
    tmp_path, monkeypatch, canonical_store_authority,
):
    from daecore.inference.model.registry import ModelStagingInProgress
    from daecore.memory.store import MemoryStore
    from daecore.server.reads import execution as read_execution

    store = MemoryStore(store_config(tmp_path), encryption_key=b'N' * 32)
    try:
        record = store.remember('query evidence acknowledged while models stage').record
        monkeypatch.setattr(get_context(), 'config', _config)
        monkeypatch.setattr(get_context(), 'memory_store', lambda: store)

        def staging(*args, **kwargs):
            raise ModelStagingInProgress('staging')

        monkeypatch.setattr(get_context(), 'embed', staging)
        monkeypatch.setattr('daecore.server.reads.execution.search_channels', lambda *_a, **_kw: ([], None, {}))
        response = read_execution.execute_search(RetrievalRequest.search('query', id_prefix=['mem_', 'imp_'])).response
        assert response.ok
        assert response.items == ()
        assert [item['reference'] for item in response.pending] == [record.id]
        assert response.channels['memory']['reason'] == 'no_memory_index_rows'
        assert any(notice['code'] == 'memory_embedder_unavailable' for notice in response.notices)
    finally:
        store.close()


def test_search_binds_ranking_to_the_generation_that_served(monkeypatch) -> None:
    from daecore.server.reads import execution as read_execution
    from daecore.server.reads.recall import RecallCorpusResults

    reference = corp_ref('served-generation')
    results = RecallCorpusResults(
        [{'chunk_id': reference, 'text': 'served source evidence', 'fused_rank': 1}],
        rerank_degradation=SimpleNamespace(code='old-failure'),
        served_generation=41,
        served_index_signature='served-config-hash',
    )
    monkeypatch.setenv('DAECORE_RERANK_MODE', 'replace')
    monkeypatch.setattr(get_context(), 'config', _config)
    monkeypatch.setattr(
        'daecore.server.reads.execution.resolve_workspace_selection',
        lambda *_args, **_kwargs: SimpleNamespace(state='pinned', workspace_ids=('test',)),
    )
    monkeypatch.setattr(
        'daecore.server.reads.execution.search_channels',
        lambda *_args, **_kwargs: (results, None, {}),
    )
    monkeypatch.setattr(
        get_context(), 'embed', lambda _query: [(_query, [0.1])],
    )

    response = read_execution.execute_search(
        RetrievalRequest.search('query', id_prefix=['corp_']),
    ).response

    assert response.ranking['generation'] == 41
    assert response.ranking['index_signature'] == 'served-config-hash'
    assert response.ranking['reranker_state'] == 'served'
    assert not any(notice['code'] == 'old-failure' for notice in response.notices)


def test_reranker_failure_marks_each_attempted_ranking_channel(monkeypatch) -> None:
    from daecore.server.reads import execution as read_execution
    from daecore.server.reads.recall import RecallCorpusResults

    reference = corp_ref('rerank-degraded')
    results = RecallCorpusResults(
        [{'chunk_id': reference, 'text': 'fusion source evidence', 'fused_rank': None}],
        rerank_degradation=SimpleNamespace(
            code='rerank-failed',
            message='reranking failed; fused order served',
        ),
    )
    monkeypatch.setenv('DAECORE_RERANK_MODE', 'replace')
    monkeypatch.setattr(get_context(), 'config', _config)
    monkeypatch.setattr(get_context(), 'memory_store', lambda **_kwargs: memory_store_stub())
    monkeypatch.setattr(
        'daecore.server.reads.execution.resolve_workspace_selection',
        lambda *_args, **_kwargs: SimpleNamespace(state='pinned', workspace_ids=('test',)),
    )
    monkeypatch.setattr(
        'daecore.server.reads.execution.search_channels',
        lambda *_args, **_kwargs: (results, [], {}),
    )
    monkeypatch.setattr(
        get_context(), 'embed', lambda _query: [(_query, [0.1])],
    )
    monkeypatch.setattr(
        'daecore.retrieval.context_composer.prepare_memory_context',
        lambda *_args, **_kwargs: {
            'items': [], 'attempted': True,
            'ranking_pipeline': 'memory_hybrid',
            'degraded': False,
            'degradation_reason': None,
        },
    )

    response = read_execution.execute_search(RetrievalRequest.search('query')).response

    assert response.ranking['reranker_state'] == 'degraded'
    assert response.channels['corpus']['reason'] == 'rerank-failed'
    assert response.channels['memory']['reason'] == 'rerank-failed'
    assert {'code': 'rerank-failed', 'message': 'reranking failed; fused order served'} in response.notices


@pytest.mark.parametrize('surface,limit', [('mcp', 20), ('cli', 10)])
@pytest.mark.parametrize('offset,total', [(-1, 50), (0, None), (0, 50), (1, 50)])
def test_recall_limit_notice_survives_service_wire_and_packet_without_degradation(
    monkeypatch, surface, limit, offset, total,
):
    from daecore.retrieval.contracts import RetrievalResponse
    from daecore.retrieval.prefix_selection import Calibration, CalibrationBinding
    from daecore.server.packets import recall_packet
    from daecore.server.reads import execution as read_execution
    from daecore.server.reads.recall import RecallCorpusResults

    qualified, total = limit + offset, total if total is not None else limit
    binding = CalibrationBinding('a' * 64, 'b' * 64, 'c' * 64)
    calibration = Calibration(binding=binding, data_sha256='d' * 64, coefficients=(1., 0.))
    results = RecallCorpusResults([
        {'chunk_id': corp_ref(str(i)), 'text': f'Source passage {i}.',
         'score': 2. if i < qualified else 0., 'rerank_score': 2. if i < qualified else 0.,
         'fused_rank': i + 1} for i in range(total)
    ], calibration_binding=binding)
    monkeypatch.setattr(get_context(), 'config', _config)
    monkeypatch.setattr(read_execution, 'resolve_workspace_selection',
                        lambda *_a, **_kw: SimpleNamespace(state='pinned', workspace_ids=('test',)))
    monkeypatch.setattr(read_execution, 'search_channels', lambda *_a, **_kw: (results, None, {}))
    monkeypatch.setattr(get_context(), 'embed', lambda query: [(query, [.1])])
    monkeypatch.setattr('daecore.retrieval.prefix_selection.registered_calibration', lambda _binding: calibration)
    execute = read_execution.execute_retrieval if surface == 'cli' else read_execution.execute_search
    execution = execute(RetrievalRequest.search('query', id_prefix=['corp_']))
    response = execution.response
    assert response.ok and len(response.items) == min(qualified, limit)
    assert not response.channels['corpus']['degraded']
    assert RetrievalResponse.from_payload(response.to_payload()).notices == response.notices
    notices = [notice for notice in response.notices if notice['code'] == 'recall_limit_reached']
    assert bool(notices) is (qualified >= limit)
    assert execution.omitted_qualifying == (max(0, qualified - limit) if qualified >= limit else None)
    if notices:
        assert notices[0]['count'] == max(0, qualified - limit)
        assert f'{limit}-result limit' in notices[0]['message']
        assert ('were omitted' in notices[0]['message']) is (qualified > limit)
        assert ('may exist' in notices[0]['message']) is (qualified == limit)
    packet = recall_packet(response=response, bundle=execution.bundle, duration_ms=0)
    assert packet['outcome'] == 'served' and packet['notices'] == list(response.notices)
    assert [item['id'] for item in packet['items']] == [corp_ref(str(i)) for i in range(min(qualified, limit))]


@pytest.mark.parametrize('code', ['gpu_memory_insufficient', 'gpu_allocation_failed', 'gpu_execution_timeout'])
def test_gpu_embedding_failure_preserves_lexical_evidence_and_its_actual_cause(monkeypatch, code):
    from daecore.inference.failures import AcceleratorError
    from daecore.server.packets import recall_packet
    from daecore.server.reads import execution as read_execution
    from daecore.server.reads.recall import RecallCorpusResults

    def failed_embedding(_query):
        raise AcceleratorError(code, provider='CUDAExecutionProvider', operation='run_session')

    def lexical_search(_query, query_pairs, **kwargs):
        assert query_pairs == [('query', None)]
        return RecallCorpusResults([
            {'chunk_id': corp_ref('lexical'), 'text': 'Useful lexical evidence.', 'fused_rank': None},
        ]), None, {}

    monkeypatch.setattr(get_context(), 'config', _config)
    monkeypatch.setattr(get_context(), 'embed', failed_embedding)
    monkeypatch.setattr(read_execution, 'resolve_workspace_selection',
                        lambda *_a, **_kw: SimpleNamespace(state='pinned', workspace_ids=('test',)))
    monkeypatch.setattr(read_execution, 'search_channels', lexical_search)
    execution = read_execution.execute_search(RetrievalRequest.search('query', id_prefix=['corp_']))
    response = execution.response
    assert response.ok and [row['reference'] for row in response.items] == [corp_ref('lexical')]
    assert response.channels['corpus']['degraded']
    assert not any(row['selection_confident'] for row in response.items)
    notice = next(row for row in response.notices if row['code'] == code)
    expected_cause = {
        'gpu_memory_insufficient': 'below the estimated requirement',
        'gpu_allocation_failed': 'refused the memory allocation',
        'gpu_execution_timeout': 'execution deadline',
    }[code]
    assert expected_cause in notice['message'] and 'retry' in notice['message'].lower()
    assert 'CUDAExecutionProvider' not in notice['message'] and 'run_session' not in notice['message']
    assert not any(row['code'] == 'recall_limit_reached' for row in response.notices)
    packet = recall_packet(response=response, bundle=execution.bundle, duration_ms=0)
    # The lexical evidence is served; the notice says what the GPU failure cost.
    assert packet['outcome'] == 'served' and notice in packet['notices']


def test_gpu_failure_without_a_safe_search_path_is_a_typed_refusal(monkeypatch):
    from daecore.inference.failures import AcceleratorError
    from daecore.server.reads import execution as read_execution

    def unavailable(*args, **kwargs):
        raise AcceleratorError('gpu_queue_timeout', provider='WebGpuExecutionProvider', operation='search admission')

    monkeypatch.setattr(get_context(), 'config', _config)
    monkeypatch.setattr(read_execution, 'resolve_workspace_selection',
                        lambda *_a, **_kw: SimpleNamespace(state='pinned', workspace_ids=('test',)))
    monkeypatch.setattr(get_context(), 'embed', lambda query: [(query, [.1])])
    monkeypatch.setattr(read_execution, 'search_channels', unavailable)
    response = read_execution.execute_search(RetrievalRequest.search('query', id_prefix=['corp_'])).response
    assert not response.ok and response.code == 'gpu_queue_timeout' and response.retryable
    assert 'WebGpuExecutionProvider' in response.error


@pytest.mark.parametrize('model', ['embedder', 'reranker'])
def test_a_query_a_ranking_model_cannot_read_whole_is_refused_not_cut(monkeypatch, model):
    from daecore.inference.sequence_budget import QueryWindowExceeded
    from daecore.server.reads import execution as read_execution

    searched = []

    def embed(query):
        if model == 'embedder':
            raise QueryWindowExceeded(model='embedder', tokens=160, limit=128)
        return [(query, [.1])]

    def channels(*_a, **_kw):
        # The reranker's window can end first; it is reached only after the embedder read the query.
        searched.append(True)
        raise QueryWindowExceeded(model='reranker', tokens=160, limit=128)

    monkeypatch.setattr(get_context(), 'config', _config)
    monkeypatch.setattr(read_execution, 'resolve_workspace_selection',
                        lambda *_a, **_kw: SimpleNamespace(state='pinned', workspace_ids=('test',)))
    monkeypatch.setattr(get_context(), 'embed', embed)
    monkeypatch.setattr(read_execution, 'search_channels', channels)
    response = read_execution.execute_search(RetrievalRequest.search(' '.join(['word'] * 150))).response

    assert not response.ok and response.code == 'query_too_long' and not response.retryable
    assert response.error.startswith('Recall reads about 120 words of one question; this one has about 150 ')
    assert f'(160 {model} tokens, limit 128)' in response.error and 'one shorter question' in response.error
    # The embedder's refusal comes before any search; an index fault never stands in for it.
    assert searched == ([] if model == 'embedder' else [True])


def test_a_long_question_written_without_spaces_is_measured_in_characters(monkeypatch):
    from daecore.inference.sequence_budget import QueryWindowExceeded
    from daecore.server.reads import execution as read_execution

    def embed(_query):
        raise QueryWindowExceeded(model='embedder', tokens=300, limit=128)

    monkeypatch.setattr(get_context(), 'config', _config)
    monkeypatch.setattr(read_execution, 'resolve_workspace_selection',
                        lambda *_a, **_kw: SimpleNamespace(state='pinned', workspace_ids=('test',)))
    monkeypatch.setattr(get_context(), 'embed', embed)
    question = 'Daecore の' + '設計について説明してください' * 15
    response = read_execution.execute_search(RetrievalRequest.search(question)).response
    assert response.code == 'query_too_long'
    assert response.error.startswith(
        f'Recall reads about {len(question) * 128 // 300} characters of one question; '
        f'this one has about {len(question)} ')


def _failing(error):
    def fail(*_args, **_kwargs):
        raise error
    return fail


def _search_context(monkeypatch, channels):
    """Answer searches from ``channels``, with no index, model or registry behind them."""
    from daecore.server.reads import execution as read_execution

    monkeypatch.setattr(get_context(), 'config', _config)
    monkeypatch.setattr(get_context(), 'memory_store', lambda **_kwargs: memory_store_stub())
    monkeypatch.setattr(get_context(), 'embed', lambda query: [(query, [.1])])
    monkeypatch.setattr(read_execution, 'resolve_workspace_selection',
                        lambda *_a, **_kw: SimpleNamespace(state='pinned', workspace_ids=('test',)))
    monkeypatch.setattr(read_execution, 'search_channels', channels)
    return read_execution


def _rerank_failed():
    from daecore.server.reads.recall import RecallCorpusResults

    return RecallCorpusResults(
        [{'chunk_id': corp_ref('rerank-degraded'), 'text': 'fusion source evidence', 'fused_rank': None}],
        rerank_degradation=SimpleNamespace(code='rerank-failed', message='reranking failed; fused order served'),
    )


def _codes(response):
    return [notice['code'] for notice in response.notices]


@pytest.mark.parametrize(('error', 'code', 'retryable'), [
    (AcceleratorError('gpu_queue_timeout'), 'gpu_queue_timeout', True),
    (AcceleratorError('gpu_execution_timeout', fault_kind='non_retryable'), 'gpu_execution_timeout', False),
    (MemoryQueryChanged('changed'), 'retrieval_changed', True),
    (RetrievalStateChanged('changed'), 'retrieval_changed', True),
    (ReadPoolRetired('retired'), 'retrieval_changed', True),
], ids=['a-busy-model-queue', 'a-graph-the-provider-cannot-run', 'memory-changed', 'evidence-changed', 'reader-retired'])
def test_a_refused_search_says_whether_asking_again_can_help(monkeypatch, error, code, retryable):
    read_execution = _search_context(monkeypatch, _failing(error))
    response = read_execution.execute_search(RetrievalRequest.search('query', id_prefix=['corp_'])).response
    assert (response.ok, response.code, response.retryable) == (False, code, retryable)


@pytest.mark.parametrize('error', [
    ServingWarming('searcher'), SchemaMismatchError('old schema'), EmbedderMismatchError('another embedder'),
], ids=['warming', 'old-schema', 'another-embedder'])
def test_a_cold_or_unusable_index_refuses_instead_of_finding_nothing(monkeypatch, error):
    """The request adapter answers these; a degraded empty reply would read as no evidence."""
    read_execution = _search_context(monkeypatch, _failing(error))
    with pytest.raises(type(error)):
        read_execution.execute_search(RetrievalRequest.search('query'))


def test_an_operator_off_reranker_is_no_fault_whatever_an_earlier_request_left(monkeypatch):
    results = _rerank_failed()
    monkeypatch.setenv('DAECORE_RERANK_MODE', 'off')
    read_execution = _search_context(monkeypatch, lambda *_a, **_kw: (results, None, {}))
    response = read_execution.execute_search(RetrievalRequest.search('query', id_prefix=['corp_'])).response
    assert response.ranking['reranker_state'] == 'operator_off'
    assert 'rerank-failed' not in _codes(response)
    assert response.channels['corpus']['degraded'] is False


def test_a_reranker_failure_leaves_a_channel_nobody_asked_for_clean(monkeypatch):
    results = _rerank_failed()
    monkeypatch.setenv('DAECORE_RERANK_MODE', 'replace')
    read_execution = _search_context(monkeypatch, lambda *_a, **_kw: (results, None, {}))
    response = read_execution.execute_search(RetrievalRequest.search('query', id_prefix=['corp_'])).response
    assert response.channels['corpus']['reason'] == 'rerank-failed'
    assert response.channels['memory'] == {'attempted': False, 'delivered': 0, 'degraded': False, 'reason': None}


def test_a_memory_the_search_could_not_read_is_disclosed(monkeypatch):
    from daecore.server.reads.recall import RecallCorpusResults

    results = RecallCorpusResults([], memory_degradation='memory_record_unreadable')
    read_execution = _search_context(monkeypatch, lambda *_a, **_kw: (results, [], {}))
    monkeypatch.setattr('daecore.retrieval.context_composer.prepare_memory_context',
                        lambda *_a, **_kw: {'items': [], 'ranking_pipeline': 'memory_hybrid'})
    response = read_execution.execute_search(RetrievalRequest.search('query')).response
    assert response.channels['memory']['reason'] == 'memory_record_unreadable'
    assert 'memory_channel_degraded' in _codes(response)


def test_a_ranked_memory_carries_how_it_was_scored(monkeypatch):
    from daecore.server.reads.recall import RecallCorpusResults

    memory = mem_ref('ranked')
    ranks = {memory: {'score_kind': 'hybrid_fused'}}
    read_execution = _search_context(monkeypatch, lambda *_a, **_kw: (RecallCorpusResults([]), [], ranks))
    monkeypatch.setattr('daecore.retrieval.context_composer.prepare_memory_context', lambda *_a, **_kw: {
        'items': with_recording_dates([{'memory_id': memory, 'kind': 'owned_memory', 'score': .9,
                                        'memory_revision': ABSENT_REVISION, 'text': 'a ranked memory'}]),
        'ranking_pipeline': 'memory_hybrid',
    })
    response = read_execution.execute_search(RetrievalRequest.search('query', id_prefix=['mem_'])).response
    assert response.items[0]['evidence']['score_kind'] == 'hybrid_fused'


def test_one_model_failure_is_disclosed_once_however_many_steps_it_stopped(monkeypatch):
    from daecore.inference.execution import record_failure
    from daecore.server.reads.recall import RecallCorpusResults

    def embedded_after_two_failures(query):
        for operation in ('first step', 'second step'):
            record_failure(AcceleratorError('gpu_queue_timeout'), operation=operation)
        return [(query, [.1])]

    read_execution = _search_context(monkeypatch, lambda *_a, **_kw: (RecallCorpusResults([]), None, {}))
    monkeypatch.setattr(get_context(), 'embed', embedded_after_two_failures)
    response = read_execution.execute_search(RetrievalRequest.search('query', id_prefix=['corp_'])).response
    assert _codes(response).count('gpu_queue_timeout') == 1


def test_a_cpu_model_failure_is_worded_for_cpu_work(monkeypatch):
    from daecore.inference.execution import record_failure
    from daecore.server.reads.recall import RecallCorpusResults

    def embedded_after_a_cpu_wait(query):
        record_failure(AcceleratorError('gpu_queue_timeout', provider='CPUExecutionProvider'),
                       operation='query embedding')
        return [(query, [.1])]

    read_execution = _search_context(monkeypatch, lambda *_a, **_kw: (RecallCorpusResults([]), None, {}))
    monkeypatch.setattr(get_context(), 'embed', embedded_after_a_cpu_wait)
    response = read_execution.execute_search(RetrievalRequest.search('query', id_prefix=['corp_'])).response
    message = next(notice['message'] for notice in response.notices if notice['code'] == 'gpu_queue_timeout')
    assert message.startswith('Model work could not start') and 'GPU' not in message


def test_a_search_keeps_the_stage_timings_its_channels_measured(monkeypatch):
    from daecore.server.reads.recall import RecallCorpusResults

    results = RecallCorpusResults([], stages={'rerank': 12.5})
    read_execution = _search_context(monkeypatch, lambda *_a, **_kw: (results, None, {}))
    assert read_execution.execute_search(RetrievalRequest.search('query', id_prefix=['corp_'])).stages == {'rerank': 12.5}


def _inspection_context(monkeypatch):
    """Inspect with no published index behind the request."""
    monkeypatch.setattr(get_context(), 'config', lambda: SimpleNamespace(index_path='missing-index'))
    monkeypatch.setattr('daecore.storage.index.generations.index_exists', lambda _path: False)


def _recording_inspection(monkeypatch):
    received = {}

    def inspected(value, **kwargs):
        received.update(kwargs)
        return {'kind': 'evidence_inspection', 'id': value, 'lane': 'source_projection', 'occurrence': {}, 'context': {}}

    monkeypatch.setattr('daecore.memory.evidence_inspection.inspect_evidence', inspected)
    return received


@pytest.mark.parametrize('error', [MemoryQueryChanged('changed'), ReadPoolRetired('retired')], ids=['memory', 'reader'])
def test_an_inspection_whose_reader_changed_asks_for_a_retry(monkeypatch, error):
    from daecore.server.reads import execution as read_execution

    _inspection_context(monkeypatch)
    monkeypatch.setattr('daecore.memory.evidence_inspection.inspect_evidence', _failing(error))
    with pytest.raises(read_execution.InspectionUnavailable, match='retry the inspection'):
        read_execution.execute_inspection(RetrievalRequest.inspect(corp_ref('changed')))


def test_a_document_waits_for_a_serving_index(monkeypatch):
    from daecore.server.reads import execution as read_execution

    _inspection_context(monkeypatch)
    with pytest.raises(read_execution.InspectionUnavailable, match='no serving document index'):
        read_execution.execute_inspection(RetrievalRequest.inspect(doc_ref('not-indexed-yet')))


def test_a_label_store_that_will_not_open_leaves_the_passage_readable(monkeypatch):
    from daecore.server.reads import execution as read_execution

    reference = corp_ref('unlabeled')
    _inspection_context(monkeypatch)
    received = _recording_inspection(monkeypatch)
    monkeypatch.setattr('daecore.inference.roles.classifier.current_contract', lambda: 'contract')
    monkeypatch.setattr(get_context(), 'inspection_store', _failing(RuntimeError('no store')))
    response = read_execution.execute_inspection(RetrievalRequest.inspect(reference)).response
    assert response.ok and response.inspection['id'] == reference
    assert received['store'] is None
