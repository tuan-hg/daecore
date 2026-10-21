"""`recall` federates corpus and store memory through ONE cross-encoder pass.

Recall used to run two serial reranks over the same index — the corpus entry,
then the memory channel's own `hybrid_search` inside
`prepare_memory_context` — which paid for the recall's dominant cost twice and
left the two channels' scores on incomparable scales. These tests pin the
converted shape: one batched scoring pass over one globally ordered top-50
window, with no channel reservation, plus the packet behavior that must
survive the change — the single shared delivered-item cut on that order by the
Composer, the historical snapshot, and the degraded-store path.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import daecore.server.reads.recall as server_search_recall
import daecore.server.tools.recall as server_tools_recall

# The real query-log writer, bound before fixtures replace it for capture.
from daecore.observability.query_log import append_recall as write_query_entry
from daecore.retrieval.prefix_selection import UNCONFIRMED_RESULTS
from daecore.retrieval.searcher import SemanticSearcher  # noqa: E402
from daecore.retrieval.selection import ChunkSelection
from daecore.server.lifecycle import get_context as serving_context
from daecore.server.scoping import CorpusWorkspaceSelection  # noqa: E402
from tests._helpers.evidence_ids import shown
from tests._helpers.query_log import read_query_entries
from tests._helpers.replies import internal_packet, shown_packet
from tests._helpers.search_membership import membership_connection, memory_store_stub
from tests._server_test_helpers import configured_server
from tests._server_test_helpers import text_of as _text  # noqa: E402

# Two sources, neither reconstituting, so the end-to-end tests exercise the
# fused pass rather than entry reassembly (which has its own coverage).
_TWO_SOURCE_TOML = (
    'schema_version = 2\n'
    '[[workspace."ws-test".sources]]\n'
    'name = "docs"\n'
    'path = "docs/guide.md"\n'
    '[[workspace."ws-test".sources]]\n'
    'name = "lessons"\n'
    'path = "docs/lessons.md"\n'
)

_RECONSTITUTING_TOML = (
    'schema_version = 2\n'
    '[[workspace."ws-test".sources]]\n'
    'name = "errors"\n'
    'path = "docs/errors.md"\n'
)


# ---------------------------------------------------------------------------
# Channel-composition boundary — what `search_channels` hands the pass
# ---------------------------------------------------------------------------

class _StubSearcher:
    """Records the channel spec the fused pass is asked to rank."""

    chunk_count = 8

    def __init__(
        self,
        *,
        corpus_rowids,
        memory_rowids,
        ranked,
        source_rowids=None,
    ):
        self._corpus = corpus_rowids
        self._memory = memory_rowids
        self._source_rowids = source_rowids or {}
        self._ranked = ranked
        self.conn = membership_connection(self._corpus, self._memory, ())
        self.fused_kwargs = None
        self.memory_kwargs = None
        self.sources_asked: list[str] = []

    def _rowids_for_facets(self, _facets, corpus_state=None):  # noqa: ARG002
        return set(self._corpus)

    def _rowids_for_source(self, source):
        self.sources_asked.append(source)
        return set(self._source_rowids.get(source, ()))

    def _rowids_for_memory(self, **kwargs):
        self.memory_kwargs = kwargs
        return set(self._memory)

    def read_snapshot(self, **_kwargs):
        from contextlib import nullcontext

        return nullcontext()

    def fused_channel_search(self, *_args, **kwargs):
        from daecore.retrieval.channel_fusion import FusedSearchResults

        self.fused_kwargs = kwargs
        return FusedSearchResults(self._ranked)


@pytest.fixture
def channel_boundary(monkeypatch, request):
    """Install a stub searcher and neutralize everything outside the channels."""

    def _install(*, sources, memory_rowids=frozenset({7}), ranked=None,
                 source_rowids=None, corpus_rowids=frozenset({1, 2})):
        config = SimpleNamespace(
            sources=sources,
        )
        monkeypatch.setattr(serving_context(), 'config', lambda: config)
        monkeypatch.setattr(server_search_recall, 'resolve_workspace_selection',
                            lambda *_a, **_kw: CorpusWorkspaceSelection.pinned('ws-local'))
        monkeypatch.setattr(server_search_recall, 'attach_evidence', lambda rows, *_a, **_kw: rows)
        stub = _StubSearcher(
            corpus_rowids=set(corpus_rowids),
            memory_rowids=set(memory_rowids),
            ranked=ranked if ranked is not None else {},
            source_rowids=source_rowids,
        )
        monkeypatch.setattr(serving_context(), 'query_searcher', lambda: stub)
        request.addfinalizer(stub.conn.close)
        monkeypatch.setattr(serving_context(), 'memory_store', lambda: memory_store_stub(get=lambda _id: None))
        return stub

    return _install


def _source(name):
    return SimpleNamespace(name=name)


def _channels_by_name(stub):
    return {channel.name: channel for channel in stub.fused_kwargs['channels']}




def test_memory_channel_stays_workspace_invariant_and_coordinate_exempt(
    channel_boundary,
):
    """Memory is installation-global; joining the pass must not scope it."""
    stub = channel_boundary(sources=[_source('docs')])

    server_search_recall.search_channels(
        'anything', [('anything', [0.1])],
    )

    memory = _channels_by_name(stub)['memory']
    assert memory.selection == ChunkSelection.memory()
    # Coordinate re-ranking is retired: a channel carries no coordinate
    # posture field through which it could return.
    assert not hasattr(memory, 'oci_config')
    assert not hasattr(memory, 'oci_context')


# ---------------------------------------------------------------------------
# End-to-end — one scoring pass through the real searcher
# ---------------------------------------------------------------------------

class _CountingReranker:
    """Records every rerank invocation and the batch it was handed."""

    def __init__(self):
        self.calls: list[list[str]] = []

    def rerank(self, query, passages, batch_size=16):  # noqa: ARG002
        passages = list(passages)
        self.calls.append(passages)
        for passage in passages:
            yield float(len(passage))


def _memory_text(index):
    return f'memory note {index} ' + 'y' * (30 - index)


def _memory_ref(index):
    from daecore.memory.records.contracts import memory_id

    return memory_id(_memory_text(index))


def _fused_searcher(path, store, *, corpus=6, memory=6, corpus_sources=('docs',)):
    """Run the real native search against encrypted, current-schema projections."""
    from daecore.memory.index_projection import record_to_chunk
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope
    from daecore.storage.index import chunk_projection, connections
    from tests._helpers.chunks import make_chunk, project_chunks
    from tests._helpers.records import commit_test_records, make_record

    conn = connections.open_db(path)
    chunk_projection.init_schema(conn, embed_dim=3)
    for i in range(corpus):
        source = corpus_sources[i % len(corpus_sources)]
        chunk = project_chunks([make_chunk(
            f'corpus passage {i} ' + 'x' * (40 - i), source=source,
            source_path=f'{source}/{i}.md', title=f'C{i}', workspace_id='ws-test',
        )], source_name=source)[0]
        chunk_projection.insert_chunk(conn, chunk=chunk, embedding=[1.0, 0.0, 0.0], now_epoch=1)
    records = [make_record(
        _memory_text(i),
    ) for i in range(memory)]
    if records:
        with operation_scope(INTERNAL_OPERATION_TYPES['canonical-store-mutation'], initiator=Initiator.INTERNAL):
            commit_test_records(store.backend, records)
    else:
        store.backend.has_records()
    for record in records:
        chunk_projection.upsert_memory_chunk(
            conn, chunk=record_to_chunk(record), embedding=[0.9, 0.1, 0.0], now_epoch=1,
        )
    conn.commit()
    from tests._helpers.chunk_geometry import character_geometry, stamp_build_contract_meta
    from tests._helpers.execution_profile import stamp_embedding_execution

    stamp_build_contract_meta(conn, character_geometry())
    stamp_embedding_execution(conn)
    conn.commit()
    conn.close()
    return SemanticSearcher(path, announce_drift=False)


@pytest.fixture
def fused_recall(monkeypatch, tmp_path, request):
    """Drive MCP recall through native SQL and canonical memory snapshots."""
    def _install(toml_text=_TWO_SOURCE_TOML, *, memory=6, corpus_sources=('docs',)):
        from daecore.inference import profile, providers
        from daecore.inference.roles import lora_reranker
        from daecore.memory.store import MemoryStore
        from daecore.storage.index import model_policy

        srv, _path = configured_server(toml_text)
        monkeypatch.setattr(model_policy, 'infer_embed_dim', lambda _model: 3)
        monkeypatch.setattr(profile, 'placement', lambda _role: SimpleNamespace(
            served=True, detail='test model', provider_chain=('CPUExecutionProvider',), realization='fixture',
        ))
        monkeypatch.setattr(providers, 'rerank_providers', lambda: ['CPUExecutionProvider'])
        monkeypatch.setattr(server_tools_recall, 'extract_request_cwd', lambda *_: str(Path(_path).parent / 'workspace'))
        store = MemoryStore(serving_context().config(), encryption_key=b'm' * 32)
        searcher = _fused_searcher(
            tmp_path / 'fused.db', store, memory=memory, corpus_sources=corpus_sources,
        )
        request.addfinalizer(searcher.close)
        request.addfinalizer(store.close)
        reranker = _CountingReranker()
        monkeypatch.setattr(lora_reranker, 'make_reranker', lambda **_kw: reranker)
        monkeypatch.setattr(serving_context(), 'searcher', lambda **kwargs: searcher)
        monkeypatch.setattr(serving_context(), 'embed', lambda _q: [(_q, [1.0, 0.0, 0.0])])
        monkeypatch.setattr(serving_context(), 'memory_store', lambda **kwargs: store)
        monkeypatch.setattr(
            'daecore.observability.query_log.append_recall', lambda **_kwargs: None,
        )
        return srv, reranker
    return _install


def test_recall_runs_exactly_one_cross_encoder_pass(fused_recall, monkeypatch):
    srv, reranker = fused_recall()
    empty_memory = {'items': [], 'filtered_total': 0, 'filtered_reasons': {}}
    monkeypatch.setattr(
        'daecore.retrieval.context_composer.prepare_memory_context',
        lambda *_a, **_kw: empty_memory,
    )

    _text(server_tools_recall.recall('how does the deploy pipeline work?'))

    assert len(reranker.calls) == 1, 'the cross-encoder must run once per recall'
    scored = reranker.calls[0]
    assert any(p.startswith('corpus passage') for p in scored)
    assert any(p.startswith('memory note') for p in scored)


@pytest.mark.usefixtures('canonical_store_authority')
def test_query_cache_reuses_vectors_but_rechecks_canonical_eligibility(fused_recall, monkeypatch):
    from daecore.memory.records.schema import utc_now
    from daecore.retrieval.candidate_cache import RERANK_SCORES
    from daecore.retrieval.query_cache import QueryEmbeddingCache
    from daecore.server import lifecycle, model_residency
    from daecore.server.reads import service
    from tests._helpers.records import commit_test_records

    srv, reranker = fused_recall()
    _qualify_test_reranker(srv, reranker, monkeypatch)
    # Reranker calls count searches here, so the exact pair cache stands aside.
    monkeypatch.setattr(RERANK_SCORES, 'capacity', 0)
    calls, executions = [], []

    class Model:
        def embed(self, texts, *, input_role):
            assert input_role == 'query'
            calls.append(tuple(texts))
            return [[1., 0., 0.] for _ in texts]

    model, cache = Model(), QueryEmbeddingCache()
    monkeypatch.setattr('daecore.retrieval.query_cache.QUERY_EMBEDDINGS', cache)
    from daecore.inference.model import registry

    monkeypatch.setattr(registry, 'register_embed_model', lambda *_a, **_kw: None)
    monkeypatch.setattr(model_residency, 'make_embedder', lambda **_kw: model)
    monkeypatch.setattr(model_residency, 'query_path_providers', lambda: ['CPUExecutionProvider'])
    monkeypatch.setattr(serving_context(), 'embed', lifecycle.ServingContext.embed.__get__(serving_context()))
    execute = service.execute_search

    def capture(*args, **kwargs):
        result = execute(*args, **kwargs)
        executions.append(result)
        return result

    monkeypatch.setattr(service, 'execute_search', capture)
    _text(server_tools_recall.recall('memory and corpus'))
    reference = _memory_ref(0)
    assert any(item['reference'] == reference for item in executions[-1].response.items)
    store = serving_context().memory_store()
    record = store.get(reference)
    record.invalid_at = utc_now()
    commit_test_records(store.backend, [record])
    _text(server_tools_recall.recall('memory and corpus'))
    assert not any(item['reference'] == reference for item in executions[-1].response.items)
    assert len(calls) == 1 and cache.snapshot()['hits'] == 1
    assert len(reranker.calls) == 2


def test_recall_query_log_stamps_the_corpus_embedder_outage(fused_recall, monkeypatch):
    """The durable query log is what degradation-rate metrics read.

    A recall whose body discloses a BM25-only corpus ranking must not log a
    healthy hybrid corpus channel through the same outage — the memory half
    of the identical channel_status already stamps it, and one logged row
    contradicting itself sent an operator hunting a phantom asymmetry.
    """
    srv, _reranker = fused_recall()
    empty_memory = {'items': [], 'filtered_total': 0, 'filtered_reasons': {}}
    monkeypatch.setattr(
        'daecore.retrieval.context_composer.prepare_memory_context',
        lambda *_a, **_kw: empty_memory,
    )
    def _raise(_query):
        raise RuntimeError('embedder bundle missing')
    monkeypatch.setattr(serving_context(), 'embed', _raise)
    captured: dict = {}
    monkeypatch.setattr(
        'daecore.observability.query_log.append_recall',
        lambda **kwargs: captured.update(kwargs),
    )

    _text(server_tools_recall.recall('how does the deploy pipeline work?'))

    corpus = captured['channel_status']['corpus']
    assert corpus['degraded'] is True
    assert corpus['degradation_reason'] == 'corpus_embedder_unavailable'


def test_separate_passages_keep_valid_query_log_counts(
    fused_recall, monkeypatch, tmp_path,
):
    """A parent never absorbs another selected passage or its delivery row."""
    from daecore.observability.telemetry_seal import configure_telemetry_key

    srv, _reranker = fused_recall()
    empty_memory = {'items': [], 'filtered_total': 0, 'filtered_reasons': {}}
    monkeypatch.setattr(
        'daecore.retrieval.context_composer.prepare_memory_context',
        lambda *_a, **_kw: empty_memory,
    )
    from contextlib import closing

    from daecore.storage.index import connections

    with closing(connections.open_db(serving_context().searcher().db_path)) as connection:
        parent = connection.execute('SELECT id FROM chunks WHERE memory_id IS NULL ORDER BY id LIMIT 1').fetchone()[0]
        connection.execute('UPDATE chunks SET parent_id=? WHERE memory_id IS NULL', (parent,))
        connection.commit()
    captured: dict = {}
    monkeypatch.setattr(
        'daecore.observability.query_log.append_recall',
        lambda **kwargs: captured.update(kwargs),
    )

    _text(server_tools_recall.recall('how does the deploy pipeline work?'))

    rows = captured['results']
    # Unconfirmed ranking delivers every candidate up to its cap: all six here.
    assert len([row for row in rows if row['shown'] == 'delivered']) == 6
    assert not any(row.get('drop_reason') == 'stitched_into_sibling' for row in rows)

    # Write the captured recall through the real writer. A stored entry is
    # the assertion: the writer validates every entry and drops one whose
    # counts disagree rather than storing it degraded.
    configure_telemetry_key(b'k' * 32)
    monkeypatch.setenv('DAECORE_QUERY_LOG_PATH', str(tmp_path / 'queries.jsonl'))
    assert write_query_entry(**captured)
    (entry,), _total = read_query_entries()
    # The absorbed fragments are accounted for without being counted as
    # results the caller received.
    assert entry['chunk_count'] == sum(
        1 for row in rows if row.get('shown') != 'computed_only'
    )
    assert entry['channel_status']['corpus']['computed_only_rows'] == sum(
        row['shown'] == 'computed_only' for row in rows if row.get('memory_id') is None
    )


@pytest.mark.parametrize('enabled', [False, True])
def test_recall_logging_uses_its_serving_settings_and_keeps_history(fused_recall, monkeypatch, tmp_path, enabled):
    from daecore.observability import query_log
    from daecore.observability.telemetry_seal import configure_telemetry_key
    from tests._helpers.query_log import channel_status

    setting = f'[query_log]\nenabled = {str(enabled).lower()}\n'
    fused_recall(_TWO_SOURCE_TOML.replace('schema_version = 2\n', 'schema_version = 2\n' + setting))
    monkeypatch.setenv('DAECORE_QUERY_LOG', '0' if enabled else '1')
    monkeypatch.setenv('DAECORE_QUERY_LOG_PATH', str(tmp_path / 'queries.jsonl'))
    configure_telemetry_key(b'k' * 32)
    assert write_query_entry(tool='recall', query='earlier query', results=[], duration_ms=1,
                             channel_status=channel_status())
    monkeypatch.setattr(query_log, 'append_recall', write_query_entry)

    server_tools_recall.recall('render a page')
    config = serving_context().config()
    payload = config.config_path.read_bytes()
    config.config_path.write_bytes(payload.replace(setting.encode(),
        f'[query_log]\nenabled = {str(not enabled).lower()}\n'.encode()))
    server_tools_recall.recall('render another page')

    entries, total = read_query_entries()
    assert total == 1 + 2 * enabled
    assert {entry['query'] for entry in entries} == (
        {'earlier query', 'render a page', 'render another page'} if enabled else {'earlier query'}
    )
    assert serving_context().config().query_log.enabled is enabled
    from daecore.server.watch_events import append_reindex_event

    reindex_log = tmp_path / 'reindex.jsonl'
    monkeypatch.setenv('DAECORE_REINDEX_LOG_PATH', str(reindex_log))
    append_reindex_event({'kind': 'watcher_failed', 'error': 'synthetic failure', 'pid': 123,
                          'inserted': 0, 'deleted': 0, 'unchanged': 0, 'chunk_count': 0})
    assert json.loads(reindex_log.read_bytes())['kind'] == 'watcher_failed'


def test_recall_scores_both_channels_on_a_keyword_query(fused_recall, monkeypatch):
    """Keyword-shaped input receives the same shared rerank as prose."""
    srv, reranker = fused_recall()
    empty_memory = {'items': [], 'filtered_total': 0, 'filtered_reasons': {}}
    monkeypatch.setattr(
        'daecore.retrieval.context_composer.prepare_memory_context',
        lambda *_a, **_kw: empty_memory,
    )

    _text(server_tools_recall.recall('stale index deployment rollback'))

    assert len(reranker.calls) == 1
    scored = reranker.calls[0]
    assert any(p.startswith('memory note') for p in scored), (
        'the memory channel must receive scored candidates on keyword queries'
    )


def test_recall_hands_scored_hits_to_the_store_side_stages(fused_recall, monkeypatch):
    """Store-side lifecycle gating stays downstream; retrieval must not repeat."""
    srv, _reranker = fused_recall()
    seen = {}

    def _capture(_store, _query, **kwargs):
        seen.update(kwargs)
        return {'items': [], 'filtered_total': 0, 'filtered_reasons': {}}

    monkeypatch.setattr(
        'daecore.retrieval.context_composer.prepare_memory_context', _capture,
    )

    _text(server_tools_recall.recall('how does the deploy pipeline work?'))

    assert seen['hits'] is not None
    # A second ranking of the same query is exactly what fusion removes.
    assert 'searcher' not in seen
    assert 'query_embedding' not in seen


def _qualify_test_reranker(srv, reranker, monkeypatch):
    from dataclasses import replace

    from tests.retrieval.test_prefix_selection import _calibration

    reranker.model_manifest_sha256 = 'a' * 64
    reranker.serving_realization_sha256 = 'b' * 64
    reranker.ranking_contract_sha256 = 'c' * 64
    instance = serving_context().searcher()
    binding = instance.hybrid_search('passage', [1., 0., 0.]).calibration_binding
    assert binding is not None
    calibrated = replace(_calibration(), binding=binding)
    monkeypatch.setattr('daecore.retrieval.prefix_selection.registered_calibration',
                        lambda actual: calibrated if actual == binding else None)
    reranker.calls.clear()


def test_mcp_reports_rejected_calibration_without_losing_ranked_evidence(fused_recall, monkeypatch):
    from daecore.retrieval.prefix_selection import CalibrationRejectedError

    srv, reranker = fused_recall()
    _qualify_test_reranker(srv, reranker, monkeypatch)

    def rejected(_binding):
        raise CalibrationRejectedError('test policy mismatch')

    monkeypatch.setattr('daecore.retrieval.prefix_selection.registered_calibration', rejected)
    body = _text(server_tools_recall.recall('passage memory'))
    assert 'Relevance calibration was rejected' in body
    assert len(json.loads(body)['items']) == UNCONFIRMED_RESULTS, 'twelve candidates, unconfirmed'
    assert len(reranker.calls) == 1


def test_mcp_marks_below_threshold_fill_separately(fused_recall, monkeypatch):
    srv, reranker = fused_recall()
    _qualify_test_reranker(srv, reranker, monkeypatch)
    monkeypatch.setattr(reranker, 'rerank', lambda query, passages: (
        .9 if text.startswith('corpus passage 0 ') else .1 for text in passages
    ))
    body = _text(server_tools_recall.recall('passage memory'))
    assert len(json.loads(body)['items']) == 3
    assert sum(item.get('below_relevance_threshold') is True for item in json.loads(body)['items']) == 2


@pytest.mark.parametrize('scope', ['resolved', 'absent', 'outside', 'disabled'])
def test_mcp_current_scope_returns_global_memory_and_discloses_only_the_fallback(
    fused_recall, monkeypatch, tmp_path, scope,
):
    from daecore.server.attribution import request_cwd
    from daecore.server.reads import service
    from daecore.workspace.config_transaction import set_workspace_disabled

    srv, reranker = fused_recall()
    _qualify_test_reranker(srv, reranker, monkeypatch)
    cwd = server_tools_recall.extract_request_cwd(None)
    if scope == 'absent':
        cwd = None
    elif scope == 'outside':
        cwd = str(tmp_path)
    elif scope == 'disabled':
        set_workspace_disabled('ws-test', True)
    monkeypatch.setattr(server_tools_recall, 'extract_request_cwd', request_cwd)
    executions = []
    execute = service.execute_search

    def capture(*args, **kwargs):
        result = execute(*args, **kwargs)
        executions.append(result)
        return result

    monkeypatch.setattr(service, 'execute_search', capture)
    ctx = SimpleNamespace(request_context=SimpleNamespace(meta={'cwd': cwd}))
    body = _text(server_tools_recall.recall('passage memory', ctx=ctx))
    response = executions[0].response
    assert response.ok
    assert response.selection['status'] == 'confident'
    assert 'next' not in json.loads(body), 'a confident result suggests no other search'
    assert 'memory note' in body
    assert len(reranker.calls) == 1
    corpus_scored = any(text.startswith('corpus passage') for text in reranker.calls[0])
    assert corpus_scored is (scope == 'resolved')
    assert response.channels['memory']['attempted']
    assert not response.channels['memory']['degraded']
    assert response.channels['corpus']['attempted'] is (scope == 'resolved')
    notices = [notice for notice in response.notices if notice['code'] == 'corpus_workspace_unresolved']
    if scope == 'resolved':
        assert 'corpus passage' in body
        assert not notices
        assert 'corpus_workspace_unresolved' not in body
    else:
        assert 'corpus passage' not in body
        assert len(notices) == 1
        assert body.count(notices[0]['message']) == 1
        assert 'global memory channel remained enabled' in body
        assert not response.channels['corpus']['degraded']


def test_mcp_unknown_named_workspace_does_not_fall_back_or_run_inference(fused_recall, monkeypatch):
    srv, reranker = fused_recall()

    def unexpected_embedding(_query):
        pytest.fail('invalid named workspace reached embedding')

    monkeypatch.setattr(serving_context(), 'embed', unexpected_embedding)
    body = _text(server_tools_recall.recall('passage memory', workspaces=['unknown']))
    assert json.loads(body)['code'] == 'invalid_request'
    assert json.loads(body)['error'].startswith('unknown workspace')
    assert not reranker.calls


def test_unresolved_workspace_uses_the_existing_memory_only_model_staging_fallback(fused_recall, monkeypatch):
    from daecore.inference.model.registry import ModelStagingInProgress

    srv, reranker = fused_recall()
    monkeypatch.setattr(server_tools_recall, 'extract_request_cwd', lambda _ctx: None)

    def staging(_query):
        raise ModelStagingInProgress('embedder is staging')

    monkeypatch.setattr(serving_context(), 'embed', staging)
    result = server_tools_recall.recall('memory note')
    body = _text(result)
    assert 'memory note' in body
    assert 'memory_embedder_unavailable' in body
    assert 'corpus_workspace_unresolved' in body
    assert not result.is_error
    assert 'corpus passage' not in body
    assert len(reranker.calls) == 1


@pytest.mark.parametrize('fault', ['absent', 'schema', 'encrypted'])
def test_recent_context_keeps_canonical_memory_when_the_corpus_index_cannot_open(
    fused_recall, monkeypatch, fault,
):
    from daecore.storage.database import EncryptedDbUnavailable
    from daecore.storage.index.errors import SchemaMismatchError

    srv, reranker = fused_recall()
    from daecore.server.tools.recall import recent_context

    failures = {
        'absent': FileNotFoundError('index absent'),
        'schema': SchemaMismatchError('index layout requires refresh'),
        'encrypted': EncryptedDbUnavailable('index cannot be decrypted'),
    }

    def unavailable(*, allow_build):
        assert allow_build is False
        raise failures[fault]

    monkeypatch.setattr(serving_context(), 'searcher', unavailable)
    response = recent_context()
    result = shown_packet(response)
    assert result['ok'] is True
    assert {item['id'] for item in result['items']} == {shown(_memory_ref(i)) for i in range(6)}
    assert [n['code'] for n in result['notices']] == ['corpus_index_unavailable']
    assert result['outcome'] == 'degraded'
    assert not reranker.calls


@pytest.mark.parametrize('memory_available', [False, True])
def test_corpus_confidence_does_not_depend_on_memory_coverage(fused_recall, monkeypatch, memory_available):
    from daecore.retrieval.contracts import RetrievalRequest
    from daecore.server.reads.service import execute_search

    srv, reranker = fused_recall(memory=0)
    _qualify_test_reranker(srv, reranker, monkeypatch)
    if not memory_available:
        def unavailable(**_kwargs):
            raise RuntimeError('memory store unavailable')
        monkeypatch.setattr(serving_context(), 'memory_store', unavailable)
    result = execute_search(RetrievalRequest(
        mode='search', query='passage', cwd=server_tools_recall.extract_request_cwd(None),
    )).response
    assert result.selection['status'] == 'confident'
    assert result.items
    assert all(item['channel'] == 'corpus' and item['usefulness_probability'] is not None for item in result.items)
    memory = result.channels['memory']
    assert memory['attempted'] is not memory_available
    assert memory['degraded'] is not memory_available
    assert memory['reason'] == (None if memory_available else 'memory_store_unavailable')


def test_recall_delivers_both_channels_from_the_one_pass(fused_recall, monkeypatch):
    srv, reranker = fused_recall()
    memory_item = {
        'memory_id': _memory_ref(0),
        'kind': 'owned_memory',
        'text': 'memory note 0',
        'score': 0.8,
        'score_kind': 'hybrid_fused',
        'rank': 1,
    }
    logged: dict = {}
    monkeypatch.setattr(
        'daecore.retrieval.context_composer.prepare_memory_context',
        lambda *_a, **_kw: {
            'channel': 'generated_memory',
            'items': [memory_item],
            'ranking_pipeline': 'memory_hybrid',
            'score_kind': 'hybrid_fused',
            'degraded': False,
            'degradation_reason': None,
            'dropped': [],
            'filtered_total': 0,
            'filtered_reasons': {},
        },
    )
    monkeypatch.setattr(
        'daecore.observability.query_log.append_recall',
        lambda **kwargs: logged.update(kwargs),
    )

    # A controlled score puts one memory between corpus ranks 1 and 2.
    def score(query, passages):
        reranker.calls.append(list(passages))
        return [56.5 if passage == _memory_text(0) else float(len(passage)) for passage in passages]
    monkeypatch.setattr(reranker, 'rerank', score)

    body = _text(server_tools_recall.recall('how does the deploy pipeline work?'))

    assert len(reranker.calls) == 1
    # One flat packet, both channels inside it, no grouping to reorder them.
    assert shown(_memory_ref(0)) in [item['id'] for item in json.loads(body)['items']]
    assert 'corpus passage' in body
    assert logged['channel_status']['corpus']['delivered_rows'] > 0
    assert logged['channel_status']['memory']['delivered_rows'] == 1
    # The Composer cuts ONE shared budget on the fused order, so the memory
    # row's logged rank is its position in the returned packet — not the
    # rank=1 its own channel handed in.
    delivered = [r for r in logged['results'] if r.get('shown') == 'delivered']
    row = next(r for r in delivered if r.get('memory_id') == _memory_ref(0))
    assert row['ranking_pipeline'] == 'memory_hybrid'
    assert row['rank'] == delivered.index(row) + 1
    assert [r['rank'] for r in delivered] == list(range(1, len(delivered) + 1))


@pytest.mark.parametrize(('result_type', 'kinds'), [('memory', ('mem_', 'imp_')), ('corpus', ('corp_',))])
def test_recall_can_be_restricted_to_memory_or_sources(fused_recall, monkeypatch, result_type, kinds):
    _srv, reranker = fused_recall()
    logged: dict = {}
    monkeypatch.setattr('daecore.observability.query_log.append_recall', lambda **kwargs: logged.update(kwargs))

    # A controlled score puts one memory between the corpus passages.
    def score(query, passages):
        reranker.calls.append(list(passages))
        return [56.5 if passage == _memory_text(0) else float(len(passage)) for passage in passages]
    monkeypatch.setattr(reranker, 'rerank', score)
    query = 'how does the deploy pipeline work?'
    both = shown_packet(server_tools_recall.recall(query))
    assert {item['id'][:4] for item in both['items']} >= {'mem_', 'corp'}

    restricted = shown_packet(server_tools_recall.recall(query, result_type=f' {result_type.title()} '))
    assert restricted['ok'] and restricted['items']
    assert all(item['id'].startswith(kinds) for item in restricted['items'])
    other = 'corpus' if result_type == 'memory' else 'memory'
    assert logged['channel_status'][result_type]['attempted'] is True
    assert logged['channel_status'][other]['attempted'] is False


@pytest.mark.parametrize('arguments', [
    {'result_type': 'documents'}, {'result_type': 7}, {'result_type': 'memory', 'workspaces': 'all'},
    {'recorded_from': '2026-13-01'}, {'recorded_from': '2026-10-15', 'recorded_to': '2026-10-01'},
    {'recorded_from': '2026-10-01', 'as_of': '2026-10-02T00:00:00Z'},
])
def test_recall_restriction_refuses_unknown_values_and_a_memory_only_scope(fused_recall, arguments):
    fused_recall()
    refused = shown_packet(server_tools_recall.recall('how does the deploy pipeline work?', **arguments))
    assert refused['ok'] is False and refused['code'] == 'invalid_request' and refused['items'] == []


def test_a_recall_period_ranks_only_evidence_dated_inside_it(fused_recall):
    from daecore.time_utils import utc_now

    fused_recall()
    query = 'how does the deploy pipeline work?'
    today = utc_now().date().isoformat()
    # The fixture's memories were saved today; its passages carry no date of their own.
    within = shown_packet(server_tools_recall.recall(query, recorded_from=today, recorded_to=today))
    assert within['ok'] and within['items']
    assert all(item['id'].startswith('mem_') and item['recorded_at'].startswith(f'{today}T')
               for item in within['items'])
    # A period without evidence is an empty ranking, not memory missing from the index.
    empty = shown_packet(server_tools_recall.recall(query, recorded_to='2000-01-01'))
    assert empty['ok'] and empty['items'] == []
    assert 'no_memory_index_rows' not in json.dumps(empty)


def test_recall_still_degrades_visibly_when_the_store_is_unavailable(
    fused_recall, monkeypatch,
):
    """A broken store is a fact about ONE channel; the corpus survives it."""
    srv, reranker = fused_recall()

    def _broken():
        raise PermissionError('store lock denied')

    monkeypatch.setattr(serving_context(), 'memory_store', _broken)

    body = _text(server_tools_recall.recall('how does the deploy pipeline work?'))

    assert len(reranker.calls) == 1
    assert json.loads(body)['items']
    assert 'memory_store_unavailable' in body
    assert 'corpus passage' in body


def test_recall_store_outage_is_not_reported_as_an_absent_projection(
    fused_recall, monkeypatch,
):
    """Ranked memory rows + an unopenable store is a STORE fault.

    Labeling it `no_memory_index_rows` advised a refresh that fixes nothing
    and dressed the outage as the fresh-install lexical fallback. The store
    stage must not even run: a second open attempt can succeed and mint
    exactly that mislabel.
    """
    srv, _reranker = fused_recall()

    def _broken():
        raise PermissionError('store lock denied')

    monkeypatch.setattr(serving_context(), 'memory_store', _broken)
    composer_calls: list[dict] = []
    monkeypatch.setattr(
        'daecore.retrieval.context_composer.prepare_memory_context',
        lambda *_a, **kw: composer_calls.append(kw) or {'items': []},
    )
    logged: dict = {}
    monkeypatch.setattr(
        'daecore.observability.query_log.append_recall',
        lambda **kwargs: logged.update(kwargs),
    )

    body = _text(server_tools_recall.recall('how does the deploy pipeline work?'))

    assert logged['channel_status']['memory']['degradation_reason'] == (
        'memory_store_unavailable'
    )
    assert 'no_memory_index_rows' not in body
    assert composer_calls == [], 'the store stage must not run on a store fault'


def test_recall_as_of_resolves_history_over_the_fused_results(
    fused_recall, monkeypatch,
):
    srv, reranker = fused_recall()
    monkeypatch.setattr(
        'daecore.retrieval.context_composer.prepare_memory_context',
        lambda *_a, **_kw: {'items': [], 'filtered_total': 0, 'filtered_reasons': {}},
    )
    from daecore.memory.as_of import resolve_selected_as_of
    applied = {}

    def resolve(items, at, store, **kwargs):
        applied['selected_count'] = len(items)
        return resolve_selected_as_of(items, at, store, **kwargs)

    monkeypatch.setattr('daecore.memory.as_of.resolve_selected_as_of', resolve)
    body = _text(server_tools_recall.recall('how does the deploy pipeline work?', as_of='2020-01-01'))
    assert len(reranker.calls) == 1
    assert applied['selected_count'] == 6
    packet = json.loads(body)
    assert packet['as_of']['omitted'] == 6
    assert packet['as_of']['out_of_period'] == 0
    assert {gap['reason'] for gap in packet['historical_gaps']} == {'mirror_not_historical'}
    assert packet['as_of']['applied'] is True


def test_recall_reconstituting_corpus_keeps_one_pass(fused_recall, monkeypatch):
    srv, reranker = fused_recall(_RECONSTITUTING_TOML)
    monkeypatch.setattr(
        'daecore.retrieval.context_composer.prepare_memory_context',
        lambda *_a, **_kw: {'items': [], 'filtered_total': 0, 'filtered_reasons': {}},
    )

    _text(server_tools_recall.recall('how does the deploy pipeline work?'))

    assert len(reranker.calls) == 1


def test_historical_gap_in_a_retained_slot_does_not_count_as_an_omitted_slot(fused_recall, monkeypatch):
    fused_recall()
    observed = {}

    def partial_history(items, at, store, **kwargs):
        observed['selected'] = len(items)
        # Two slots survive. The first discloses a damaged contributor while
        # retaining healthy evidence from its other provenance.
        retained = tuple({**item, 'rank_inherited': True} for item in items[:2])
        gaps = [{'reference': item.get('memory_id') or item.get('chunk_id'),
                 'ranked_text_id': item.get('search_text_id'), 'reason': reason}
                for item, reason in ((items[0], 'memory_record_unreadable'),
                                     (items[-1], 'mirror_not_historical'))]
        return retained, gaps

    monkeypatch.setattr('daecore.memory.as_of.resolve_selected_as_of', partial_history)
    packet = shown_packet(server_tools_recall.recall('how does the deploy pipeline work?', as_of='2020-01-01'))
    assert observed['selected'] == UNCONFIRMED_RESULTS
    assert packet['as_of'] == {'requested': '2020-01-01', 'applied': True,
                               'substituted': 2, 'omitted': UNCONFIRMED_RESULTS - 2, 'out_of_period': 0}
    assert len(packet['historical_gaps']) == 2 and len(packet['items']) == 2


@pytest.mark.usefixtures('canonical_store_authority')
def test_context_capture_uses_one_serving_pass_and_cannot_pass_a_skipped_memory_channel(fused_recall, monkeypatch):
    from daecore.time_utils import utc_now
    from eval.memory.context import (
        capture_context_bundles_for_cases,
        evaluate_context_bundle_cases,
    )
    from tests._helpers.records import commit_test_records

    srv, reranker = fused_recall()
    store = serving_context().memory_store()
    before = store.get(_memory_ref(0)).to_dict()
    forbidden = store.get(_memory_ref(1))
    forbidden.invalid_at = utc_now()
    commit_test_records(store.backend, [forbidden])

    def scores(query, passages):
        passages = list(passages)
        reranker.calls.append(passages)
        return [100.0 if text == forbidden.content else 60.0 if text == _memory_text(0)
                else float(len(text)) for text in passages]

    monkeypatch.setattr(reranker, 'rerank', scores)
    cases = [{'id': 'capture', 'query': 'memory and corpus',
              'expected_corpus_contains': ['corpus passage'],
              'expected_memory_contains': [_memory_text(0)],
              'forbidden_memory_contains': [forbidden.content]}]
    capture = capture_context_bundles_for_cases(cases, cwd=server_tools_recall.extract_request_cwd(None))
    bundle = capture['bundles']['capture']
    assert len(reranker.calls) == 1
    assert any(text.startswith('memory note') for text in reranker.calls[0])
    assert any(text.startswith('corpus passage') for text in reranker.calls[0])
    assert forbidden.content not in reranker.calls[0]
    assert store.get(forbidden.id).invalid_at is not None
    assert bundle['selection']['status'] == 'calibration_unavailable'
    assert evaluate_context_bundle_cases(cases, capture['bundles'])['passed']
    assert store.get(_memory_ref(0)).to_dict() == before
    bundle['capture_channels']['memory']['degraded'] = True
    result = evaluate_context_bundle_cases(cases, capture['bundles'])
    assert result['passed'] is False
    assert result['cases'][0]['forbidden_memory_verified'] is False


def test_browse_threads_dates_and_scope_without_inference(fused_recall, monkeypatch):
    from daecore.server.tools.browse import browse

    srv, reranker = fused_recall()
    from contextlib import closing

    from daecore.server.tools import browse as browse_tools
    from daecore.storage.index import connections

    # Browse resolves the request's workspace as recall does in this fixture.
    monkeypatch.setattr(browse_tools, 'extract_request_cwd', server_tools_recall.extract_request_cwd)
    with closing(connections.open_db(serving_context().searcher().db_path)) as index:
        index.execute("UPDATE chunks SET corpus_date='2026-09-02' WHERE memory_id IS NULL")
        index.commit()
    monkeypatch.setattr(serving_context(), 'embed', lambda *_: pytest.fail('browse must not embed'))
    output = shown_packet(browse.__wrapped__(
        filters={'contains': 'corpus', 'recorded_from': '2026-09-02', 'recorded_to': '2026-09-02'}, ctx=None,
    ).serialize(time.perf_counter()))
    assert output['ok'] is True
    assert len(output['items']) == 6
    assert {item['workspace_id'] for item in output['items']} == {'ws-test'}
    assert all(item['recorded_at'] == '2026-09-02' and item['time_precision'] == 'day' for item in output['items'])
    assert reranker.calls == []


def test_browse_previews_leave_out_each_passage_parser_frame(fused_recall, monkeypatch):
    """A passage's leading parser frame (its title and heading) stays out of the
    preview, as in recall: the item names the file and section instead. The
    frame is not searched either, so the query names words after it."""
    from contextlib import closing

    from daecore.server.tools import browse as browse_tools
    from daecore.server.tools.browse import browse
    from daecore.storage.index import connections

    fused_recall()
    monkeypatch.setattr(browse_tools, 'extract_request_cwd', server_tools_recall.extract_request_cwd)
    db_path = serving_context().searcher().db_path
    with closing(connections.open_db(db_path)) as index:
        index.execute("UPDATE chunks SET corpus_date='2026-09-02' WHERE memory_id IS NULL")
        index.commit()

    def excerpts() -> dict[str, str]:
        result = browse.__wrapped__(filters={'contains': 'passage', 'recorded_from': '2026-09-02',
                                             'recorded_to': '2026-09-02'}, ctx=None)
        items = internal_packet(result.serialize(time.perf_counter()))['items']
        assert not any(item.get('shortened') for item in items)
        return {item['id']: item['content'] for item in items}

    whole = excerpts()
    framed = next(reference for reference, content in whole.items() if len(content) > 5)
    with closing(connections.open_db(db_path)) as index:
        index.execute('UPDATE chunks SET header_length = 5 WHERE id = ?', (framed,))
        index.commit()

    after = excerpts()
    assert after[framed] == whole[framed][5:]
    assert {reference: content for reference, content in after.items() if reference != framed} == {
        reference: content for reference, content in whole.items() if reference != framed}


def test_recent_context_public_tool_uses_current_scope_and_never_runs_models(fused_recall, monkeypatch):
    import inspect

    from daecore.server.tools.recall import recent_context

    srv, reranker = fused_recall()
    monkeypatch.setattr(serving_context(), 'embed', lambda *_: pytest.fail('activity must not embed'))
    monkeypatch.setattr('daecore.server.response_write.prepare_return',
                        lambda *args, **kwargs: pytest.fail('activity must not issue relevance credit'))
    tool = recent_context
    assert set(inspect.signature(tool).parameters) == {'cursor', 'ctx'}, (
        'the activity feed takes a continuation and nothing that could widen its scope')
    before = serving_context().memory_store().backend.record_revision()
    first = shown_packet(tool.__wrapped__(ctx=None).serialize(time.perf_counter()))
    assert first['ok'] is True
    assert len(first['items']) == 10
    assert {item['workspace_id'] for item in first['items'] if item['id'].startswith('corp_')} == {'ws-test'}
    second = shown_packet(tool.__wrapped__(ctx=None).serialize(time.perf_counter()))
    assert {k: v for k, v in second.items() if k != 'duration_ms'} == {k: v for k, v in first.items() if k != 'duration_ms'}
    assert reranker.calls == []
    assert serving_context().memory_store().backend.record_revision() == before


def test_native_recall_repeats_execution_and_focus_changes_only_presentation(fused_recall, monkeypatch):
    from daecore.retrieval.presentation import FOCUS_VALUES

    srv, reranker = fused_recall()
    embeddings = []
    receipts = []
    monkeypatch.setattr(serving_context(), 'embed', lambda query: embeddings.append(query) or [(query, [1.0, 0.0, 0.0])])
    monkeypatch.setattr('daecore.server.response_write.prepare_return',
                        lambda response, **kwargs: receipts.append(kwargs) or response)
    shown_items = {}
    for focus in (*FOCUS_VALUES, 'general'):
        body = json.loads(_text(server_tools_recall.recall('memory and corpus evidence', focus=focus)))
        assert len(body['items']) == UNCONFIRMED_RESULTS and 'focus_map' not in body
        # Ids, order, words, roles and times never move; a focus adds only its strength.
        shown_items[focus] = [{key: value for key, value in item.items() if key != 'focus_strength'}
                              for item in body['items']]
    assert all(items == shown_items['general'] for items in shown_items.values())
    assert len(reranker.calls) == len(FOCUS_VALUES) + 1
    assert all(call == reranker.calls[0] for call in reranker.calls)
    assert embeddings == ['memory and corpus evidence'] * (len(FOCUS_VALUES) + 1)
    assert all(receipt['eligible'] is False for receipt in receipts), 'uncalibrated results cannot earn relevance credit'


def test_native_query_accounting_includes_every_computed_candidate(fused_recall, monkeypatch):
    srv, reranker = fused_recall()
    logged = {}

    def scores(query, passages):
        passages = list(passages)
        reranker.calls.append(passages)
        return [60.0 if text == _memory_text(0) else float(len(text)) for text in passages]

    monkeypatch.setattr(reranker, 'rerank', scores)
    monkeypatch.setattr('daecore.observability.query_log.append_recall', lambda **kwargs: logged.update(kwargs))
    body = _text(server_tools_recall.recall('memory and corpus evidence'))
    assert len(json.loads(body)['items']) == UNCONFIRMED_RESULTS
    assert len(logged['results']) == len(reranker.calls[0]) == 12
    assert len({row.get('memory_id') or row['chunk_id'] for row in logged['results']}) == 12
    delivered = [row for row in logged['results'] if row['shown'] == 'delivered']
    # Unconfirmed, the first ten of the reranked order arrive: memory note 0, the six
    # longer corpus passages, then three more memory notes.
    assert [row['rank'] for row in delivered] == list(range(1, UNCONFIRMED_RESULTS + 1))
    assert logged['channel_status']['memory']['delivered_rows'] == 4
    assert logged['channel_status']['memory']['computed_only_rows'] == 2
    assert logged['channel_status']['corpus']['computed_only_rows'] == 0


@pytest.mark.parametrize('failure_kind', ['integrity', 'read'])
def test_historical_storage_failure_does_not_present_current_text_as_history(fused_recall, monkeypatch, failure_kind):
    from daecore.memory.canonical.errors import MemoryStoreIntegrityError, MemoryStoreReadError

    srv, reranker = fused_recall()
    original = serving_context().memory_store
    reads = []

    def scores(query, passages):
        reranker.calls.append(list(passages))
        return [60.0 if text == _memory_text(0) else float(len(text)) for text in passages]

    # The canonical ranking and hydration reads work. Fail the separate
    # historical read, whose permanent integrity fault must not say retry.
    backend = original().backend
    snapshot = backend.query_snapshot

    def historical_failure():
        reads.append(True)
        if len(reads) > 1:
            failure = MemoryStoreIntegrityError if failure_kind == 'integrity' else MemoryStoreReadError
            raise failure('historical payload unavailable')
        return snapshot()

    monkeypatch.setattr(reranker, 'rerank', scores)
    monkeypatch.setattr(backend, 'query_snapshot', historical_failure)
    body = _text(server_tools_recall.recall('memory and corpus evidence', as_of='2020-01-01'))
    assert len(reads) == 2
    packet = json.loads(body)
    assert packet['outcome'] == 'current_fallback'
    assert 'as_of' not in packet, 'the as_of object reports only an applied history'
    assert [(notice['code'], notice.get('reason')) for notice in packet['notices']
            if notice['code'] == 'historical_fallback'] == [('historical_fallback', 'unavailable')]
    assert 'retry' not in body.lower()
    assert _memory_text(0) in body


@pytest.mark.usefixtures('canonical_store_authority')
@pytest.mark.parametrize('change', ['large_history', 'retired_head'])
def test_historical_fallback_never_credits_or_reuses_retired_current_evidence(fused_recall, monkeypatch, change):
    from daecore.memory.as_of import HistoricalContextTooLarge, resolve_selected_as_of
    from daecore.retrieval.candidate_cache import RERANK_SCORES
    from daecore.time_utils import utc_now
    from tests._helpers.records import commit_test_records

    srv, reranker = fused_recall()
    _qualify_test_reranker(srv, reranker, monkeypatch)
    # Reranker calls count searches here, so the exact pair cache stands aside.
    monkeypatch.setattr(RERANK_SCORES, 'capacity', 0)
    eligibility = []

    def receipt_boundary(response, *, eligible, **_kwargs):
        eligibility.append(eligible)
        return response

    monkeypatch.setattr('daecore.server.response_write.prepare_return', receipt_boundary)
    current = _text(server_tools_recall.recall('memory and corpus evidence'))
    assert eligibility == [True], 'the control must be calibrated and credit-eligible'
    assert shown(_memory_ref(0)) in current

    def historical(items, at, store_factory, **kwargs):
        if change == 'large_history':
            raise HistoricalContextTooLarge('large retained merge')
        from concurrent.futures import ThreadPoolExecutor

        from daecore.operations.contract import Initiator
        from daecore.operations.registry import INTERNAL_OPERATION_TYPES
        from daecore.operations.runtime import operation_scope

        store = serving_context().memory_store()

        def retire():
            with operation_scope(INTERNAL_OPERATION_TYPES['canonical-store-mutation'], initiator=Initiator.INTERNAL):
                record = store.get(_memory_ref(0))
                record.invalid_at = utc_now()
                commit_test_records(store.backend, [record])

        with ThreadPoolExecutor(max_workers=1) as writer:
            writer.submit(retire).result(5)
        return resolve_selected_as_of(items, at, store_factory, **kwargs)

    monkeypatch.setattr('daecore.memory.as_of.resolve_selected_as_of', historical)
    before = len(reranker.calls)
    body = _text(server_tools_recall.recall('memory and corpus evidence', as_of='2020-01-01'))
    assert eligibility == [True, False]
    packet = json.loads(body)
    assert packet['outcome'] == 'current_fallback' and 'as_of' not in packet
    assert [notice.get('reason') for notice in packet['notices'] if notice['code'] == 'historical_fallback'] == [
        'too_large' if change == 'large_history' else 'changed']
    assert 'corpus passage' in body
    if change == 'retired_head':
        assert shown(_memory_ref(0)) not in body
        assert len(reranker.calls) - before == 2
    else:
        assert shown(_memory_ref(0)) in body
        assert len(reranker.calls) - before == 1


def test_historical_programming_errors_are_not_disguised_as_store_outages(fused_recall, monkeypatch):
    srv, _ = fused_recall()

    def broken(*_args, **_kwargs):
        raise TypeError('composer contract defect')

    monkeypatch.setattr('daecore.memory.as_of.resolve_selected_as_of', broken)
    with pytest.raises(TypeError, match='composer contract defect'):
        _text(server_tools_recall.recall('memory and corpus evidence', as_of='2020-01-01'))


def test_composer_budget_refusal_is_a_typed_service_failure(fused_recall, monkeypatch):
    from daecore.retrieval.contracts import RetrievalRequest
    from daecore.server.reads.service import execute_search

    srv, _ = fused_recall()
    # Refuse when even one byte of evidence cannot fit the response bound.
    monkeypatch.setattr('daecore.retrieval.context_composer.RESPONSE_BUDGET_BYTES', 0)
    result = execute_search(RetrievalRequest.search('evidence', cwd=server_tools_recall.extract_request_cwd(None))).response
    assert not result.ok and result.code == 'composition_failed'
    assert not result.items
