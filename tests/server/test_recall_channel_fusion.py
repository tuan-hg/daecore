"""`recall` federates corpus and store memory through ONE cross-encoder pass.

Recall used to run two serial reranks over the same index — the corpus entry,
then the memory channel's own `hybrid_search` inside
`prepare_memory_context` — which paid for the recall's dominant cost twice and
left the two channels' scores on incomparable scales. These tests pin the
converted shape: one batched scoring pass over one globally ordered set of
candidates, with no channel reservation, plus the packet behavior that must
survive the change — the single shared delivered-item cut on that order by the
Composer and the degraded-store path.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from mcp.shared.exceptions import MCPError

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
from tests._helpers.memory_revisions import ABSENT_REVISION
from tests._helpers.query_log import read_query_entries
from tests._helpers.replies import internal_packet, shown_packet
from tests._helpers.reranking import RerankerSession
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
    # No reranker scores this ranking, so none counts the query.
    reranker = SimpleNamespace(check_query=lambda _query: None)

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
        monkeypatch.setattr(serving_context(), 'memory_store', lambda **_kwargs: memory_store_stub(get=lambda _id: None))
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

class _CountingReranker(RerankerSession):
    """Records every rerank invocation and the batch it was handed."""

    def __init__(self):
        self.calls: list[list[str]] = []

    def query_window(self, _query):
        return None  # No registered query envelope to count against.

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
    from tests._helpers.chunks import make_chunk, project_chunks, write_source_document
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
        write_source_document(conn, workspace_id=chunk['workspace_id'], source_path=chunk['source_path'], text=chunk['content'])
    records = [make_record(
        _memory_text(i),
    ) for i in range(memory)]
    if records:
        with operation_scope(INTERNAL_OPERATION_TYPES['canonical-store-mutation'], initiator=Initiator.INTERNAL):
            commit_test_records(store.database, records)
    else:
        store.database.has_records()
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
    return SemanticSearcher(path)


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
            detail='test model', provider_chain=('CPUExecutionProvider',), realization='fixture',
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
    from daecore.server.reads import execution as read_execution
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
    execute = read_execution.execute_search

    def capture(*args, **kwargs):
        result = execute(*args, **kwargs)
        executions.append(result)
        return result

    monkeypatch.setattr(read_execution, 'execute_search', capture)
    _text(server_tools_recall.recall('memory and corpus'))
    reference = _memory_ref(0)
    assert any(item['reference'] == reference for item in executions[-1].response.items)
    store = serving_context().memory_store()
    record = store.get(reference)
    record.invalid_at = utc_now()
    commit_test_records(store.database, [record])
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
    fused_recall()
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
    """Every selected passage keeps its own delivery row."""
    from daecore.observability.telemetry_seal import configure_telemetry_key

    fused_recall()
    empty_memory = {'items': [], 'filtered_total': 0, 'filtered_reasons': {}}
    monkeypatch.setattr(
        'daecore.retrieval.context_composer.prepare_memory_context',
        lambda *_a, **_kw: empty_memory,
    )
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
    from daecore.server.watch.event_log import append_reindex_event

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
    """Store-side eligibility gating stays downstream; retrieval must not repeat it."""
    fused_recall()
    seen = {}

    def _capture(**kwargs):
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


def test_a_failing_browse_suggestion_leaves_the_composed_evidence_whole(fused_recall, monkeypatch, caplog):
    from daecore.retrieval.prefix_selection import CalibrationRejectedError
    from daecore.server import recall_handoff

    srv, reranker = fused_recall()
    _qualify_test_reranker(srv, reranker, monkeypatch)

    def rejected(_binding):
        raise CalibrationRejectedError('test policy mismatch')

    monkeypatch.setattr('daecore.retrieval.prefix_selection.registered_calibration', rejected)
    served = json.loads(_text(server_tools_recall.recall('passage memory')))
    assert served['next'], 'an unconfirmed result offers the exact search'

    def broken(*_args, **_kwargs):
        raise RuntimeError('tokenizer unavailable')

    monkeypatch.setattr(recall_handoff, 'recall_next', broken)
    without = json.loads(_text(server_tools_recall.recall('passage memory')))
    assert 'next' not in without
    # The step that could not run is named; everything else is the same reply.
    named = [notice for notice in without['notices'] if notice['code'] == 'search_suggestion_unavailable']
    assert len(named) == 1
    without['notices'].remove(named[0])
    if not without['notices']:
        del without['notices']
    assert ({key: value for key, value in without.items() if key != 'duration_ms'}
            == {key: value for key, value in served.items() if key not in {'duration_ms', 'next'}})
    assert [record.getMessage() for record in caplog.records
            if record.name == server_tools_recall.__name__] == ['recall next call could not be built']


def test_a_failing_suggestion_is_not_counted_as_reduced_coverage(fused_recall, monkeypatch):
    from daecore.server import recall_handoff

    fused_recall()
    states = []
    monkeypatch.setattr('daecore.observability.rolling.record_recall',
                        lambda **fields: states.append(fields['state']))

    def broken(*_args, **_kwargs):
        raise RuntimeError('tokenizer unavailable')

    monkeypatch.setattr(recall_handoff, 'recall_next', broken)
    # An empty period still offers the exact search, so the suggestion is built and fails.
    empty = json.loads(_text(server_tools_recall.recall('passage memory', recorded_to='2000-01-01')))
    assert 'search_suggestion_unavailable' in [notice['code'] for notice in empty['notices']]
    # A suggestion is not evidence: the operator's recall window records the search as it ran.
    assert empty['outcome'] == 'empty' and states == ['empty']


def test_a_confident_recall_past_its_limit_reads_on_by_cursor_and_then_offers_the_exact_search(
        fused_recall, monkeypatch):
    from daecore.retrieval.prefix_selection import MAX_SELECTED

    srv, reranker = fused_recall(memory=MAX_SELECTED + 4)
    _qualify_test_reranker(srv, reranker, monkeypatch)
    served = json.loads(_text(server_tools_recall.recall('passage memory')))
    assert len(served['items']) == MAX_SELECTED
    # More results cleared the bar than a reply holds: the cursor reads them, from the store as it is now.
    assert not [call for call in served.get('next', ()) if call['tool'] == 'browse']
    last = json.loads(_text(server_tools_recall.recall('passage memory', cursor=served['cursor'])))
    assert last['items'] and [item['rank'] for item in last['items']] == list(
        range(MAX_SELECTED + 1, MAX_SELECTED + 1 + len(last['items'])))
    assert not {item['id'] for item in last['items']} & {item['id'] for item in served['items']}
    assert 'cursor' not in last
    (search,) = [call for call in last['next'] if call['tool'] == 'browse']
    assert search['reason'].startswith('No ranked result is left to show. '), 'more may match'


def test_mcp_marks_below_threshold_fill_separately(fused_recall, monkeypatch):
    srv, reranker = fused_recall()
    _qualify_test_reranker(srv, reranker, monkeypatch)
    monkeypatch.setattr(reranker, 'rerank', lambda query, passages: (
        .9 if text.startswith('corpus passage 0 ') else .1 for text in passages
    ))
    body = _text(server_tools_recall.recall('passage memory'))
    assert len(json.loads(body)['items']) == 3
    assert sum(item.get('below_relevance_threshold') is True for item in json.loads(body)['items']) == 2


@pytest.mark.parametrize('scope', ['resolved', 'absent', 'outside', 'disabled', 'memory_only'])
def test_mcp_current_scope_returns_global_memory_and_discloses_only_the_fallback(
    fused_recall, monkeypatch, tmp_path, scope,
):
    from daecore.server.attribution import request_cwd
    from daecore.server.reads import execution as read_execution
    from daecore.workspace.config_transaction import set_workspace_disabled
    from daecore.workspace.registry import registry_path

    srv, reranker = fused_recall()
    _qualify_test_reranker(srv, reranker, monkeypatch)
    cwd = server_tools_recall.extract_request_cwd(None)
    if scope == 'absent':
        cwd = None
    elif scope == 'outside':
        cwd = str(tmp_path)
    elif scope == 'disabled':
        set_workspace_disabled('ws-test', True)
    elif scope == 'memory_only':
        # A fresh home: the registry is readable and holds no workspace.
        registry_path().unlink()
    monkeypatch.setattr(server_tools_recall, 'extract_request_cwd', request_cwd)
    executions = []
    execute = read_execution.execute_search

    def capture(*args, **kwargs):
        result = execute(*args, **kwargs)
        executions.append(result)
        return result

    monkeypatch.setattr(read_execution, 'execute_search', capture)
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
    if scope in ('resolved', 'memory_only'):
        assert ('corpus passage' in body) is (scope == 'resolved')
        assert not notices
        assert 'corpus_workspace_unresolved' not in body
        assert not response.channels['corpus']['degraded']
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
    assert json.loads(body)['outcome'] == 'refused'
    assert json.loads(body)['error']['code'] == 'invalid_request'
    assert json.loads(body)['error']['message'].startswith('workspaces[0] names no workspace')
    assert not reranker.calls


@pytest.mark.parametrize('scope', ['unresolved', 'memory_only'])
def test_unresolved_workspace_uses_the_existing_memory_only_model_staging_fallback(fused_recall, monkeypatch, scope):
    from daecore.inference.model.registry import ModelStagingInProgress
    from daecore.workspace.registry import registry_path

    srv, reranker = fused_recall()
    monkeypatch.setattr(server_tools_recall, 'extract_request_cwd', lambda _ctx: None)
    if scope == 'memory_only':
        # With no workspace to search, recall stays memory-only while the embedder stages.
        registry_path().unlink()

    def staging(_query):
        raise ModelStagingInProgress('embedder is staging')

    monkeypatch.setattr(serving_context(), 'embed', staging)
    result = server_tools_recall.recall('memory note')
    body = _text(result)
    assert 'memory note' in body
    assert 'memory_embedder_unavailable' in body
    assert ('corpus_workspace_unresolved' in body) is (scope == 'unresolved')
    assert not result.is_error
    assert 'corpus passage' not in body
    assert len(reranker.calls) == 1


@pytest.mark.parametrize('fault', ['absent', 'encrypted'])
def test_recent_context_keeps_canonical_memory_when_the_corpus_index_cannot_open(
    fused_recall, monkeypatch, fault,
):
    from daecore.storage.database import EncryptedDbUnavailable

    srv, reranker = fused_recall()
    from daecore.server.tools.recall import recent_context

    failures = {
        'absent': FileNotFoundError('index absent'),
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


def test_recent_context_refuses_an_unusable_index_instead_of_reading_around_it(fused_recall, monkeypatch):
    """An index fault makes Daecore unavailable; it is never a corpus channel to omit."""
    from daecore.storage.index.errors import SchemaMismatchError

    fused_recall()
    from daecore.server.tools.recall import recent_context

    def unusable(*, allow_build):
        raise SchemaMismatchError('index layout requires refresh')

    monkeypatch.setattr(serving_context(), 'searcher', unusable)
    with pytest.raises(MCPError) as caught:
        recent_context()
    assert caught.value.data['failure_class'] == 'index-fault'
    assert caught.value.data['repair'] == 'daecore refresh --all'
    assert caught.value.data['detail'] == 'index layout requires refresh'


@pytest.mark.parametrize('memory_available', [False, True])
def test_corpus_confidence_does_not_depend_on_memory_coverage(fused_recall, monkeypatch, memory_available):
    from daecore.retrieval.contracts import RetrievalRequest
    from daecore.server.reads.execution import execute_search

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
        'memory_revision': ABSENT_REVISION,
        'memory_id': _memory_ref(0),
        'kind': 'owned_memory',
        'text': 'memory note 0',
        'recorded_at': '2026-01-01T00:00:00Z', 'time_basis': 'recorded',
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


@pytest.mark.parametrize(('channel', 'kinds'), [('memory', ('mem_', 'imp_')), ('memory', ('mem_',)),
                                               ('corpus', ('corp_',))])
def test_recall_can_be_restricted_to_memory_or_sources(fused_recall, monkeypatch, channel, kinds):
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

    restricted = shown_packet(server_tools_recall.recall(query, id_prefix=list(kinds)))
    assert restricted['ok'] and restricted['items']
    assert all(item['id'].startswith(kinds) for item in restricted['items'])
    other = 'corpus' if channel == 'memory' else 'memory'
    assert logged['channel_status'][channel]['attempted'] is True
    assert logged['channel_status'][other]['attempted'] is False


@pytest.mark.parametrize('arguments', [
    {'id_prefix': ['documents']}, {'id_prefix': 7}, {'id_prefix': []}, {'id_prefix': ['mem_', 'mem_']},
    {'recorded_from': '2026-13-01'}, {'recorded_from': '2026-10-15', 'recorded_to': '2026-10-01'},
])
def test_recall_restriction_refuses_unknown_values(fused_recall, arguments):
    fused_recall()
    refused = shown_packet(server_tools_recall.recall('how does the deploy pipeline work?', **arguments))
    assert refused['ok'] is False and refused['code'] == 'invalid_request' and refused['items'] == []


@pytest.mark.parametrize('choice', ['all', ['test']])
def test_a_memory_only_recall_takes_any_valid_workspace_choice(fused_recall, choice):
    """Workspaces choose whose documents count; memory belongs to the whole installation."""
    fused_recall()
    packet = shown_packet(server_tools_recall.recall('memory note', id_prefix=['mem_', 'imp_'], workspaces=choice))
    assert packet['ok'] and packet['items']
    assert all(item['id'].startswith('mem_') for item in packet['items'])


def test_a_memory_only_recall_still_refuses_a_workspace_name_that_matches_nothing(fused_recall):
    _srv, reranker = fused_recall()
    body = json.loads(_text(server_tools_recall.recall('memory note', id_prefix=['mem_'], workspaces=['unknown'])))
    assert body['outcome'] == 'refused' and body['error']['code'] == 'invalid_request'
    assert body['error']['message'].startswith('workspaces[0] names no workspace')
    assert not reranker.calls


def test_a_memory_only_recall_reads_the_workspace_list_only_to_check_names(fused_recall):
    from daecore.workspace.registry import registry_path

    fused_recall()
    registry_path().write_text('not a registry', encoding='utf-8')
    # Without names there is nothing to check, so an unreadable list cannot stop a memory search.
    packet = shown_packet(server_tools_recall.recall('memory note', id_prefix=['mem_'], workspaces='all'))
    assert packet['ok'] and packet['items']
    # A name still has to be checked, and an unreadable list is Daecore's failure, not the agent's.
    body = json.loads(_text(server_tools_recall.recall('memory note', id_prefix=['mem_'], workspaces=['test'])))
    assert body['outcome'] == 'error' and body['error']['code'] == 'workspace_registry_unavailable'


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


def test_an_end_date_in_the_past_says_what_it_leaves_out(fused_recall, monkeypatch):
    fused_recall()
    query = 'how does the deploy pipeline work?'
    states = []
    monkeypatch.setattr('daecore.observability.rolling.record_recall',
                        lambda **fields: states.append(fields['state']))

    def codes(**dates):
        packet = shown_packet(server_tools_recall.recall(query, **dates))
        return [notice['code'] for notice in packet.get('notices', ())]

    assert 'later_records_excluded' in codes(recorded_to='2000-01-01')
    # It describes the question asked, not reduced coverage.
    assert states[-1] != 'degraded'
    # A memory reused as a replacement keeps its own saved date, so only text saved later is left out.
    message = next(notice['message'] for notice in shown_packet(server_tools_recall.recall(
        query, recorded_to='2000-01-01'))['notices'] if notice['code'] == 'later_records_excluded')
    assert 'saved after recorded_to' in message
    # Nothing is saved after an end date still to come, and a start date drops nothing later.
    assert 'later_records_excluded' not in codes(recorded_to='2999-01-01')
    assert 'later_records_excluded' not in codes(recorded_from='2000-01-01')
    assert 'later_records_excluded' not in codes()


def test_recall_still_degrades_visibly_when_the_store_is_unavailable(
    fused_recall, monkeypatch,
):
    """A broken store is a fact about ONE channel; the corpus survives it."""
    srv, reranker = fused_recall()

    def _broken(*, prepare=True, **_kwargs):
        # Content access checks erasure with an unprepared open first; the
        # store then fails when recall opens it for the memory channel.
        if not prepare:
            return memory_store_stub()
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
    fused_recall()

    def _broken(*, prepare=True, **_kwargs):
        # Content access checks erasure with an unprepared open first; the
        # store then fails when recall opens it for the memory channel.
        if not prepare:
            return memory_store_stub()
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


def test_recall_reconstituting_corpus_keeps_one_pass(fused_recall, monkeypatch):
    srv, reranker = fused_recall(_RECONSTITUTING_TOML)
    monkeypatch.setattr(
        'daecore.retrieval.context_composer.prepare_memory_context',
        lambda *_a, **_kw: {'items': [], 'filtered_total': 0, 'filtered_reasons': {}},
    )

    _text(server_tools_recall.recall('how does the deploy pipeline work?'))

    assert len(reranker.calls) == 1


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
        query={'where': {'contains': 'corpus', 'recorded_from': '2026-09-02', 'recorded_to': '2026-09-02'}}, ctx=None,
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
        result = browse.__wrapped__(query={'where': {'contains': 'passage', 'recorded_from': '2026-09-02',
                                             'recorded_to': '2026-09-02'}}, ctx=None)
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
                        lambda *args, **kwargs: pytest.fail('an activity reply is never recorded as a recall return'))
    tool = recent_context
    assert set(inspect.signature(tool).parameters) == {'id_prefix', 'workspaces', 'since', 'cursor', 'ctx'}, (
        'the activity feed takes its kinds, its workspaces, its oldest change and a continuation, and nothing else')
    before = serving_context().memory_store().database.record_revision()
    first = shown_packet(tool.__wrapped__(ctx=None).serialize(time.perf_counter()))
    assert first['ok'] is True
    # The installed population is twelve changes, one page's worth.
    assert len(first['items']) == 12 and 'cursor' not in first
    assert {item['workspace_id'] for item in first['items'] if item['id'].startswith('doc_')} == {'ws-test'}
    second = shown_packet(tool.__wrapped__(ctx=None).serialize(time.perf_counter()))
    assert {k: v for k, v in second.items() if k != 'duration_ms'} == {k: v for k, v in first.items() if k != 'duration_ms'}
    assert reranker.calls == []
    assert serving_context().memory_store().database.record_revision() == before


def test_native_recall_repeats_execution_and_focus_changes_only_presentation(fused_recall, monkeypatch):
    from daecore.classifier.labels import FOCUS_VALUES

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
    assert [receipt['eligible'] for receipt in receipts] == [True] * (len(FOCUS_VALUES) + 1), (
        'every reply that delivers results is recorded, confident or not')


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
    # A row computed but left out of the reply was never shown at a position, so it has no rank.
    assert all('rank' not in row for row in logged['results'] if row['shown'] == 'computed_only')
    assert logged['channel_status']['memory']['delivered_rows'] == 4
    assert logged['channel_status']['memory']['computed_only_rows'] == 2
    assert logged['channel_status']['corpus']['computed_only_rows'] == 0


def test_native_query_accounting_logs_passages_left_out_of_the_reply(fused_recall, monkeypatch):
    srv, reranker = fused_recall()
    logged = {}
    notes = {_memory_text(index): index for index in range(6)}

    def scores(query, passages):
        passages = list(passages)
        reranker.calls.append(passages)
        # Every memory note outranks every passage, so the two shortest passages fall outside the reply.
        return [100.0 - notes[text] if text in notes else float(len(text)) for text in passages]

    monkeypatch.setattr(reranker, 'rerank', scores)
    monkeypatch.setattr('daecore.observability.query_log.append_recall', lambda **kwargs: logged.update(kwargs))
    body = json.loads(_text(server_tools_recall.recall('memory and corpus evidence')))
    assert len(body['items']) == UNCONFIRMED_RESULTS
    left_out = [row for row in logged['results'] if row['shown'] == 'computed_only']
    assert sorted(row['source_path'] for row in left_out) == ['docs/4.md', 'docs/5.md']
    for row in left_out:
        assert row['memory_id'] is None and 'rank' not in row
        assert row['drop_reason'] == 'outside_returned_prefix'
    status = logged['channel_status']
    assert (status['corpus']['delivered_rows'], status['corpus']['computed_only_rows']) == (4, 2)
    assert (status['memory']['delivered_rows'], status['memory']['computed_only_rows']) == (6, 0)


@pytest.mark.parametrize('outcome', ['replies', 'cannot-compose', 'refused'])
def test_only_a_recall_whose_reply_reaches_the_agent_ends_a_run_of_search_timeouts(fused_recall, monkeypatch, outcome):
    """A refused request, or a reply that could not be composed, says nothing about whether searches answer in
    time, so the timeouts before it still repeat."""
    from daecore.observability.rolling import record_search_timeout, search_timeouts
    from daecore.retrieval.context_composer import CompositionBudgetExceeded

    fused_recall()
    if outcome == 'cannot-compose':
        def too_large(**_kwargs):
            raise CompositionBudgetExceeded('required notices exceed the budget')

        monkeypatch.setattr(server_tools_recall, 'recall_packet', too_large)
    record_search_timeout(None)
    record_search_timeout(None)

    body = json.loads(_text(server_tools_recall.recall(
        'memory and corpus evidence', focus='nonsense' if outcome == 'refused' else 'general')))

    assert ('error' not in body) is (outcome == 'replies'), body
    assert search_timeouts()['count'] == (0 if outcome == 'replies' else 2)


def test_composer_budget_refusal_is_a_typed_service_failure(fused_recall, monkeypatch):
    from daecore.retrieval.contracts import RetrievalRequest
    from daecore.server.reads.execution import execute_search

    srv, _ = fused_recall()
    # Refuse when even one byte of evidence cannot fit the response bound.
    monkeypatch.setattr('daecore.retrieval.context_composer.RESPONSE_BUDGET_BYTES', 0)
    result = execute_search(RetrievalRequest.search('evidence', cwd=server_tools_recall.extract_request_cwd(None))).response
    assert not result.ok and result.code == 'composition_failed'
    assert not result.items
