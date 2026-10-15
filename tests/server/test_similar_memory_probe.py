"""Remember uses only warm, projected memory for advisory similarity hints."""
from __future__ import annotations

import threading
from contextlib import closing
from dataclasses import replace
from types import SimpleNamespace

import pytest

from daecore.inference import profile as execution_profile
from daecore.inference.model import registry
from daecore.memory import write_classifier
from daecore.memory.index_projection import record_to_chunk
from daecore.memory.store import MemoryStore
from daecore.server import lifecycle, model_residency
from daecore.storage.index import chunk_projection, connections
from tests._helpers.chunks import make_chunk, project_chunks
from tests._helpers.records import commit_test_records, make_record
from tests._helpers.serving_index import config_for_index, create_index

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


@pytest.fixture
def duplicate_context(tmp_path, monkeypatch):
    def prepare(*, project_memory=True, canonical_memory=True, corpus=0, imported=0, threshold=0.94, vectors=True,
                others=(), unstored=()):
        config = config_for_index(tmp_path / 'index.db')
        config = replace(config, memory=replace(config.memory, similar_memory_threshold=threshold))
        record = make_record('existing durable memory')
        # More current memories, each projected with its own similarity vector,
        # and memories the index still holds after the store let them go.
        projected = [(make_record(text), vector) for text, vector in others]
        leftover = [(make_record(text), vector) for text, vector in unstored]
        with closing(MemoryStore(config)) as store:
            store.has_records()
            if canonical_memory:
                commit_test_records(store.backend, [record, *(item for item, _vector in projected)])
        create_index(config.index_path)
        from tests._helpers.execution_profile import stamp_embedding_execution

        with closing(connections.open_db(config.index_path)) as conn:
            stamp_embedding_execution(conn)
            for i in range(corpus):
                chunk = project_chunks([make_chunk(f'nearer corpus {i}', source='docs', source_path=f'{i}.md', section_path='A', workspace_id='ws-test')], source_name='docs')[0]
                chunk_projection.insert_chunk(conn, chunk=chunk, embedding=[1.0] + [0.0] * 767, now_epoch=1)
            # Leftover source-owned rows may remain after consent withdrawal.
            # They cannot compete with owned memories for an advisory hint.
            for i in range(imported):
                chunk = record_to_chunk(make_record(f'nearer import {i}', origin='imported'))
                chunk_projection.upsert_memory_chunk(conn, chunk=chunk, embedding=[1.0] + [0.0] * 767, now_epoch=1)
            if project_memory:
                chunk = record_to_chunk(record)
                if vectors:
                    chunk_projection.upsert_memory_chunk(conn, chunk=chunk, embedding=[0.8, 0.2] + [0.0] * 766, now_epoch=1)
                else:
                    chunk_projection.stage_chunk(conn, chunk=chunk, now_epoch=1)
            for item, vector in (*projected, *leftover):
                chunk_projection.upsert_memory_chunk(conn, chunk=record_to_chunk(item), embedding=vector, now_epoch=1)
            conn.commit()
        context = lifecycle.ServingContext(config)
        contexts.append(context)
        return context, context.memory_store(prepare=False), record

    contexts = []
    monkeypatch.setenv('DAECORE_RERANK_MODE', 'off')
    monkeypatch.setattr(registry, 'register_embed_model', lambda *_a, **_kw: None)
    monkeypatch.setattr(registry, 'embed_bundle', lambda _model: None)
    monkeypatch.setattr(execution_profile, 'active_profile', lambda *_a: execution_profile.ActiveProfile(
        execution_profile.FLOOR_PROFILE, 'record', None, None,
    ))
    monkeypatch.setattr(model_residency, 'query_path_providers', lambda: ['CPUExecutionProvider'])
    monkeypatch.setattr(write_classifier, 'warm_write_classifier', lambda: None)
    yield prepare
    for context in contexts:
        context.close()


@pytest.mark.parametrize('case', ['cold', 'reader-only', 'empty', 'corpus-only', 'imported-only', 'imported-nearest', 'missing-canonical', 'no-vectors', 'embed-fails', 'drift', 'above-threshold', 'below-threshold'])
def test_write_uses_raw_memory_cosine_and_keeps_degraded_paths_available(duplicate_context, monkeypatch, case):
    context, store, record = duplicate_context(
        project_memory=case not in ('empty', 'corpus-only', 'imported-only'),
        canonical_memory=case != 'missing-canonical',
        corpus=70 if case in ('above-threshold', 'corpus-only') else 0,
        imported=70 if case in ('imported-only', 'imported-nearest') else 0,
        threshold=0.98 if case == 'below-threshold' else 0.94,
        vectors=case != 'no-vectors',
    )
    calls = []
    failed = False

    def embed(texts, **kwargs):
        calls.append((tuple(texts), kwargs.get('input_role')))
        if failed:
            raise RuntimeError('provider execution failed')
        return [[1.0] + [0.0] * 767 for _ in texts]

    monkeypatch.setattr(model_residency, 'make_embedder', lambda **_kw: SimpleNamespace(embed=embed))
    if case == 'reader-only':
        context.searcher(allow_build=False)
    elif case != 'cold':
        context.readiness.begin()
        assert context.readiness.wait(5).ready
    calls.clear()
    failed = case == 'embed-fails'
    if case == 'drift':
        context._searcher._drift = SimpleNamespace(dense_usable=False)
    result = store.remember('a different phrasing', content_types=['observation'])
    matched = case in ('above-threshold', 'imported-nearest')
    assert result.record.id != record.id
    assert result.similar_memory_id == (record.id if matched else None)
    assert result.disposition.value == 'created'
    unavailable = case in ('cold', 'reader-only', 'no-vectors', 'embed-fails', 'drift')
    assert result.warnings == (('similar_memory_probe_unavailable',) if unavailable else ())
    assert store.get(result.record.id).content == 'a different phrasing'
    if case in ('cold', 'reader-only', 'empty', 'corpus-only', 'imported-only', 'drift'):
        assert calls == [], 'no native inference is needed for this write'
    else:
        assert calls == [(('a different phrasing',), 'passage')]


def _toward(cosine):
    from math import sqrt

    return [cosine, sqrt(1 - cosine * cosine)] + [0.0] * 766


def _remember_beside(duplicate_context, monkeypatch, **memories):
    context, store, _record = duplicate_context(project_memory=False, **memories)
    monkeypatch.setattr(model_residency, 'make_embedder', lambda **_kw: SimpleNamespace(
        embed=lambda texts, **_kwargs: [[1.0] + [0.0] * 767 for _ in texts]))
    context.readiness.begin()
    assert context.readiness.wait(5).ready
    return store.remember('a new memory', content_types=['observation'])


def test_a_new_memory_lists_its_nearest_current_memories_above_the_floor(duplicate_context, monkeypatch):
    # Inserted farthest first, so the order shown comes from similarity.
    result = _remember_beside(duplicate_context, monkeypatch, others=[
        ('a distant memory', _toward(0.35)), ('a related memory', _toward(0.7)), ('a close memory', _toward(0.9)),
    ])

    assert [neighbor.content for neighbor in result.neighbors] == ['a close memory', 'a related memory']
    assert result.similar_memory_id is None


def test_memories_only_the_index_still_holds_leave_room_for_current_neighbors(duplicate_context, monkeypatch):
    result = _remember_beside(duplicate_context, monkeypatch, unstored=[
        ('a forgotten memory', _toward(0.95)), ('a retired memory', _toward(0.92)),
    ], others=[('a close memory', _toward(0.9)), ('a related memory', _toward(0.7)), ('a near-topic memory', _toward(0.6))])

    assert [neighbor.content for neighbor in result.neighbors] == [
        'a close memory', 'a related memory', 'a near-topic memory']


def test_write_does_not_run_inference_during_initial_warmup(duplicate_context, monkeypatch):
    context, store, _record = duplicate_context()
    started, release = threading.Event(), threading.Event()
    calls = []

    def embed(texts, **kwargs):
        calls.append((tuple(texts), threading.current_thread().name))
        if texts == ['warmup']:
            started.set()
            assert release.wait(5)
        return [[1.0] + [0.0] * 767 for _ in texts]

    monkeypatch.setattr(model_residency, 'make_embedder', lambda **_kw: SimpleNamespace(embed=embed))
    context.readiness.begin()
    try:
        assert started.wait(5)
        assert not context.is_warm()
        result = store.remember('write during warm-up', content_types=['observation'])
        assert result.disposition.value == 'created'
        assert result.warnings == ('similar_memory_probe_unavailable',)
        assert [texts for texts, _thread in calls] == [('warmup',)]
    finally:
        release.set()
    assert context.readiness.wait(5).ready and context.is_warm()


def test_similarity_acquires_the_published_generation_without_loading_models(duplicate_context, monkeypatch):
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope
    from daecore.storage.index import generations
    from tests._helpers.execution_profile import stamp_embedding_execution

    context, store, record = duplicate_context()
    calls = []

    def embed(texts, **_kwargs):
        calls.extend(texts)
        return [[1.0] + [0.0] * 767 for _ in texts]

    monkeypatch.setattr(model_residency, 'make_embedder', lambda **_kw: SimpleNamespace(embed=embed))
    context.readiness.begin()
    assert context.readiness.wait(5).ready
    first = store.remember('first similar phrasing', content_types=['observation'])
    assert first.similar_memory_id == record.id

    # A new, empty memory lane must replace the old projection for this write,
    # even though no recall or preload has acquired it yet.
    path = generations.begin_generation(context.config().index_path)
    create_index(path)
    with closing(connections.open_db(path)) as conn:
        stamp_embedding_execution(conn)
        conn.commit()
    with operation_scope('daecore.cli.refresh', initiator=Initiator.INTERNAL):
        generations.commit_generation(context.config().index_path, path)
    calls.clear()
    monkeypatch.setattr(model_residency, 'make_embedder',
                        lambda **_kw: pytest.fail('similarity loaded an embedder'))
    monkeypatch.setattr(context.index_rebuilds, 'start_first_build',
                        lambda: pytest.fail('similarity started a build'))
    result = store.remember('second similar phrasing', content_types=['observation'])
    assert result.disposition.value == 'created'
    assert result.similar_memory_id is None
    assert result.warnings == ()
    assert calls == [], 'an empty memory lane needs no inference'


def test_similarity_pins_its_snapshot_without_holding_the_writer_lock(duplicate_context, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from daecore.operations.contract import Initiator
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope

    context, store, record = duplicate_context()
    checking = False

    def concurrent_write():
        with (operation_scope(INTERNAL_OPERATION_TYPES['canonical-store-mutation'],
                              initiator=Initiator.INTERNAL),
              closing(MemoryStore(context.config())) as other):
            return other.remember('an independent write', content_types=['observation'])

    def embed(texts, **_kwargs):
        if checking:
            assert context.searcher(allow_build=False).conn.in_transaction
            with ThreadPoolExecutor(1) as writer:
                assert writer.submit(concurrent_write).result(3).disposition.value == 'created'
        return [[1.0] + [0.0] * 767 for _ in texts]

    monkeypatch.setattr(model_residency, 'make_embedder', lambda **_kw: SimpleNamespace(embed=embed))
    context.readiness.begin()
    assert context.readiness.wait(5).ready
    checking = True
    result = store.remember('a similar phrasing beside another write', content_types=['observation'])
    assert result.similar_memory_id == record.id
    assert result.warnings == ()


def test_write_suggests_a_match_while_only_the_reranker_is_cold(duplicate_context, monkeypatch):
    context, store, record = duplicate_context()
    entered, release, embedded = threading.Event(), threading.Event(), threading.Event()

    def embed(texts, **_kwargs):
        if texts == ['warmup']:
            embedded.set()
        return [[1.0] + [0.0] * 767 for _ in texts]

    def prepare(_lifetime, *, cache_wait=False):
        assert cache_wait is True
        entered.set()
        assert release.wait(5)

    searcher = context.searcher(allow_build=False)
    monkeypatch.setattr(model_residency, 'make_embedder', lambda **_kw: SimpleNamespace(embed=embed))
    monkeypatch.setenv('DAECORE_RERANK_MODE', 'replace')
    monkeypatch.setattr(type(searcher.reranker), 'prepare', prepare)
    monkeypatch.setattr(type(searcher.reranker), 'warm', lambda _self: None)
    monkeypatch.setattr(type(searcher.reranker), 'status', property(lambda _self: 'cold'))
    context.readiness.begin()
    try:
        assert entered.wait(5) and embedded.wait(5)
        # Wait for actual embedder warm-up completion, without releasing rerank.
        for thread in threading.enumerate():
            if thread.name == 'daecore-embedder-warmup':
                thread.join(timeout=2)
                assert not thread.is_alive()
        assert not context.is_warm()
        result = store.remember('a different phrasing', content_types=['observation'])
        assert result.disposition.value == 'created'
        assert result.similar_memory_id == record.id
        assert result.record.id != record.id
    finally:
        release.set()
    context.readiness.wait(5)


def test_failed_query_warmup_ends_the_optional_wait_before_reranking_finishes(duplicate_context, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from daecore.server import content_access

    context, _store, _record = duplicate_context()
    entered, release = threading.Event(), threading.Event()

    def embed(_texts, **_kwargs):
        raise RuntimeError('query encoder failed to prime')

    def prepare(_lifetime, *, cache_wait=False):
        entered.set()
        assert release.wait(5)

    searcher = context.searcher(allow_build=False)
    monkeypatch.setattr(model_residency, 'make_embedder', lambda **_kw: SimpleNamespace(embed=embed))
    monkeypatch.setenv('DAECORE_RERANK_MODE', 'replace')
    monkeypatch.setattr(type(searcher.reranker), 'prepare', prepare)
    monkeypatch.setattr(type(searcher.reranker), 'warm', lambda _self: None)
    monkeypatch.setattr(content_access, 'get_context', lambda: context)
    context.readiness.begin()
    with ThreadPoolExecutor(1) as caller:
        try:
            assert entered.wait(5)
            for thread in threading.enumerate():
                if thread.name == 'daecore-embedder-warmup':
                    thread.join(timeout=2)
                    assert not thread.is_alive()
            assert not context.readiness.snapshot().terminal
            caller.submit(content_access.wait_similarity_ready, 30).result(1)
            assert not context.readiness.snapshot().terminal
        finally:
            release.set()
    context.readiness.wait(5)


@pytest.fixture
def handoff_context(duplicate_context, monkeypatch):
    import numpy as np

    from daecore.memory.projection_outbox import OutboxDrainer

    context, store, existing = duplicate_context()
    calls = []
    vector = np.array([1.] + [0.] * 767, dtype=np.float32)

    def embed(texts, **kwargs):
        calls.append((tuple(texts), kwargs.get('input_role', 'passage')))
        return [vector.copy() for _ in texts]

    model = SimpleNamespace(embed=embed, execution_identity=('qualified-session', 0))
    monkeypatch.setattr(model_residency, 'make_embedder', lambda **_kw: model)
    context._get_model()
    context.searcher(allow_build=False)
    context._model_residency.mark_primed(model)
    for item in store.backend.pending_projection():
        store.backend.complete_projection(item.seq)
    drainer = OutboxDrainer(store.backend, project=context._memory_projection.project,
                           remove=context._memory_projection.remove)
    return context, store, existing, model, calls, vector, drainer


@pytest.mark.parametrize('eager', [False, True])
def test_remember_vector_is_ready_before_commit_exposes_projection(handoff_context, monkeypatch, eager):
    import numpy as np

    from daecore.memory import index_projection

    context, store, existing, _model, calls, vector, drainer = handoff_context
    content = '\ufeffExact é bytes\r\nremain unchanged.'
    published = []
    project = index_projection.project_record

    def observed(conn, record, value):
        published.append(np.asarray(value, dtype=np.float32).tobytes())
        return project(conn, record, value)

    monkeypatch.setattr(index_projection, 'project_record', observed)
    if eager:
        commit = store.backend.commit_remember

        def immediate_projection(*args, **kwargs):
            result = commit(*args, **kwargs)
            assert drainer.drain_once() == 1
            return result

        monkeypatch.setattr(store.backend, 'commit_remember', immediate_projection)
    result = store.remember(content, content_types=['observation'], facet_posteriors={'observation': 1.})
    assert result.similar_memory_id == existing.id and result.warnings == ()
    assert store.get(result.record.id).content == content
    if not eager:
        assert [r.id for r in store.pending_projection_records(limit=1)] == [result.record.id]
        assert published == []
        assert drainer.drain_once() == 1
    assert published == [vector.tobytes()]
    assert calls == [((content,), 'passage')]
    assert store.pending_projection_records(limit=1) == []
    assert context._embedding_handoff.snapshot()['entries'] == 0
    # A replay after lost acknowledgment consumes no hint twice.
    context._memory_projection.project(result.record)
    assert calls == [((content,), 'passage')] * 2
    assert published == [vector.tobytes()] * 2


@pytest.mark.parametrize('change', ['generation', 'contract', 'expired', 'no_identity', 'no_hint'])
def test_projection_recomputes_when_vector_handoff_cannot_be_validated(handoff_context, change):
    context, store, _existing, model, calls, _vector, drainer = handoff_context
    result = store.remember('exact handoff input', facet_posteriors={'observation': 1.})
    if change == 'generation':
        model.execution_identity = ('qualified-session', 1)
    elif change == 'contract':
        model.execution_identity = ('another-execution-contract', 0)
    elif change == 'expired':
        context._embedding_handoff.clock = lambda: float('inf')
    elif change == 'no_identity':
        model.execution_identity = None
    else:
        context._embedding_handoff.discard_record(result.record.id)
    assert drainer.drain_once() == 1
    assert calls == [(('exact handoff input',), 'passage')] * 2


def test_failed_canonical_commit_discards_the_probe_vector(handoff_context, monkeypatch):
    context, store, _existing, _model, calls, _vector, _drainer = handoff_context
    from daecore.memory.records.contracts import memory_id

    def failed(*args, **kwargs):
        assert context._embedding_handoff.snapshot()['entries'] == 1
        raise RuntimeError('canonical commit failed')

    monkeypatch.setattr(store.backend, 'commit_remember', failed)
    with pytest.raises(RuntimeError, match='canonical commit failed'):
        store.remember('must not publish', facet_posteriors={'observation': 1.})
    assert len(calls) == 1 and context._embedding_handoff.snapshot()['entries'] == 0
    assert store.get(memory_id('must not publish')) is None
    assert store.backend.pending_projection() == []


def test_request_rollback_after_record_write_discards_its_probe_vector(handoff_context):
    from daecore.memory.canonical.retry_outcomes import MutationInvocation
    from daecore.memory.records.contracts import memory_id

    context, store, _existing, _model, calls, _vector, _drainer = handoff_context
    content = 'This write fails after its record update.'
    with pytest.raises(RuntimeError, match='result rejected'):
        with MutationInvocation(store, 'remember', {'content': content}):
            store.remember(content, facet_posteriors={'observation': 1.})
            assert context._embedding_handoff.snapshot()['entries'] == 1
            raise RuntimeError('result rejected before the durable commit')
    assert store.get(memory_id(content)) is None
    assert store.backend.pending_projection() == []
    assert len(calls) == 1
    assert context._embedding_handoff.snapshot()['entries'] == 0


def test_uncompleted_request_discards_its_hint_without_a_python_error(handoff_context):
    from daecore.memory.canonical.retry_outcomes import MutationInvocation
    from daecore.memory.records.contracts import memory_id

    context, store, _existing, _model, _calls, _vector, _drainer = handoff_context
    content = 'This request returns without publishing its successful outcome.'
    with MutationInvocation(store, 'remember', {'content': content}):
        store.remember(content, facet_posteriors={'observation': 1.})
        assert context._embedding_handoff.snapshot()['entries'] == 1
    assert store.get(memory_id(content)) is None
    assert store.backend.pending_projection() == []
    assert context._embedding_handoff.snapshot()['entries'] == 0


def test_error_after_durable_completion_preserves_the_committed_hint(handoff_context):
    from daecore.memory.canonical.retry_outcomes import MutationInvocation
    from daecore.memory.records.contracts import memory_id

    context, store, _existing, _model, _calls, vector, _drainer = handoff_context
    content = 'This memory commits before a later caller error.'
    with pytest.raises(RuntimeError, match='after commit'):
        with MutationInvocation(store, 'remember', {'content': content}) as invocation:
            result = store.remember(content, facet_posteriors={'observation': 1.})
            invocation.complete({'tool': 'remember', 'ok': True, 'outcome': 'created', 'id': result.record.id},
                                [result.record.id])
            raise RuntimeError('caller failed after commit')
    assert store.get(memory_id(content)) is not None
    assert store.backend.pending_projection()
    assert context._embedding_handoff.take(content, ('qualified-session', 0), dimension=768).tobytes() == vector.tobytes()


def test_forget_after_probe_cannot_publish_from_a_retained_vector(handoff_context, monkeypatch, forget_executor_authority):
    context, store, _existing, _model, calls, _vector, _drainer = handoff_context
    from daecore.memory import index_projection
    from daecore.memory.forget import execute_due_forgets, plan_forget, schedule_forget
    from daecore.memory.projection_outbox import ProjectionDeferred

    record = store.remember('forget before projection', facet_posteriors={'observation': 1.}).record
    cfg = context.config()
    request = schedule_forget(cfg, plan_forget(cfg, reference=record.id))
    assert execute_due_forgets(cfg, now=request.execute_after, store=store)
    assert store.get(record.id) is None
    monkeypatch.setattr(index_projection, 'project_record', lambda *_a: pytest.fail('forgotten hint published'))
    with pytest.raises(ProjectionDeferred, match='canonical memory changed'):
        context._memory_projection.upsert(record)
    assert len(calls) == 1 and context._embedding_handoff.snapshot()['entries'] == 0


def test_similarity_lookup_failure_keeps_its_notice_and_can_reuse_the_valid_vector(handoff_context, monkeypatch):
    context, store, _existing, _model, calls, _vector, drainer = handoff_context
    monkeypatch.setattr(context._searcher, '_dense_retrieve', lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError('index busy')))
    result = store.remember('vector before optional lookup failure', facet_posteriors={'observation': 1.})
    assert result.warnings == ('similar_memory_probe_unavailable',)
    assert drainer.drain_once() == 1
    assert len(calls) == 1


def test_recovery_during_probe_does_not_publish_a_hint_for_the_old_generation(handoff_context, monkeypatch):
    context, store, _existing, model, calls, _vector, drainer = handoff_context
    embed = model.embed

    def recovered(texts, **kwargs):
        result = embed(texts, **kwargs)
        model.execution_identity = ('qualified-session', 1)
        return result

    monkeypatch.setattr(model, 'embed', recovered)
    store.remember('recovered while probing', facet_posteriors={'observation': 1.})
    assert context._embedding_handoff.snapshot()['entries'] == 0
    assert drainer.drain_once() == 1
    assert len(calls) == 2


def test_failed_projection_retries_without_reusing_a_consumed_hint(handoff_context, monkeypatch):
    context, store, _existing, _model, calls, _vector, _drainer = handoff_context
    from daecore.memory import index_projection

    record = store.remember('retry projection', facet_posteriors={'observation': 1.}).record
    project = index_projection.project_record
    failures = []

    def once(*args, **kwargs):
        if not failures:
            failures.append(True)
            raise RuntimeError('publication failed')
        return project(*args, **kwargs)

    monkeypatch.setattr(index_projection, 'project_record', once)
    with pytest.raises(RuntimeError, match='publication failed'):
        context._memory_projection.project(record)
    assert context._embedding_handoff.snapshot()['entries'] == 0
    assert len(calls) == 1 and store.backend.pending_projection()
    context._memory_projection.project(record)
    assert len(calls) == 2 and store.get(record.id).content == record.content


def test_normal_write_hands_its_vector_through_deferred_classification(handoff_context, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np

    from daecore.memory import index_projection
    from daecore.memory.deferred_classification import classify_obligation
    from daecore.memory.projection_outbox import OutboxDrainer
    from tests._helpers.classification import FakeClassifier

    context, store, _existing, _model, calls, vector, _drainer = handoff_context
    published = []
    project = index_projection.project_record

    def observed(conn, record, value):
        published.append((record.classifier_version, np.asarray(value, dtype=np.float32).tobytes()))
        return project(conn, record, value)

    monkeypatch.setattr(index_projection, 'project_record', observed)
    record = store.remember('ordinary asynchronous remember').record
    assert [item.op for item in store.backend.pending_projection()] == ['classify']

    def drain_in_worker():
        with closing(store.backend.projection_worker_backend()) as worker:
            drainer = OutboxDrainer(worker, project=context._memory_projection.project,
                                   remove=context._memory_projection.remove,
                                   classify=lambda item: classify_obligation(
                                       store, item, classifier=FakeClassifier(), worker_backend=worker))
            assert drainer._drain_if_pending() == 1
            assert [item.op for item in worker.pending_projection()] == ['upsert']
            assert drainer._drain_if_pending() == 1

    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(drain_in_worker).result(timeout=5)
    assert published == [('clf-test', vector.tobytes())]
    assert calls == [((record.content,), 'passage')]
    assert store.backend.pending_projection() == []
