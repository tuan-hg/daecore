"""A remember reply's related memories come from warm, projected memory, after the save commits."""
from __future__ import annotations

import threading
from contextlib import closing
from dataclasses import replace
from types import SimpleNamespace

import pytest

from daecore.inference import profile as execution_profile
from daecore.inference.model import registry
from daecore.memory.index_projection import record_to_chunk
from daecore.memory.store import MemoryStore
from daecore.server import lifecycle, model_residency
from daecore.server.reads.write_reply import complete_write_reply
from daecore.storage.index import chunk_projection, connections
from daecore.time_utils import UTC_CALENDAR
from tests._helpers.chunks import make_chunk, project_chunks
from tests._helpers.records import commit_test_records, make_record
from tests._helpers.serving_index import config_for_index, create_index

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


@pytest.fixture(autouse=True)
def unflagged(monkeypatch):
    """These replies are built beside the serving lifetime the support read uses; the probe's index flags none
    of the listed memories' citations."""
    monkeypatch.setattr('daecore.server.reads.links.read_support', lambda _references, _revisions, **_options: ({}, {}))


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
                commit_test_records(store.database, [record, *(item for item, _vector in projected)])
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
    yield prepare
    for context in contexts:
        context.close()


def saved(context, store, text, *, on_ready=None):
    """Save ``text``, then add what its remember reply adds once the save has committed."""
    result = store.remember(text)
    packet = {'tool': 'remember', 'ok': True, 'outcome': result.disposition.value, 'id': result.record.id,
              'memory_revision': result.memory_revision}
    complete_write_reply(packet, store=store, context=context, cwd=None, calendar=UTC_CALENDAR, on_ready=on_ready)
    return result, packet


def listed(packet):
    return [item['id'] for item in packet.get('neighbors', ())]


def codes(packet):
    return [notice['code'] for notice in packet.get('notices', ())]


@pytest.mark.parametrize('case', ['cold', 'reader-only', 'empty', 'corpus-only', 'imported-only', 'imported-nearest', 'missing-canonical', 'no-vectors', 'embed-fails', 'above-threshold', 'below-threshold'])
def test_related_memories_use_raw_memory_cosine_and_keep_degraded_paths_available(duplicate_context, monkeypatch, case):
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
    result, packet = saved(context, store, 'a different phrasing')
    assert result.record.id != record.id and result.disposition.value == 'created'
    assert store.get(result.record.id).content == 'a different phrasing'
    unavailable = case in ('cold', 'reader-only', 'no-vectors', 'embed-fails')
    assert codes(packet) == (['related_memories_unavailable'] if unavailable else [])
    # Owned memory alone, read as it stands now: a nearer import or passage never takes a place.
    near = case in ('above-threshold', 'imported-nearest', 'below-threshold')
    assert listed(packet) == ([record.id] if near else [])
    if near:
        assert packet['neighbors'][0].get('near_duplicate') is (None if case == 'below-threshold' else True)
    if case in ('cold', 'reader-only', 'empty', 'corpus-only', 'imported-only'):
        assert calls == [], 'no native inference is needed for this write'
    else:
        assert calls == [(('a different phrasing',), 'passage')]


def _toward(cosine):
    from math import sqrt

    return [cosine, sqrt(1 - cosine * cosine)] + [0.0] * 766


def _saved_beside(duplicate_context, monkeypatch, **memories):
    context, store, _record = duplicate_context(project_memory=False, **memories)
    monkeypatch.setattr(model_residency, 'make_embedder', lambda **_kw: SimpleNamespace(
        embed=lambda texts, **_kwargs: [[1.0] + [0.0] * 767 for _ in texts]))
    context.readiness.begin()
    assert context.readiness.wait(5).ready
    return saved(context, store, 'a new memory')[1]


def test_a_new_memory_lists_its_nearest_current_memories_above_the_floor(duplicate_context, monkeypatch):
    # Inserted farthest first, so the order shown comes from similarity.
    packet = _saved_beside(duplicate_context, monkeypatch, others=[
        ('a distant memory', _toward(0.35)), ('a related memory', _toward(0.7)), ('a close memory', _toward(0.9)),
    ])

    assert [item['content'] for item in packet['neighbors']] == ['a close memory', 'a related memory']
    assert not any(item.get('near_duplicate') for item in packet['neighbors'])


def test_memories_only_the_index_still_holds_leave_room_for_current_neighbors(duplicate_context, monkeypatch):
    packet = _saved_beside(duplicate_context, monkeypatch, unstored=[
        ('a forgotten memory', _toward(0.95)), ('a retired memory', _toward(0.92)),
    ], others=[('a close memory', _toward(0.9)), ('a related memory', _toward(0.7)), ('a near-topic memory', _toward(0.6))])

    assert [item['content'] for item in packet['neighbors']] == [
        'a close memory', 'a related memory', 'a near-topic memory']


def test_the_lookup_waits_out_the_query_encoder_warm_up(duplicate_context, monkeypatch):
    context, store, record = duplicate_context()
    started, release = threading.Event(), threading.Event()
    calls = []

    def embed(texts, **_kwargs):
        calls.append(tuple(texts))
        if texts == ['warmup']:
            started.set()
            assert release.wait(5)
        return [[1.0] + [0.0] * 767 for _ in texts]

    monkeypatch.setattr(model_residency, 'make_embedder', lambda **_kw: SimpleNamespace(embed=embed))
    context.readiness.begin()
    assert started.wait(5) and not context.is_warm()
    threading.Timer(0.2, release.set).start()

    _result, packet = saved(context, store, 'write during warm-up')

    assert listed(packet) == [record.id] and codes(packet) == []
    assert calls == [('warmup',), ('write during warm-up',)]


def test_a_warm_up_longer_than_the_allowance_runs_no_inference(duplicate_context, monkeypatch):
    from daecore.server.reads import write_reply

    context, store, _record = duplicate_context()
    started, release = threading.Event(), threading.Event()
    calls = []

    def embed(texts, **_kwargs):
        calls.append(tuple(texts))
        if texts == ['warmup']:
            started.set()
            assert release.wait(5)
        return [[1.0] + [0.0] * 767 for _ in texts]

    monkeypatch.setattr(model_residency, 'make_embedder', lambda **_kw: SimpleNamespace(embed=embed))
    monkeypatch.setattr(write_reply, 'RELATED_SECONDS', 0.2)
    context.readiness.begin()
    try:
        assert started.wait(5)
        result, packet = saved(context, store, 'write during a long warm-up')
        assert result.disposition.value == 'created'
        assert codes(packet) == ['related_memories_unavailable'] and calls == [('warmup',)]
    finally:
        release.set()
    assert context.readiness.wait(5).ready and context.is_warm()


def test_the_lookup_never_starts_warm_up(duplicate_context, monkeypatch):
    context, store, _record = duplicate_context()
    monkeypatch.setattr(model_residency, 'make_embedder', lambda **_kw: pytest.fail('the lookup loaded a model'))

    _result, packet = saved(context, store, 'saved before any warm-up')

    assert codes(packet) == ['related_memories_unavailable']
    assert not context.readiness.begun


def test_similarity_acquires_the_published_generation_without_loading_models(duplicate_context, monkeypatch):
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope
    from daecore.storage.index.generations import candidates, publication
    from tests._helpers.execution_profile import stamp_embedding_execution

    context, store, record = duplicate_context()
    calls = []

    def embed(texts, **_kwargs):
        calls.extend(texts)
        return [[1.0] + [0.0] * 767 for _ in texts]

    monkeypatch.setattr(model_residency, 'make_embedder', lambda **_kw: SimpleNamespace(embed=embed))
    context.readiness.begin()
    assert context.readiness.wait(5).ready
    assert listed(saved(context, store, 'first similar phrasing')[1]) == [record.id]

    # A new, empty memory lane must replace the old projection for this lookup,
    # even though no recall or preload has acquired it yet.
    path = candidates.begin_generation(context.config().index_path)
    create_index(path)
    with closing(connections.open_db(path)) as conn:
        stamp_embedding_execution(conn)
        conn.commit()
    with operation_scope('daecore.cli.refresh', initiator=Initiator.INTERNAL):
        publication.commit_generation(context.config().index_path, path)
    calls.clear()
    monkeypatch.setattr(model_residency, 'make_embedder',
                        lambda **_kw: pytest.fail('similarity loaded an embedder'))
    monkeypatch.setattr(context.index_rebuilds, 'start_first_build',
                        lambda: pytest.fail('similarity started a build'))
    result, packet = saved(context, store, 'second similar phrasing')
    assert result.disposition.value == 'created'
    assert 'neighbors' not in packet and codes(packet) == []
    assert calls == [], 'an empty memory lane needs no inference'


def test_another_write_completes_while_the_lookup_holds_its_snapshot(duplicate_context, monkeypatch):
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
            return other.remember('an independent write')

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
    _result, packet = saved(context, store, 'a similar phrasing beside another write')
    assert listed(packet) == [record.id] and codes(packet) == []


def test_related_memories_are_listed_while_only_the_reranker_is_cold(duplicate_context, monkeypatch):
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
        result, packet = saved(context, store, 'a different phrasing')
        assert result.disposition.value == 'created' and result.record.id != record.id
        assert listed(packet) == [record.id]
    finally:
        release.set()
    context.readiness.wait(5)


def test_a_failed_query_warm_up_ends_the_lookup_before_reranking_finishes(duplicate_context, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    context, store, _record = duplicate_context()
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
    context.readiness.begin()
    with ThreadPoolExecutor(1) as caller:
        try:
            assert entered.wait(5)
            for thread in threading.enumerate():
                if thread.name == 'daecore-embedder-warmup':
                    thread.join(timeout=2)
                    assert not thread.is_alive()
            assert not context.readiness.snapshot().terminal
            _result, packet = caller.submit(saved, context, store, 'after a failed warm-up').result(2)
            assert codes(packet) == ['related_memories_unavailable']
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
    for item in store.database.pending_projection():
        store.database.complete_projection(item.seq)
    drainer = OutboxDrainer(store.database, project=context._memory_projection.project,
                           remove=context._memory_projection.remove)
    return context, store, existing, model, calls, vector, drainer



def test_publication_can_finish_before_the_related_search_looks_up_neighbors(handoff_context):
    context, store, existing, _model, calls, _vector, drainer = handoff_context
    published = []

    def ready():
        published.append(drainer.drain_once())

    text = 'A committed memory before the related search is finished.'
    result, packet = saved(context, store, text, on_ready=ready)
    assert published == [1] and not store.database.pending_projection()
    assert listed(packet) == [existing.id] and codes(packet) == []
    assert calls == [((text,), 'passage')]
    with closing(connections.open_db_readonly(context.config().index_path, allow_wal=True)) as conn:
        assert conn.execute('SELECT 1 FROM chunks WHERE memory_id=?', (result.record.id,)).fetchone()


def test_the_lookup_hands_the_saved_text_vector_to_projection(handoff_context, monkeypatch):
    import numpy as np

    from daecore.memory import index_projection

    context, store, existing, _model, calls, vector, drainer = handoff_context
    content = '﻿Exact é bytes\r\nremain unchanged.'
    published = []
    project = index_projection.project_record

    def observed(conn, record, value, **options):
        published.append(np.asarray(value, dtype=np.float32).tobytes())
        return project(conn, record, value, **options)

    monkeypatch.setattr(index_projection, 'project_record', observed)
    result, packet = saved(context, store, content)
    assert listed(packet) == [existing.id] and codes(packet) == []
    assert store.get(result.record.id).content == content
    queued, = store.database.pending_projection(limit=1)
    assert queued.op == 'upsert' and queued.record_id == result.record.id
    assert published == []
    assert drainer.drain_once() == 1
    # One embedding per save: the lookup's, which projection takes.
    assert published == [vector.tobytes()]
    assert calls == [((content,), 'passage')]
    assert store.database.pending_projection(limit=1) == []
    assert context._embedding_handoff.snapshot()['entries'] == 0
    # A replay after lost acknowledgment consumes no hint twice.
    context._memory_projection.project(result.record)
    assert calls == [((content,), 'passage')] * 2
    assert published == [vector.tobytes()] * 2


@pytest.mark.parametrize('change', ['generation', 'contract', 'expired', 'no_identity', 'no_hint'])
def test_projection_recomputes_when_vector_handoff_cannot_be_validated(handoff_context, change):
    context, store, _existing, model, calls, _vector, drainer = handoff_context
    result, _packet = saved(context, store, 'exact handoff input')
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


def test_forget_after_the_lookup_cannot_publish_from_a_retained_vector(handoff_context, monkeypatch, forget_executor_authority):
    context, store, _existing, _model, calls, _vector, _drainer = handoff_context
    from daecore.memory import index_projection
    from daecore.memory.forget import execute_due_forgets, plan_forget, schedule_forget
    from daecore.memory.projection_outbox import ProjectionDeferred

    record = saved(context, store, 'forget before projection')[0].record
    cfg = context.config()
    request = schedule_forget(cfg, plan_forget(cfg, reference=record.id))
    assert execute_due_forgets(cfg, now=request.execute_after, store=store)
    assert store.get(record.id) is None
    monkeypatch.setattr(index_projection, 'project_record', lambda *_a: pytest.fail('forgotten hint published'))
    with pytest.raises(ProjectionDeferred, match='canonical memory changed'):
        context._memory_projection.upsert(record)
    assert len(calls) == 1 and context._embedding_handoff.snapshot()['entries'] == 0


@pytest.mark.parametrize('removal', ['retired', 'erased'])
def test_a_memory_removed_during_the_lookup_leaves_no_vector_behind(handoff_context, monkeypatch, removal,
                                                                    forget_executor_authority):
    from daecore.memory.correction import supersede_record
    from daecore.memory.correction_request import CorrectionRequest
    from daecore.memory.forget import execute_due_forgets, plan_forget, schedule_forget
    from daecore.memory.records.contracts import memory_id
    from tests._helpers.memory_revisions import reviewed_revisions

    context, store, _existing, model, calls, _vector, _drainer = handoff_context
    text = 'removed while its neighbors are looked up'
    embed = model.embed

    def removed_first(texts, **kwargs):
        if not calls:
            # The save has committed; it is removed, and projection's removal finds no
            # hand-over yet, before the lookup's embedding is ready to hand over.
            if removal == 'retired':
                supersede_record(store, memory_id(text), CorrectionRequest(
                    reason='Withdrawn at once.', expected_revisions=reviewed_revisions(store, memory_id(text))))
            else:
                cfg = context.config()
                request = schedule_forget(cfg, plan_forget(cfg, reference=memory_id(text)))
                assert execute_due_forgets(cfg, now=request.execute_after, store=store)
            context._embedding_handoff.discard_record(memory_id(text))
        return embed(texts, **kwargs)

    monkeypatch.setattr(model, 'embed', removed_first)
    saved(context, store, text, on_ready=lambda: pytest.fail('a withdrawn vector woke the worker'))

    assert len(calls) == 1 and not (store.get(memory_id(text)) or SimpleNamespace(is_current=False)).is_current
    assert context._embedding_handoff.snapshot()['entries'] == 0


def test_a_failed_neighbor_read_keeps_its_notice_and_the_valid_vector(handoff_context, monkeypatch):
    context, store, _existing, _model, calls, _vector, drainer = handoff_context
    monkeypatch.setattr(context._searcher, '_dense_retrieve', lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError('index busy')))
    _result, packet = saved(context, store, 'vector before optional lookup failure')
    assert codes(packet) == ['related_memories_unavailable']
    assert drainer.drain_once() == 1
    assert len(calls) == 1


def test_recovery_during_the_lookup_hands_over_no_vector_for_the_old_generation(handoff_context, monkeypatch):
    context, store, _existing, model, calls, _vector, drainer = handoff_context
    embed = model.embed

    def recovered(texts, **kwargs):
        result = embed(texts, **kwargs)
        model.execution_identity = ('qualified-session', 1)
        return result

    monkeypatch.setattr(model, 'embed', recovered)
    saved(context, store, 'recovered while probing', on_ready=lambda: pytest.fail('an obsolete vector woke the worker'))
    assert context._embedding_handoff.snapshot()['entries'] == 0
    assert drainer.drain_once() == 1
    assert len(calls) == 2


def test_failed_projection_retries_without_reusing_a_consumed_hint(handoff_context, monkeypatch):
    context, store, _existing, _model, calls, _vector, _drainer = handoff_context
    from daecore.memory import index_projection

    record = saved(context, store, 'retry projection')[0].record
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
    assert len(calls) == 1 and store.database.pending_projection()
    context._memory_projection.project(record)
    assert len(calls) == 2 and store.get(record.id).content == record.content


def test_an_ordinary_save_hands_its_vector_to_its_publication(handoff_context, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np

    from daecore.memory import index_projection
    from daecore.memory.projection_outbox import OutboxDrainer

    context, store, _existing, _model, calls, vector, _drainer = handoff_context
    published = []
    project = index_projection.project_record

    def observed(conn, record, value, **options):
        published.append(np.asarray(value, dtype=np.float32).tobytes())
        return project(conn, record, value, **options)

    monkeypatch.setattr(index_projection, 'project_record', observed)
    record = saved(context, store, 'ordinary asynchronous remember')[0].record
    assert [item.op for item in store.database.pending_projection()] == ['upsert']

    def drain_in_worker():
        with closing(store.database.projection_worker_database()) as worker:
            drainer = OutboxDrainer(worker, project=context._memory_projection.project,
                                   remove=context._memory_projection.remove)
            assert drainer._drain_if_pending() == 1

    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(drain_in_worker).result(timeout=5)
    assert published == [vector.tobytes()]
    assert calls == [((record.content,), 'passage')]
    assert store.database.pending_projection() == []


def test_the_lookup_takes_its_turn_on_a_busy_model_queue(duplicate_context, monkeypatch):
    """The lookup needs milliseconds of model time, so it waits its turn on the shared queue,
    within its own allowance, instead of giving up when the queue is busy."""
    from daecore.inference.execution import inference_wait_policy
    from daecore.retrieval.searcher import SemanticSearcher

    context, store, record = duplicate_context()
    monkeypatch.setattr(model_residency, 'make_embedder', lambda **_kw: SimpleNamespace(
        embed=lambda texts, **_kwargs: [[1.0] + [0.0] * 767 for _ in texts]))
    context.readiness.begin()
    assert context.readiness.wait(5).ready
    policies = []
    original = SemanticSearcher.probe_memory_neighbors

    def probe(self, *args, **kwargs):
        policies.append(inference_wait_policy())
        return original(self, *args, **kwargs)

    monkeypatch.setattr(SemanticSearcher, 'probe_memory_neighbors', probe)

    _result, packet = saved(context, store, 'a check that waits its turn')

    assert listed(packet) == [record.id] and policies == ['required']
