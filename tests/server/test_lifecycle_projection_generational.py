"""Canonical outbox work reaches the serving generation and survives absence."""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from daecore.inference.execution import MODEL_SCHEDULER, inference_request, inference_wait
from daecore.inference.model import registry
from daecore.inference.roles import embedding
from daecore.memory import index_projection
from daecore.server import lifecycle, model_residency
from daecore.storage.index import connections, pointer
from daecore.storage.index.generations import lease
from daecore.time_utils import utc_now
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.records import commit_test_records, make_record
from tests._helpers.serving_index import config_for_index, publish_index

pytestmark = pytest.mark.usefixtures('generation_publication_authority')


@pytest.fixture
def serving(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, 'register_embed_model', lambda *_a, **_kw: None)
    monkeypatch.setattr(model_residency, 'query_path_providers', lambda: ['CPUExecutionProvider'])
    monkeypatch.setattr(model_residency, 'make_embedder', lambda **_kw: SimpleNamespace(
        embed=lambda texts, **_kw: [[1.0] + [0.0] * 767 for _ in texts],
    ))
    with lifecycle.ServingContext(config_for_index(tmp_path / 'index.db')) as context:
        context.memory_store()  # Provision the one key before publishing an index.
        yield context


def persist(store, record):
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    with operation_scope('daecore.internal.canonical.store.mutation', initiator=Initiator.INTERNAL):
        commit_test_records(store.database, [record])


def wait_for_projection(store):
    deadline = time.monotonic() + 5
    while store.database.pending_projection() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert store.database.pending_projection() == []


def projected_ids(base):
    with closing(connections.open_db_readonly(base, allow_wal=True)) as conn:
        return {row[0] for row in conn.execute('SELECT memory_id FROM chunks WHERE memory_id IS NOT NULL')}


def test_shutdown_keeps_a_busy_projection_owned_and_can_finish_after_it_returns(serving, monkeypatch):
    base = serving.config().index_path
    publish_index(base)
    entered, release = threading.Event(), threading.Event()
    project = index_projection.project_record

    def blocked(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return project(*args, **kwargs)

    monkeypatch.setattr(index_projection, 'project_record', blocked)
    store = serving.memory_store()
    record = make_record('projection still owns this write during shutdown')
    persist(store, record)
    serving.notify_projection()
    try:
        assert entered.wait(5)
        with pytest.raises(ExceptionGroup, match='shutdown is incomplete') as caught:
            serving.close(timeout=0)
        assert any(isinstance(exc, TimeoutError) for exc in caught.value.exceptions)
        assert store.get(record.id) is not None
        assert store.database.pending_projection()
    finally:
        release.set()
        serving.close(timeout=5)
    assert projected_ids(base) == {record.id}


def test_live_projection_adds_and_retires_records_in_the_serving_generation(serving):
    base = serving.config().index_path
    published = publish_index(base)
    assert not base.exists() and published.exists()
    store = serving.memory_store()
    record = make_record('projection survives a generation pointer')
    persist(store, record)
    assert serving.notify_projection()
    wait_for_projection(store)
    assert projected_ids(base) == {record.id}
    # A retirement arrives with the decision that closes it, as every correction writes it.
    from daecore.memory.correction import supersede_record
    from daecore.memory.correction_request import CorrectionRequest
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    with operation_scope('daecore.internal.canonical.store.mutation', initiator=Initiator.INTERNAL):
        supersede_record(store, record.id, CorrectionRequest(
            reason='The projection test retires it.', now=utc_now(),
            expected_revisions=reviewed_revisions(store, record.id)))
    assert serving.notify_projection()
    wait_for_projection(store)
    assert projected_ids(base) == set()
    assert store.get(record.id) is not None, 'retirement must retain canonical history'


def test_live_note_refresh_reaches_the_serving_generation_without_body_publication(serving, monkeypatch):
    from daecore.memory.annotation_writes import annotate_record
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope
    from tests._helpers.memory_links import current_memory_links

    base = serving.config().index_path
    publish_index(base)
    store = serving.memory_store()
    record = make_record('Use the current operations guide.')
    persist(store, record)
    serving.notify_projection()
    wait_for_projection(store)
    full_publications = []
    project = index_projection.project_record

    def counted(*args, **kwargs):
        full_publications.append(args[1].id)
        return project(*args, **kwargs)

    monkeypatch.setattr(index_projection, 'project_record', counted)
    with operation_scope('daecore.internal.canonical.store.mutation', initiator=Initiator.INTERNAL):
        annotate_record(store, record.id, content='See [the guide](docs/guide.md).',
            expected_revisions=reviewed_revisions(store, record.id),
        )
    serving.notify_projection()
    wait_for_projection(store)
    current = store.get(record.id)
    (note,) = current.metadata['annotations']
    with closing(connections.open_db_readonly(base, allow_wal=True)) as conn:
        assert [link.target for link in current_memory_links(conn, current)[note['note_id']]] == ['docs/guide.md']
    assert full_publications == []


def test_projection_commits_before_releasing_the_generation_lease(serving, monkeypatch):
    base = serving.config().index_path
    publish_index(base)
    record = make_record('one leased projection')
    original_lease, original_project = lease.generation_lease, index_projection.project_record
    local = threading.local()
    verified = threading.Event()

    @contextmanager
    def observed_lease(path):
        with original_lease(path):
            local.leased = True
            local.projected = False
            try:
                yield
                if local.projected:
                    assert projected_ids(base) == {record.id}, 'lease ended before SQL commit'
                    verified.set()
            finally:
                local.leased = False

    def project(*args, **kwargs):
        assert getattr(local, 'leased', False), 'projection wrote outside publication lease'
        original_project(*args, **kwargs)
        local.projected = True

    monkeypatch.setattr(lease, 'generation_lease', observed_lease)
    monkeypatch.setattr(index_projection, 'project_record', project)
    store = serving.memory_store()
    persist(store, record)
    serving.notify_projection()
    assert verified.wait(5)
    wait_for_projection(store)


def test_absent_index_keeps_the_obligation_until_a_valid_generation_exists(serving, monkeypatch):
    from daecore.daemon import quiescence

    base = serving.config().index_path
    completed_attempt = threading.Event()
    original = quiescence.background_mutation_unit

    @contextmanager
    def observe_attempt(label):
        with original(label) as admitted:
            yield admitted
        if label == 'projection-outbox':
            completed_attempt.set()

    monkeypatch.setattr(quiescence, 'background_mutation_unit', observe_attempt)
    store = serving.memory_store()
    record = make_record('pending while the first index is absent')
    persist(store, record)
    serving.notify_projection()
    assert completed_attempt.wait(5)
    pending = store.database.pending_projection()
    assert len(pending) == 1 and pending[0].record_id == record.id
    assert pending[0].attempts == 0
    assert not pointer.index_exists(base)
    publish_index(base)
    serving.notify_projection()
    wait_for_projection(store)
    assert projected_ids(base) == {record.id}


def test_queued_projection_cannot_hide_an_uncached_query_from_interactive_admission(serving, monkeypatch):
    encoders = []
    order = []

    class Encoder:
        def __init__(self, spec, **_kwargs):
            self.model = self
            self.providers = list(_kwargs['providers'])
            self.closed = 0
            encoders.append(self)

        def get_providers(self):
            return self.providers

        def tokenize(self, texts, *, input_role):
            return [SimpleNamespace(attention_mask=[1] * len(text), role=input_role) for text in texts]

        def device_memory(self):
            return None

        def embed(self, rows, _longest):
            with MODEL_SCHEDULER.hold(provider='CPUExecutionProvider'):
                order.append(rows[0].role)
                return [np.asarray([1.0] + [0.0] * 767, dtype=np.float32) for _ in rows]

        def close(self):
            self.closed += 1

    monkeypatch.setattr(embedding, '_RoleEncoder', Encoder)
    monkeypatch.setattr(model_residency, 'make_embedder', lambda *, providers, model_id, **kwargs:
        embedding.create_embedder(model_id, providers=providers, threads=1,
                                  specific_model_path=str(serving.config().index_path.parent / 'model-fixture'), **kwargs))
    query_model = serving._get_model()
    serving.embed('warm the query model')
    order.clear()
    base = serving.config().index_path
    publish_index(base)
    store = serving.memory_store()
    record = make_record('a recovered projection with no vector handoff')

    def wait_for_waiters(count):
        deadline = time.monotonic() + 2
        while len(MODEL_SCHEDULER.snapshot()['waiting']) < count:
            assert time.monotonic() < deadline, 'foreground query never reached interactive admission'
            time.sleep(.001)

    def foreground():
        with inference_request(deadline=time.perf_counter() + 5), inference_wait('required'):
            return serving.embed('an uncached foreground query')

    with ThreadPoolExecutor(max_workers=1) as pool:
        with MODEL_SCHEDULER.hold():
            persist(store, record)
            serving.notify_projection()
            wait_for_waiters(1)
            result = pool.submit(foreground)
            wait_for_waiters(2)
        assert result.result(timeout=5)
    wait_for_projection(store)
    assert order == ['query', 'passage']
    projection_model = serving._get_model(projection=True)
    assert projection_model is not query_model
    assert projection_model.execution_identity == query_model.execution_identity
    assert len(encoders) == 1
    assert projected_ids(base) == {record.id}
    serving.close(timeout=5)
    assert encoders[0].closed == 1
