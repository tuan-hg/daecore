"""Serving lifetime behavior through the same operations used by boot and tools."""
from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from daecore.config import Config
from daecore.server import lifecycle, model_residency
from daecore.server.lifecycle import ServingContext
from daecore.server.work import ServingClosed


def _config(tmp_path):
    return Config(
        tmp_path, None, tmp_path / 'index.db', 'test/embedder', 'test/reranker', (),
        memory_root=tmp_path / '.daecore' / 'memory',
    )


class _Model:
    def embed(self, texts, **_kwargs):
        return [[1.0, 0.0, 0.0] for _text in texts]


def test_construction_and_queryless_observation_create_nothing(tmp_path, monkeypatch):
    from daecore import paths
    from daecore.server import model_residency

    monkeypatch.setattr(model_residency, 'make_embedder', lambda **_kw: pytest.fail('model construction'))
    home = paths.home()
    with ServingContext(_config(tmp_path)) as serving:
        assert not serving.snapshot().embedder_resident
        assert not serving.is_warm()
        assert serving.searcher(allow_build=False) is None
        assert serving.memory_store(prepare=False) is None
        with serving.inspection_store() as store:
            assert store is None
    assert not (tmp_path / 'index.db').exists()
    assert not home.exists()
    assert not (tmp_path / '.daecore').exists()


def test_snapshot_preparation_drains_work_while_shutdown_also_joins_supervisors(tmp_path):
    finite, supervisor = threading.Event(), threading.Event()
    with ServingContext(_config(tmp_path)) as serving:
        serving.run_background('finite-prepare', lambda: finite.wait(5))
        serving.run_background('periodic-supervisor', lambda: supervisor.wait(5), supervisor=True)
        try:
            with pytest.raises(TimeoutError, match='finite-prepare'):
                serving.prepare_frozen_reads(timeout=.02)
            finite.set()
            serving.prepare_frozen_reads(timeout=1)
            assert serving._work.running('periodic-supervisor')
            with pytest.raises(ExceptionGroup, match='shutdown is incomplete'):
                serving.close(timeout=.02)
            assert serving._work.running('periodic-supervisor')
        finally:
            finite.set()
            supervisor.set()
        serving.close(timeout=1)


def test_concurrent_embedding_constructs_one_model(tmp_path, monkeypatch):
    import numpy as np

    from daecore.inference.model import registry
    from daecore.server import model_residency

    entered, release = threading.Event(), threading.Event()
    constructions = []
    registered_twice = threading.Event()
    registrations = 0

    def register(*_args, **_kwargs):
        nonlocal registrations
        registrations += 1
        if registrations == 2:
            registered_twice.set()

    def construct(**kwargs):
        constructions.append(kwargs)
        entered.set()
        assert release.wait(5)
        return _Model()

    monkeypatch.setattr(registry, 'register_embed_model', register)
    monkeypatch.setattr(model_residency, 'make_embedder', construct)
    monkeypatch.setattr(model_residency, 'query_path_providers', lambda: ['CPUExecutionProvider'])
    with ServingContext(_config(tmp_path)) as serving, ThreadPoolExecutor(2) as pool:
        def query():
            with serving.request():
                return serving.embed('shared query')

        first = pool.submit(query)
        try:
            assert entered.wait(5)
            second = pool.submit(query)
            assert registered_twice.wait(5), 'the second query never reached construction'
        finally:
            release.set()
        first_pairs, second_pairs = first.result(5), second.result(5)
        assert [pair[0] for pair in first_pairs] == [pair[0] for pair in second_pairs]
        for first_pair, second_pair in zip(first_pairs, second_pairs, strict=True):
            np.testing.assert_array_equal(first_pair[1], second_pair[1])
        assert len(constructions) == 1


def test_failed_construction_can_retry_without_replacing_the_lifetime(tmp_path, monkeypatch):
    from daecore.inference.model import registry
    from daecore.server import model_residency

    attempts = 0

    def construct(**_kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError('model open interrupted')
        return _Model()

    monkeypatch.setattr(registry, 'register_embed_model', lambda *_a, **_kw: None)
    monkeypatch.setattr(model_residency, 'make_embedder', construct)
    monkeypatch.setattr(model_residency, 'query_path_providers', lambda: ['CPUExecutionProvider'])
    with ServingContext(_config(tmp_path)) as serving:
        with pytest.raises(RuntimeError, match='interrupted'):
            serving.embed('retry query')
        assert serving.embed('retry query')
        assert attempts == 2


@pytest.mark.parametrize('failure', [OSError, ValueError, TimeoutError])
def test_registration_failure_cannot_fall_through_to_model_construction(tmp_path, monkeypatch, failure):
    from daecore.inference.model import registry

    error = failure('model preparation failed')
    attempts, constructions = [], []

    def register(*_args, **_kwargs):
        attempts.append(True)
        if len(attempts) == 1:
            raise error

    def construct(**_kwargs):
        constructions.append(True)
        return _Model()

    monkeypatch.setattr(registry, 'register_embed_model', register)
    monkeypatch.setattr(model_residency, 'make_embedder', construct)
    monkeypatch.setattr(model_residency, 'query_path_providers', lambda: ['CPUExecutionProvider'])
    with ServingContext(_config(tmp_path)) as serving:
        with pytest.raises(failure) as caught:
            serving.embed('preparation failure')
        assert caught.value is error
        assert not constructions
        assert not serving.snapshot().embedder_resident
        assert serving.embed('preparation repaired')
        assert len(attempts) == 2
        assert len(constructions) == 1


def test_shutdown_refuses_new_requests_but_retains_an_active_worker(tmp_path):
    serving = ServingContext(_config(tmp_path))
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()

    def work():
        with serving.request():
            entered.set()
            assert release.wait(5)
            assert serving.config().index_path == tmp_path / 'index.db'
        finished.set()

    serving.run_background('serving-request-test', work)
    try:
        assert entered.wait(5)
        with pytest.raises(ExceptionGroup, match='shutdown is incomplete'):
            serving.close(timeout=0)
        with pytest.raises(ServingClosed):
            with serving.request():
                pytest.fail('a stopped lifetime admitted a new request')
        assert not finished.is_set()
    finally:
        release.set()
        serving.close(timeout=5)
    assert finished.is_set()
    with pytest.raises(ServingClosed):
        serving.config()


def test_shutdown_retires_reranking_only_after_the_admitted_call_finishes(tmp_path, monkeypatch):
    from tests._helpers.reranking import RerankerSession, serving_reranker
    from tests._helpers.serving_index import config_for_index, create_index

    path = tmp_path / 'index.db'
    create_index(path)
    session = RerankerSession()
    serving_reranker(monkeypatch, session)
    serving = ServingContext(config_for_index(path))
    lifetime = serving.searcher(allow_build=False).reranker
    lifetime.prepare()
    entered, release = threading.Event(), threading.Event()

    def work():
        with serving.request(), lifetime.session() as (borrowed, _):
            entered.set()
            assert release.wait(5)
            assert borrowed is session and lifetime.succeeded(borrowed)

    serving.run_background('reranker-shutdown-test', work)
    try:
        assert entered.wait(5)
        with pytest.raises(ExceptionGroup, match='shutdown is incomplete'):
            serving.close(timeout=0)
        assert lifetime.succeeded(session), 'incomplete shutdown still owns the session'
    finally:
        release.set()
        serving.close(timeout=5)
    assert lifetime.succeeded(session) is False
    with pytest.raises(RuntimeError, match='closed'):
        lifetime.prepare()


def test_failed_thread_start_does_not_leave_a_phantom_worker(tmp_path, monkeypatch):
    real_start = threading.Thread.start
    attempts = 0

    def start(thread):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError('thread capacity')
        real_start(thread)

    monkeypatch.setattr(threading.Thread, 'start', start)
    finished = threading.Event()
    with ServingContext(_config(tmp_path)) as serving:
        with pytest.raises(RuntimeError, match='capacity'):
            serving.run_background('failed-start-test', finished.set)
        serving.run_background('successful-start-test', finished.set)
        assert finished.wait(5)


def test_a_worker_started_before_a_start_error_remains_owned(tmp_path, monkeypatch):
    real_start = threading.Thread.start
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    started = []
    config = _config(tmp_path)
    serving = ServingContext(config)

    def start(thread):
        real_start(thread)
        started.append(thread)
        assert entered.wait(5)
        raise RuntimeError('start returned an error after launch')

    def work():
        entered.set()
        assert release.wait(5)
        assert serving.config() is config
        finished.set()

    monkeypatch.setattr(threading.Thread, 'start', start)
    try:
        with pytest.raises(RuntimeError, match='after launch'):
            serving.run_background('partially-started-test', work)
        with pytest.raises(ExceptionGroup, match='shutdown is incomplete'):
            serving.close(timeout=0)
    finally:
        release.set()
        for thread in started:
            thread.join(5)
        serving.close(timeout=5)
    assert finished.is_set()


def test_published_config_ignores_construction_lock_but_refuses_after_close(tmp_path):
    config = _config(tmp_path)
    with ServingContext(config) as serving, ThreadPoolExecutor(max_workers=1) as worker:
        with serving._singleton_lock:
            result = worker.submit(serving.config)
            assert result.result(timeout=1.0) is config
    with pytest.raises(ServingClosed):
        serving.config()


def test_concurrent_config_construction_publishes_one_result(monkeypatch, tmp_path):
    from daecore import config

    value = _config(tmp_path)
    entered, release, second_waiting = threading.Event(), threading.Event(), threading.Event()
    loads = []

    def load():
        loads.append(True)
        entered.set()
        assert release.wait(5.0)
        return value

    class ObservedLock:
        def __init__(self):
            self.lock = threading.RLock()

        def __enter__(self):
            if not self.lock.acquire(blocking=False):
                second_waiting.set()
                assert self.lock.acquire(timeout=5.0)
            return self

        def __exit__(self, *_exc):
            self.lock.release()

    monkeypatch.setattr(config, 'load_daemon_config', load)
    with ServingContext() as serving, ThreadPoolExecutor(max_workers=2) as workers:
        monkeypatch.setattr(serving, '_singleton_lock', ObservedLock())
        first = workers.submit(serving.config)
        try:
            assert entered.wait(2.0)
            second = workers.submit(serving.config)
            assert second_waiting.wait(2.0), 'second reader did not reach construction'
        finally:
            release.set()
        assert first.result(timeout=2.0) is value
        assert second.result(timeout=2.0) is value
        assert loads == [True]


def test_health_observation_does_not_wait_for_config_construction(monkeypatch, tmp_path):
    from daecore import config

    entered, release, observed = threading.Event(), threading.Event(), threading.Event()

    def load():
        entered.set()
        assert release.wait(5)
        return _config(tmp_path)

    monkeypatch.setattr(config, 'load_daemon_config', load)
    with ServingContext() as serving:
        serving.run_background('blocked-config-test', serving.config)
        try:
            assert entered.wait(5)
            serving.run_background('health-observation-test', lambda: (serving.snapshot(), serving.is_warm(), observed.set()))
            assert observed.wait(1), 'health waited on the construction lock'
        finally:
            release.set()


def test_unprepared_readiness_does_not_start_model_or_index_work(monkeypatch):
    from daecore.inference import profile as execution_profile
    from daecore.server.readiness import PHASE_READY, POSTURE_MODEL_FREE

    monkeypatch.setattr(execution_profile, 'active_profile', lambda *_a, **_k: execution_profile.ActiveProfile(execution_profile.FLOOR_PROFILE, 'unconfigured', None, None))
    monkeypatch.setattr(threading.Thread, 'start', lambda _t: pytest.fail('unprepared boot started model work'))
    with ServingContext() as serving:
        serving.readiness.begin()
        snap = serving.readiness.snapshot()
        assert snap.phase == PHASE_READY
        assert snap.posture == POSTURE_MODEL_FREE
        assert serving.snapshot().index_path is None
        assert not serving.snapshot().embedder_resident


def test_failed_resource_close_keeps_the_handle_for_an_explicit_retry(tmp_path, monkeypatch):
    from daecore.memory import store

    closes = 0

    class Store:
        database = SimpleNamespace(checked=True)

        def abandon_check(self):
            pass

        def close(self):
            nonlocal closes
            closes += 1
            if closes == 1:
                raise OSError('connection close interrupted')

        def record_planned_stop(self):
            stops.append(closes)

    stops = []
    monkeypatch.setattr(store, 'MemoryStore', lambda *_a, **_kw: Store())
    serving = ServingContext(_config(tmp_path))
    serving.memory_store(prepare=False)
    with pytest.raises(ExceptionGroup, match='could not all close'):
        serving.close()
    assert stops == []
    serving.close()
    assert closes == 2 and stops == [2]  # Nothing is said about the store until it has closed.


def test_health_observation_does_not_initialize_a_store(tmp_path, monkeypatch):
    from daecore import paths
    from daecore.server.tools.admin import health
    from tests._server_test_helpers import text_of

    home = paths.home()
    serving = lifecycle.get_context()
    monkeypatch.setattr(serving, 'config', lambda: _config(tmp_path))
    packet = json.loads(text_of(health()))
    assert packet['readiness']['memory'] == 'unavailable'
    assert any('not been initialized' in notice.get('reason', '') for notice in packet['notices'])
    assert not (home / 'meta.enc').exists()
    assert not (home / 'projects').exists()
    assert not (tmp_path / '.daecore').exists()


@pytest.mark.parametrize('installed', [False, True])
def test_preparing_memory_starts_only_an_installed_labeler_and_shutdown_stops_it(tmp_path, monkeypatch, installed):
    from daecore.memory.projection_outbox import OutboxDrainer
    from tests._helpers.classification import FakeClassifier, use_classifier

    # Stage only a deterministic classifier; neither branch loads a model.
    use_classifier(monkeypatch, FakeClassifier() if installed else None)
    monkeypatch.setattr(OutboxDrainer, 'start', lambda _self: None)
    serving = ServingContext(_config(tmp_path))
    try:
        serving.memory_store(prepare=True)
        labelers = [thread for thread in threading.enumerate() if thread.name == 'daecore-facet-labeler']
        assert len(labelers) == int(installed)
        assert all(thread.is_alive() for thread in labelers)
        serving.memory_store(prepare=True)
        assert [thread for thread in threading.enumerate() if thread.name == 'daecore-facet-labeler'] == labelers
    finally:
        serving.close()
    assert all(not thread.is_alive() for thread in labelers)
