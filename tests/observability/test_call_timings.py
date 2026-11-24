"""Call timing accounting survives nested waits, failure and worker handoff."""
from concurrent.futures import ThreadPoolExecutor

import pytest

from daecore import stage_timings as timings


def test_nested_waits_are_exclusive_and_open_spans_are_clipped(monkeypatch):
    clock = [0.]
    monkeypatch.setattr(timings.time, 'perf_counter', lambda: clock[0])
    call = timings.CallTimings(0.)
    with timings.bind_timings(call), timings.stage('query_embedding'):
        clock[0] = 1.
        with timings.stage('model_queue_wait'):
            clock[0] = 3.
            snapshot = call.snapshot(2.)
            assert snapshot['model_queue_wait_ms'] == 1000.
            assert snapshot['query_embedding_ms'] == 1000.
        clock[0] = 4.
    clock[0] = 5.
    snapshot = call.snapshot(5.)
    assert snapshot['model_queue_wait_ms'] == 2000.
    assert snapshot['query_embedding_ms'] == 2000.
    assert snapshot['other_ms'] == 1000.
    assert sum(snapshot.values()) == 5000.


def test_worker_reported_wait_is_removed_from_its_enclosing_stage(monkeypatch):
    clock = [0.]
    monkeypatch.setattr(timings.time, 'perf_counter', lambda: clock[0])
    call = timings.CallTimings(0.)
    with timings.bind_timings(call), timings.stage('reranking'):
        clock[0] = 5.
        call.add_elapsed('model_queue_wait', 2.)
    snapshot = call.snapshot(5.)
    assert snapshot['reranking_ms'] == 3000.
    assert snapshot['model_queue_wait_ms'] == 2000.


def test_collectors_do_not_leak_across_reused_threads_or_after_failure():
    def work(call):
        assert timings.current_timings() is None
        with pytest.raises(ValueError, match='body failed'), timings.bind_timings(call), timings.stage('search'):
            raise ValueError('body failed')
        assert timings.current_timings() is None

    with ThreadPoolExecutor(max_workers=1) as executor:
        calls = [timings.CallTimings(timings.time.perf_counter()) for _ in range(2)]
        for call in calls:
            executor.submit(work, call).result()
            snapshot = call.snapshot(timings.time.perf_counter())
            assert snapshot['search_ms'] > 0
            assert snapshot['query_embedding_ms'] == 0


def test_unregistered_stage_cannot_store_content():
    call = timings.CallTimings(0.)
    with timings.bind_timings(call), pytest.raises(ValueError, match='unknown timing stage'):
        with timings.stage('a query or path'):
            pass


def test_a_file_update_measures_its_own_stages_and_lets_query_stages_pass(monkeypatch):
    """Shared code names its stage once: an update must not fail on, or count, a stage of a tool call."""
    clock = [0.]
    monkeypatch.setattr(timings.time, 'perf_counter', lambda: clock[0])
    update = timings.CallTimings(0., timings.FILE_UPDATE_STAGES)
    with timings.bind_timings(update):
        with timings.stage('structure'):
            clock[0] = 2.
            with timings.stage('read'):
                clock[0] = 3.
        with timings.stage('query_embedding'):
            clock[0] = 7.
        with pytest.raises(ValueError, match='unknown timing stage'), timings.stage('a query or path'):
            pass
    snapshot = update.snapshot(7.)
    assert set(snapshot) == {name + '_ms' for name in timings.FILE_UPDATE_STAGES}
    assert (snapshot['structure_ms'], snapshot['read_ms'], snapshot['other_ms']) == (2000., 1000., 4000.)
    call = timings.CallTimings(0.)
    with timings.bind_timings(call), timings.stage('packing'):
        clock[0] = 9.
    assert call.snapshot(9.) == {**dict.fromkeys((name + '_ms' for name in timings.STAGES), 0.), 'other_ms': 9000.}
