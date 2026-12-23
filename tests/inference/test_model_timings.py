"""Native hold observations separate background execution from foreground waits."""
import time

import pytest

from daecore.inference.execution import ModelScheduler, inference_request
from daecore.inference.sessions import model_worker as worker
from daecore.inference.sessions import worker_process
from daecore.observability import rolling
from daecore.stage_timings import CallTimings, bind_timings, stage


def test_background_holds_include_failed_work_but_not_interactive_work(monkeypatch):
    monkeypatch.setattr(rolling, 'BACKGROUND_MODEL_HOLDS', rolling.RollingWindow())
    gate = ModelScheduler()
    with gate.hold(provider='CPUExecutionProvider'):
        time.sleep(.002)
    with pytest.raises(ValueError), gate.hold(provider='CPUExecutionProvider'):
        raise ValueError('provider failed')
    with inference_request(deadline=time.perf_counter() + 5), gate.hold(provider='CPUExecutionProvider'):
        pass
    summary = rolling.health_windows()['background_model_holds']
    assert summary['count'] == 2
    assert summary['by_outcome'] == {'completed': 1, 'error': 1}
    assert summary['by_execution']['CPUExecutionProvider']['inference']['max_ms'] >= 1


def test_native_execution_is_not_charged_as_model_queue_wait():
    gate = ModelScheduler()
    call = CallTimings(time.perf_counter())
    with bind_timings(call), stage('query_embedding'), inference_request(deadline=time.perf_counter() + 5):
        with gate.hold(provider='CPUExecutionProvider'):
            time.sleep(.02)
    ended = time.perf_counter()
    observation = call.snapshot(ended)
    assert observation['query_embedding_ms'] >= 15
    assert sum(observation.values()) == pytest.approx((ended - call.started) * 1000)


def _typed_error_after_ready(connection):
    def refuse(*args, **kwargs):
        raise worker.AcceleratorError('gpu_capacity_unknown', operation='batch admission')

    worker_process.handle_request = refuse
    worker_process.serve(connection)


def test_worker_error_keeps_empty_detail_and_original_operation(monkeypatch):
    from daecore.observability import rolling

    monkeypatch.setattr(rolling, 'BACKGROUND_MODEL_HOLDS', rolling.RollingWindow())
    client = worker._WorkerClient(worker_main=_typed_error_after_ready)
    try:
        with pytest.raises(worker.AcceleratorError) as caught:
            client.request('run_session', {}, timeout_sec=2., start=True)
        assert caught.value.code == 'gpu_capacity_unknown'
        assert caught.value.detail == '' and caught.value.operation == 'batch admission'
        assert 'worker operation failed' not in str(caught.value)
        (entry,) = rolling.BACKGROUND_MODEL_HOLDS.entries()
        assert entry['operation'] == 'run_session' and entry['outcome'] == 'error'
        assert entry['duration_ms'] >= 0
    finally:
        client.shutdown()
