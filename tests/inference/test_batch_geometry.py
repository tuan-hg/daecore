"""Batch geometry consumes capacity; native probes preserve adapter identity."""
import os
import time

import pytest

from daecore.inference import device_memory
from daecore.inference.batch_geometry import (
    FAILED_TRIAL_BACKOFF_CAP_SECONDS,
    FAILED_TRIAL_BACKOFF_SECONDS,
    REGROWTH_INTERVAL_SECONDS,
    REGROWTH_SUCCESSES,
    RealizationGeometry,
    SessionGeometry,
    padded_length,
)
from daecore.inference.device_memory import DeviceMemory
from daecore.inference.execution import (
    ModelScheduler,
    current_batch_hold,
    inference_batch,
    inference_request,
    record_background_hold,
)
from daecore.inference.failures import AcceleratorError, is_capacity_refusal
from daecore.inference.sessions import model_worker as worker
from daecore.inference.sessions import worker_process
from tests._helpers.memory_capacity import capacity

MIB = 1024 * 1024
GEOMETRY = RealizationGeometry(768, 4, 8, 284_000, 45.)
WIDE = RealizationGeometry(768, 8, 32, 284_000, 45.)


def _reading(*, total_mib=8192, device_used_mib=None, process_budget_mib=None, process_used_mib=None,
             sources=('test',), provider='CUDAExecutionProvider'):
    def mb(value): return None if value is None else value * MIB
    return DeviceMemory(provider, 'test adapter', mb(total_mib), mb(device_used_mib),
                        mb(process_budget_mib), mb(process_used_mib), sources)


def test_unknown_capacity_plans_one_row_without_forgetting_learned_limits():
    plan = SessionGeometry(GEOMETRY, None)
    assert plan.rows_for(768) == plan.rows_for(128) == 1
    assert plan.memory_limit_bytes() is None
    plan.observe_budget(capacity())
    plan.note_overflow(8, 768)
    assert plan.rows_for(768) == 4
    assert not plan.observe_budget(capacity(None))
    assert plan.rows_for(768) == 4
    plan.require_capacity(1, 768, capacity(None))
    with pytest.raises(AcceleratorError) as caught:
        plan.require_capacity(2, 768, capacity(None))
    assert caught.value.code == 'gpu_capacity_unknown'
    assert not is_capacity_refusal(caught.value)


def test_rebuilt_session_forgets_readings_and_warm_shapes_but_keeps_learning():
    plan = SessionGeometry(GEOMETRY, capacity())
    plan.note_overflow(8, 768)
    assert not plan.observe_completed(4, 768, 5.)
    # A warm batch that ran like paging lowers its bucket again.
    assert plan.observe_completed(4, 768, 5.)
    plan.session_started()
    assert plan.capacity_bytes is None and plan.rows_for(768) == 1
    assert not plan.observe_completed(4, 768, 5.)
    plan.observe_budget(capacity())
    assert plan.rows_for(768) == 2


def test_duplicate_or_older_observation_never_inflates_capacity():
    first = capacity(1000, at=20)
    plan = SessionGeometry(GEOMETRY, first)
    assert not plan.observe_budget(first)
    assert not plan.observe_budget(capacity(2000, at=19))
    assert plan.capacity_bytes == 1000


def test_final_admission_checks_current_capacity_not_cached_planning():
    plan = SessionGeometry(GEOMETRY, capacity())
    assert plan.rows_for(768) == 8
    with pytest.raises(AcceleratorError) as caught:
        plan.require_capacity(8, 768, capacity(1))
    assert caught.value.code == 'gpu_memory_insufficient'
    assert plan.rows_for(768) == 8  # a transient refusal does not invent a measured allocation


def test_capacity_limits_rows_and_no_separate_geometry_reserve_is_charged():
    row = GEOMETRY.batch_bytes(1, 768)
    plan = SessionGeometry(GEOMETRY, capacity(2 * row, resident=12345))
    assert plan.capacity_bytes == 2 * row and plan.rows_for(768) == 2
    assert plan.memory_limit_bytes() == 12345 + 2 * row
    assert plan.snapshot()['memory_limit_bytes'] == plan.memory_limit_bytes()
    plan.observe_budget(capacity(row - 1, resident=12345))
    assert plan.rows_for(768) == 1
    assert plan.memory_limit_bytes() == 12345 + row


def test_capacity_move_replans_but_small_jitter_keeps_compiled_shapes():
    plan = SessionGeometry(WIDE, capacity(4000 * MIB))
    rows = plan.rows_for(768)
    assert not plan.observe_budget(capacity(3900 * MIB))
    assert plan.rows_for(768) == rows
    assert plan.observe_budget(capacity(2000 * MIB))
    assert plan.rows_for(768) < rows


def test_allocation_refusal_halves_only_the_affected_length_bucket():
    plan = SessionGeometry(WIDE, capacity())
    rows = plan.rows_for(768)
    assert plan.note_overflow(rows, 768) == rows // 2
    assert plan.rows_for(768) == rows // 2
    assert plan.rows_for(256) == WIDE.max_rows
    assert plan.note_overflow(1, 768) is None and plan.overflow_events == 2


def test_shape_warmup_and_scheduler_jitter_are_not_paging():
    plan = SessionGeometry(GEOMETRY, capacity())
    assert not plan.observe_completed(8, 768, 8 * .045 * 8)
    assert plan.observe_completed(8, 768, 8 * .045 * 8)
    assert not plan.observe_completed(8, 768, 8 * .045 * 2)
    assert not plan.observe_completed(8, 32, .3)
    assert not plan.observe_completed(8, 32, .09)
    assert plan.observe_completed(8, 32, .3)
    assert not plan.observe_completed(1, 768, 10.)
    assert not plan.observe_completed(1, 768, 10.)


def test_token_lengths_round_up_to_the_padding_multiple():
    assert [padded_length(n) for n in (1, 32, 33, 768)] == [32, 32, 64, 768]


@pytest.mark.parametrize('message', ['Not enough memory resources are available to complete this operation.',
    '[ONNXRuntimeError] : 1 : FAIL : CUDA out of memory', 'Failed to allocate memory for requested buffer of size 1073741824',
    'BFCArena::AllocateRawInternal Available memory of 8397312 is smaller than requested bytes of 9103872'])
def test_allocation_failures_are_recognized(message):
    assert is_capacity_refusal(RuntimeError(message))
    assert not is_capacity_refusal(RuntimeError('input_ids has invalid dimensions'))


@pytest.mark.parametrize('bad', [dict(max_tokens=0), dict(floor_rows=0), dict(max_rows=2),
                                  dict(bytes_per_row_token=0), dict(reference_ms_per_row=0)])
def test_geometry_refuses_impossible_envelopes(bad):
    fields = dict(max_tokens=768, floor_rows=4, max_rows=8, bytes_per_row_token=1, reference_ms_per_row=1.)
    fields.update(bad)
    with pytest.raises(ValueError):
        RealizationGeometry(**fields)


class TestDeviceMemoryProbe:
    @pytest.mark.parametrize('status, kind', [(2, 'capacity'), (700, 'context_fatal'), (999, 'retryable')])
    def test_loaded_cuda_api_errors_are_not_absent_telemetry(self, monkeypatch, status, kind):
        from types import SimpleNamespace
        from unittest.mock import Mock

        library = SimpleNamespace(cudaMemGetInfo=Mock(return_value=status))
        monkeypatch.setattr(device_memory.ctypes, 'CDLL', lambda _name: library)
        monkeypatch.setattr(device_memory, '_dxgi_reading', lambda _provider: None)
        with pytest.raises(AcceleratorError) as caught:
            device_memory.device_memory('CUDAExecutionProvider', max_age_seconds=0)
        assert caught.value.fault_kind == kind
        assert caught.value.evidence.native_api == 'cudaMemGetInfo'
        assert caught.value.evidence.native_code == status

    @pytest.fixture(autouse=True)
    def _no_ambient_driver(self, monkeypatch):
        def absent(_name):
            raise OSError('native driver is isolated by this fixture')

        device_memory.reset_cache_for_tests()
        monkeypatch.setattr(device_memory.ctypes, 'CDLL', absent)
        yield
        device_memory.reset_cache_for_tests()

    def test_cpu_budget_uses_available_ram_without_probing_the_gpu(self, monkeypatch):
        from types import SimpleNamespace

        import psutil

        monkeypatch.setattr(psutil, 'virtual_memory', lambda: SimpleNamespace(total=16 << 30, available=3 << 30))
        monkeypatch.setattr(device_memory, '_dxgi_reading', lambda *_args: pytest.fail('CPU probed GPU'))
        reading = device_memory.device_memory('CPUExecutionProvider', max_age_seconds=0)
        assert reading.total_bytes == 16 << 30
        assert reading.device_used_bytes == 13 << 30
        assert reading.sources == ('system-available-memory', 'private-resident-memory')
        device_memory.reset_cache_for_tests()

    def test_the_process_and_device_pictures_are_merged(self, monkeypatch):
        device_memory.reset_cache_for_tests()
        monkeypatch.setattr(device_memory.os, 'name', 'nt')
        monkeypatch.setattr(device_memory, '_dxgi_reading', lambda provider: _reading(
            total_mib=8024, process_budget_mib=7000, process_used_mib=600, sources=('dxgi',)))
        monkeypatch.setattr(device_memory, '_cudart_reading', lambda provider: _reading(
            total_mib=8192, device_used_mib=2100, sources=('cudart',)))
        reading = device_memory.device_memory('CUDAExecutionProvider', max_age_seconds=0)
        assert reading.total_bytes == 8192 * MIB  # the driver's physical figure wins
        assert reading.device_used_bytes == 2100 * MIB
        assert reading.process_budget_bytes == 7000 * MIB
        assert reading.process_used_bytes == 600 * MIB
        assert reading.sources == ('dxgi', 'cudart')
        device_memory.reset_cache_for_tests()

    def test_readings_are_memoised_briefly_per_provider(self, monkeypatch):
        device_memory.reset_cache_for_tests()
        calls = []

        def fake(provider):
            calls.append(provider)
            return _reading(total_mib=8192, device_used_mib=100)

        monkeypatch.setattr(device_memory, '_probe', fake)
        first = device_memory.device_memory('CUDAExecutionProvider')
        second = device_memory.device_memory('CUDAExecutionProvider')
        assert first is second
        assert calls == ['CUDAExecutionProvider']
        device_memory.device_memory('CUDAExecutionProvider', max_age_seconds=0)
        assert len(calls) == 2
        device_memory.reset_cache_for_tests()

    def test_failing_probes_answer_unknown_not_an_error(self, monkeypatch):
        device_memory.reset_cache_for_tests()

        def broken(provider):
            raise OSError('no adapter')

        for name in ('_dxgi_reading', '_cudart_reading'):
            monkeypatch.setattr(device_memory, name, broken)
        assert device_memory.device_memory('WebGpuExecutionProvider', max_age_seconds=0) is None
        device_memory.reset_cache_for_tests()

    @pytest.mark.skipif(os.name != 'nt', reason='DXGI is the Windows process-budget authority')
    def test_dxgi_reports_this_process_budget_on_windows(self):
        reading = device_memory._dxgi_reading('WebGpuExecutionProvider')
        if reading is None:
            pytest.skip('no hardware adapter on this host')
        assert reading.sources == ('dxgi',)
        assert 0 < reading.process_budget_bytes <= reading.total_bytes + 512 * MIB
        assert reading.process_used_bytes >= 0
        assert reading.device_used_bytes is None


class TestDeviceMemoryProbeByProvider:
    def test_vulkan_reads_only_the_windows_budget_never_the_cuda_runtime(self, monkeypatch):
        device_memory.reset_cache_for_tests()
        monkeypatch.setattr(device_memory.os, 'name', 'nt')
        monkeypatch.setattr(device_memory, '_dxgi_reading', lambda provider: _reading(
            total_mib=8024, process_budget_mib=7000, process_used_mib=600, sources=('dxgi',)))

        def never(provider):
            raise AssertionError('the CUDA runtime must not be woken for Vulkan')

        monkeypatch.setattr(device_memory, '_cudart_reading', never)
        monkeypatch.setattr(device_memory.ctypes, 'CDLL', never)
        reading = device_memory.device_memory('WebGpuExecutionProvider', max_age_seconds=0)
        assert reading.sources == ('dxgi',)
        assert reading.device_used_bytes is None and reading.process_budget_bytes == 7000 * MIB
        device_memory.reset_cache_for_tests()

    def test_native_fallback_uses_the_same_short_planner_cache(self, monkeypatch):
        device_memory.reset_cache_for_tests()
        calls = []

        def fake(provider):
            calls.append(provider)
            return _reading(total_mib=8192, device_used_mib=100, sources=('nvml',))

        monkeypatch.setattr(device_memory, '_probe', fake)
        clock = {'now': 1000.0}
        monkeypatch.setattr(device_memory.time, 'monotonic', lambda: clock['now'])
        device_memory.device_memory('CUDAExecutionProvider')
        clock['now'] += 1.0
        device_memory.device_memory('CUDAExecutionProvider')
        assert calls == ['CUDAExecutionProvider']
        clock['now'] += 2.0
        device_memory.device_memory('CUDAExecutionProvider')
        assert len(calls) == 2
        device_memory.reset_cache_for_tests()


@pytest.mark.parametrize('failure', ['none', 'handle', 'reading', 'invalid', 'multiple'])
@pytest.mark.parametrize('cuda_readable', [False, True])
def test_native_driver_reading_bounds_cuda_without_guessing_an_adapter(monkeypatch, failure, cuda_readable):
    import ctypes
    from types import SimpleNamespace

    class Memory(ctypes.Structure):
        _fields_ = [('total', ctypes.c_ulonglong), ('free', ctypes.c_ulonglong), ('used', ctypes.c_ulonglong)]

    class Function:
        def __init__(self, impl):
            self.impl = impl

        def __call__(self, *args):
            return self.impl(*args)

    reads = []

    def count(target):
        ctypes.cast(target, ctypes.POINTER(ctypes.c_uint))[0] = 2 if failure == 'multiple' else 1
        return 0

    def handle(index, target):
        assert index == 0
        ctypes.cast(target, ctypes.POINTER(ctypes.c_void_p))[0] = ctypes.c_void_p(71)
        return 1 if failure == 'handle' else 0

    def memory(device, target):
        assert device.value == 71
        info = ctypes.cast(target, ctypes.POINTER(Memory)).contents
        reads.append(1)
        info.total, info.free, info.used = 8192, 1024 * len(reads), 8192 - 1024 * len(reads)
        if failure == 'invalid':
            info.free = 9000
        return 1 if failure == 'reading' else 0

    library = SimpleNamespace(nvmlInit_v2=Function(lambda: 0), nvmlShutdown=Function(lambda: 0),
                              nvmlDeviceGetCount_v2=Function(count),
                              nvmlDeviceGetHandleByIndex_v2=Function(handle), nvmlDeviceGetMemoryInfo=Function(memory),
                              nvmlDeviceGetUUID=Function(lambda _handle, target, _length: (setattr(target, 'value', b'GPU-test') or 0)))
    monkeypatch.setattr(device_memory.ctypes, 'CDLL', lambda _path: library)
    cuda = DeviceMemory('CUDAExecutionProvider', 'cuda:0', 8192, 512, None, None, ('cudart',))
    monkeypatch.setattr(device_memory, '_cudart_reading', lambda _provider: cuda if cuda_readable else None)
    monkeypatch.setattr(device_memory, '_dxgi_reading', lambda _provider: None)
    device_memory.reset_cache_for_tests()
    try:
        reading = device_memory.device_memory('CUDAExecutionProvider', max_age_seconds=0)
        if failure == 'none':
            sources = ('nvml',)  # the differently identified CUDA adapter cannot donate evidence
            assert (reading.total_bytes, reading.device_used_bytes, reading.sources) == (8192, 7168, sources)
            fresh = device_memory.device_memory('CUDAExecutionProvider', max_age_seconds=0)
            assert fresh.device_used_bytes == 6144, 'final admission cannot reuse the old driver reading'
        else:
            if cuda_readable:
                assert reading.device_used_bytes == 512 and reading.sources == ('cudart',)
            else:
                assert reading is None
    finally:
        device_memory.reset_cache_for_tests()


def test_native_cuda_pci_identity_merges_only_with_its_nvml_uuid(monkeypatch):
    import ctypes
    from types import SimpleNamespace
    class Function:
        def __init__(self, impl): self.impl = impl
        def __call__(self, *args): return self.impl(*args)
    class Memory(ctypes.Structure):
        _fields_ = [('total', ctypes.c_ulonglong), ('free', ctypes.c_ulonglong), ('used', ctypes.c_ulonglong)]
    def store(pointer, ctype, value):
        ctypes.cast(pointer, ctypes.POINTER(ctype))[0] = value
        return 0
    def cuda_memory(free, total):
        store(free, ctypes.c_size_t, 2000)
        return store(total, ctypes.c_size_t, 8000)
    cuda = SimpleNamespace(cudaMemGetInfo=Function(cuda_memory),
        cudaGetDevice=Function(lambda target: store(target, ctypes.c_int, 0)),
        cudaDeviceGetPCIBusId=Function(lambda buf, size, index: (setattr(buf, 'value', b'0000:01:00.0') or 0)))
    def memory(handle, pointer):
        data = ctypes.cast(pointer, ctypes.POINTER(Memory)).contents
        data.total, data.free, data.used = 8000, 6000, 2000
        return 0
    def lookup(bus, handle):
        assert bus == b'0000:01:00.0'
        return store(handle, ctypes.c_void_p, ctypes.c_void_p(71))
    nvml = SimpleNamespace(nvmlInit_v2=Function(lambda: 0), nvmlShutdown=Function(lambda: 0),
        nvmlDeviceGetCount_v2=Function(lambda target: store(target, ctypes.c_uint, 1)),
        nvmlDeviceGetHandleByIndex_v2=Function(lambda index, target: store(target, ctypes.c_void_p, ctypes.c_void_p(71))),
        nvmlDeviceGetHandleByPciBusId_v2=Function(lookup), nvmlDeviceGetMemoryInfo=Function(memory),
        nvmlDeviceGetUUID=Function(lambda handle, buf, length: (setattr(buf, 'value', b'GPU-test') or 0)))
    monkeypatch.setattr(device_memory.ctypes, 'CDLL', lambda path: nvml if 'nvml' in path or 'nvidia-ml' in path else cuda)
    monkeypatch.setattr(device_memory, '_dxgi_reading', lambda _: None)
    device_memory.reset_cache_for_tests()
    try:
        result = device_memory.device_memory('CUDAExecutionProvider', max_age_seconds=0)
        assert result.adapter == 'gpu-test'
        assert result.sources == ('cudart', 'nvml')
        assert result.total_bytes - result.device_used_bytes == 2000
    finally:
        device_memory.reset_cache_for_tests()


@pytest.mark.parametrize('case, generation', [('first card', 8), ('second card', 6), ('refused', None),
                                              ('old library', None), ('no library', None)])
def test_the_generation_is_that_of_the_card_cuda_uses(monkeypatch, case, generation):
    from types import SimpleNamespace

    def current(result):
        result._obj.value = int(case == 'second card')
        return 0

    def read(result, attribute, card):
        # The numbers of the CUDA header: 75 is the major part of the compute capability, 76 the minor one.
        result._obj.value = {(75, 0): 8, (76, 0): 6, (75, 1): 6, (76, 1): 1}[attribute, card.value]
        return 101 if case == 'refused' else 0

    def load(_name):
        if case == 'no library':
            raise OSError('no CUDA here')
        return SimpleNamespace() if case == 'old library' else SimpleNamespace(cudaGetDevice=current, cudaDeviceGetAttribute=read)

    monkeypatch.setattr(device_memory.ctypes, 'CDLL', load)
    device_memory.reset_cache_for_tests()
    try:
        assert device_memory.cuda_generation() == generation
    finally:
        device_memory.reset_cache_for_tests()


@pytest.mark.skipif(os.name != 'nt', reason='Windows native private-working-set ABI')
@pytest.mark.parametrize('supported', [True, False])
def test_private_working_set_uses_ex2_or_falls_back_without_crediting_commit(monkeypatch, supported):
    import ctypes
    from types import SimpleNamespace

    import psutil
    class Function:
        def __init__(self, impl): self.impl = impl
        def __call__(self, *args): return self.impl(*args)
    calls = []
    def read(handle, pointer, size):
        # Two DWORDs precede the SIZE_T fields in PROCESS_MEMORY_COUNTERS_EX2.
        fields = ctypes.cast(ctypes.cast(pointer, ctypes.c_void_p).value + 8, ctypes.POINTER(ctypes.c_size_t))
        fields[1], fields[8] = 10000, 50000  # physical WS and much larger private commitment
        if supported:
            fields[9] = 7000
        return 1
    library = SimpleNamespace(K32GetProcessMemoryInfo=Function(read),
                              OpenProcess=Function(lambda *args: 123), CloseHandle=Function(lambda handle: calls.append(handle) or 1))
    monkeypatch.setattr(device_memory.ctypes, 'WinDLL', lambda *args, **kwargs: library)
    monkeypatch.setattr(psutil, 'Process', lambda pid=None: SimpleNamespace(memory_full_info=lambda: SimpleNamespace(uss=6000)))
    device_memory.reset_cache_for_tests()
    try:
        assert device_memory.private_resident_bytes(456) == (7000 if supported else 6000)
        assert calls == [123]
    finally:
        device_memory.reset_cache_for_tests()


def geometry():
    return SessionGeometry(RealizationGeometry(1024, 1, 16, 1024, 10), capacity())


def test_learning_is_per_length_respects_memory_and_does_not_limit_foreground():
    plan = geometry()
    assert plan.batch_rows(32) == 1
    plan.observe_hold(1, 32, .02)
    assert plan.batch_rows(32) == 2
    plan.observe_hold(2, 32, .03)
    assert plan.batch_rows(32) == 4
    plan.observe_hold(4, 32, .16)
    assert plan.batch_rows(32) == 2
    assert plan.batch_rows(256) == 1
    assert plan.snapshot()['background_hold_overruns'] == 1
    with inference_request(deadline=None):
        assert plan.batch_rows(32) == plan.rows_for(32) == 16
    plan.note_overflow(2, 32)
    assert plan.batch_rows(32) == 1


def test_new_session_clears_timing_learning_and_one_long_row_remains_possible():
    plan = geometry()
    plan.observe_hold(8, 32, .02)
    assert plan.batch_rows(32) > 1
    plan.session_started()
    plan.observe_budget(capacity())
    assert plan.batch_rows(32) == 1
    assert plan.snapshot()['background_hold_samples'] == 0
    plan.observe_hold(1, 32, 1.0)
    assert plan.batch_rows(32) == 1
    assert plan.snapshot()['background_hold_overruns'] == 1


@pytest.mark.parametrize('seconds,outcome,operation', [
    (None, 'completed', 'run_session'), (0, 'completed', 'inference'),
    (.01, 'error', 'inference'), (.01, 'completed', 'session_memory'),
])
def test_missing_or_failed_execution_cannot_teach_a_faster_batch(seconds, outcome, operation):
    plan = geometry()
    with inference_batch(final=True, plan=plan, rows=1, tokens=32):
        record_background_hold('CUDAExecutionProvider', operation, seconds, outcome=outcome,
                               batch=current_batch_hold())
    assert plan.batch_rows(32) == 1
    assert plan.snapshot()['background_hold_samples'] == 0


def test_cpu_scheduler_observes_actual_completed_hold_only():
    plan = geometry()
    gate = ModelScheduler()
    with inference_batch(final=True, plan=plan, rows=1, tokens=32):
        with gate.hold(provider='CPUExecutionProvider'):
            time.sleep(.002)
    assert plan.snapshot()['background_hold_samples'] == 1
    with pytest.raises(ValueError), inference_batch(final=True, plan=plan, rows=1, tokens=32):
        with gate.hold(provider='CPUExecutionProvider'):
            raise ValueError('kernel failed')
    with inference_request(deadline=None), inference_batch(final=True, plan=plan, rows=1, tokens=32):
        with gate.hold(provider='CPUExecutionProvider'):
            pass
    assert plan.snapshot()['background_hold_samples'] == 1


def _measured_worker(connection):
    def kernel(*_args, **_kwargs):
        time.sleep(.002)
        return {}

    worker_process.handle_request = kernel
    worker_process.serve(connection)


def test_worker_reply_delivers_its_hold_to_the_original_callers_geometry():
    plan = geometry()
    client = worker._WorkerClient(worker_main=_measured_worker)
    try:
        with inference_batch(final=True, plan=plan, rows=1, tokens=32):
            client.request('run_session', {}, timeout_sec=2, start=True,
                           provider='CUDAExecutionProvider')
        assert plan.snapshot()['background_hold_samples'] == 1
        assert current_batch_hold() is None
        client.request('run_session', {}, timeout_sec=2, start=False,
                       provider='CUDAExecutionProvider')
        assert plan.snapshot()['background_hold_samples'] == 1
    finally:
        client.shutdown()


# A geometry whose doubled ceiling is capped below twice, so a restored ceiling
# differs from a halved trial.
TRIAL = RealizationGeometry(768, 4, 20, 284_000, 45.)


def _clocked(geometry=TRIAL, reading=None):
    now = [0.]
    return SessionGeometry(geometry, capacity() if reading is None else reading, clock=lambda: now[0]), now


def _complete(plan, rows, times, tokens=768):
    """``times`` judged completions at ``rows``, after the unjudged first run of the shape."""
    for _ in range(times + 1):
        assert not plan.observe_completed(rows, tokens, .01)


def _open_trial(plan, now, safe):
    _complete(plan, safe, REGROWTH_SUCCESSES)
    now[0] += REGROWTH_INTERVAL_SECONDS
    assert not plan.observe_completed(safe, 768, .01)
    return plan.snapshot()['ceiling_trials']


def test_a_lowered_ceiling_grows_back_by_trial_only_after_quiet_judged_successes():
    plan, now = _clocked()
    assert plan.note_overflow(16, 768) == 8
    _complete(plan, 8, REGROWTH_SUCCESSES)
    assert plan.rows_for(768) == 8, 'no trial before the quiet interval'
    now[0] += REGROWTH_INTERVAL_SECONDS
    assert not plan.observe_completed(4, 768, .01)
    assert plan.rows_for(768) == 8, 'a batch below the ceiling proves nothing about it'
    assert not plan.observe_completed(8, 768, .01)
    assert plan.rows_for(768) == 16 and plan.snapshot()['ceiling_trials'] == {768: 8}, 'at most twice'
    # The trial size's first run is not judged, so only its second proves it.
    assert not plan.observe_completed(16, 768, .01)
    assert plan.snapshot()['ceiling_trials'] == {768: 8}
    assert not plan.observe_completed(16, 768, .01)
    assert plan.snapshot()['ceiling_trials'] == {} and plan.rows_for(768) == 16


def test_a_trial_never_exceeds_the_registered_rows_or_the_measured_room():
    row = TRIAL.batch_bytes(1, 768)
    plan, now = _clocked(reading=capacity(14 * row))
    plan.note_overflow(12, 768)
    assert _open_trial(plan, now, 6) == {768: 6}
    assert plan.rows_for(768) == 12, 'room for fourteen, but the plan made for this capacity is twelve'
    roomy, now = _clocked()
    roomy.note_overflow(24, 768)
    assert _open_trial(roomy, now, 12) == {768: 12}
    assert roomy.rows_for(768) == TRIAL.max_rows


def test_a_failed_trial_restores_the_proven_ceiling_and_waits_longer_each_time():
    plan, now = _clocked()
    plan.note_overflow(24, 768)
    assert _open_trial(plan, now, 12) == {768: 12}
    assert plan.note_overflow(20, 768) == 12, 'the proven ceiling stands; halving the trial would give ten'
    for failures in (1, 2):
        _complete(plan, 12, REGROWTH_SUCCESSES)
        now[0] += FAILED_TRIAL_BACKOFF_SECONDS * 2 ** (failures - 1) - 1
        assert not plan.observe_completed(12, 768, .01)
        assert plan.rows_for(768) == 12, 'still within the wait after a failed trial'
        now[0] += 1
        assert not plan.observe_completed(12, 768, .01)
        assert plan.rows_for(768) == 20
        assert plan.note_overflow(20, 768) == 12


def test_an_overflow_at_or_below_the_proven_ceiling_halves_it_as_before():
    plan, now = _clocked()
    plan.note_overflow(24, 768)
    _open_trial(plan, now, 12)
    assert plan.note_overflow(12, 768) == 6
    assert plan.snapshot()['ceiling_trials'] == {} and plan.rows_for(768) == 6


def test_measured_pressure_withdraws_a_trial_without_counting_it_failed():
    plan, now = _clocked()
    plan.note_overflow(24, 768)
    _open_trial(plan, now, 12)
    shortage = AcceleratorError('gpu_memory_insufficient', provider='CUDAExecutionProvider', operation='admission')
    assert plan.retry_rows(shortage, 20, 768) == 10
    assert plan.rows_for(768) == 12 and plan.snapshot()['ceiling_trials'] == {}
    # The ordinary quiet interval applies, not a failed trial's longer wait.
    assert _open_trial(plan, now, 12) == {768: 12}


@pytest.mark.parametrize('allowance', [.6, 0., None], ids=['allowance-left', 'allowance-spent', 'no-request'])
def test_a_one_row_shortage_waits_a_bounded_step_of_the_requests_allowance(allowance):
    """A transient shortage at the smallest batch may clear within the request; the wait spends the
    request's availability allowance and is timed as a model queue wait in the timings every tool
    call binds. Work outside a request keeps its own pacing."""
    from daecore.inference.execution import MEMORY_RETRY_SECONDS, inference_request
    from daecore.stage_timings import CallTimings, bind_timings

    plan, _now = _clocked()
    shortage = AcceleratorError('gpu_memory_insufficient', provider='CPUExecutionProvider', operation='admission')
    call = CallTimings(time.perf_counter())
    with bind_timings(call):
        if allowance is None:
            assert plan.retry_rows(shortage, 1, 768) is None
            return
        with inference_request(deadline=time.perf_counter() + 10) as budget:
            budget.wait_remaining = allowance
            started = time.perf_counter()
            retry = plan.retry_rows(shortage, 1, 768)
            waited = time.perf_counter() - started
    queued_ms = call.snapshot(time.perf_counter())['model_queue_wait_ms']
    if allowance:
        assert retry == 1 and waited >= MEMORY_RETRY_SECONDS * .9
        # The wait is charged as measured and never below the retry step, so a slow sleep spends more.
        spent = allowance - budget.wait_remaining
        assert MEMORY_RETRY_SECONDS - 1e-9 <= spent <= max(waited, MEMORY_RETRY_SECONDS) + 1e-9
        assert queued_ms >= MEMORY_RETRY_SECONDS * 900
    else:
        assert retry is None and waited < .05 and queued_ms == 0


def test_a_trial_opens_only_on_freshly_measured_capacity():
    """A newer reading that could not measure capacity keeps planning on the last figure, but no
    upward trial opens until a reading measures it again."""
    plan, now = _clocked()
    plan.note_overflow(24, 768)
    plan.observe_budget(capacity(None))
    _complete(plan, 12, REGROWTH_SUCCESSES)
    now[0] += REGROWTH_INTERVAL_SECONDS
    assert not plan.observe_completed(12, 768, .01)
    assert plan.snapshot()['ceiling_trials'] == {} and plan.rows_for(768) == 12
    plan.observe_budget(capacity())
    assert not plan.observe_completed(12, 768, .01)
    assert plan.snapshot()['ceiling_trials'] == {768: 12}


def test_repeated_failed_trials_wait_no_longer_than_the_cap():
    plan, now = _clocked()
    plan.note_overflow(24, 768)
    _open_trial(plan, now, 12)
    for _ in range(12):
        assert plan.note_overflow(20, 768) == 12
        _complete(plan, 12, REGROWTH_SUCCESSES)
        now[0] += FAILED_TRIAL_BACKOFF_CAP_SECONDS
        assert not plan.observe_completed(12, 768, .01)
        assert plan.rows_for(768) == 20, 'the wait after a failed trial never exceeds its cap'


def test_a_new_session_forgets_an_unproven_trial_and_its_successes():
    plan, now = _clocked()
    plan.note_overflow(24, 768)
    _open_trial(plan, now, 12)
    plan.session_started()
    plan.observe_budget(capacity())
    assert plan.rows_for(768) == 12 and plan.snapshot()['ceiling_trials'] == {}
    assert not plan.observe_completed(12, 768, .01)
    assert not plan.observe_completed(12, 768, .01)
    assert plan.rows_for(768) == 12, 'one judged success in the new session is not enough'


def test_no_trial_starts_without_a_capacity_reading():
    plan, now = _clocked()
    plan.note_overflow(24, 768)
    plan.session_started()
    now[0] += REGROWTH_INTERVAL_SECONDS
    _complete(plan, 12, REGROWTH_SUCCESSES + 1)
    assert plan.snapshot()['ceiling_trials'] == {}


def test_regrowth_constants_are_the_measured_choice():
    """Set by the model-recovery plan's recorded rule from measured jitter on the
    qualification machine; changing one changes agreed behavior and needs review."""
    assert (REGROWTH_SUCCESSES, REGROWTH_INTERVAL_SECONDS) == (3, 60.)
    assert (FAILED_TRIAL_BACKOFF_SECONDS, FAILED_TRIAL_BACKOFF_CAP_SECONDS) == (240., 1800.)


def test_a_session_measures_its_pace_on_warm_batches_and_never_on_a_paged_one():
    """A shape's first run compiles kernels and a paged batch is lowered instead: neither prices the next pass."""
    plan = SessionGeometry(RealizationGeometry(
        max_tokens=128, floor_rows=1, max_rows=4, bytes_per_row_token=1024, reference_ms_per_row=250,
    ), None)
    assert plan.measured_pace() is None
    plan.observe_completed(4, 128, 3.0)
    assert plan.measured_pace() is None
    plan.observe_completed(4, 128, 0.5)
    plan.observe_completed(4, 128, 1.5)
    assert plan.measured_pace() == pytest.approx(1.0)
    assert plan.observe_completed(4, 128, 30.0)
    assert plan.measured_pace() == pytest.approx(1.0)
