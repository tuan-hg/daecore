"""Accelerated batch geometry follows the live device picture, never a swept constant."""
import os
from dataclasses import asdict

import pytest

from daecore.inference import device_memory
from daecore.inference.batch_geometry import (
    RealizationGeometry,
    SessionGeometry,
    is_capacity_refusal,
    padded_length,
    plan_batches,
)
from daecore.inference.device_memory import DeviceMemory

MIB = 1024 * 1024

# The release classifier's CUDA realization as measured on the 8 GB reference
# card: 657 MiB resident, ~0.27 MiB per row per padded token, 45 ms per row
# at 768 tokens, throughput flat from four rows so eight is the ceiling.
GEOMETRY = RealizationGeometry(
    max_tokens=768,
    floor_rows=4,
    max_rows=8,
    session_bytes=657 * MIB,
    bytes_per_row_token=284_000,
    reference_ms_per_row=45.0,
)
# A wide envelope for tests that need planned rows to move with capacity.
WIDE = RealizationGeometry(
    max_tokens=768,
    floor_rows=8,
    max_rows=32,
    session_bytes=657 * MIB,
    bytes_per_row_token=284_000,
    reference_ms_per_row=45.0,
)


def _reading(
    *,
    total_mib: int = 8192,
    device_used_mib: int | None = None,
    process_budget_mib: int | None = None,
    process_used_mib: int | None = None,
    sources: tuple[str, ...] = ('test',),
    provider: str = 'CUDAExecutionProvider',
) -> DeviceMemory:
    return DeviceMemory(
        provider=provider,
        adapter='test adapter',
        total_bytes=total_mib * MIB,
        device_used_bytes=None if device_used_mib is None else device_used_mib * MIB,
        process_budget_bytes=None if process_budget_mib is None else process_budget_mib * MIB,
        process_used_bytes=None if process_used_mib is None else process_used_mib * MIB,
        sources=sources,
    )


def test_padded_length_snaps_to_the_tokenizer_multiple():
    assert padded_length(1) == 32
    assert padded_length(32) == 32
    assert padded_length(33) == 64
    assert padded_length(768) == 768


def test_rebuilt_session_forgets_old_arena_credit_and_warm_shapes():
    plan = SessionGeometry(GEOMETRY, _reading(process_budget_mib=7200, process_used_mib=1500))
    plan.note_completed_batch(8, 768)
    plan.note_overflow(8, 768)
    assert not plan.ran_like_overflow(4, 768, 5.0)
    assert plan.ran_like_overflow(4, 768, 5.0)
    plan.session_started()
    assert plan.capacity_bytes is None
    assert plan.rows_for(768) <= 4
    assert not plan.ran_like_overflow(4, 768, 5.0)
    reading = _reading(process_budget_mib=7200, process_used_mib=1500)
    plan.observe_budget(reading)
    assert plan.capacity_bytes == reading.capacity_bytes(
        session_bytes=GEOMETRY.session_bytes, own_bytes=GEOMETRY.session_bytes,
        headroom_bytes=GEOMETRY.headroom(reading.total_bytes),
    )


def test_cached_observation_cannot_credit_later_allocations_as_new_capacity():
    reading = _reading(provider='DmlExecutionProvider', process_budget_mib=7256, process_used_mib=6000)
    geometry = SessionGeometry(WIDE, reading, session_resident=True)
    capacity, rows = geometry.capacity_bytes, geometry.rows_for(768)
    for _ in range(5):
        geometry.note_completed_batch(rows, 768)
        # DirectML marshals a new Python object for the same cached reading.
        assert not geometry.observe_budget(DeviceMemory(**asdict(reading)))
        assert (geometry.capacity_bytes, geometry.rows_for(768)) == (capacity, rows)
    # Another classifier can refresh the process cache during this batch,
    # before its allocation. Newer than our last read is not new enough.
    concurrent_reading = _reading(provider='DmlExecutionProvider', process_budget_mib=7256, process_used_mib=6000)
    geometry.note_completed_batch(rows + 1, 768)
    geometry.observe_budget(concurrent_reading)
    assert geometry.capacity_bytes == capacity
    allocated = WIDE.batch_bytes(rows + 1, 768)
    fresh = _reading(provider='DmlExecutionProvider', process_budget_mib=7256, process_used_mib=6000 + allocated // MIB)
    geometry.observe_budget(fresh)
    assert geometry.rows_for(768) == rows


class TestCapacity:
    def test_capacity_is_what_other_processes_leave_bounded_by_the_process_budget(self):
        reading = _reading(total_mib=8192, device_used_mib=3000, process_budget_mib=7000, process_used_mib=1000)
        # others hold 2000 MiB -> 6192 left physically; the budget (7000) is looser
        assert reading.capacity_bytes(session_bytes=500 * MIB, headroom_bytes=500 * MIB, own_bytes=1000 * MIB) == (8192 - 2000 - 500 - 500) * MIB
        tighter = _reading(total_mib=8192, device_used_mib=3000, process_budget_mib=5000, process_used_mib=1000)
        assert tighter.capacity_bytes(session_bytes=500 * MIB, headroom_bytes=500 * MIB, own_bytes=1000 * MIB) == (5000 - 500 - 500) * MIB

    def test_without_a_process_figure_the_callers_own_estimate_stands_in(self):
        reading = _reading(total_mib=8192, device_used_mib=3000)
        assert reading.capacity_bytes(session_bytes=500 * MIB, headroom_bytes=500 * MIB, own_bytes=1000 * MIB) == (8192 - 2000 - 500 - 500) * MIB
        assert reading.capacity_bytes(session_bytes=500 * MIB, headroom_bytes=500 * MIB, own_bytes=None) == (8192 - 3000 - 500 - 500) * MIB

    def test_a_budget_alone_still_answers(self):
        reading = _reading(total_mib=8192, process_budget_mib=7000, process_used_mib=100)
        assert reading.capacity_bytes(session_bytes=0, headroom_bytes=0, own_bytes=None) == 6900 * MIB

    def test_nothing_known_answers_unknown(self):
        assert _reading(total_mib=8192).capacity_bytes(session_bytes=0, headroom_bytes=0, own_bytes=None) is None


def test_an_unreadable_picture_plans_the_qualified_floor():
    session = SessionGeometry(GEOMETRY, None)
    assert session.capacity_bytes is None
    assert session.memory_limit_bytes() is None
    assert session.rows_for(768) == GEOMETRY.floor_rows
    assert session.rows_for(128) == GEOMETRY.floor_rows


def test_missing_measurement_preserves_learning_but_does_not_admit_multiple_rows():
    from daecore.inference.execution import AcceleratorError

    session = SessionGeometry(WIDE, _reading(device_used_mib=1000), unknown_rows=1)
    rows, capacity = session.rows_for(128), session.capacity_bytes
    assert rows > 1
    assert not session.observe_budget(None)
    assert session.capacity_bytes == capacity and session.rows_for(128) == rows
    with pytest.raises(AcceleratorError) as caught:
        session.require_capacity(rows, 128, None)
    assert caught.value.code == 'gpu_capacity_unknown'
    assert not is_capacity_refusal(caught.value)
    session.require_capacity(1, 128, None)
    assert session.overflow_events == 0


def test_a_partial_reading_without_available_capacity_is_also_unknown():
    from daecore.inference.execution import AcceleratorError

    session = SessionGeometry(WIDE, _reading(device_used_mib=1000), unknown_rows=1)
    partial = _reading(total_mib=8192)
    capacity, rows = session.capacity_bytes, session.rows_for(128)
    assert not session.observe_budget(partial)
    assert session.capacity_bytes == capacity and session.rows_for(128) == rows
    with pytest.raises(AcceleratorError) as caught:
        session.require_capacity(2, 128, partial)
    assert caught.value.code == 'gpu_capacity_unknown'
    session.require_capacity(1, 128, partial)


def test_final_admission_uses_new_capacity_instead_of_a_previously_planned_batch():
    from daecore.inference.execution import AcceleratorError

    session = SessionGeometry(WIDE, _reading(device_used_mib=1000))
    rows = session.rows_for(128)
    with pytest.raises(AcceleratorError) as caught:
        session.require_capacity(rows, 128, _reading(device_used_mib=8192))
    assert caught.value.code == 'gpu_memory_insufficient'
    assert caught.value.temporary
    # Missing telemetry is not a full GPU.
    session.require_capacity(1, 128, None)


def test_a_generous_device_plans_up_to_the_ceiling_and_a_contended_one_below_the_floor():
    session = SessionGeometry(WIDE, _reading(total_mib=8192, device_used_mib=0, process_budget_mib=7256, process_used_mib=0))
    capacity = 7256 * MIB - WIDE.session_bytes - WIDE.headroom(8192 * MIB)
    assert session.capacity_bytes == capacity
    assert session.rows_for(768) == min(32, capacity // (768 * 284_000))
    assert session.rows_for(768) > WIDE.floor_rows
    assert session.rows_for(128) == WIDE.max_rows
    contended = SessionGeometry(WIDE, _reading(total_mib=8192, device_used_mib=6500, process_budget_mib=7256, process_used_mib=0))
    assert 1 <= contended.rows_for(768) < WIDE.floor_rows


def test_the_memory_limit_is_the_session_plus_its_capacity():
    session = SessionGeometry(GEOMETRY, _reading(total_mib=8192, process_budget_mib=7256, process_used_mib=0))
    assert session.memory_limit_bytes() == GEOMETRY.session_bytes + session.capacity_bytes
    assert session.memory_limit_bytes() == 7256 * MIB - GEOMETRY.headroom(8192 * MIB)


def test_the_plan_follows_other_processes_not_this_sessions_own_arena():
    """The runtime arena keeps freed blocks, so this session's own growth must
    not shrink its plan; another application claiming memory must."""
    session = SessionGeometry(WIDE, _reading(provider='DmlExecutionProvider', total_mib=8192, device_used_mib=700, process_budget_mib=7600, process_used_mib=700), session_resident=True)
    rows = session.rows_for(768)
    session.note_completed_batch(rows, 768)
    # our own arena grew by 3 GB: device use and process use rise together
    assert session.observe_budget(_reading(provider='DmlExecutionProvider', total_mib=8192, device_used_mib=3700, process_budget_mib=7600, process_used_mib=3700)) is False
    assert session.rows_for(768) == rows
    # another application took 3 GB: device use rises, ours does not
    assert session.observe_budget(_reading(provider='DmlExecutionProvider', total_mib=8192, device_used_mib=6700, process_budget_mib=7600, process_used_mib=3700)) is True
    assert session.rows_for(768) < rows
    # it released the memory again
    assert session.observe_budget(_reading(provider='DmlExecutionProvider', total_mib=8192, device_used_mib=3700, process_budget_mib=7600, process_used_mib=3700)) is True
    assert session.rows_for(768) == rows


def test_cuda_never_credits_working_memory_it_released():
    """CUDA releases scratch after each batch; only resident weights earn credit."""
    session = SessionGeometry(WIDE, _reading(total_mib=8192, device_used_mib=700), session_resident=True)
    rows = session.rows_for(768)
    session.note_completed_batch(rows, 768)
    own = WIDE.session_bytes + WIDE.batch_bytes(rows, 768)
    grown = _reading(total_mib=8192, device_used_mib=(700 * MIB + own) // MIB)
    assert session.observe_budget(grown) is True
    assert session.rows_for(768) < rows


def test_a_refused_allocation_halves_that_length_bucket_for_the_session():
    session = SessionGeometry(WIDE, _reading(total_mib=8192, process_budget_mib=7256, process_used_mib=0))
    rows = session.rows_for(768)
    assert session.note_overflow(rows, 768) == rows // 2
    assert session.rows_for(768) == rows // 2
    assert session.rows_for(256) == WIDE.max_rows  # other buckets keep their plan
    assert session.note_overflow(1, 768) is None  # one row is a provider fault, not geometry
    assert session.overflow_events == 2


def test_a_warm_batch_far_slower_than_its_reference_reads_as_paged_overflow():
    """The first run of a shape compiles kernels under DirectML and is never
    judged; a shape the session already ran warm is."""
    session = SessionGeometry(GEOMETRY, _reading(total_mib=8192, process_budget_mib=7256, process_used_mib=0))
    assert session.ran_like_overflow(8, 768, seconds=8 * 0.045 * 8) is False  # first sight: compile
    assert session.ran_like_overflow(8, 768, seconds=8 * 0.045 * 8) is True
    assert session.ran_like_overflow(8, 768, seconds=8 * 0.045 * 2) is False
    session.ran_like_overflow(1, 768, seconds=10.0)
    assert session.ran_like_overflow(1, 768, seconds=10.0) is False


def test_rows_per_length_are_fixed_for_the_session_until_capacity_moves():
    """A session presents each input shape repeatedly so DirectML compiles it
    once; only a capacity move or a learned ceiling changes the plan."""
    session = SessionGeometry(WIDE, _reading(total_mib=8192, process_budget_mib=7256, process_used_mib=0))
    rows = session.rows_for(768)
    assert session.rows_for(768) == rows
    assert session.observe_budget(_reading(total_mib=8192, process_budget_mib=7000, process_used_mib=0)) is False
    assert session.rows_for(768) == rows
    assert session.observe_budget(_reading(total_mib=8192, process_budget_mib=3500, process_used_mib=0)) is True
    assert session.rows_for(768) < rows


@pytest.mark.parametrize('device_picture', [True, False])
def test_neighboring_sessions_remain_charged_to_physical_and_process_capacity(device_picture):
    reading = _reading(
        device_used_mib=7000 if device_picture else None,
        process_used_mib=6000, process_budget_mib=7256,
    )
    session = SessionGeometry(GEOMETRY, reading, session_resident=True)
    available = (8192 - 1000 - 6000 if device_picture else 7256 - 6000) * MIB
    assert session.capacity_bytes == max(0, available - GEOMETRY.headroom(8192 * MIB))
    assert session.rows_for(768) <= 2


def test_planned_but_unexecuted_batches_cannot_claim_neighbor_allocations():
    reading = _reading(device_used_mib=657, process_used_mib=657, process_budget_mib=7256)
    session = SessionGeometry(GEOMETRY, reading, session_resident=True)
    assert session.rows_for(768) == 8
    changed = _reading(device_used_mib=6200, process_used_mib=6200, process_budget_mib=7256)
    assert session.observe_budget(changed)
    # Planning did not allocate an arena: the other session's new footprint
    # cannot be reclaimed by this session's speculative high-water estimate.
    assert session.capacity_bytes == (7256 - 6200) * MIB - GEOMETRY.headroom(8192 * MIB)
    assert session.rows_for(768) == 1


def test_new_session_does_not_credit_residency_before_construction():
    reading = _reading(device_used_mib=6000, process_used_mib=6000, process_budget_mib=7256)
    session = SessionGeometry(GEOMETRY, reading)
    assert session.capacity_bytes == max(0, (7256 - 6000) * MIB - GEOMETRY.session_bytes - GEOMETRY.headroom(8192 * MIB))


def test_plan_batches_groups_longest_first_within_each_padded_length():
    lengths = [10, 700, 300, 290, 33, 768, 31]
    groups = plan_batches(lengths, rows_for=lambda padded: 2 if padded >= 512 else 3)
    assert groups == [[5, 1], [2, 3, 4], [6, 0]]
    assert sorted(index for group in groups for index in group) == list(range(len(lengths)))


def test_out_of_memory_is_recognised_across_runtimes():
    assert is_capacity_refusal(RuntimeError('Not enough memory resources are available to complete this operation.'))
    assert is_capacity_refusal(RuntimeError('[ONNXRuntimeError] : 1 : FAIL : CUDA out of memory'))
    assert is_capacity_refusal(RuntimeError('Failed to allocate memory for requested buffer of size 1073741824'))
    assert not is_capacity_refusal(RuntimeError('input_ids has invalid dimensions'))


@pytest.mark.parametrize('bad', [
    dict(max_tokens=0), dict(floor_rows=0), dict(max_rows=2), dict(bytes_per_row_token=0),
    dict(reference_ms_per_row=0),
])
def test_geometry_refuses_impossible_envelopes(bad):
    fields = dict(max_tokens=768, floor_rows=4, max_rows=8, session_bytes=1, bytes_per_row_token=1,
                  reference_ms_per_row=1.0)
    fields.update(bad)
    with pytest.raises(ValueError):
        RealizationGeometry(**fields)


class TestDeviceMemoryProbe:
    @pytest.fixture(autouse=True)
    def _no_ambient_driver(self, monkeypatch):
        def absent(_name):
            raise OSError('native driver is isolated by this fixture')

        device_memory.reset_cache_for_tests()
        monkeypatch.setattr(device_memory.ctypes, 'CDLL', absent)
        yield
        device_memory.reset_cache_for_tests()

    def test_allocation_during_a_probe_cannot_make_old_usage_earn_new_credit(self, monkeypatch):
        from dataclasses import replace

        total, used = 32 * 1024 * MIB, 20 * 1024 * MIB
        row = GEOMETRY.batch_bytes(1, GEOMETRY.max_tokens)
        budget = used + GEOMETRY.headroom(total) + int(1.2 * row)
        first = DeviceMemory('CUDAExecutionProvider', 'test', total, None, budget, used, ('dxgi',))
        geometry = SessionGeometry(GEOMETRY, first, session_resident=True)
        capacity = geometry.capacity_bytes
        assert geometry.rows_for(768) == 1
        monkeypatch.setattr(device_memory.os, 'name', 'nt')
        monkeypatch.setattr(device_memory, '_dxgi_reading', lambda provider: replace(first))

        def device_probe(provider):
            # DXGI has already sampled usage. CUDA finishes its reading after
            # the other caller completes an allocation in the same process.
            geometry.note_completed_batch(1, 768)
            return DeviceMemory(provider, 'test', total, used + row, None, None, ('cudart',))

        monkeypatch.setattr(device_memory, '_cudart_reading', device_probe)
        merged = device_memory._probe('CUDAExecutionProvider')
        geometry.observe_budget(merged)
        assert (geometry.capacity_bytes, geometry.rows_for(768)) == (capacity, 1)
        fresh = DeviceMemory('CUDAExecutionProvider', 'test', total, used + row, budget, used + row, ('dxgi', 'cudart'))
        geometry.observe_budget(fresh)
        assert (geometry.capacity_bytes, geometry.rows_for(768)) == (capacity - row, 1)

    def test_cpu_budget_uses_available_ram_without_probing_the_gpu(self, monkeypatch):
        from types import SimpleNamespace

        import psutil

        monkeypatch.setattr(psutil, 'virtual_memory', lambda: SimpleNamespace(total=16 << 30, available=3 << 30))
        monkeypatch.setattr(device_memory, '_dxgi_reading', lambda *_args: pytest.fail('CPU probed GPU'))
        reading = device_memory.device_memory('CPUExecutionProvider', max_age_seconds=0)
        assert reading.total_bytes == 16 << 30
        assert reading.device_used_bytes == 13 << 30
        assert reading.sources == ('system-available-memory',)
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
        assert device_memory.device_memory('DmlExecutionProvider', max_age_seconds=0) is None
        device_memory.reset_cache_for_tests()

    @pytest.mark.skipif(os.name != 'nt', reason='DXGI is the Windows process-budget authority')
    def test_dxgi_reports_this_process_budget_on_windows(self):
        reading = device_memory._dxgi_reading('DmlExecutionProvider')
        if reading is None:
            pytest.skip('no hardware adapter on this host')
        assert reading.sources == ('dxgi',)
        assert 0 < reading.process_budget_bytes <= reading.total_bytes + 512 * MIB
        assert reading.process_used_bytes >= 0
        assert reading.device_used_bytes is None


def test_the_memory_limit_never_starves_one_full_length_row():
    """A device that leaves less than one row still gets to try a single row;
    the device, not an arena starved by its own cap, says whether it fits."""
    session = SessionGeometry(GEOMETRY, _reading(total_mib=8192, process_budget_mib=1200, process_used_mib=0))
    assert session.capacity_bytes < GEOMETRY.batch_bytes(1, GEOMETRY.max_tokens)
    assert session.memory_limit_bytes() == GEOMETRY.session_bytes + GEOMETRY.batch_bytes(1, GEOMETRY.max_tokens)
    assert session.snapshot()['memory_limit_bytes'] == session.memory_limit_bytes()
    assert session.rows_for(768) == 1


def test_scheduler_jitter_on_a_short_batch_is_not_paging():
    session = SessionGeometry(GEOMETRY, _reading(total_mib=8192, process_budget_mib=7256, process_used_mib=0))
    session.ran_like_overflow(8, 32, seconds=0.02)  # first sight: compile
    expected = GEOMETRY.expected_seconds(8, 32)
    assert expected < 0.02
    assert session.ran_like_overflow(8, 32, seconds=0.09) is False
    assert session.ran_like_overflow(8, 32, seconds=0.3) is True


class TestDeviceMemoryProbeByProvider:
    def test_directml_reads_only_the_windows_budget_never_the_cuda_runtime(self, monkeypatch):
        device_memory.reset_cache_for_tests()
        monkeypatch.setattr(device_memory.os, 'name', 'nt')
        monkeypatch.setattr(device_memory, '_dxgi_reading', lambda provider: _reading(
            total_mib=8024, process_budget_mib=7000, process_used_mib=600, sources=('dxgi',)))

        def never(provider):
            raise AssertionError('the CUDA runtime must not be woken for DirectML')

        monkeypatch.setattr(device_memory, '_cudart_reading', never)
        monkeypatch.setattr(device_memory.ctypes, 'CDLL', never)
        reading = device_memory.device_memory('DmlExecutionProvider', max_age_seconds=0)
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
                              nvmlDeviceGetHandleByIndex_v2=Function(handle), nvmlDeviceGetMemoryInfo=Function(memory))
    monkeypatch.setattr(device_memory.ctypes, 'CDLL', lambda _path: library)
    cuda = DeviceMemory('CUDAExecutionProvider', 'cuda:0', 8192, 512, None, None, ('cudart',))
    monkeypatch.setattr(device_memory, '_cudart_reading', lambda _provider: cuda if cuda_readable else None)
    monkeypatch.setattr(device_memory, '_dxgi_reading', lambda _provider: None)
    device_memory.reset_cache_for_tests()
    try:
        reading = device_memory.device_memory('CUDAExecutionProvider', max_age_seconds=0)
        if failure == 'none':
            sources = ('cudart', 'nvml') if cuda_readable else ('nvml',)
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
