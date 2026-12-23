"""Live external peaks, process-owned footprints, and admission boundaries."""
import time

import numpy as np
import pytest

from daecore.inference.execution import MODEL_SCHEDULER, inference_request
from daecore.inference.failures import AcceleratorError
from daecore.inference.hardware import CPU_PROVIDER, CUDA_PROVIDER
from daecore.inference.memory_budget import (
    DeviceMemory,
    MemoryBudget,
    ModelMemory,
    artifact_bytes,
    model_identity,
    pin_gpu_reserve_mb,
    reserve_bytes,
)
from daecore.lifecycle_gate import lifecycle_control_dir


def reading(*, provider=CUDA_PROVIDER, total=10000, used=4000, own=1000, budget=None, adapter='gpu-a', at=None):
    return DeviceMemory(provider, adapter, total, used, budget, own, ('fake',),
                        time.perf_counter_ns() if at is None else at)


def test_budget_subtracts_external_peak_then_all_daemon_allocations():
    clock = [1_000_000_000]
    owner = MemoryBudget(clock=lambda: clock[0])
    first = owner.observe(CUDA_PROVIDER, reading=reading())
    assert (first.external_now_bytes, first.external_peak_bytes, first.limit_bytes, first.available_bytes) == (3000, 3000, 7000, 6000)
    clock[0] += 1_000_000_000
    grown = owner.observe(CUDA_PROVIDER, reading=reading(used=8000, own=5000))
    assert (grown.external_now_bytes, grown.external_peak_bytes, grown.available_bytes) == (3000, 3000, 2000)
    external = owner.observe(CUDA_PROVIDER, reading=reading(used=9000, own=5000))
    assert (external.external_now_bytes, external.available_bytes) == (4000, 1000)
    fallen = owner.observe(CUDA_PROVIDER, reading=reading(used=6000, own=4000))
    assert (fallen.external_now_bytes, fallen.external_peak_bytes, fallen.available_bytes) == (2000, 4000, 2000)
    clock[0] += 60_000_000_000
    expired = owner.observe(CUDA_PROVIDER, reading=reading(used=6000, own=4000))
    assert (expired.external_peak_bytes, expired.available_bytes) == (2000, 4000)
    assert all(row[0] == clock[0] for row in next(iter(owner.snapshot()['devices'].values()))['peaks'])


@pytest.mark.parametrize('sample', [None, reading(used=None), reading(provider=CPU_PROVIDER),
                                  reading(total=0), reading(used=10001), reading(own=-1),
                                  reading(adapter='')])
def test_unknown_and_invalid_readings_allow_one_row_and_report_why(sample):
    owner = MemoryBudget(probe=lambda _p: pytest.fail('explicit missing reading was reprobed'))
    with inference_request(deadline=None) as request:
        capacity = owner.observe(CUDA_PROVIDER, reading=sample)
        assert not capacity.known
        capacity.admit(10**9, rows=1)
        with pytest.raises(AcceleratorError, match='conservative replanning'):
            capacity.admit(1, rows=2)
        assert request.memory_decisions[-1]['capacity_unknown'] is True
        assert request.memory_decisions[-1]['rows'] == 2


def test_aggregate_reading_never_invents_credit_and_process_only_is_unknown():
    owner = MemoryBudget()
    aggregate = owner.observe(CUDA_PROVIDER, reading=reading(own=None))
    assert aggregate.available_bytes == 6000
    assert aggregate.attribution == 'aggregate-conservative'
    partial = owner.observe(CUDA_PROVIDER, reading=reading(used=None, budget=7000))
    assert partial.available_bytes is None and partial.process_available_bytes == 6000
    partial.admit(7000, rows=1)


def test_adapter_identity_keeps_peaks_and_estimates_separate(tmp_path):
    owner = MemoryBudget()
    path = tmp_path / 'model.onnx'
    path.write_bytes(b'model')
    model = model_identity(path)
    owner.publish(CUDA_PROVIDER, reading(own=0), reading(own=4000), session='one', model=model, fallback=5,
                  at_construction=True)
    assert owner.estimate(CUDA_PROVIDER, path, adapter='gpu-a') == 4000
    assert owner.estimate(CUDA_PROVIDER, path, adapter='gpu-b') == 5
    assert owner.estimate(CUDA_PROVIDER, path) == 5
    second = owner.observe(CUDA_PROVIDER, reading=reading(adapter='gpu-b', used=200, own=0))
    assert second.external_peak_bytes == 200
    assert len(owner.snapshot()['devices']) == 2


def test_stale_observation_cannot_credit_a_later_allocation():
    owner = MemoryBudget()
    old = reading(own=1000, at=100)
    owner.observe(CUDA_PROVIDER, reading=reading(used=7000, own=4000, at=200))
    capacity = owner.observe(CUDA_PROVIDER, reading=old)
    assert not capacity.known and capacity.attribution == 'stale-observation'
    state = owner.snapshot()
    assert next(iter(next(iter(state['devices'].values()))['owners'].values()))['used'] == 4000


@pytest.mark.parametrize('provider', [CUDA_PROVIDER, CPU_PROVIDER])
def test_operator_reserve_is_additional_headroom_for_both_domains(monkeypatch, provider):
    monkeypatch.setenv('DAECORE_RAM_RESERVE_MB', '0')
    monkeypatch.setenv('DAECORE_VRAM_RESERVE_MB', '999')
    assert reserve_bytes(provider) == 0
    sample = reading(provider=provider, total=16 << 20, used=4 << 20, own=1 << 20)
    owner = MemoryBudget()
    assert owner.observe(provider, reading=sample).available_bytes == 12 << 20
    if provider == CPU_PROVIDER:
        monkeypatch.setenv('DAECORE_RAM_RESERVE_MB', '2')
    else:
        pin_gpu_reserve_mb(2)
    capacity = owner.observe(provider, reading=sample)
    assert capacity.reserve_bytes == 2 << 20 and capacity.available_bytes == 10 << 20
    capacity.admit(10 << 20)
    with pytest.raises(AcceleratorError) as caught:
        capacity.admit((10 << 20) + 1)
    assert caught.value.code == 'gpu_memory_insufficient'
    monkeypatch.setenv('DAECORE_RAM_RESERVE_MB', '-1')
    pin_gpu_reserve_mb(None)
    assert reserve_bytes(provider) == 0


def test_process_budget_bounds_physical_capacity():
    capacity = MemoryBudget().observe(CUDA_PROVIDER, reading=reading(budget=2500))
    assert capacity.available_bytes == 1500
    assert capacity.limit_bytes == 7000


def test_external_tensors_count_and_invalidate_learned_identity(tmp_path):
    graph = tmp_path / 'model.onnx'
    graph.write_bytes(b'graph')
    tensor = tmp_path / 'weights'
    tensor.write_bytes(b'123456789')
    (tmp_path / 'tokenizer.json').write_text('ignored')
    (tmp_path / 'alternative.onnx').write_bytes(b'ignored')
    assert artifact_bytes(graph) == 14
    old = model_identity(graph)
    tensor.write_bytes(b'changed weights')
    assert model_identity(graph) != old
    assert artifact_bytes(tmp_path / 'absent.onnx') is None


def test_a_session_must_fit_only_what_it_loads(tmp_path, monkeypatch):
    monkeypatch.setattr('daecore.inference.memory_budget.bytes_in_file',
                        lambda _path, provider: 2500 if provider == CUDA_PROVIDER else 0)
    artifact = tmp_path / 'model.onnx'
    artifact.write_bytes(bytes(5000))
    owner = MemoryBudget(probe=lambda provider: reading(provider=provider, used=7000, own=0))
    assert owner.estimate(CPU_PROVIDER, artifact) == 5000
    assert owner.estimate(CUDA_PROVIDER, artifact) == owner.estimate(CPU_PROVIDER, artifact, lead=CUDA_PROVIDER) == 2500
    with MODEL_SCHEDULER.hold():
        with pytest.raises(AcceleratorError) as caught, ModelMemory(CPU_PROVIDER, artifact, owner=owner).construction():
            pytest.fail('3,000 free bytes cannot hold a model of 5,000')
        assert caught.value.code == 'gpu_memory_insufficient'
        with ModelMemory(CUDA_PROVIDER, artifact, owner=owner).construction() as capacity:
            assert capacity.resident_bytes == 2500
    # What a session was seen to take counts from then on, whatever it leaves in the file.
    owner.publish(CUDA_PROVIDER, reading(own=0), reading(own=2700), session='one', model=model_identity(artifact),
                  fallback=5, at_construction=True)
    assert owner.estimate(CUDA_PROVIDER, artifact, adapter='gpu-a') == 2700


def test_unstaged_model_identity_never_scans_its_parent_directory(tmp_path, monkeypatch):
    import os
    monkeypatch.setattr(os, 'scandir', lambda *_args: pytest.fail('unstaged model scanned unrelated files'))
    first = model_identity(tmp_path / 'first.onnx')
    assert first == model_identity(tmp_path / 'first.onnx')
    assert first != model_identity(tmp_path / 'second.onnx')


def test_measurement_replaces_artifact_only_on_success_and_release_keeps_learning(tmp_path):
    artifact = tmp_path / 'model.onnx'
    artifact.write_bytes(b'12345')
    used = [0]
    owner = MemoryBudget(probe=lambda p: reading(provider=p, own=used[0]))
    tracker = ModelMemory(CPU_PROVIDER, artifact, owner=owner)
    with MODEL_SCHEDULER.hold():
        with tracker.construction():
            used[0] = 1234
    assert owner.estimate(CPU_PROVIDER, artifact, adapter='gpu-a') == 1234
    assert tracker.capacity().resident_bytes == 1234
    with MODEL_SCHEDULER.hold():
        used[0] = 0
        tracker.released()
    assert all(not row['models'] for device in owner.snapshot()['devices'].values() for row in device['owners'].values())
    assert owner.estimate(CPU_PROVIDER, artifact, adapter='gpu-a') == 1234
    other = tmp_path / 'other.onnx'
    other.write_bytes(b'123')
    broken = ModelMemory(CPU_PROVIDER, other, owner=owner)
    with MODEL_SCHEDULER.hold(), pytest.raises(ValueError):
        with broken.construction():
            used[0] = 4321
            raise ValueError('load failed')
    assert owner.estimate(CPU_PROVIDER, other, adapter='gpu-a') == 3



def test_failed_capacity_unknown_attempt_is_a_degradation_with_cause(tmp_path):
    artifact = tmp_path / 'model.onnx'
    artifact.write_bytes(b'graph')
    tracker = ModelMemory(CPU_PROVIDER, artifact, owner=MemoryBudget(probe=lambda _: None))
    with inference_request(deadline=None) as request:
        with MODEL_SCHEDULER.hold(), pytest.raises(AcceleratorError) as caught:
            with tracker.batch(None, {}):
                raise RuntimeError('native allocator failed')
    assert caught.value.__cause__.args == ('native allocator failed',)
    assert caught.value.code == 'gpu_provider_failed'
    assert request.failures[0].detail == 'native allocator failed'
    assert request.memory_decisions[0]['capacity_unknown'] is True


@pytest.mark.parametrize('stage', ['construction', 'batch'])
def test_running_out_of_memory_while_capacity_is_unknown_stays_a_passing_shortage(tmp_path, stage):
    artifact = tmp_path / 'model.onnx'
    artifact.write_bytes(b'graph')
    tracker = ModelMemory(CPU_PROVIDER, artifact, owner=MemoryBudget(probe=lambda _: None))
    with inference_request(deadline=None) as request:
        with MODEL_SCHEDULER.hold(), pytest.raises(AcceleratorError) as caught:
            with tracker.construction() if stage == 'construction' else tracker.batch(None, {}):
                raise RuntimeError('CUDA failure 2: out of memory ; GPU=0')
    # A refused allocation is temporary pressure, never a provider fault.
    assert caught.value.code == 'gpu_allocation_failed' and caught.value.temporary
    assert request.failures[0].code == 'gpu_allocation_failed'


def test_peak_history_is_bounded_and_overflow_is_explicit_unknown():
    clock = [1_000_000_000]
    owner = MemoryBudget(clock=lambda: clock[0])
    for index in range(4100):
        clock[0] += 1
        result = owner.observe(CUDA_PROVIDER, reading=reading(total=20000, used=12000-index, own=0))
    assert not result.known and result.attribution == 'history-incomplete'
    peaks = next(iter(owner.snapshot()['devices'].values()))['peaks']
    assert len(peaks) == 4096
    assert (lifecycle_control_dir() / 'model-memory.state').stat().st_size == (4 << 20) + 8 + 128 * 2048
    clock[0] += 60_000_000_000
    assert owner.observe(CUDA_PROVIDER, reading=reading(own=0)).known
    assert len(next(iter(owner.snapshot()['devices'].values()))['peaks']) == 1


def test_non_dict_tensor_mapping_cannot_hide_rows_after_capacity_disappears(tmp_path):
    from collections import UserDict
    owner = MemoryBudget(probe=lambda _: None)
    assert MemoryBudget().observe(CUDA_PROVIDER, reading=reading()).known
    tracker = ModelMemory(CUDA_PROVIDER, None, owner=owner)
    feeds = UserDict(input_ids=np.zeros((2, 32), dtype=np.int64))
    with inference_request(deadline=None) as request:
        with MODEL_SCHEDULER.hold(), pytest.raises(AcceleratorError) as caught:
            with tracker.batch(None, feeds):
                pytest.fail('unknown capacity cannot admit multiple rows')
        assert caught.value.code == 'gpu_capacity_unknown'
        assert request.memory_decisions[-1]['rows'] == 2
        feeds['input_ids'] = feeds['input_ids'][:1]
        with MODEL_SCHEDULER.hold(), tracker.batch(None, feeds):
            pass


def test_disabling_the_probe_keeps_the_one_row_attempt_without_sampling(monkeypatch):
    monkeypatch.setenv('DAECORE_RESIDENCY_PROBE', 'off')
    owner = MemoryBudget(probe=lambda _: pytest.fail('disabled memory probe ran'))
    assert owner.reading(CPU_PROVIDER) is None
    observed = owner.observe(CPU_PROVIDER)
    assert not observed.known
    observed.admit(1 << 40, rows=1)


def test_missing_report_withdraws_old_process_credit():
    owner = MemoryBudget()
    owner.observe(CUDA_PROVIDER, reading=reading())
    owner.observe(CUDA_PROVIDER, reading=None)
    rows = next(iter(owner.snapshot()['devices'].values()))['owners']
    assert all(row['used'] is None for row in rows.values())


def test_clock_restart_discards_future_peak_samples():
    clock = [100_000_000_000]
    owner = MemoryBudget(clock=lambda: clock[0])
    owner.observe(CUDA_PROVIDER, reading=reading(used=9000, own=0))
    clock[0] = 2_000_000_000
    result = owner.observe(CUDA_PROVIDER, reading=reading(used=4000, own=0))
    assert result.external_peak_bytes == 4000 and result.available_bytes == 6000


def test_directory_artifact_identity_ignores_unrelated_siblings(tmp_path):
    artifact = tmp_path / 'bundle'
    artifact.mkdir()
    (artifact / 'model.safetensors').write_bytes(b'weights')
    identity = model_identity(artifact)
    (tmp_path / 'unrelated.bin').write_bytes(b'not model data')
    assert model_identity(artifact) == identity
    assert artifact_bytes(artifact) == 7


def test_unknown_host_capacity_replans_a_measured_gpu_batch():
    owner = MemoryBudget(probe=lambda provider: reading() if provider == CUDA_PROVIDER else None)
    tracker = ModelMemory(CUDA_PROVIDER, None, owner=owner)
    feeds = {'input_ids': np.zeros((2, 32), dtype=np.int64)}
    with MODEL_SCHEDULER.hold(), pytest.raises(AcceleratorError) as caught:
        with tracker.batch(None, feeds):
            pytest.fail('unknown host capacity admitted multiple rows')
    assert caught.value.provider == CPU_PROVIDER and caught.value.code == 'gpu_capacity_unknown'
    feeds['input_ids'] = feeds['input_ids'][:1]
    with MODEL_SCHEDULER.hold(), tracker.batch(None, feeds):
        pass
    assert tracker.pressure


def test_sessions_are_admitted_on_what_building_them_cost_not_their_batch_peak(tmp_path):
    artifact = tmp_path / 'model.onnx'
    artifact.write_bytes(b'12345')
    used = [0]
    owner = MemoryBudget(probe=lambda p: reading(provider=p, own=used[0]))
    tracker = ModelMemory(CPU_PROVIDER, artifact, owner=owner)
    with MODEL_SCHEDULER.hold():
        with tracker.construction():
            used[0] = 1000
        with tracker.batch(None, {}):
            used[0] = 3000
    # The batch grew the live session, which stays charged, but not what a new session must find free.
    assert tracker.capacity().resident_bytes == 3000
    assert owner.estimate(CPU_PROVIDER, artifact, adapter='gpu-a') == 1000


def test_an_unmeasured_construction_learns_nothing_from_later_batches(tmp_path):
    artifact = tmp_path / 'model.onnx'
    artifact.write_bytes(b'12345')
    used = [None]
    owner = MemoryBudget(probe=lambda p: None if used[0] is None else reading(provider=p, own=used[0]))
    tracker = ModelMemory(CPU_PROVIDER, artifact, owner=owner)
    with MODEL_SCHEDULER.hold():
        with tracker.construction():
            pass
        used[0] = 0
        with tracker.batch(None, {}):
            used[0] = 3000
    assert owner.estimate(CPU_PROVIDER, artifact, adapter='gpu-a') == 5


def test_probe_env_var_registered():
    """Behavior: DAECORE_RESIDENCY_PROBE must be registered or the typed read
    falls over. Mutation killed: forgetting the registration."""
    from daecore import envconf

    spec = envconf.REGISTRY["DAECORE_RESIDENCY_PROBE"]
    assert spec.type_ is str and spec.default == "auto"
    assert spec.owner is envconf.OwnerCategory.SEARCH
