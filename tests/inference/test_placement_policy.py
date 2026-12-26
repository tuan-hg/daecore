"""An accelerated realization may borrow CPU only for tiny shape/control work.

Vulkan and CUDA both leave shape assembly and mask construction on CPU. The
proof keeps that an allowance, never a whole-graph fallback, and candidate
preparation runs it on the exact graph and chain a realization serves.
"""
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.inference import assurance_provider, placement
from daecore.inference.accelerator import accelerator_label
from daecore.inference.placement import inspect_placement as placement_failure
from tests._helpers.placement import _FakeSession, fake_ort
from tests._helpers.simulated_host import simulate_host

VULKAN = 'WebGpuExecutionProvider'
CUDA = 'CUDAExecutionProvider'
ROCM = 'ROCMExecutionProvider'
CPU = 'CPUExecutionProvider'


@pytest.fixture(autouse=True)
def registered_vulkan_device(monkeypatch):
    device = SimpleNamespace(ep_name=VULKAN)
    monkeypatch.setattr('daecore.inference.webgpu.registered_devices', lambda: [device])


@pytest.mark.parametrize('lock_fault', [False, True], ids=['unavailable', 'lock-fault'])
def test_admission_refusal_is_not_a_failed_placement_proof(tmp_path, monkeypatch, lock_fault):
    from contextlib import contextmanager

    from daecore._exclusive_lock import ExecutionQueueLockError
    from daecore.inference import execution
    from daecore.inference.failures import AcceleratorError

    @contextmanager
    def refused(*, operation='inference', **_kwargs):
        # A failed queue lock, like unavailable admission, means no proof ran.
        if lock_fault:
            raise ExecutionQueueLockError('control', 13, 5)
        raise AcceleratorError('gpu_queue_timeout', operation=operation)
        yield

    monkeypatch.setattr(execution.MODEL_SCHEDULER, 'hold', refused)
    with pytest.raises(ExecutionQueueLockError if lock_fault else AcceleratorError) as caught:
        placement_failure(tmp_path / 'model.onnx', [CUDA])
    assert lock_fault or caught.value.code == 'gpu_queue_timeout'


def test_construction_capacity_refusal_stays_unavailable_and_recovers(tmp_path, monkeypatch):
    from dataclasses import replace

    from daecore.inference.failures import AcceleratorError
    from daecore.inference.memory_budget import MEMORY_BUDGET, Capacity

    _ort, _np, _options, constructed = fake_ort(
        monkeypatch, tmp_path, realized=[CUDA, CPU], events=[_event(CUDA, 'MatMul')],
    )
    capacity = Capacity(CUDA, 'test', 1024, 0, 0, 0, 0, 1024, 0, 0, 'observed', 1)
    monkeypatch.setattr(MEMORY_BUDGET, 'reading', lambda *_: None)
    monkeypatch.setattr(MEMORY_BUDGET, 'estimate', lambda *a, **kw: 1)
    monkeypatch.setattr(MEMORY_BUDGET, 'observe', lambda *a, **kw: capacity)
    with pytest.raises(AcceleratorError) as caught:
        placement_failure(tmp_path / 'model.onnx', [CUDA, CPU])
    assert caught.value.code == 'gpu_memory_insufficient'
    assert not constructed

    capacity = replace(capacity, available_bytes=1024)
    assert placement_failure(tmp_path / 'model.onnx', [CUDA, CPU]) is None
    assert len(constructed) == 1


def test_a_probe_that_runs_out_of_device_memory_is_unavailable_not_failed(tmp_path, monkeypatch):
    from daecore.inference.failures import AcceleratorError
    from daecore.inference.memory_budget import MEMORY_BUDGET, Capacity

    ort, _np, _options, _constructed = fake_ort(
        monkeypatch, tmp_path, realized=[CUDA, CPU], events=[_event(CUDA, 'MatMul')],
    )

    def exhausted(*_args, **_kwargs):
        raise RuntimeError('CUDA failure 2: out of memory ; GPU=0')

    monkeypatch.setattr(ort, 'InferenceSession', staticmethod(exhausted))
    capacity = Capacity(CUDA, 'test', 1024, 0, 0, 0, 0, 1024, 1024, 0, 'observed', 1)
    monkeypatch.setattr(MEMORY_BUDGET, 'reading', lambda *_: None)
    monkeypatch.setattr(MEMORY_BUDGET, 'estimate', lambda *a, **kw: 1)
    monkeypatch.setattr(MEMORY_BUDGET, 'observe', lambda *a, **kw: capacity)
    with pytest.raises(AcceleratorError) as caught:
        placement_failure(tmp_path / 'model.onnx', [CUDA, CPU])
    assert caught.value.code == 'gpu_allocation_failed' and caught.value.temporary


def test_a_probe_caps_its_cuda_pool_at_what_admission_found(tmp_path, monkeypatch):
    from daecore.inference.memory_budget import MEMORY_BUDGET, Capacity

    _ort, _np, _options, constructed = fake_ort(
        monkeypatch, tmp_path, realized=[CUDA, CPU], events=[_event(CUDA, 'MatMul')],
    )
    # 1,024 MiB to build the session, 1,124 MiB free: its inference may use only the other 100 MiB.
    capacity = Capacity(CUDA, 'test', 8 << 30, 0, 0, 0, 0, 8 << 30, 1124 << 20, 1124 << 20, 'observed', 1)
    monkeypatch.setattr(MEMORY_BUDGET, 'reading', lambda *_: None)
    monkeypatch.setattr(MEMORY_BUDGET, 'estimate', lambda *a, **kw: 1024 << 20)
    monkeypatch.setattr(MEMORY_BUDGET, 'observe', lambda *a, **kw: capacity)

    assert placement_failure(tmp_path / 'model.onnx', [CUDA, CPU]) is None
    [(_path, _sess_options, providers)] = constructed
    [cuda_options] = [entry[1] for entry in providers if isinstance(entry, tuple) and entry[0] == CUDA]
    assert cuda_options['gpu_mem_limit'] == str(1124 << 20)
    assert cuda_options['arena_extend_strategy'] == 'kSameAsRequested'


def test_cpu_placement_proof_owns_the_native_lease_through_disposal(tmp_path, monkeypatch):
    import os
    import sys

    import numpy as np

    from daecore.inference.execution import MODEL_SCHEDULER

    observed = []

    def observe(stage):
        active = MODEL_SCHEDULER.snapshot()['active']
        observed.append((stage, active['executor'][0] if active else None))

    class Session:
        def __init__(self, *args, **kwargs):
            observe('construction')

        def get_inputs(self):
            return []

        def run(self, *args):
            observe('run')
            return [np.asarray([.5])]

        def __del__(self):
            observe('disposal')

    monkeypatch.setitem(sys.modules, 'onnxruntime', SimpleNamespace(
        InferenceSession=Session, disable_telemetry_events=lambda: None))
    monkeypatch.setattr('daecore.inference.providers.session_arguments', lambda *args, **kwargs: {})
    assert placement_failure(tmp_path / 'model.onnx', [CPU]) is None
    assert observed == [(stage, os.getpid()) for stage in ('construction', 'run', 'disposal')]
    assert MODEL_SCHEDULER.snapshot()['active'] is None


@pytest.mark.parametrize('provider,realization,filename', [
    (CUDA, 'cuda-fp16', 'model.onnx'),
    (VULKAN, 'vulkan-fp32', 'model.vulkan.onnx'),
])
def test_doctor_inspection_selects_the_serving_graph_from_a_shared_bundle(
    tmp_path, monkeypatch, provider, realization, filename,
):
    from daecore.inference.model_status import RoleStatus
    from daecore.model_ids import RERANKER_MODEL_ID

    for graph in ('model.onnx', 'model.vulkan.onnx'):
        (tmp_path / graph).write_bytes(b'graph')
    status = RoleStatus(
        'reranker', RERANKER_MODEL_ID, 'managed', True, 'ready',
        realization=realization, location=str(tmp_path),
    )
    monkeypatch.setattr('daecore.inference.model_status.reranker_status', lambda _config: status)
    monkeypatch.setattr('daecore.inference.providers.rerank_providers', lambda: [provider, CPU])
    monkeypatch.setattr('daecore.inference.model.registry.staged_embed_onnx_path', lambda _model: None)
    config = SimpleNamespace(embedder_model='daecore/embeddinggemma-300m-memory-ft-v2',
                             reranker_model=RERANKER_MODEL_ID)

    probed = []
    monkeypatch.setattr(placement, 'placement_failure',
                        lambda path, providers: probed.append((path, providers)))
    first = assurance_provider.inspect_model_execution(config)
    assert probed == [(tmp_path / filename, (provider, CPU))]
    assert not any(row.startswith('reranker:') for row in first.failures)
    (tmp_path / filename).unlink()
    probed.clear()
    second = assurance_provider.inspect_model_execution(config)
    assert not probed
    assert 'reranker: no local graph' in second.failures


@pytest.fixture
def placement_verdict(monkeypatch, tmp_path):
    """Feed an ORT profile through the public placement operation."""
    def prove(events, accelerated):
        fake_ort(monkeypatch, tmp_path, realized=[accelerated, 'CPUExecutionProvider'], events=events)
        return placement_failure(tmp_path / 'model.onnx', [accelerated, 'CPUExecutionProvider'])

    return prove


def _event(provider: str, op_name: str) -> dict:
    return {'args': {'provider': provider, 'op_name': op_name}}


def _shape_event(op_name: str) -> dict:
    return {
        'args': {
            'provider': CPU,
            'op_name': op_name,
            'input_type_shape': [{'int64': [3]}],
            'output_type_shape': [{'int64': [3]}],
        },
    }


def _activation_event(op_name: str) -> dict:
    return {
        'args': {
            'provider': CPU,
            'op_name': op_name,
            'input_type_shape': [{'float': [1, 128, 768]}],
            'output_type_shape': [{'float': [1, 128, 768]}],
        },
    }


@pytest.mark.parametrize('accelerated', [VULKAN, CUDA])
def test_profile_requires_real_work_on_the_accelerated_provider(placement_verdict, accelerated):
    assert placement_verdict([_shape_event('Concat')], accelerated) == (
        f'no node ran on {accelerated}'
    )


@pytest.mark.parametrize('accelerated', [VULKAN, CUDA])
def test_profile_allows_tiny_shape_ops_beside_accelerated_compute(placement_verdict, accelerated):
    assert placement_verdict([
        _event(accelerated, 'MatMul'),
        _shape_event('Concat'),
        _shape_event('Reshape'),
    ], accelerated) is None


@pytest.mark.parametrize('accelerated', [VULKAN, CUDA])
def test_profile_rejects_substantive_cpu_compute(placement_verdict, accelerated):
    assert placement_verdict([
        _event(accelerated, 'MatMul'),
        _activation_event('Softmax'),
    ], accelerated) == 'Softmax ran on CPU over model tensors'


def test_profile_rejects_work_on_a_provider_outside_the_proved_chain(placement_verdict):
    """Vulkan nodes prove nothing about a CUDA chain, and vice versa."""
    assert placement_verdict([_event(VULKAN, 'MatMul')], CUDA) == (
        f'MatMul ran on {VULKAN}, outside the proved chain'
    )


@pytest.mark.parametrize('chain', [[VULKAN, CPU], [CUDA, CPU], [ROCM, CPU], [CPU], []])
def test_every_accelerated_lead_requires_profile_evidence(monkeypatch, tmp_path, chain):
    _ort, _np, options, _constructed = fake_ort(
        monkeypatch, tmp_path, realized=chain, events=[],
    )
    reason = placement_failure(tmp_path / 'model.onnx', chain)
    if chain and chain[0] != CPU:
        assert reason == f'no node ran on {chain[0]}'
        assert options.enable_profiling is True
    else:
        assert reason is None
        assert not hasattr(options, 'enable_profiling')


@pytest.mark.parametrize('platform,label', [('linux', 'Vulkan'), ('darwin', 'Metal')])
def test_labels_come_from_the_shared_provider_table(monkeypatch, platform, label):
    from types import SimpleNamespace

    from daecore import runtime_contracts

    monkeypatch.setattr(runtime_contracts, 'sys', SimpleNamespace(platform=platform))
    assert accelerator_label(VULKAN) == label
    assert accelerator_label(CUDA) == 'CUDA'
    assert accelerator_label(ROCM) == 'ROCm'
    assert accelerator_label('FutureExecutionProvider') == 'Future'


def test_a_provider_that_did_not_load_is_an_environment_fault(
    monkeypatch, tmp_path,
):
    """ONNX Runtime quietly builds a CPU session when a provider library
    fails to load; that must not read as misplaced work."""
    fake_ort(
        monkeypatch, tmp_path, realized=[CPU], events=[_event(CPU, 'MatMul')],
    )

    assert placement_failure(tmp_path / 'model.onnx', [VULKAN, CPU]) == (
        f"{VULKAN} did not load; the session fell back to ['{CPU}']"
    )


def test_a_strict_chain_is_proved_with_cpu_fallback_disabled(
    monkeypatch, tmp_path,
):
    """A realization without a CPU allowance serves from a session that
    refuses to build when any node needs CPU; the proof is no looser."""
    ort, np, options, _constructed = fake_ort(
        monkeypatch, tmp_path, realized=[VULKAN], events=[_event(VULKAN, 'MatMul')],
    )

    assert placement_failure(tmp_path / 'model.onnx', [VULKAN]) is None
    assert options.entries == {'session.disable_cpu_ep_fallback': '1'}
    assert options.log_severity_level == 3 and options.enable_profiling is True
    assert not Path(options.profile_file_prefix).parent.exists()


def test_a_fault_after_the_graph_ran_is_a_reason_not_a_traceback(
    monkeypatch, tmp_path,
):
    """An output the probe cannot judge (here, text) fails inside the guard
    like a fault before the run, so the session is released and the temp
    directory can drop instead of a traceback keeping both alive."""
    ort, np, _options, _constructed = fake_ort(
        monkeypatch, tmp_path, realized=[VULKAN], events=[_event(VULKAN, 'MatMul')],
    )
    monkeypatch.setattr(
        _FakeSession, 'run', lambda self, names, feeds: [np.array(['text'])],
    )

    reason = placement_failure(tmp_path / 'model.onnx', [VULKAN])
    assert reason is not None
    assert reason == 'the probe could not run: unexpected error'
    assert not Path(_options.profile_file_prefix).parent.exists()


@pytest.mark.parametrize('known_capacity', [False, True])
def test_constructor_failure_releases_native_handle_before_scratch_cleanup(monkeypatch, tmp_path, known_capacity):
    from daecore.inference.failures import AcceleratorError
    from daecore.inference.memory_budget import MEMORY_BUDGET, Capacity

    ort, _np, options, _constructed = fake_ort(
        monkeypatch, tmp_path, realized=[CUDA, CPU], events=[],
    )
    released = []
    class BrokenSession:
        def __init__(self, *args, **kwargs):
            self.handle = open(options.profile_file_prefix + '.json', 'wb')
            raise RuntimeError('native constructor failed after opening its profile')

        def __del__(self):
            self.handle.close()
            released.append(True)

    monkeypatch.setattr(ort, 'InferenceSession', BrokenSession)
    monkeypatch.setattr(MEMORY_BUDGET, 'reading', lambda *_: None)
    monkeypatch.setattr(MEMORY_BUDGET, 'estimate', lambda *a, **kw: 1)
    capacity = Capacity(CUDA, 'test', 1024, 0, 0, 0, 0, 1024,
                        1024 if known_capacity else None, 1024, 'observed', 1)
    monkeypatch.setattr(MEMORY_BUDGET, 'observe', lambda *a, **kw: capacity)
    with pytest.raises(AcceleratorError) as caught:
        placement_failure(tmp_path / 'model.onnx', [CUDA, CPU], scratch_root=tmp_path)
    assert caught.value.code == 'gpu_provider_failed'
    assert caught.value.evidence.stage == 'construction'
    assert released == [True]
    assert not list(tmp_path.glob('placement-*'))


def test_a_chain_with_a_cpu_allowance_keeps_fallback_enabled(
    monkeypatch, tmp_path,
):
    from daecore.inference import webgpu

    # The plugin names its native backend from the platform it runs on.
    simulate_host(monkeypatch, 'linux', modules=(webgpu,))
    ort, np, options, constructed = fake_ort(
        monkeypatch, tmp_path, realized=[VULKAN, CPU],
        events=[_event(VULKAN, 'MatMul'), _shape_event('Concat')],
    )

    assert placement_failure(tmp_path / 'model.onnx', [VULKAN, CPU]) is None
    assert options.entries == {}
    assert constructed[0][2] is None
    assert options.devices[0].ep_name == VULKAN
    assert options.device_options['dawnBackendType'] == 'Vulkan'


@pytest.mark.parametrize('failure', ['placement', 'unavailable', 'provider'])
def test_doctor_inspection_carries_each_failing_role_with_its_reason(
    monkeypatch, tmp_path, failure,
):
    """Doctor's model probe must be able to say WHY a graph failed; a
    placement verdict and a graph that would not run are different faults."""
    from daecore.inference.model_status import RoleStatus
    from daecore.model_ids import RERANKER_MODEL_ID

    reranker = tmp_path / 'model.onnx'
    reranker.write_bytes(b'graph')
    monkeypatch.setattr('daecore.inference.model.registry.staged_embed_onnx_path', lambda _: None)
    monkeypatch.setattr('daecore.inference.model_status.reranker_status', lambda _: RoleStatus(
        'reranker', RERANKER_MODEL_ID, 'managed', True, 'ready',
        realization='cuda-fp16', location=str(tmp_path)))
    monkeypatch.setattr('daecore.inference.providers.rerank_providers', lambda: [CUDA, CPU])
    config = SimpleNamespace(embedder_model='daecore/embeddinggemma-300m-memory-ft-v2',
                             reranker_model=RERANKER_MODEL_ID)
    from daecore.assurance.providers import ObservationUnavailable
    from daecore.inference.failures import AcceleratorError

    probed = []
    def probe(path, providers):
        probed.append(path)
        if failure == 'unavailable':
            raise AcceleratorError('gpu_memory_insufficient')
        if failure == 'provider':
            raise AcceleratorError('gpu_provider_failed')
        return 'Softmax ran on CPU over model tensors'
    monkeypatch.setattr(placement, 'placement_failure', probe)

    if failure == 'unavailable':
        with pytest.raises(ObservationUnavailable) as caught:
            assurance_provider.inspect_model_execution(config)
        assert caught.value.reason_code == 'model_probe_unavailable'
        assert 'GPU memory' in caught.value.details[0]
        assert 'corpus-embedder: no local graph' in caught.value.details
        assert probed == [reranker]
        return

    report = assurance_provider.inspect_model_execution(config)

    assert report.probed_models == 2
    assert report.failed_models == 2
    reason = ('Softmax ran on CPU over model tensors' if failure == 'placement'
              else AcceleratorError('gpu_provider_failed').user_message)
    assert report.failures == (
        'corpus-embedder: no local graph',
        f'reranker: {reason}',
    )


class _Instance:
    def __init__(self, required: str | None, *, cpu_allowance: bool):
        self.batch_size = 2
        self._geometry = None
        self._batch_lock = __import__("threading").Lock()
        self.required_provider = required
        self.include_cpu_control_provider = cpu_allowance
        self.weights_path = 'managed/model.onnx'

    def rerank(self, _query, passages, **_kwargs):
        return [0.5] * len(passages)


def _serve(monkeypatch, required: str | None, *, cpu_allowance=True, failure=None):
    """Serve one fake reranker; returns the probes made and a weak handle."""
    probes = []
    handle = {}

    def _make(**_kwargs):
        instance = _Instance(required, cpu_allowance=cpu_allowance)
        handle['ref'] = weakref.ref(instance)
        return instance

    def _placement_failure(path, providers):
        probes.append((Path(path), tuple(providers), handle['ref']() is None))
        return failure

    monkeypatch.setattr('daecore.inference.roles.lora_reranker.make_reranker', _make)
    monkeypatch.setattr(
        'daecore.inference.providers.rerank_providers',
        lambda: [required or CPU, CPU],
    )
    monkeypatch.setattr(
        'daecore.inference.placement.placement_failure',
        _placement_failure,
    )
    return probes


@pytest.mark.parametrize('required', [VULKAN, CUDA, ROCM])
def test_prepare_reranker_proves_the_declared_chain_on_the_served_graph(
    monkeypatch, required,
):
    """The proof covers every accelerator a realization may require, and it
    runs after the serving session is released so a CUDA graph is never
    resident on the device twice."""
    from daecore.inference import model_preparation as prepare

    probes = _serve(monkeypatch, required)

    prepare.prepare_reranker('daecore/ettin-150m-memory-reranker-ft-v1')

    assert probes == [(Path('managed/model.onnx'), (required, CPU), True)]


def test_prepare_reranker_proves_a_strict_realization_without_cpu(monkeypatch):
    """A realization that declares no CPU allowance is proved without one."""
    from daecore.inference import model_preparation as prepare

    probes = _serve(monkeypatch, CUDA, cpu_allowance=False)

    prepare.prepare_reranker('daecore/ettin-150m-memory-reranker-ft-v1')

    assert probes == [(Path('managed/model.onnx'), (CUDA,), True)]


def test_prepare_reranker_skips_the_proof_for_a_cpu_only_realization(monkeypatch):
    from daecore.inference import model_preparation as prepare

    probes = _serve(monkeypatch, None)

    prepare.prepare_reranker('daecore/ettin-150m-memory-reranker-ft-v1')

    assert probes == []


@pytest.mark.parametrize(
    'required, label', [(VULKAN, 'Vulkan'), (CUDA, 'CUDA'), (ROCM, 'ROCm')],
)
def test_prepare_reranker_refuses_with_the_probe_reason(
    monkeypatch, required, label,
):
    simulate_host(monkeypatch, 'linux')
    from daecore.inference import model_preparation as prepare

    _serve(monkeypatch, required, failure='Softmax ran on CPU over model tensors')

    with pytest.raises(
        RuntimeError,
        match=f'reranker {label} placement probe: Softmax ran on CPU over model',
    ):
        prepare.prepare_reranker('daecore/ettin-150m-memory-reranker-ft-v1')


def test_a_graph_that_runs_but_answers_no_number_is_refused(tmp_path):
    """Matching bytes cannot prove a session still answers after a runtime change."""
    import onnx
    from onnx import TensorProto, helper

    graph = helper.make_graph(
        [helper.make_node('Add', ['x', 'nan'], ['y'])], 'nan-graph',
        [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info('y', TensorProto.FLOAT, [1])],
        initializer=[helper.make_tensor('nan', TensorProto.FLOAT, [1], [float('nan')])],
    )
    path = tmp_path / 'model.onnx'
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)], ir_version=8), str(path))

    assert 'the graph produced empty or non-finite outputs' in placement.placement_failure(path, [CPU])
