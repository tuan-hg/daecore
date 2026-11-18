"""Query units the configured route cannot serve run whole on an approved CPU view.

The owner is driven directly with fake model views: the route decision, the
build lane, borrowing and release are what is under test, not inference.
"""
from __future__ import annotations

import threading
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest

from daecore import read_posture
from daecore._exclusive_lock import ExecutionQueueLockError
from daecore.inference import execution
from daecore.inference.failures import AcceleratorError, FailureEvidence
from daecore.inference.profile import COMPATIBILITY_CONTRACTS, ModelRole, profile_for_mode
from daecore.inference.role_health import ROLE_HEALTH
from daecore.model_ids import EMBEDDER_MODEL_ID
from daecore.server import model_residency
from daecore.server.model_residency import ModelResidency
from daecore.server.work import ServingClosed
from tests._helpers.execution_profile import write_execution_profile

CPU, CUDA = 'CPUExecutionProvider', 'CUDAExecutionProvider'
# The contract a CUDA profile's index is built under; it approves CPU queries.
CUDA_CONTRACT = profile_for_mode('cuda').embedding_compatibility


def _worker_fault():
    return AcceleratorError('gpu_worker_suspect', provider=CUDA, operation='run_session',
                            evidence=FailureEvidence(scope='worker', worker_generation=1, attempt_id='a-1'))


class _View:
    def __init__(self, providers, role):
        self.providers, self.role = list(providers), role
        self.realized_provider = self.providers[0]
        self.input_spec = SimpleNamespace(model_id=EMBEDDER_MODEL_ID)
        self.execution_identity = (tuple(self.providers), id(self))
        self.fault = None
        self.units = 0
        self.closed = False

    def close(self):
        self.closed = True


class _Models:
    """Builds the views the residency asks for; a GPU chain is the configured route.

    ``lane_error``, when set, is what starting a background build lane raises.
    """

    def __init__(self):
        self.lane_error = None
        self.built = []
        self.gpu_fault = None
        self.cpu_gate = None
        self.cpu_fault = None
        self.cpu_realized = None

    def __call__(self, *, providers, model_id, role=None, **_kwargs):
        if providers[0] == CPU:
            if self.cpu_gate is not None:
                assert self.cpu_gate.wait(10)
            if self.cpu_fault is not None:
                raise self.cpu_fault
        elif self.gpu_fault is not None:
            raise self.gpu_fault
        view = _View(providers, role)
        if providers[0] == CPU and self.cpu_realized is not None:
            view.realized_provider = self.cpu_realized
        self.built.append(view)
        return view

    def of(self, provider):
        return [view for view in self.built if view.providers[0] == provider]


@pytest.fixture
def served(monkeypatch):
    write_execution_profile('cuda')
    models = _Models()
    monkeypatch.setattr(model_residency, 'make_embedder', models)
    monkeypatch.setattr('daecore.retrieval.embedders.make_embedder', models)
    monkeypatch.setattr('daecore.inference.model.registry.register_embed_model', lambda *_a, **_kw: None)
    monkeypatch.setattr(model_residency, 'query_path_providers', lambda: [CUDA, CPU])
    contract = [CUDA_CONTRACT.contract_id]
    lanes = []

    def run_background(name, operation):
        if models.lane_error is not None:
            raise models.lane_error
        lane = threading.Thread(target=operation, name=name, daemon=True)
        lanes.append(lane)
        lane.start()
        return True

    residency = ModelResidency(
        config=lambda: SimpleNamespace(embedder_model=EMBEDDER_MODEL_ID), ensure_open=lambda: None,
        model_build_lock=threading.Lock(), singleton_lock=threading.RLock(), keep_failed_close=lambda _v: None,
        served_contract=lambda: contract[0], run_background=run_background,
    )
    yield residency, models, contract
    for lane in lanes:
        lane.join(10)


def _unit(residency, *, inference=True):
    """A query unit: one whole batch on one view, recorded as a real view records it."""
    def unit(view):
        if view.fault is not None:
            raise view.fault
        if inference:
            view.units += 1
            ROLE_HEALTH.succeeded(view.role, view.realized_provider)
            residency.mark_primed(view)
        return view.providers[0]
    return unit


def test_a_unit_the_configured_route_cannot_serve_runs_whole_on_the_approved_cpu_view(served):
    residency, models, _contract = served
    assert residency.run_query(_unit(residency)) == CUDA
    gpu = models.of(CUDA)[0]
    gpu.fault = _worker_fault()
    with execution.inference_request(deadline=None) as budget:
        assert residency.run_query(_unit(residency)) == CPU
    # A request served whole on an approved alternative is a normal result: it names no failure.
    assert budget.failures == []
    (cpu,) = models.of(CPU)
    assert cpu.providers == [CPU] and cpu.role == ModelRole.QUERY_EMBEDDING and cpu.units == 1
    assert residency.query_serving() == (True, ('fp32-cpu', CPU))
    assert gpu.role == ModelRole.QUERY_EMBEDDING
    # Health keeps the configured route's failure; serving elsewhere does not heal it.
    assert ROLE_HEALTH.evidence(ModelRole.QUERY_EMBEDDING).failure_on(CUDA).code == 'gpu_worker_suspect'


@pytest.mark.parametrize('fault', [
    AcceleratorError('gpu_request_deadline', provider=CUDA),
    AcceleratorError('gpu_queue_timeout', provider=CUDA),
    AcceleratorError('gpu_capacity_unknown', provider=CUDA),
    ValueError('the caller sent a malformed query'),
    ExecutionQueueLockError('control', 13, 5),
    RuntimeError('an untyped failure'),
], ids=['deadline', 'queue', 'unknown-capacity', 'input', 'queue-lock', 'untyped'])
def test_a_fault_no_alternative_can_help_never_falls_back(served, fault):
    residency, models, _contract = served
    residency.run_query(_unit(residency))
    models.of(CUDA)[0].fault = fault
    with pytest.raises(type(fault)) as caught:
        residency.run_query(_unit(residency))
    assert caught.value is fault and models.of(CPU) == []


@pytest.mark.parametrize('stamped', [None, 'an-unregistered-contract', 'cuda-queries-only'])
@pytest.mark.parametrize('built', [False, True], ids=['unbuilt', 'built'])
def test_no_fallback_serves_unless_the_served_index_approves_it(served, stamped, built, monkeypatch):
    residency, models, contract = served
    residency.run_query(_unit(residency))
    fault = models.of(CUDA)[0].fault = _worker_fault()
    if built:
        assert residency.run_query(_unit(residency)) == CPU
    if stamped == 'cuda-queries-only':
        monkeypatch.setitem(COMPATIBILITY_CONTRACTS, stamped, replace(
            CUDA_CONTRACT, contract_id=stamped, approved_query_realizations=('fp32-cuda',)))
    contract[0] = stamped
    # A generation served now that does not approve it is never queried with it, nor reported serving.
    with pytest.raises(AcceleratorError) as caught:
        residency.run_query(_unit(residency))
    assert caught.value is fault and len(models.of(CPU)) == int(built)
    assert residency.query_serving() == (True, None)
    assert all(view.units == int(built) for view in models.of(CPU))


def test_a_service_starting_with_its_configured_route_dead_serves_and_reads_warm(served):
    residency, models, _contract = served
    models.gpu_fault = _worker_fault()
    assert residency.serving_view() == (None, False)
    # Warm-up waits for the build, then the duplicate check uses what served.
    assert residency.run_query(_unit(residency), wait=True) == CPU
    (cpu,) = models.of(CPU)
    assert residency.serving_view() == (cpu, True)
    assert residency.run_query(_unit(residency), served_only=True) == CPU
    assert cpu.units == 2


def test_the_fallback_is_released_once_the_configured_route_serves_or_its_last_holder_leaves(served):
    residency, models, _contract = served
    models.gpu_fault = _worker_fault()
    residency.run_query(_unit(residency), wait=True)
    (cpu,) = models.of(CPU)
    models.gpu_fault = None
    with residency.held_serving_view() as held:
        assert held is cpu
        assert residency.run_query(_unit(residency)) == CUDA
        assert not cpu.closed, 'a frozen read still holds the fallback'
    # The read that held it releases it as it ends; no later query is needed.
    assert cpu.closed and residency.serving_view() == (models.of(CUDA)[0], True)


def test_a_unit_that_ran_no_inference_on_the_configured_route_keeps_the_fallback(served):
    residency, models, _contract = served
    residency.run_query(_unit(residency))
    gpu = models.of(CUDA)[0]
    gpu.fault = _worker_fault()
    residency.run_query(_unit(residency))
    (cpu,) = models.of(CPU)
    gpu.fault = None
    # A query with nothing to embed proves nothing about the configured route.
    residency.run_query(_unit(residency, inference=False))
    assert not cpu.closed
    residency.run_query(_unit(residency))
    assert cpu.closed


def test_a_first_fallback_load_that_outlasts_its_request_serves_the_next_one(served):
    residency, models, _contract = served
    residency.run_query(_unit(residency))
    models.of(CUDA)[0].fault = _worker_fault()
    models.cpu_gate = threading.Event()
    with execution.inference_request(deadline=time.perf_counter() + 0.3):
        with pytest.raises(AcceleratorError) as caught:
            residency.run_query(_unit(residency))
    assert caught.value.code == 'gpu_request_deadline'
    models.cpu_gate.set()
    assert residency.run_query(_unit(residency)) == CPU
    assert len(models.of(CPU)) == 1, 'the load the first request started is the one that serves'


def test_a_build_lane_refused_at_shutdown_leaves_later_units_free_to_start_one(served):
    residency, models, _contract = served
    residency.run_query(_unit(residency))
    models.of(CUDA)[0].fault = _worker_fault()
    models.lane_error = ServingClosed('the daemon is stopping; background work cannot start')
    with pytest.raises(ServingClosed):
        residency.run_query(_unit(residency))
    models.lane_error = None
    # Bounded, so a build left marked as started fails here instead of waiting forever.
    with execution.inference_request(deadline=time.perf_counter() + 5):
        assert residency.run_query(_unit(residency)) == CPU


def test_a_fallback_that_cannot_load_reports_its_own_failure_and_the_route_it_replaced(served):
    residency, models, _contract = served
    residency.run_query(_unit(residency))
    models.of(CUDA)[0].fault = _worker_fault()
    models.cpu_fault = AcceleratorError('gpu_memory_insufficient', provider=CPU, operation='session construction')
    with execution.inference_request(deadline=None) as budget:
        with pytest.raises(AcceleratorError) as caught:
            residency.run_query(_unit(residency))
    assert (caught.value.code, caught.value.provider) == ('gpu_memory_insufficient', CPU)
    assert [(failure.code, failure.provider) for failure in budget.failures] == [('gpu_worker_suspect', CUDA)]


def test_a_fallback_that_did_not_build_as_approved_is_closed_and_never_queried(served):
    residency, models, _contract = served
    residency.run_query(_unit(residency))
    models.of(CUDA)[0].fault = _worker_fault()
    models.cpu_realized = 'AnotherExecutionProvider'
    with pytest.raises(AcceleratorError, match='did not build as approved') as caught:
        residency.run_query(_unit(residency))
    assert (caught.value.code, caught.value.provider) == ('gpu_provider_failed', CPU)
    (cpu,) = models.of(CPU)
    assert cpu.closed and cpu.units == 0


def test_a_frozen_read_never_builds_a_fallback(served):
    residency, models, _contract = served
    residency.run_query(_unit(residency))
    fault = models.of(CUDA)[0].fault = _worker_fault()
    with read_posture.bind(object()), pytest.raises(AcceleratorError) as caught:
        residency.run_query(_unit(residency))
    assert caught.value is fault and models.of(CPU) == []


def test_a_saved_texts_vector_from_the_cpu_view_is_never_handed_to_projection(monkeypatch):
    """Projection takes a hand-over only from its own view's execution; a CPU
    fallback's vector is refused, so projection embeds it with its own producer."""
    import numpy as np

    from daecore.inference.model.registry import EMBED_MODEL_SPECS, RealizationGeometry
    from daecore.inference.roles import embedding
    from daecore.server._embedding_handoff import EmbeddingHandoff

    class Encoder:
        def __init__(self, *_args, **_kwargs):
            self.model = SimpleNamespace(execution_identity=('session', 1))

    monkeypatch.setattr(embedding, '_RoleEncoder', Encoder)
    geometry = RealizationGeometry(max_tokens=1024, floor_rows=1, max_rows=4, bytes_per_row_token=1,
                                   reference_ms_per_row=1)
    spec = replace(next(iter(EMBED_MODEL_SPECS.values())), batch_geometry=((CUDA, geometry), (CPU, geometry)))
    gpu, cpu = (embedding.ManagedTextEmbedding(spec, providers=providers, threads=1, specific_model_path='fixture')
                for providers in ([CUDA, CPU], [CPU]))
    handoff = EmbeddingHandoff()
    handoff.put('saved text', cpu.execution_identity, np.ones(4, dtype=np.float32), dimension=4, record_id='m')
    assert handoff.take('saved text', gpu.execution_identity, dimension=4) is None
