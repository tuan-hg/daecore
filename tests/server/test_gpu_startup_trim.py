"""Only a quiet Windows daemon can trim its warmed CUDA or Vulkan worker."""
from __future__ import annotations

import sys
import threading
from types import SimpleNamespace

import pytest

from daecore.daemon import drain
from daecore.inference import residency
from daecore.inference.execution import MODEL_SCHEDULER
from daecore.inference.hardware import CPU_PROVIDER, CUDA_PROVIDER, WEBGPU_PROVIDER
from daecore.inference.profile import ModelRole, profile_for_mode
from daecore.inference.role_health import ROLE_HEALTH
from daecore.inference.sessions import model_worker
from daecore.server.boot import common_boot
from daecore.server.lifecycle import get_context
from daecore.server.readiness import POSTURE_RERANKER_FALLBACK
from tests._helpers.boot import boot_stages, isolated_content_plane
from tests.inference.test_model_worker import _echo_after_ready
from tests.server.test_readiness import _require_models
from tests.server.test_readiness import warm as warm


@pytest.mark.parametrize('daemon', [False, True])
def test_only_daemon_boot_marks_readiness_for_trim(monkeypatch, daemon):
    serving = isolated_content_plane(monkeypatch)
    starts = []
    monkeypatch.setattr(serving.readiness, 'begin', lambda **kwargs: starts.append(kwargs.get('daemon', False)))
    common_boot(start_lifecycle_services=daemon)
    assert starts == [daemon]


@pytest.fixture(params=['cuda', 'vulkan'])
def startup(monkeypatch, warm, request):  # noqa: F811
    _require_models(monkeypatch)
    monkeypatch.setattr(residency, 'sys', SimpleNamespace(platform='win32'))
    released = threading.Event()
    released.set()
    profile = profile_for_mode(request.param)
    worker = SimpleNamespace(
        mode=profile.mode,
        generation=7, generation_is_live=lambda generation: generation == 7,
        _closing=False, _lock=threading.Lock(), _released=released, _process=SimpleNamespace(sentinel=1234),
    )
    handles = []
    monkeypatch.setattr(residency, 'empty_working_set', lambda handle: handles.append(handle) or True)
    controller = drain.DrainController()
    monkeypatch.setattr(drain, 'get_controller', lambda: controller)
    ROLE_HEALTH.reset_for_tests()
    try:
        for role in (ModelRole.QUERY_EMBEDDING, ModelRole.RERANKING):
            placement = profile.placement(role)
            generation = 3 if placement.provider == CPU_PROVIDER else worker.generation
            ROLE_HEALTH.succeeded(role, placement.provider, realization=placement.realization,
                                  session=(role.value, generation))
        with monkeypatch.context() as patch:
            patch.setattr(model_worker, '_GPU_WORKER', worker)
            cpu = SimpleNamespace(generation_is_live=lambda generation: generation == 3,
                                  _process=SimpleNamespace(sentinel=5678))
            patch.setattr(model_worker, '_CPU_WORKER', cpu)
            yield worker, handles
    finally:
        ROLE_HEALTH.reset_for_tests()


def _begin(*, daemon=True):
    ready = get_context().readiness
    ready.begin(daemon=daemon)
    result = ready.wait(5)
    assert result.ready, result
    ready.begin(daemon=True)
    return result.posture


def test_daemon_trims_the_existing_worker_once(startup):
    worker, handles = startup
    assert _begin() == 'full'
    assert handles == [1234]
    assert [s for s in boot_stages() if s.endswith('_startup_trim')] == [f'{worker.mode}_startup_trim']


@pytest.mark.parametrize('role', [ModelRole.QUERY_EMBEDDING, ModelRole.RERANKING])
def test_both_roles_need_success_in_a_known_session(startup, role):
    worker, handles = startup
    placement = profile_for_mode(worker.mode).placement(role)
    ROLE_HEALTH.succeeded(role, placement.provider, realization=placement.realization)
    assert _begin() == 'full'
    assert not handles


def test_refused_trim_is_not_retried_or_reported_as_success(monkeypatch, startup):
    _, handles = startup
    monkeypatch.setattr(residency, 'empty_working_set', lambda handle: handles.append(handle) or False)
    assert _begin() == 'full'
    assert handles == [1234]
    assert not any(s.endswith('_startup_trim') for s in boot_stages())


@pytest.mark.parametrize('skip', ['linux', 'darwin', 'proof', 'gone', 'closing', 'cleanup', 'active', 'drain'])
def test_only_idle_live_gpu_generations_qualify(startup, skip):
    worker, handles = startup
    if skip in ('linux', 'darwin'):
        residency.sys.platform = skip
    elif skip == 'gone':
        worker.generation_is_live = lambda generation: False
    elif skip == 'closing':
        worker._closing = True
    elif skip == 'cleanup':
        worker._released.clear()
    elif skip == 'active':
        assert drain.get_controller().try_admit_request()
    elif skip == 'drain':
        drain.get_controller().request_drain()
    assert _begin(daemon=skip != 'proof') == 'full'
    assert not handles


@pytest.mark.parametrize('mismatch', ['mixed', 'stale'])
def test_query_must_match_the_live_search_workers(startup, mismatch):
    worker, handles = startup
    other = 'cuda' if worker.mode == 'vulkan' else 'vulkan'
    mode = other if mismatch == 'mixed' else worker.mode
    placement = profile_for_mode(mode).placement(ModelRole.QUERY_EMBEDDING)
    live = 7 if mode == 'cuda' else 3
    generation = live if mismatch == 'mixed' else 6
    ROLE_HEALTH.succeeded(ModelRole.QUERY_EMBEDDING, placement.provider, realization=placement.realization,
                          session=('query', generation))
    assert _begin() == 'full'
    assert not handles


@pytest.mark.parametrize('startup', ['vulkan'], indirect=True)
@pytest.mark.parametrize('realization', [None, 'metal-fp32'])
def test_webgpu_must_prove_a_vulkan_reranker(startup, realization):
    _, handles = startup
    ROLE_HEALTH.succeeded(ModelRole.RERANKING, WEBGPU_PROVIDER, realization=realization, session=('rerank', 7))
    assert _begin() == 'full'
    assert not handles


@pytest.mark.parametrize('role', [ModelRole.QUERY_EMBEDDING, ModelRole.RERANKING])
def test_a_later_provider_failure_prevents_trim(startup, role):
    worker, handles = startup
    provider = profile_for_mode(worker.mode).placement(role).provider
    assert ROLE_HEALTH.failed(role, RuntimeError('session failed'), provider=provider)
    assert _begin() == 'full'
    assert not handles


def test_fallback_is_ready_without_trim(monkeypatch, startup):
    _, handles = startup
    monkeypatch.setattr(get_context(), 'warmed_posture', lambda: POSTURE_RERANKER_FALLBACK)
    assert _begin() == POSTURE_RERANKER_FALLBACK
    assert not handles


def test_model_work_keeps_priority_over_the_trim(startup):
    _, handles = startup
    with MODEL_SCHEDULER.dispatch(provider=CUDA_PROVIDER, operation='busy'):
        assert _begin() == 'full'
    assert not handles
    assert not MODEL_SCHEDULER.snapshot()['waiting']


def test_transport_in_use_skips_trim(startup):
    worker, handles = startup
    with worker._lock:
        assert _begin() == 'full'
    assert not handles


def test_windows_failure_cannot_break_readiness(monkeypatch, startup):
    worker, handles = startup

    def refused(handle):
        handles.append(handle)
        raise OSError('access denied')

    monkeypatch.setattr(residency, 'empty_working_set', refused)
    assert _begin() == 'full'
    assert handles == [1234]
    assert not worker._lock.locked()
    assert MODEL_SCHEDULER.snapshot()['active'] is None


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows process handle')
def test_real_worker_survives_reclamation(monkeypatch):
    client = model_worker._WorkerClient(worker_main=_echo_after_ready)
    monkeypatch.setattr(model_worker, '_GPU_WORKER', client)
    try:
        _, generation = client.request('before', {}, timeout_sec=5, start=True)
        for role in (ModelRole.QUERY_EMBEDDING, ModelRole.RERANKING):
            ROLE_HEALTH.succeeded(role, CUDA_PROVIDER, session=(role.value, generation))
        assert residency.trim_warmed_gpu_worker() == 'cuda'
        assert client.request('after', {}, timeout_sec=5, start=False) == ('after', generation)
    finally:
        client.shutdown()
        ROLE_HEALTH.reset_for_tests()
