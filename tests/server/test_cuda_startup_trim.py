"""Only a quiet Windows CUDA daemon can trim its warmed worker at startup."""
from __future__ import annotations

import sys
import threading
from types import SimpleNamespace

import pytest

from daecore.daemon import drain
from daecore.inference import residency
from daecore.inference.execution import MODEL_SCHEDULER
from daecore.inference.hardware import CPU_PROVIDER, CUDA_PROVIDER
from daecore.inference.profile import ModelRole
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


@pytest.fixture
def startup(monkeypatch, warm):  # noqa: F811
    _require_models(monkeypatch)
    monkeypatch.setattr(residency, 'sys', SimpleNamespace(platform='win32'))
    released = threading.Event()
    released.set()
    worker = SimpleNamespace(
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
            ROLE_HEALTH.succeeded(role, CUDA_PROVIDER, session=(role.value, worker.generation))
        with monkeypatch.context() as patch:
            patch.setattr(model_worker, '_GPU_WORKER', worker)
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
    _, handles = startup
    assert _begin() == 'full'
    assert handles == [1234]
    assert boot_stages().count('cuda_startup_trim') == 1


@pytest.mark.parametrize('role', [ModelRole.QUERY_EMBEDDING, ModelRole.RERANKING])
def test_both_roles_need_success_in_a_known_session(startup, role):
    _, handles = startup
    ROLE_HEALTH.succeeded(role, CUDA_PROVIDER)
    assert _begin() == 'full'
    assert not handles


def test_refused_trim_is_not_retried_or_reported_as_success(monkeypatch, startup):
    _, handles = startup
    monkeypatch.setattr(residency, 'empty_working_set', lambda handle: handles.append(handle) or False)
    assert _begin() == 'full'
    assert handles == [1234]
    assert 'cuda_startup_trim' not in boot_stages()


@pytest.mark.parametrize('skip', ['other-os', 'proof', 'cpu', 'stale', 'gone', 'closing', 'cleanup', 'active', 'drain'])
def test_only_idle_live_cuda_generations_qualify(startup, skip):
    worker, handles = startup
    if skip == 'other-os':
        residency.sys.platform = 'linux'
    elif skip in ('cpu', 'stale'):
        provider = CPU_PROVIDER if skip == 'cpu' else CUDA_PROVIDER
        ROLE_HEALTH.succeeded(ModelRole.QUERY_EMBEDDING, provider, session=('query', 6 if skip == 'stale' else 7))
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
        assert residency.trim_warmed_cuda_worker()
        assert client.request('after', {}, timeout_sec=5, start=False) == ('after', generation)
    finally:
        client.shutdown()
        ROLE_HEALTH.reset_for_tests()
