"""Daemon recall readiness: one coordinator, one completion event, one gate.

``ReadinessCoordinator`` decides once whether an installation owes model
preparation, drives the critical warm-up off the request path, and classifies
what actually opened into the posture every client then waits on. These tests
pin that classification and the admission gate that reads it:

- a never-prepared installation serves memory and lexical evidence at once and
  never touches model assets;
- a stamped execution-profile record makes the embedder bundle a requirement,
  so missing or unverified bytes are a terminal refusal naming ``daecore models
  prepare`` — never a retryable cold-start mode;
- a recall arriving during ordinary cached warm-up waits on the one completion
  event for a bounded slice of its tool deadline instead of being refused for a
  blind retry.

The gate is armed only by the daemon serve path, so every gate test arms the
module flag explicitly and lets ``monkeypatch`` restore it.
"""
from __future__ import annotations

import asyncio
import threading
import time
import types

import anyio
import pytest
from mcp.shared.exceptions import MCPError

from daecore.inference.profile import PROFILE_STATE_REPAIR
from daecore.relay_support import protocol
from daecore.relay_support.protocol import MODEL_REPAIR_COMMAND
from daecore.server import content_access, readiness, tool_requests, tool_runtime
from daecore.server.lifecycle import get_context as serving_context
from daecore.server.tool_codes import MCP_TOOL_TIMEOUT_ERROR_CODE, MCP_TOOL_WARMING_ERROR_CODE
from tests._helpers.reranking import RerankerSession
from tests._helpers.search_membership import memory_store_stub

_BUNDLE = object()
"""Opaque stand-in for a resolved embedder bundle; only identity matters."""


class _Warm:
    """Drive the coordinator's warm thread from the test.

    ``blocking`` parks the thread so a test can observe the warming phase (and
    the bounded gate wait) deterministically instead of racing the thread.
    """

    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()
        self.calls = 0
        self.raises: Exception | None = None
        self.blocking = False
        self.ready = False

    def warmup(self) -> None:
        self.calls += 1
        self.started.set()
        if self.blocking:
            self.release.wait(timeout=10)
        if self.raises is not None:
            raise self.raises
        self.ready = True


def _pin_profile(monkeypatch, provenance: str) -> None:
    """Pin the profile authority the posture resolver asks at call time."""
    from daecore.inference import profile as execution_profile

    monkeypatch.setattr(
        execution_profile, 'active_profile', lambda *_a, **_k: execution_profile.ActiveProfile(execution_profile.FLOOR_PROFILE, provenance, None, None),
    )


def _pin_bundle(monkeypatch, *, ready: bool, bundle: object = _BUNDLE) -> None:
    """Resolve the required embedder to a verified/unverified/native bundle."""
    from daecore.inference.model import assets, registry

    monkeypatch.setattr(
        serving_context(),
        'config',
        lambda: types.SimpleNamespace(embedder_model='test/embedder'),
    )
    monkeypatch.setattr(registry, 'embed_bundle', lambda _model: bundle)
    monkeypatch.setattr(assets, 'bundle_ready', lambda _bundle: ready)


def _require_models(monkeypatch) -> None:
    """A stamped record whose required bundle is installed and verified."""
    _pin_profile(monkeypatch, 'record')
    _pin_bundle(monkeypatch, ready=True)


def test_required_readiness_settles_if_warm_worker_cannot_start(monkeypatch):
    _require_models(monkeypatch)
    monkeypatch.setattr(
        threading.Thread,
        'start',
        lambda _thread: (_ for _ in ()).throw(RuntimeError('thread unavailable')),
    )
    coordinator = serving_context().readiness

    coordinator.begin()

    snapshot = coordinator.snapshot()
    assert snapshot.phase == readiness.PHASE_FAILED
    assert snapshot.failure_class == readiness.FAILURE_STARTUP
    assert snapshot.repair == 'daecore doctor'


@pytest.fixture
def warm(monkeypatch, request):
    """Replace the warm thread's real work with a test-driven harness."""

    harness = _Warm()
    monkeypatch.setattr(serving_context(), 'warm', harness.warmup)
    monkeypatch.setattr(
        serving_context(), 'cold_component', lambda: None if harness.ready else 'recall-path',
    )
    monkeypatch.setattr(serving_context(), 'warmed_posture', lambda: readiness.POSTURE_FULL)
    # Classifier warmth is deliberately noncritical background work; keeping it
    # out means no test pays for (or hangs on) a real ONNX session open.
    # A parked warm thread must never outlive its test.
    request.addfinalizer(harness.release.set)
    return harness


@pytest.mark.parametrize('provenance,failure', [
    ('unconfigured', None), ('record', readiness.FAILURE_MODELS_MISSING),
    ('pending-candidate', readiness.FAILURE_MODELS_MISSING),
    ('novel-state', readiness.FAILURE_MODELS_MISSING),
    ('corrupt', readiness.FAILURE_PROFILE_INVALID),
])
def test_profile_provenance_controls_model_requirements(monkeypatch, warm, provenance, failure):
    _pin_profile(monkeypatch, provenance)
    _pin_bundle(monkeypatch, ready=False)
    coordinator = serving_context().readiness
    coordinator.begin()
    snapshot = coordinator.wait(5)
    assert snapshot.failure_class == failure
    assert snapshot.ready is (failure is None)
    if failure is None:
        assert snapshot.posture == readiness.POSTURE_MODEL_FREE
    assert warm.calls == 0


def test_unmanaged_model_proves_itself_by_opening_without_a_bundle_check(monkeypatch, warm):
    from daecore.inference.model import assets

    _pin_profile(monkeypatch, 'record')
    _pin_bundle(monkeypatch, ready=False, bundle=None)
    monkeypatch.setattr(assets, 'bundle_ready', lambda _bundle: pytest.fail('unmanaged model has no bundle'))
    coordinator = serving_context().readiness
    coordinator.begin()
    assert coordinator.wait(5).ready
    assert warm.calls == 1


class CoordinatorPostureTests:
    """`begin` settles the posture the whole attachment boundary waits on."""

    def test_a_never_prepared_installation_is_ready_immediately(
        self, monkeypatch, warm,
    ):
        _pin_profile(monkeypatch, 'unconfigured')
        coordinator = serving_context().readiness

        coordinator.begin()

        snap = coordinator.snapshot()
        assert snap.phase == readiness.PHASE_READY
        assert snap.posture == readiness.POSTURE_MODEL_FREE
        assert snap.failure_class is None
        assert not warm.started.is_set()
        assert warm.calls == 0

    def test_missing_required_bytes_fail_readiness_with_the_prepare_repair(
        self, monkeypatch, warm,
    ):
        _pin_profile(monkeypatch, 'record')
        _pin_bundle(monkeypatch, ready=False)
        coordinator = serving_context().readiness

        coordinator.begin()

        # Bundle verification runs on the warm thread (a stamp-miss re-hash
        # must not block the pre-bind boot path), so wait for the terminal.
        snap = coordinator.wait(5.0)
        assert snap.phase == readiness.PHASE_FAILED
        assert snap.failure_class == readiness.FAILURE_MODELS_MISSING
        assert snap.repair == MODEL_REPAIR_COMMAND
        assert 'test/embedder' in snap.detail

    def test_a_corrupt_profile_record_fails_before_the_warm_thread(
        self, monkeypatch, warm,
    ):
        _pin_profile(monkeypatch, 'corrupt')
        coordinator = serving_context().readiness

        coordinator.begin()

        snap = coordinator.snapshot()
        assert snap.phase == readiness.PHASE_FAILED
        assert snap.failure_class == readiness.FAILURE_PROFILE_INVALID
        assert snap.repair == PROFILE_STATE_REPAIR
        assert 'unreadable' in snap.detail
        assert not warm.started.wait(timeout=0.2)

    def test_an_integrity_failure_attempts_no_model_work_at_all(
        self, monkeypatch, warm,
    ):
        """Preparation belongs to install/update, never to a serving daemon."""
        _pin_profile(monkeypatch, 'record')
        _pin_bundle(monkeypatch, ready=False)

        serving_context().readiness.begin()

        assert not warm.started.wait(timeout=0.2)
        assert warm.calls == 0

    def test_a_bundle_verification_fault_fails_closed(
        self, monkeypatch, warm,
    ):
        _pin_profile(monkeypatch, 'record')
        from daecore.inference.model import assets

        _pin_bundle(monkeypatch, ready=True)
        monkeypatch.setattr(assets, 'bundle_ready',
                            lambda _bundle: (_ for _ in ()).throw(OSError('bundle manifest unreadable')))

        coordinator = serving_context().readiness
        coordinator.begin()
        snap = coordinator.wait(5.0)

        assert snap.phase == readiness.PHASE_FAILED
        assert snap.failure_class == readiness.FAILURE_MODELS_MISSING
        assert snap.repair == MODEL_REPAIR_COMMAND
        assert 'bundle manifest unreadable' in (snap.detail or '')
        assert warm.calls == 0

    def test_a_locked_store_fails_readiness_with_the_doctor_repair(
        self, monkeypatch, warm,
    ):
        _pin_profile(monkeypatch, 'record')
        coordinator = serving_context().readiness

        coordinator.begin(locked_reason='master key unavailable')

        snap = coordinator.snapshot()
        assert snap.phase == readiness.PHASE_FAILED
        assert snap.failure_class == readiness.FAILURE_LOCKED
        assert snap.detail == 'master key unavailable'
        assert snap.repair == 'daecore doctor'
        assert warm.calls == 0

    def test_an_unreadable_profile_fails_closed_instead_of_claiming_model_free(
        self, monkeypatch, warm,
    ):
        """An I/O fault cannot prove the installation was never prepared."""
        from daecore.inference import profile as execution_profile

        def _boom(*_a, **_k):
            raise OSError('profile record unreadable')

        monkeypatch.setattr(execution_profile, 'active_profile', _boom)

        serving_context().readiness.begin()

        snap = serving_context().readiness.snapshot()
        assert snap.phase == readiness.PHASE_FAILED
        assert snap.failure_class == readiness.FAILURE_PROFILE_INVALID
        assert snap.posture is None
        assert snap.detail == 'profile record unreadable'
        assert snap.repair == PROFILE_STATE_REPAIR
        assert warm.calls == 0

    def test_profile_repair_import_failure_has_a_safe_fallback(self, monkeypatch):
        import builtins

        real_import = builtins.__import__

        def _import(name, *args, **kwargs):
            if name == 'daecore.inference.profile':
                raise ImportError('partial runtime')
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, '__import__', _import)

        coordinator = serving_context().readiness
        coordinator.begin()
        snap = coordinator.snapshot()
        assert snap.phase == readiness.PHASE_FAILED
        assert snap.repair == 'daecore doctor'
        assert 'partial runtime' in snap.detail

    def test_a_second_begin_cannot_overwrite_a_settled_outcome(
        self, monkeypatch, warm,
    ):
        _pin_profile(monkeypatch, 'unconfigured')
        coordinator = serving_context().readiness
        coordinator.begin()

        coordinator.begin(locked_reason='a second boot caller')

        snap = coordinator.snapshot()
        assert snap.phase == readiness.PHASE_READY
        assert snap.failure_class is None


class WarmOutcomeTests:
    """The warm thread classifies what the recall path actually opened."""

    def _begin_required(self, monkeypatch) -> readiness.ReadinessCoordinator:
        _require_models(monkeypatch)
        coordinator = serving_context().readiness
        coordinator.begin()
        return coordinator

    def test_warm_up_names_what_it_waits_for_until_it_settles(self, monkeypatch, warm):
        warm.blocking = True
        coordinator = self._begin_required(monkeypatch)
        assert warm.started.wait(timeout=5)
        coordinator.note_waiting('not enough free memory: needs 1,186 MiB, 325 MiB free')
        waiting = coordinator.snapshot()
        warm.release.set()
        settled = coordinator.wait(5)
        coordinator.note_waiting('a note after the outcome')

        assert (waiting.phase, waiting.detail) == (
            readiness.PHASE_WARMING, 'not enough free memory: needs 1,186 MiB, 325 MiB free')
        assert (settled.phase, settled.detail) == (readiness.PHASE_READY, None)
        assert coordinator.snapshot().detail is None

    def test_readiness_stays_warming_until_the_warm_thread_finishes(
        self, monkeypatch, warm,
    ):
        warm.blocking = True
        coordinator = self._begin_required(monkeypatch)
        assert warm.started.wait(timeout=5)

        parked = coordinator.snapshot()
        assert parked.phase == readiness.PHASE_WARMING
        assert not parked.terminal

        warm.release.set()

        snap = coordinator.wait(5)
        assert snap.phase == readiness.PHASE_READY
        assert snap.posture == readiness.POSTURE_FULL
        assert snap.warm_ms is not None
        assert snap.warm_ms >= 0

    def test_failure_classifier_failure_cannot_strand_warming(
        self, monkeypatch, warm,
    ):
        _require_models(monkeypatch)
        warm.raises = RuntimeError('warm path failed')
        import builtins

        real_import = builtins.__import__

        def import_role(name, *args, **kwargs):
            if name == 'daecore.inference.model.assets' and 'ModelAssetsReadOnly' in kwargs.get(
                'fromlist', args[2] if len(args) > 2 else (),
            ):
                raise ImportError('partial runtime')
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, '__import__', import_role)

        coordinator = serving_context().readiness
        coordinator.begin()
        snap = coordinator.wait(5)

        assert snap.terminal is True
        assert snap.phase == readiness.PHASE_FAILED
        assert snap.failure_class == readiness.FAILURE_MODELS_MISSING
        assert snap.repair == MODEL_REPAIR_COMMAND
        assert 'warm path failed' in (snap.detail or '')
        assert 'partial runtime' in (snap.detail or '')

    def test_a_cold_recall_path_after_warm_up_is_an_integrity_failure(
        self, monkeypatch, warm,
    ):
        """Verified bytes plus an unopened session is corruption, not warmth."""

        monkeypatch.setattr(serving_context(), 'cold_component', lambda: 'recall-path')
        coordinator = self._begin_required(monkeypatch)

        snap = coordinator.wait(5)

        assert snap.phase == readiness.PHASE_FAILED
        assert snap.failure_class == readiness.FAILURE_MODELS_MISSING
        assert snap.repair == MODEL_REPAIR_COMMAND
        assert 'recall path' in snap.detail

    def test_an_unprimed_reranker_is_ready_in_the_fusion_only_fallback(
        self, monkeypatch, warm,
    ):

        monkeypatch.setattr(serving_context(), 'cold_component', lambda: 'reranker')
        coordinator = self._begin_required(monkeypatch)

        snap = coordinator.wait(5)

        assert snap.phase == readiness.PHASE_READY
        assert snap.posture == readiness.POSTURE_RERANKER_FALLBACK
        assert 'fusion-only' in snap.detail

    def test_a_read_only_staging_refusal_names_the_prepare_repair(
        self, monkeypatch, warm,
    ):
        from daecore.inference.model.assets import ModelAssetsReadOnly

        warm.raises = ModelAssetsReadOnly('daemon model opens are read-only')
        coordinator = self._begin_required(monkeypatch)

        snap = coordinator.wait(5)

        assert snap.phase == readiness.PHASE_FAILED
        assert snap.failure_class == readiness.FAILURE_MODELS_MISSING
        assert snap.repair == MODEL_REPAIR_COMMAND
        assert snap.detail == 'daemon model opens are read-only'

    def test_a_concurrent_stagers_busy_signal_is_the_same_refusal(
        self, monkeypatch, warm,
    ):
        from daecore.inference.model.registry import ModelStagingInProgress

        warm.raises = ModelStagingInProgress('another stager holds the lock')
        coordinator = self._begin_required(monkeypatch)

        snap = coordinator.wait(5)

        assert snap.phase == readiness.PHASE_FAILED
        assert snap.failure_class == readiness.FAILURE_MODELS_MISSING
        assert snap.repair == MODEL_REPAIR_COMMAND

    def test_any_other_required_warm_up_fault_fails_readiness(
        self, monkeypatch, warm,
    ):
        """An unproved critical path cannot advertise ready and fail on recall."""
        warm.raises = RuntimeError('index generation vanished')
        coordinator = self._begin_required(monkeypatch)

        snap = coordinator.wait(5)

        assert snap.phase == readiness.PHASE_FAILED
        assert snap.posture is None
        assert snap.failure_class == readiness.FAILURE_STARTUP
        assert snap.repair == 'daecore doctor'
        assert snap.detail == 'warm-up failed: index generation vanished'

    def test_wait_returns_a_non_terminal_snapshot_instead_of_hanging(
        self, monkeypatch, warm,
    ):
        warm.blocking = True
        coordinator = self._begin_required(monkeypatch)
        assert warm.started.wait(timeout=5)

        started = time.monotonic()
        snap = coordinator.wait(0.05)
        elapsed = time.monotonic() - started

        assert not snap.terminal
        assert snap.phase == readiness.PHASE_WARMING
        assert elapsed < 2.0


def test_first_readiness_finisher_publishes_fields_and_event_atomically(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    _pin_profile(monkeypatch, 'unconfigured')
    coordinator = serving_context().readiness
    entered, release = threading.Event(), threading.Event()
    event_set = threading.Event.set

    def blocking_set(event):
        if threading.current_thread().name.startswith('ready-finisher') and event not in (entered, release):
            event_set(entered)
            assert release.wait(5)
        event_set(event)

    with ThreadPoolExecutor(1, thread_name_prefix='ready-finisher') as first, ThreadPoolExecutor(1) as second:
        # Start the pool threads before delaying Event.set; Thread.start uses
        # its own startup event, which must remain outside this scheduling fault.
        first.submit(lambda: None).result(5)
        second.submit(lambda: None).result(5)
        monkeypatch.setattr(threading.Event, 'set', blocking_set)
        ready = first.submit(coordinator.begin)
        try:
            assert entered.wait(5)
            stopped = second.submit(coordinator.stop)
        finally:
            release.set()
        ready.result(5)
        stopped.result(5)
    snapshot = coordinator.wait(0)
    assert snapshot.phase == readiness.PHASE_READY
    assert snapshot.posture == readiness.POSTURE_MODEL_FREE
    assert snapshot.failure_class is None


def test_readiness_middleware_is_registered_on_the_real_server():
    import daecore.server.application as server

    assert any(
        isinstance(item, tool_requests.ToolRequestMiddleware)
        for item in server.create_application(server.AgentFeatures(classifier_installed=True)).middleware
    )


def test_async_readiness_wait_does_not_consume_the_sdk_thread_pool(monkeypatch):
    started = 0
    all_started = asyncio.Event()
    release = asyncio.Event()

    async def _wait(_timeout_sec):
        nonlocal started
        started += 1
        if started == 40:
            all_started.set()
        await release.wait()

    async def _scenario():
        middleware = tool_requests.ToolRequestMiddleware(tool_requests.ToolArguments(content_readiness=frozenset({'recall'})))
        ctx = types.SimpleNamespace(
            method='tools/call', params={'name': 'recall', 'arguments': {'query': 'q'}},
        )

        async def _next(_ctx):
            return 'recall'

        calls = [
            asyncio.create_task(middleware(ctx, _next))
            for _ in range(40)
        ]
        await asyncio.wait_for(all_started.wait(), timeout=2.0)
        health = await asyncio.wait_for(
            anyio.to_thread.run_sync(lambda: 'health'),
            timeout=2.0,
        )
        release.set()
        assert await asyncio.gather(*calls) == ['recall'] * 40
        return health

    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 30.0)
    monkeypatch.setattr(content_access, 'wait_content_path_ready_async', _wait)

    assert anyio.run(_scenario) == 'health'


def test_middleware_prewait_is_charged_once_and_skips_the_sync_wait(monkeypatch):
    async def _ready(_timeout_sec):
        return None

    async def _scenario():
        middleware = tool_requests.ToolRequestMiddleware(tool_requests.ToolArguments(content_readiness=frozenset({'recall'})))
        ctx = types.SimpleNamespace(
            method='tools/call', params={'name': 'recall', 'arguments': {'query': 'q'}},
        )

        async def _next(_ctx):
            return await anyio.to_thread.run_sync(
                lambda: tool_runtime.run_mcp_tool(
                    'health',
                    None,
                    lambda: 'ok',
                    content_readiness=True,
                ),
            )

        return await middleware(ctx, _next)

    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 30.0)
    monkeypatch.setattr(content_access, 'wait_content_path_ready_async', _ready)
    monkeypatch.setattr(
        content_access,
        'wait_content_path_ready',
        lambda _timeout: pytest.fail('middleware prewait ran twice'),
    )
    monkeypatch.setattr(serving_context().tool_limits, 'check', lambda *_a, **_kw: None)

    assert anyio.run(_scenario) == 'ok'


class SnapshotContractTests:
    """`/health` serializes this payload; its shape is a published contract."""

    def _snapshot(self, **overrides) -> readiness.ReadinessSnapshot:
        fields = {
            'phase': readiness.PHASE_PENDING,
            'posture': None,
            'failure_class': None,
            'detail': None,
            'repair': None,
            'warm_ms': None,
        }
        fields.update(overrides)
        return readiness.ReadinessSnapshot(**fields)

    def test_the_payload_carries_exactly_the_six_documented_fields(self):
        payload = self._snapshot(phase=readiness.PHASE_READY, warm_ms=12).payload()

        assert set(payload) == {
            'phase', 'posture', 'failure_class', 'detail', 'repair', 'warm_ms',
        }
        assert payload['phase'] == readiness.PHASE_READY
        assert payload['warm_ms'] == 12

    @pytest.mark.parametrize(
        ('phase', 'ready', 'terminal'),
        [
            (readiness.PHASE_PENDING, False, False),
            (readiness.PHASE_WARMING, False, False),
            (readiness.PHASE_READY, True, True),
            (readiness.PHASE_FAILED, False, True),
        ],
    )
    def test_only_ready_reads_as_ready_and_failed_is_still_terminal(
        self, phase, ready, terminal,
    ):
        snap = self._snapshot(phase=phase)

        assert snap.ready is ready
        assert snap.terminal is terminal

    def test_a_fresh_coordinator_starts_pending_with_nothing_decided(self):
        snap = serving_context().readiness.snapshot()

        assert snap.phase == readiness.PHASE_PENDING
        assert not snap.terminal
        assert snap.posture is None
        assert snap.warm_ms is None


@pytest.mark.usefixtures('generation_publication_authority')
@pytest.mark.parametrize('outcome', ['healthy', 'construction-failed', 'prime-failed', 'off'])
def test_warmed_posture_follows_the_real_reranker_outcome(monkeypatch, tmp_path, outcome):
    from daecore.inference import profile, providers
    from daecore.inference.model import registry
    from daecore.inference.roles import lora_reranker
    from daecore.server import lifecycle, model_residency
    from tests._helpers.serving_index import config_for_index, create_index

    index = tmp_path / 'index.db'
    create_index(index)
    constructed, primed = [], []

    class Embedder:
        def embed(self, texts, **_kwargs):
            return [[0.0] * 768 for _ in texts]

    class Reranker(RerankerSession):
        def rerank(self, query, passages, **_kwargs):
            primed.append((query, len(passages)))
            if outcome == 'prime-failed':
                return []
            return [0.5] * len(passages)

    def construct(**_kwargs):
        constructed.append(True)
        if outcome == 'construction-failed':
            raise RuntimeError('reranker session failed to open')
        return Reranker()

    monkeypatch.setenv('DAECORE_RERANK_MODE', 'off' if outcome == 'off' else 'replace')
    monkeypatch.setattr(registry, 'register_embed_model', lambda *_args, **_kwargs: None)
    monkeypatch.setattr(model_residency, 'make_embedder', lambda **_kwargs: Embedder())
    monkeypatch.setattr(model_residency, 'query_path_providers', lambda: ['CPUExecutionProvider'])
    monkeypatch.setattr(profile, 'placement', lambda _role: types.SimpleNamespace(
        detail='test profile', realization='fixture', provider='CPUExecutionProvider'))
    monkeypatch.setattr(providers, 'rerank_providers', lambda: ['CPUExecutionProvider'])
    monkeypatch.setattr(lora_reranker, 'make_reranker', construct)
    with lifecycle.ServingContext(config_for_index(index)) as serving:
        serving.warm()
        assert serving.cold_component() is None
        failed = outcome in ('construction-failed', 'prime-failed')
        assert serving.warmed_posture() == (
            readiness.POSTURE_RERANKER_FALLBACK if failed else readiness.POSTURE_FULL
        )
        assert (serving.rerank_degradation() is not None) is failed
        assert len(constructed) == (0 if outcome == 'off' else 1)
        assert len(primed) == (1 if outcome in ('healthy', 'prime-failed') else 0)


class ReadinessGateTests:
    """Content access classifies recall from the settled readiness state."""

    @pytest.fixture(autouse=True)
    def _after_the_gate(self, monkeypatch):
        # Admission continues past readiness to the active filesystems and due erasure; those
        # gates have their own tests, so here they admit whatever readiness admits.
        monkeypatch.setattr('daecore.storage.database.ensure_active_config_filesystems', lambda _config: None)
        monkeypatch.setattr('daecore.memory.forget.forget_watermark', lambda _config, **_kwargs: False)
        monkeypatch.setattr(serving_context(), 'memory_store', lambda **_kwargs: memory_store_stub())

    def _begin_failed(self, monkeypatch) -> None:
        _pin_profile(monkeypatch, 'record')
        _pin_bundle(monkeypatch, ready=False)
        serving_context().readiness.begin()
        assert serving_context().readiness.wait(5).failure_class == readiness.FAILURE_MODELS_MISSING

    def test_failed_readiness_is_a_terminal_repair_naming_refusal(
        self, monkeypatch, warm,
    ):
        self._begin_failed(monkeypatch)

        with pytest.raises(MCPError) as excinfo:
            content_access.check_content_access('recall', content_readiness=True)

        error = excinfo.value
        assert error.code == MCP_TOOL_WARMING_ERROR_CODE
        assert error.data['models_missing'] is True
        assert error.data['retryable'] is False
        assert error.data['repair'] == MODEL_REPAIR_COMMAND
        assert MODEL_REPAIR_COMMAND in error.message

    def test_unbegun_readiness_does_not_park_direct_calls(self):
        assert not serving_context().readiness.begun
        assert content_access.check_content_access('recall', content_readiness=True) is None

    def test_a_locked_failure_is_left_to_the_store_gate(self, monkeypatch, warm):
        serving_context().readiness.begin(locked_reason='master key unavailable')

        assert content_access.check_content_access('recall', content_readiness=True) is None

    def test_invalid_profile_names_its_own_terminal_repair(self, monkeypatch, warm):
        _pin_profile(monkeypatch, 'corrupt')
        serving_context().readiness.begin()

        with pytest.raises(MCPError) as excinfo:
            content_access.check_content_access('recall', content_readiness=True)

        error = excinfo.value
        assert error.data['readiness_failed'] is True
        assert error.data['failure_class'] == readiness.FAILURE_PROFILE_INVALID
        assert error.data['retryable'] is False
        assert error.data['repair'] == PROFILE_STATE_REPAIR

    def test_the_model_free_posture_serves_without_probing_model_state(
        self, monkeypatch, warm,
    ):

        probes: list[int] = []
        monkeypatch.setattr(
            serving_context(), 'cold_component', lambda: probes.append(1),
        )
        _pin_profile(monkeypatch, 'unconfigured')
        serving_context().readiness.begin()

        assert content_access.check_content_access('recall', content_readiness=True) is None
        assert probes == []

    def test_a_warm_up_that_completes_inside_the_budget_admits_the_recall(
        self, monkeypatch, warm,
    ):
        """An ordinary cold start needs no client retry: the pre-slot
        ``wait_content_path_ready`` parks; the settled check then admits."""
        warm.blocking = True
        _require_models(monkeypatch)
        coordinator = serving_context().readiness
        coordinator.begin()
        assert warm.started.wait(timeout=5)
        threading.Timer(0.1, warm.release.set).start()

        content_access.wait_content_path_ready(12.0)
        assert coordinator.snapshot().phase == readiness.PHASE_READY
        assert content_access.check_content_access('recall', content_readiness=True) is None

    def test_a_warm_up_that_outlives_the_budget_hands_back_a_retryable_refusal(
        self, monkeypatch, warm,
    ):

        warm.blocking = True
        # 10.1 s deadline minus the 10 s execution reserve leaves ~0.1 s of
        # readiness wait, so the bounded budget is observable in a unit test.
        monkeypatch.setattr(serving_context(), 'cold_component', lambda: 'recall-path')
        _require_models(monkeypatch)
        serving_context().readiness.begin()
        assert warm.started.wait(timeout=5)

        started = time.monotonic()
        content_access.wait_content_path_ready(10.1)
        with pytest.raises(MCPError) as excinfo:
            content_access.check_content_access('recall', content_readiness=True)
        elapsed = time.monotonic() - started

        error = excinfo.value
        assert error.code == MCP_TOOL_WARMING_ERROR_CODE
        assert (error.data['models_warming'], error.data['retryable']) == (True, True)
        assert elapsed < 2.0

    def test_a_recall_while_a_model_waits_for_memory_is_told_why(self, monkeypatch, warm):
        """The agent learns what the model waits for, and that retrying later will work."""
        warm.blocking = True
        monkeypatch.setattr(serving_context(), 'cold_component', lambda: 'recall-path')
        _require_models(monkeypatch)
        coordinator = serving_context().readiness
        coordinator.begin()
        assert warm.started.wait(timeout=5)
        coordinator.note_waiting('not enough free memory: needs 1,186 MiB, 325 MiB free')

        with pytest.raises(MCPError) as excinfo:
            content_access.check_content_access('recall', content_readiness=True)

        error = excinfo.value
        assert (error.data['retryable'], error.data['detail']) == (True, 'not enough free memory: needs 1,186 MiB, 325 MiB free')
        assert 'needs 1,186 MiB, 325 MiB free' in error.message
        assert coordinator.snapshot().phase == readiness.PHASE_WARMING


def test_readiness_wait_and_tool_body_share_one_deadline(monkeypatch, tmp_path):
    from tests._helpers.deadlines import wait_with_clock

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 0.1)
    monkeypatch.setenv('DAECORE_MCP_TIMEOUT_HARD_EXIT_SEC', '1')
    waits: list[float] = []
    budgets: list[float] = []
    clock = [10.0]
    release = threading.Event()

    def observe_budget(futures, timeout=None):
        budgets.append(timeout)
        return wait_with_clock(futures, clock=clock, timeout=timeout)

    def _wait(timeout_sec: float) -> None:
        waits.append(timeout_sec)
        clock[0] += 0.07

    monkeypatch.setattr(content_access, 'wait_content_path_ready', _wait)
    monkeypatch.setattr(tool_runtime.time, 'perf_counter', lambda: clock[0])
    monkeypatch.setattr(tool_runtime, 'wait', observe_budget)
    try:
        with pytest.raises(MCPError) as exc_info:
            tool_runtime.run_mcp_tool('health', None, lambda: release.wait(timeout=2), content_readiness=True)
    finally:
        release.set()

    assert waits == [0.10]
    assert exc_info.value.code == MCP_TOOL_TIMEOUT_ERROR_CODE
    assert budgets == pytest.approx([0.03]), 'the worker receives only the remaining deadline'


def test_late_finish_duration_starts_when_the_tool_body_starts(
    monkeypatch, tmp_path,
):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import contextmanager

    from daecore.operations import runtime as operations_runtime
    from tests._helpers.deadlines import wait_with_clock

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    # Admission consumes 1.03 seconds of the shared deadline. The body must
    # start within that deadline before this test can measure its late finish.
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 1.08)
    monkeypatch.setenv('DAECORE_MCP_TIMEOUT_HARD_EXIT_SEC', '1')
    release = threading.Event()
    body_started = threading.Event()
    observed: dict[str, float] = {}
    clock = [10.0]
    operation_scope = operations_runtime.operation_scope

    @contextmanager
    def delayed_admission(*args, **kwargs):
        with operation_scope(*args, **kwargs):
            clock[0] += 1.0
            yield

    class StartedExecutor(ThreadPoolExecutor):
        def submit(self, fn, /, *args, **kwargs):
            future = super().submit(fn, *args, **kwargs)
            assert body_started.wait(timeout=2.0), 'tool body never started'
            return future

    monkeypatch.setattr(operations_runtime, 'operation_scope', delayed_admission)
    monkeypatch.setattr(tool_runtime.time, 'perf_counter', lambda: clock[0])
    monkeypatch.setattr(tool_runtime, 'ThreadPoolExecutor', StartedExecutor)
    monkeypatch.setattr(tool_runtime, 'wait', lambda futures, timeout:
                        wait_with_clock(futures, clock=clock, timeout=timeout))

    def _wait(_timeout_sec: float) -> None:
        clock[0] += 0.03

    def _body() -> str:
        observed['body_started'] = time.perf_counter()
        body_started.set()
        assert release.wait(timeout=2.0), 'tool body was never released'
        return 'done'

    from concurrent.futures import Future

    emitted = threading.Event()
    add_callback = Future.add_done_callback

    def observe_completion(future, callback):
        add_callback(future, callback)
        # Move the clock while the body still runs, after the timeout installed
        # its real completion callback. The audit must time the body, not admission.
        clock[0] += 2.0
        release.set()

    def late_finish(_tool, _client, elapsed_ms):
        observed['elapsed_ms'] = elapsed_ms
        emitted.set()

    monkeypatch.setattr(content_access, 'wait_content_path_ready', _wait)
    monkeypatch.setattr(Future, 'add_done_callback', observe_completion)
    monkeypatch.setattr('daecore.server.tool_audit.emit_late_finish', late_finish)

    try:
        with pytest.raises(MCPError) as exc_info:
            tool_runtime.run_mcp_tool(
                'health', None, _body, content_readiness=True,
            )
    finally:
        release.set()

    assert exc_info.value.code == MCP_TOOL_TIMEOUT_ERROR_CODE
    assert emitted.wait(5)
    assert observed['elapsed_ms'] == pytest.approx(2050)
    assert observed['body_started'] == pytest.approx(11.03)


def test_breach_protected_model_free_read_does_not_wait_for_readiness(
    monkeypatch, tmp_path,
):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setattr(
        content_access,
        'wait_content_path_ready',
        lambda _timeout: pytest.fail('model-free evidence read waited on models'),
    )
    monkeypatch.setattr(
        'daecore.storage.database.ensure_active_config_filesystems',
        lambda _config: None,
    )
    monkeypatch.setattr(serving_context(), 'config', lambda: object())
    monkeypatch.setattr('daecore.memory.forget.forget_watermark', lambda _config, **_kwargs: False)
    monkeypatch.setattr(serving_context(), 'memory_store', lambda **_kwargs: memory_store_stub())

    assert tool_runtime.run_mcp_tool(
        'inspect', None, lambda: 'evidence', breach_check=True,
    ) == 'evidence'


def test_readiness_wait_precedes_worker_admission(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    parked = threading.Barrier(5)
    release = threading.Event()

    def wait(_timeout):
        parked.wait(5)
        assert release.wait(10)

    monkeypatch.setattr(protocol, 'MAX_INFLIGHT_REQUESTS', 4)
    monkeypatch.setattr(content_access, 'wait_content_path_ready', wait)
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 30.0)
    with ThreadPoolExecutor(4) as callers:
        pending = [callers.submit(tool_runtime.run_mcp_tool, 'health', None, lambda: 'evidence',
                                  content_readiness=True) for _ in range(4)]
        try:
            parked.wait(5)
            assert tool_runtime.run_mcp_tool('health', None, lambda: 'available') == 'available'
        finally:
            release.set()
        assert [call.result(10) for call in pending] == ['evidence'] * 4


def test_settled_admission_never_waits_on_readiness(monkeypatch, warm):
    _pin_profile(monkeypatch, 'unconfigured')
    coordinator = serving_context().readiness
    coordinator.begin()
    monkeypatch.setattr(coordinator, 'wait', lambda _timeout: pytest.fail('settled admission waited'))
    content_access.check_content_access('recall', content_readiness=True)


def test_first_inference_still_pending_refuses_after_bounded_wait(monkeypatch, warm):
    _require_models(monkeypatch)
    warm.blocking = True
    monkeypatch.setattr(serving_context(), 'cold_component', lambda: 'recall-path')
    coordinator = serving_context().readiness
    coordinator.begin()
    assert warm.started.wait(5)
    assert serving_context().cold_component() == 'recall-path'
    # The warm wait has exhausted its slice, but first-inference proof is still
    # pending. Real model construction and priming are covered by warm_admission.
    content_access.wait_content_path_ready(1.0)
    with pytest.raises(MCPError) as caught:
        content_access.check_content_access('recall', content_readiness=True)
    assert caught.value.data['models_warming'] is True
    assert caught.value.data['retryable'] is True
