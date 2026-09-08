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
import shutil
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import anyio
import pytest

from daecore.server import readiness, tool_runtime

_BUNDLE = object()
"""Opaque stand-in for a resolved embedder bundle; only identity matters."""


class _Profile:
    """Stand-in for the installed execution-profile record."""

    def __init__(self, provenance: str) -> None:
        self.provenance = provenance


class _Searcher:
    """Minimal searcher shape read by the warmed-posture detail probe."""

    def __init__(self, *, requested: bool = True, failed: bool = False) -> None:
        self._requested = requested
        self._reranker_failed_at = 123.0 if failed else None
        self._reranker_unserved = False

    def _rerank_requested(self) -> bool:
        return self._requested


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

    def warmup(self) -> None:
        self.calls += 1
        self.started.set()
        if self.blocking:
            self.release.wait(timeout=10)
        if self.raises is not None:
            raise self.raises


def _pin_profile(monkeypatch, provenance: str) -> None:
    """Pin the profile authority the posture resolver asks at call time."""
    from daecore.inference.profile import state as profile_state

    monkeypatch.setattr(
        profile_state, 'active_profile', lambda *_a, **_k: _Profile(provenance),
    )


def _pin_bundle(monkeypatch, *, ready: bool, bundle: object = _BUNDLE) -> None:
    """Resolve the required embedder to a verified/unverified/native bundle."""
    from daecore.inference.model import assets, registry
    from daecore.server import lifecycle

    monkeypatch.setattr(
        lifecycle,
        '_get_config',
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
    coordinator = readiness.ReadinessCoordinator()

    coordinator.begin()

    snapshot = coordinator.snapshot()
    assert snapshot.phase == readiness.PHASE_FAILED
    assert snapshot.failure_class == readiness.FAILURE_STARTUP
    assert snapshot.repair == 'daecore doctor'


@pytest.fixture(autouse=True)
def _fresh_coordinator():
    """Readiness is a process singleton; no test may inherit another's."""
    readiness.reset_coordinator_for_tests()
    yield
    readiness.reset_coordinator_for_tests()


@pytest.fixture
def warm(monkeypatch, request):
    """Replace the warm thread's real work with a test-driven harness."""
    from daecore.memory import engine
    from daecore.server import lifecycle

    harness = _Warm()
    monkeypatch.setattr(lifecycle, '_warmup', harness.warmup)
    monkeypatch.setattr(lifecycle, '_content_serving_cold', lambda: None)
    monkeypatch.setattr(readiness, '_warmed_posture', lambda: readiness.POSTURE_FULL)
    # Classifier warmth is deliberately noncritical background work; keeping it
    # out means no test pays for (or hangs on) a real ONNX session open.
    monkeypatch.setattr(engine, 'warm_write_classifier', lambda: None)
    # A parked warm thread must never outlive its test.
    request.addfinalizer(harness.release.set)
    return harness


class PostureResolutionTests:
    """`_required_model_posture` reads provenance alone — cheap on boot."""

    def test_an_installation_with_no_profile_record_requires_no_models(
        self, monkeypatch,
    ):
        _pin_profile(monkeypatch, 'unconfigured')

        assert readiness._required_model_posture() == (False, None)

    def test_a_stamped_record_requires_models(self, monkeypatch):
        _pin_profile(monkeypatch, 'record')

        assert readiness._required_model_posture() == (True, None)

    def test_a_staged_candidate_runtime_still_requires_models(self, monkeypatch):
        """`daecore update` runs through the candidate; a prepared install
        must never be served cold during an ordinary update."""
        _pin_profile(monkeypatch, 'pending-candidate')

        assert readiness._required_model_posture() == (True, None)

    def test_a_corrupt_profile_record_fails_closed(self, monkeypatch):
        _pin_profile(monkeypatch, 'corrupt')

        required, detail = readiness._required_model_posture()

        assert required is True
        assert 'unreadable' in detail

    def test_an_unknown_future_provenance_fails_toward_required(self, monkeypatch):
        _pin_profile(monkeypatch, 'novel-state')

        assert readiness._required_model_posture() == (True, None)


class BundleVerificationTests:
    """`_missing_required_bundles` runs on the warm thread, never on boot."""

    def test_a_verified_bundle_owes_nothing(self, monkeypatch):
        _pin_bundle(monkeypatch, ready=True)

        assert readiness._missing_required_bundles() is None

    def test_an_unverified_bundle_names_the_model_that_is_owed(self, monkeypatch):
        _pin_bundle(monkeypatch, ready=False)

        detail = readiness._missing_required_bundles()

        assert 'test/embedder' in detail
        assert 'verification' in detail

    def test_an_unmanaged_embedder_has_no_staged_bundle_to_verify(self, monkeypatch):
        """A native embedder proves itself by opening, under read-only rules."""
        _pin_bundle(monkeypatch, ready=False, bundle=None)

        assert readiness._missing_required_bundles() is None


class CoordinatorPostureTests:
    """`begin` settles the posture the whole attachment boundary waits on."""

    def test_a_never_prepared_installation_is_ready_immediately(
        self, monkeypatch, warm,
    ):
        _pin_profile(monkeypatch, 'unconfigured')
        coordinator = readiness.get_coordinator()

        coordinator.begin()

        snap = coordinator.snapshot()
        assert snap.phase == readiness.PHASE_READY
        assert snap.posture == readiness.POSTURE_MODEL_FREE
        assert snap.failure_class is None
        # The boundary opened first; index-side warm work still runs behind it.
        assert warm.started.wait(timeout=5)

    def test_missing_required_bytes_fail_readiness_with_the_prepare_repair(
        self, monkeypatch, warm,
    ):
        _pin_profile(monkeypatch, 'record')
        _pin_bundle(monkeypatch, ready=False)
        coordinator = readiness.get_coordinator()

        coordinator.begin()

        # Bundle verification runs on the warm thread (a stamp-miss re-hash
        # must not block the pre-bind boot path), so wait for the terminal.
        snap = coordinator.wait(5.0)
        assert snap.phase == readiness.PHASE_FAILED
        assert snap.failure_class == readiness.FAILURE_MODELS_MISSING
        assert snap.repair == 'daecore models prepare'
        assert 'test/embedder' in snap.detail

    def test_a_corrupt_profile_record_fails_before_the_warm_thread(
        self, monkeypatch, warm,
    ):
        _pin_profile(monkeypatch, 'corrupt')
        coordinator = readiness.get_coordinator()

        coordinator.begin()

        snap = coordinator.snapshot()
        assert snap.phase == readiness.PHASE_FAILED
        assert snap.failure_class == readiness.FAILURE_PROFILE_INVALID
        assert snap.repair == 'daecore update --accelerator auto'
        assert 'unreadable' in snap.detail
        assert not warm.started.wait(timeout=0.2)

    def test_an_integrity_failure_attempts_no_model_work_at_all(
        self, monkeypatch, warm,
    ):
        """Preparation belongs to install/update, never to a serving daemon."""
        _pin_profile(monkeypatch, 'record')
        _pin_bundle(monkeypatch, ready=False)

        readiness.get_coordinator().begin()

        assert not warm.started.wait(timeout=0.2)
        assert warm.calls == 0

    def test_a_bundle_verification_fault_fails_closed(
        self, monkeypatch, warm,
    ):
        _pin_profile(monkeypatch, 'record')
        monkeypatch.setattr(
            readiness,
            '_missing_required_bundles',
            lambda: (_ for _ in ()).throw(OSError('bundle manifest unreadable')),
        )

        coordinator = readiness.get_coordinator()
        coordinator.begin()
        snap = coordinator.wait(5.0)

        assert snap.phase == readiness.PHASE_FAILED
        assert snap.failure_class == readiness.FAILURE_MODELS_MISSING
        assert snap.repair == 'daecore models prepare'
        assert 'bundle manifest unreadable' in (snap.detail or '')
        assert warm.calls == 0

    def test_a_locked_store_fails_readiness_with_the_doctor_repair(
        self, monkeypatch, warm,
    ):
        _pin_profile(monkeypatch, 'record')
        coordinator = readiness.get_coordinator()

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
        from daecore.inference.profile import state as profile_state

        def _boom(*_a, **_k):
            raise OSError('profile record unreadable')

        monkeypatch.setattr(profile_state, 'active_profile', _boom)

        readiness.get_coordinator().begin()

        snap = readiness.get_coordinator().snapshot()
        assert snap.phase == readiness.PHASE_FAILED
        assert snap.failure_class == readiness.FAILURE_PROFILE_INVALID
        assert snap.posture is None
        assert 'OSError' in snap.detail
        assert snap.repair == 'daecore update --accelerator auto'
        assert warm.calls == 0

    def test_profile_repair_import_failure_has_a_safe_fallback(self, monkeypatch):
        import builtins

        real_import = builtins.__import__

        def _import(name, *args, **kwargs):
            if name == 'daecore.inference.profile':
                raise ImportError('partial runtime')
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, '__import__', _import)

        assert readiness._profile_state_repair() == 'daecore doctor'

    def test_a_second_begin_cannot_overwrite_a_settled_outcome(
        self, monkeypatch, warm,
    ):
        _pin_profile(monkeypatch, 'unconfigured')
        coordinator = readiness.get_coordinator()
        coordinator.begin()

        coordinator.begin(locked_reason='a second boot caller')

        snap = coordinator.snapshot()
        assert snap.phase == readiness.PHASE_READY
        assert snap.failure_class is None


class WarmOutcomeTests:
    """The warm thread classifies what the recall path actually opened."""

    def _begin_required(self, monkeypatch) -> readiness.ReadinessCoordinator:
        _require_models(monkeypatch)
        coordinator = readiness.get_coordinator()
        coordinator.begin()
        return coordinator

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
        monkeypatch.setattr(
            readiness,
            '_is_staging_refusal',
            lambda _exc: (_ for _ in ()).throw(ImportError('partial runtime')),
        )

        coordinator = readiness.get_coordinator()
        coordinator.begin()
        snap = coordinator.wait(5)

        assert snap.terminal is True
        assert snap.phase == readiness.PHASE_FAILED
        assert snap.failure_class == readiness.FAILURE_MODELS_MISSING
        assert snap.repair == 'daecore models prepare'
        assert 'warm path failed' in (snap.detail or '')
        assert 'partial runtime' in (snap.detail or '')

    def test_a_cold_recall_path_after_warm_up_is_an_integrity_failure(
        self, monkeypatch, warm,
    ):
        """Verified bytes plus an unopened session is corruption, not warmth."""
        from daecore.server import lifecycle

        monkeypatch.setattr(lifecycle, '_content_serving_cold', lambda: 'recall-path')
        coordinator = self._begin_required(monkeypatch)

        snap = coordinator.wait(5)

        assert snap.phase == readiness.PHASE_FAILED
        assert snap.failure_class == readiness.FAILURE_MODELS_MISSING
        assert snap.repair == 'daecore models prepare'
        assert 'recall path' in snap.detail

    def test_an_unprimed_reranker_is_ready_in_the_fusion_only_fallback(
        self, monkeypatch, warm,
    ):
        from daecore.server import lifecycle

        monkeypatch.setattr(lifecycle, '_content_serving_cold', lambda: 'reranker')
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
        assert snap.repair == 'daecore models prepare'
        assert 'ModelAssetsReadOnly' in snap.detail

    def test_a_concurrent_stagers_busy_signal_is_the_same_refusal(
        self, monkeypatch, warm,
    ):
        from daecore.inference.model.registry import ModelStagingInProgress

        warm.raises = ModelStagingInProgress('another stager holds the lock')
        coordinator = self._begin_required(monkeypatch)

        snap = coordinator.wait(5)

        assert snap.phase == readiness.PHASE_FAILED
        assert snap.failure_class == readiness.FAILURE_MODELS_MISSING
        assert snap.repair == 'daecore models prepare'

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
        assert 'warm-up failed' in snap.detail
        assert 'RuntimeError' in snap.detail
        assert 'index generation vanished' in snap.detail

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


def test_first_readiness_finisher_publishes_fields_and_event_atomically():
    coordinator = readiness.ReadinessCoordinator()
    entered = threading.Event()
    release = threading.Event()

    class _BlockingEvent:
        def __init__(self):
            self.settled = False

        def is_set(self):
            return self.settled

        def set(self):
            entered.set()
            release.wait(timeout=5.0)
            self.settled = True

    coordinator._complete = _BlockingEvent()
    first = threading.Thread(
        target=lambda: coordinator._finish(
            readiness.PHASE_READY,
            posture=readiness.POSTURE_MODEL_FREE,
        ),
    )
    second = threading.Thread(
        target=lambda: coordinator._finish(
            readiness.PHASE_FAILED,
            failure_class=readiness.FAILURE_STARTUP,
        ),
    )

    first.start()
    assert entered.wait(timeout=5.0)
    second.start()
    release.set()
    first.join(timeout=5.0)
    second.join(timeout=5.0)

    snapshot = coordinator.snapshot()
    assert snapshot.phase == readiness.PHASE_READY
    assert snapshot.posture == readiness.POSTURE_MODEL_FREE
    assert snapshot.failure_class is None


def test_readiness_middleware_is_registered_on_the_real_server():
    import daecore.server as server

    assert any(
        isinstance(item, tool_runtime.ReadinessWaitMiddleware)
        for item in server.mcp.middleware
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
        middleware = tool_runtime.ReadinessWaitMiddleware()
        ctx = types.SimpleNamespace(
            method='tools/call', params={'name': 'recall'},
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

    monkeypatch.setattr(tool_runtime, '_CONTENT_READINESS_TOOLS', {'recall'})
    monkeypatch.setattr(tool_runtime, '_resolve_timeout_seconds', lambda: 30.0)
    monkeypatch.setattr(tool_runtime, '_wait_content_path_ready_async', _wait)

    assert anyio.run(_scenario) == 'health'


def test_middleware_prewait_is_charged_once_and_skips_the_sync_wait(monkeypatch):
    async def _ready(_timeout_sec):
        return None

    async def _scenario():
        middleware = tool_runtime.ReadinessWaitMiddleware()
        ctx = types.SimpleNamespace(
            method='tools/call', params={'name': 'recall'},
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

    monkeypatch.setattr(tool_runtime, '_CONTENT_READINESS_TOOLS', {'recall'})
    monkeypatch.setattr(tool_runtime, '_resolve_timeout_seconds', lambda: 30.0)
    monkeypatch.setattr(tool_runtime, '_wait_content_path_ready_async', _ready)
    monkeypatch.setattr(
        tool_runtime,
        '_wait_content_path_ready',
        lambda _timeout: pytest.fail('middleware prewait ran twice'),
    )
    monkeypatch.setattr(tool_runtime, '_enforce_public_tool_rate_limit', lambda *_a: None)

    assert anyio.run(_scenario) == 'ok'


class WarmedPostureTests:
    """The full/fallback distinction is a detail read off published state."""

    def _posture(self, monkeypatch, searcher) -> str:
        from daecore.server import _state

        monkeypatch.setattr(_state, '_searcher', searcher)
        return readiness._warmed_posture()

    def test_a_torn_down_reranker_reports_the_qualified_fallback(self, monkeypatch):
        assert self._posture(
            monkeypatch, _Searcher(failed=True),
        ) == readiness.POSTURE_RERANKER_FALLBACK

    def test_a_healthy_reranking_searcher_reports_the_full_posture(self, monkeypatch):
        assert self._posture(
            monkeypatch, _Searcher(),
        ) == readiness.POSTURE_FULL

    def test_a_searcher_that_never_requested_reranking_is_full(self, monkeypatch):
        assert self._posture(
            monkeypatch, _Searcher(requested=False, failed=True),
        ) == readiness.POSTURE_FULL

    def test_no_searcher_at_all_reports_the_full_posture(self, monkeypatch):
        assert self._posture(monkeypatch, None) == readiness.POSTURE_FULL

    def test_an_introspection_surprise_reports_the_full_posture(self, monkeypatch):
        class _Weird:
            def _rerank_requested(self):
                raise RuntimeError('exotic searcher')

        assert self._posture(monkeypatch, _Weird()) == readiness.POSTURE_FULL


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
        snap = readiness.get_coordinator().snapshot()

        assert snap.phase == readiness.PHASE_PENDING
        assert not snap.terminal
        assert snap.posture is None
        assert snap.warm_ms is None


class StagingRefusalClassificationTests:
    """Absent bytes surface as typed refusals, never as a download."""

    def test_a_read_only_refusal_is_a_staging_refusal(self):
        from daecore.inference.model.assets import ModelAssetsReadOnly

        assert readiness._is_staging_refusal(ModelAssetsReadOnly('read-only'))

    def test_a_busy_stager_is_a_staging_refusal(self):
        from daecore.inference.model.registry import ModelStagingInProgress

        assert readiness._is_staging_refusal(ModelStagingInProgress('busy'))

    def test_an_ordinary_fault_is_not_a_staging_refusal(self):
        assert not readiness._is_staging_refusal(RuntimeError('index fault'))


class ReadinessGateTests:
    """`_assert_content_path_warm` waits on the coordinator, then classifies."""

    @pytest.fixture(autouse=True)
    def _arm_gate(self, monkeypatch):
        """Arm the serve-path-only gate; monkeypatch restores the default."""
        monkeypatch.setattr(tool_runtime, '_WARM_GATE_ENABLED', True)

    def _begin_failed(self, monkeypatch) -> None:
        _pin_profile(monkeypatch, 'record')
        _pin_bundle(monkeypatch, ready=False)
        readiness.get_coordinator().begin()

    def test_failed_readiness_is_a_terminal_repair_naming_refusal(
        self, monkeypatch, warm,
    ):
        self._begin_failed(monkeypatch)

        with pytest.raises(tool_runtime.McpError) as excinfo:
            tool_runtime._assert_content_path_warm('recall')

        error = excinfo.value.error
        assert error.code == tool_runtime.MCP_TOOL_WARMING_ERROR_CODE
        assert error.data['models_missing'] is True
        assert error.data['retryable'] is False
        assert error.data['repair'] == 'daecore models prepare'
        assert 'daecore models prepare' in error.message

    def test_a_disarmed_gate_admits_even_a_failed_readiness(self, monkeypatch, warm):
        """CLI and in-process callers run against state the gate cannot judge."""
        monkeypatch.setattr(tool_runtime, '_WARM_GATE_ENABLED', False)
        self._begin_failed(monkeypatch)

        assert tool_runtime._assert_content_path_warm('recall') is None

    def test_a_locked_failure_is_left_to_the_store_gate(self, monkeypatch, warm):
        readiness.get_coordinator().begin(locked_reason='master key unavailable')

        assert tool_runtime._assert_content_path_warm('recall') is None

    def test_invalid_profile_names_its_own_terminal_repair(self, monkeypatch, warm):
        _pin_profile(monkeypatch, 'corrupt')
        readiness.get_coordinator().begin()

        with pytest.raises(tool_runtime.McpError) as excinfo:
            tool_runtime._assert_content_path_warm('recall')

        error = excinfo.value.error
        assert error.data['readiness_failed'] is True
        assert error.data['failure_class'] == readiness.FAILURE_PROFILE_INVALID
        assert error.data['retryable'] is False
        assert error.data['repair'] == 'daecore update --accelerator auto'

    def test_the_model_free_posture_serves_without_probing_model_state(
        self, monkeypatch, warm,
    ):
        from daecore.server import lifecycle

        probes: list[int] = []
        monkeypatch.setattr(
            lifecycle, '_content_serving_cold', lambda: probes.append(1),
        )
        _pin_profile(monkeypatch, 'unconfigured')
        readiness.get_coordinator().begin()

        assert tool_runtime._assert_content_path_warm('recall') is None
        assert probes == []

    def test_a_warm_up_that_completes_inside_the_budget_admits_the_recall(
        self, monkeypatch, warm,
    ):
        """An ordinary cold start needs no client retry: the pre-slot
        ``_wait_content_path_ready`` parks; the settled check then admits."""
        warm.blocking = True
        monkeypatch.setattr(tool_runtime, '_resolve_timeout_seconds', lambda: 12.0)
        _require_models(monkeypatch)
        coordinator = readiness.get_coordinator()
        coordinator.begin()
        assert warm.started.wait(timeout=5)
        threading.Timer(0.1, warm.release.set).start()

        tool_runtime._wait_content_path_ready(12.0)
        assert coordinator.snapshot().phase == readiness.PHASE_READY
        assert tool_runtime._assert_content_path_warm('recall') is None

    def test_a_warm_up_that_outlives_the_budget_hands_back_a_retryable_refusal(
        self, monkeypatch, warm,
    ):
        from daecore.server import lifecycle

        warm.blocking = True
        # 10.1 s deadline minus the 10 s execution reserve leaves ~0.1 s of
        # readiness wait, so the bounded budget is observable in a unit test.
        monkeypatch.setattr(tool_runtime, '_resolve_timeout_seconds', lambda: 10.1)
        monkeypatch.setattr(lifecycle, '_content_serving_cold', lambda: 'recall-path')
        _require_models(monkeypatch)
        readiness.get_coordinator().begin()
        assert warm.started.wait(timeout=5)

        started = time.monotonic()
        tool_runtime._wait_content_path_ready(10.1)
        with pytest.raises(tool_runtime.McpError) as excinfo:
            tool_runtime._assert_content_path_warm('recall')
        elapsed = time.monotonic() - started

        error = excinfo.value.error
        assert error.code == tool_runtime.MCP_TOOL_WARMING_ERROR_CODE
        assert (error.data['models_warming'], error.data['retryable']) == (True, True)
        assert elapsed < 2.0


def test_unlimited_tool_deadline_uses_a_finite_transport_safe_readiness_budget(
    monkeypatch,
):
    waits: list[float | None] = []

    class _Snapshot:
        terminal = False

    class _Coordinator:
        begun = True

        def snapshot(self):
            return _Snapshot()

        def wait(self, timeout_sec):
            waits.append(timeout_sec)
            return _Snapshot()

    monkeypatch.setattr(tool_runtime, '_WARM_GATE_ENABLED', True)
    monkeypatch.setattr(
        'daecore.server.readiness.get_coordinator', lambda: _Coordinator(),
    )

    tool_runtime._wait_content_path_ready(0.0)

    assert waits == [tool_runtime._UNLIMITED_DEADLINE_WARM_WAIT_SEC]
    assert waits[0] < 90.0


def test_readiness_wait_and_tool_body_share_one_deadline(monkeypatch, tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setenv('DAECORE_MCP_TOOL_TIMEOUT_SEC', '0.10')
    monkeypatch.setenv('DAECORE_MCP_TIMEOUT_HARD_EXIT_SEC', '1')
    tool_runtime._reset_tool_runtime_for_tests()
    waits: list[float] = []
    budgets: list[float] = []
    clock = [10.0]
    release = threading.Event()

    class BudgetExecutor(ThreadPoolExecutor):
        def submit(self, fn, /, *args, **kwargs):
            future = super().submit(fn, *args, **kwargs)
            result = future.result

            def observe_budget(timeout=None):
                if timeout is not None:
                    budgets.append(timeout)
                return result(timeout=timeout)

            monkeypatch.setattr(future, 'result', observe_budget)
            return future

    def _wait(timeout_sec: float) -> None:
        waits.append(timeout_sec)
        clock[0] += 0.07

    monkeypatch.setattr(tool_runtime, '_wait_content_path_ready', _wait)
    monkeypatch.setattr(tool_runtime.time, 'perf_counter', lambda: clock[0])
    monkeypatch.setattr(tool_runtime, 'ThreadPoolExecutor', BudgetExecutor)
    try:
        with pytest.raises(tool_runtime.McpError) as exc_info:
            tool_runtime.run_mcp_tool('health', None, lambda: release.wait(timeout=2), content_readiness=True)
    finally:
        release.set()

    assert waits == [0.10]
    assert exc_info.value.error.code == tool_runtime.MCP_TOOL_TIMEOUT_ERROR_CODE
    assert budgets == pytest.approx([0.03]), 'the worker receives only the remaining deadline'
    tool_runtime._reset_tool_runtime_for_tests()


def test_late_finish_duration_starts_when_the_tool_body_starts(
    monkeypatch, tmp_path,
):
    from contextlib import contextmanager

    from daecore.operations import runtime as operations_runtime

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setenv('DAECORE_MCP_TOOL_TIMEOUT_SEC', '0.08')
    monkeypatch.setenv('DAECORE_MCP_TIMEOUT_HARD_EXIT_SEC', '1')
    tool_runtime._reset_tool_runtime_for_tests()
    release = threading.Event()
    observed: dict[str, float] = {}
    clock = [10.0]
    operation_scope = operations_runtime.operation_scope

    @contextmanager
    def delayed_admission(*args, **kwargs):
        with operation_scope(*args, **kwargs):
            clock[0] += 1.0
            yield

    monkeypatch.setattr(operations_runtime, 'operation_scope', delayed_admission)
    monkeypatch.setattr(tool_runtime.time, 'perf_counter', lambda: clock[0])

    def _wait(_timeout_sec: float) -> None:
        time.sleep(0.03)

    def _body() -> str:
        observed['body_started'] = time.perf_counter()
        release.wait(timeout=2.0)
        return 'done'

    def _capture_release(future, _tool, _client, started_at, **_kwargs):
        release.set()
        future.result(timeout=2.0)
        observed['reported_start'] = started_at[0]
        hard_exit_cancel = _kwargs.get('hard_exit_cancel')
        if hard_exit_cancel is not None:
            hard_exit_cancel.set()
        tool_runtime._release_worker_slot()

    monkeypatch.setattr(tool_runtime, '_wait_content_path_ready', _wait)
    monkeypatch.setattr(tool_runtime, '_release_slot_when_done', _capture_release)

    with pytest.raises(tool_runtime.McpError):
        tool_runtime.run_mcp_tool(
            'health', None, _body, content_readiness=True,
        )

    assert observed['reported_start'] == observed['body_started'] == 11.0
    tool_runtime._reset_tool_runtime_for_tests()


def test_breach_protected_model_free_read_does_not_wait_for_readiness(
    monkeypatch, tmp_path,
):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setenv('DAECORE_MCP_TOOL_TIMEOUT_SEC', '0')
    monkeypatch.setattr(
        tool_runtime,
        '_wait_content_path_ready',
        lambda _timeout: pytest.fail('model-free evidence read waited on models'),
    )
    monkeypatch.setattr(tool_runtime, '_assert_recall_breach_gate', lambda _name: None)
    monkeypatch.setattr(tool_runtime, '_assert_tool_store_unlocked', lambda _name: None)
    monkeypatch.setattr(
        'daecore.storage.fs_safety.ensure_active_config_filesystems',
        lambda _config: None,
    )
    monkeypatch.setattr('daecore.server.lifecycle._get_config', lambda: object())
    monkeypatch.setattr(tool_runtime, '_dispatch_autonomous_forget_sweep', lambda: None)

    assert tool_runtime.run_mcp_tool(
        'inspect_memory', None, lambda: 'evidence', breach_check=True,
    ) == 'evidence'


class WarmWaitSlotDisciplineTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-warm-slot-'))
        self.addCleanup(shutil.rmtree, self._tmp, True)
        self._tool_runtime = tool_runtime
        self._saved_flag = tool_runtime._WARM_GATE_ENABLED
        self.addCleanup(self._restore_flag)
        tool_runtime._WARM_GATE_ENABLED = False

    def _restore_flag(self) -> None:
        self._tool_runtime._WARM_GATE_ENABLED = self._saved_flag

    def _recall_tool(self):
        from daecore.server.tool_runtime import mcp_tool_guard

        @mcp_tool_guard('recall', breach_check=True, content_readiness=True)
        def _inner(query: str) -> str:
            return f'hit:{query}'

        return _inner

    def test_readiness_wait_runs_before_the_worker_slot(self) -> None:
        from daecore.server.tool_runtime import enable_warm_admission_gate

        enable_warm_admission_gate()
        order: list[str] = []
        tr = self._tool_runtime
        real_acquire = tr._acquire_worker_slot

        def _recording_acquire() -> bool:
            order.append('slot')
            return real_acquire()

        tool = self._recall_tool()
        with patch.object(
            tr, '_wait_content_path_ready',
            side_effect=lambda _timeout: order.append('wait'),
        ), patch.object(
            tr, '_acquire_worker_slot', side_effect=_recording_acquire,
        ), patch.object(
            tr, '_resolve_timeout_seconds', return_value=30.0,
        ), patch(
            'daecore.server.lifecycle._content_serving_cold', return_value=None,
        ), patch('daecore.paths.home', return_value=self._tmp):
            self.assertEqual(tool('q'), 'hit:q')
        self.assertEqual(order[:2], ['wait', 'slot'])

    def test_settled_check_never_waits_on_the_coordinator(self) -> None:
        from daecore.server.tool_runtime import enable_warm_admission_gate

        enable_warm_admission_gate()
        readiness.reset_coordinator_for_tests()
        self.addCleanup(readiness.reset_coordinator_for_tests)
        coordinator = readiness.get_coordinator()
        coordinator._begun = True
        with patch.object(
            type(coordinator), 'wait',
            side_effect=AssertionError('the settled check must not wait'),
        ), patch(
            'daecore.server.lifecycle._content_serving_cold', return_value=None,
        ), patch('daecore.paths.home', return_value=self._tmp):
            self._tool_runtime._assert_content_path_warm('recall')
