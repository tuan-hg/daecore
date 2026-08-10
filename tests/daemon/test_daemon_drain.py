"""Graceful drain protocol regression coverage.

State machine: ACTIVE -> DRAINING -> {DRAINED | FORCED}, one-way per process.
Gate semantics: only ACTIVE accepts new traffic; everything else returns 503.
Replace endpoint: triggers drain, blocks until terminal, returns final state.
Downgrade refusal: target version older than current is rejected at the
runtime-replacement boundary so an explicit update cannot install a regression.
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.daemon.drain import (  # noqa: E402
    DEFAULT_FORCE_CLOSE_TIMEOUT_SEC,
    DrainController,
    DrainState,
    _is_downgrade,
    get_controller,
    reset_controller_for_tests,
)


class DrainStateMachineTests:
    def test_initial_state_is_active_and_accepts_requests(self):
        c = DrainController()
        assert c.state == DrainState.ACTIVE
        assert c.is_accepting_requests() is True
        assert c.drain_started_at is None

    def test_request_drain_transitions_active_to_draining(self):
        c = DrainController()
        assert c.request_drain() is True
        assert c.state == DrainState.DRAINING
        assert c.is_accepting_requests() is False
        assert c.drain_started_at is not None

    def test_concurrent_replace_requests_idempotent(self):
        """Second request_drain returns False; state stays DRAINING."""
        c = DrainController()
        assert c.request_drain() is True
        assert c.request_drain() is False
        assert c.state == DrainState.DRAINING

    def test_drain_completes_when_in_flight_drops_to_zero(self):
        """wait_for_drain reaches DRAINED after every admitted request exits."""
        c = DrainController(force_close_timeout_sec=2.0, poll_interval_sec=0.01)
        for _ in range(3):
            assert c.try_admit_request() is True
        c.request_drain()

        worker = threading.Thread(
            target=lambda: [c.finish_request() for _ in range(3)],
        )
        worker.start()
        final = c.wait_for_drain()
        worker.join(timeout=1.0)
        assert final == DrainState.DRAINED
        assert c.state == DrainState.DRAINED
        assert c.drain_ended_at is not None

    def test_force_close_fires_when_in_flight_stays_positive(self):
        """30s default trimmed to 0.2s for the test; final state must be FORCED."""
        c = DrainController(force_close_timeout_sec=0.2, poll_interval_sec=0.01)
        assert c.try_admit_request() is True
        c.request_drain()
        final = c.wait_for_drain()
        c.finish_request()
        assert final == DrainState.FORCED
        assert c.state == DrainState.FORCED
        # Force-close fires no earlier than the budget.
        elapsed = c.drain_ended_at - c.drain_started_at
        assert elapsed >= 0.2

    def test_wait_for_drain_noop_when_active(self):
        """Calling wait_for_drain before request_drain returns ACTIVE untouched."""
        c = DrainController()
        result = c.wait_for_drain()
        assert result == DrainState.ACTIVE
        assert c.state == DrainState.ACTIVE


class DrainGateTests:
    """Covers the request-gate contract used by the Starlette middleware.

    `is_accepting_requests()` is the predicate the middleware reads on
    every inbound request to decide whether to short-circuit with 503.
    """

    def test_active_accepts_requests(self):
        c = DrainController()
        assert c.is_accepting_requests() is True

    def test_admission_is_registered_before_a_concurrent_drain_can_finish(self):
        """A request is either counted or refused; no check/register gap exists."""
        c = DrainController(force_close_timeout_sec=1.0, poll_interval_sec=0.001)
        assert c.try_admit_request() is True
        assert c.active_request_count == 1

        assert c.request_drain() is True
        assert c.try_admit_request() is False

        released = threading.Event()

        def finish_request() -> None:
            time.sleep(0.02)
            c.finish_request()
            released.set()

        worker = threading.Thread(target=finish_request)
        worker.start()
        try:
            assert c.wait_for_drain() is DrainState.DRAINED
        finally:
            worker.join(timeout=1.0)

        assert released.is_set()
        assert c.active_request_count == 0

    def test_draining_rejects_new_requests(self):
        c = DrainController()
        c.request_drain()
        assert c.is_accepting_requests() is False

    def test_drained_rejects_new_requests(self):
        c = DrainController(force_close_timeout_sec=0.1, poll_interval_sec=0.01)
        c.request_drain()
        c.wait_for_drain()
        assert c.state == DrainState.DRAINED
        assert c.is_accepting_requests() is False

    def test_forced_rejects_new_requests(self):
        c = DrainController(force_close_timeout_sec=0.1, poll_interval_sec=0.01)
        assert c.try_admit_request() is True
        c.request_drain()
        c.wait_for_drain()
        c.finish_request()
        assert c.state == DrainState.FORCED
        assert c.is_accepting_requests() is False


class ReplaceEndpointDrainTests:
    def test_admin_request_is_not_part_of_content_admission(self):
        """An admin-triggered drain waits only for admitted content work."""
        c = DrainController(force_close_timeout_sec=0.5, poll_interval_sec=0.01)
        c.request_drain()
        final = c.wait_for_drain()

        assert final == DrainState.DRAINED
        assert c.state == DrainState.DRAINED

    def test_health_snapshot_reports_runtime_fingerprint(self, monkeypatch):
        """Launchers need this to reject same-version stale daemons after reinstall."""
        from daecore.server import transport as server_daemon

        monkeypatch.setattr(
            server_daemon,
            "runtime_fingerprint",
            lambda: "runtime-current",
            raising=False,
        )

        assert server_daemon._build_health_snapshot()["runtime_fingerprint"] == "runtime-current"


class DowngradeRefusedTests:
    def test_older_target_is_downgrade(self):
        assert _is_downgrade('0.0.9', '0.1.0') is True
        assert _is_downgrade('0.1.0', '0.2.0') is True
        assert _is_downgrade('1.0.0', '2.0.0') is True

    def test_same_version_is_not_downgrade(self):
        assert _is_downgrade('0.1.0', '0.1.0') is False

    def test_newer_target_is_not_downgrade(self):
        assert _is_downgrade('0.2.0', '0.1.0') is False
        assert _is_downgrade('1.0.0', '0.9.9') is False

    def test_prerelease_suffix_handled(self):
        """`0.1.0a1` should be treated as `0.1.0` for the comparison.

        The endpoint refuses comparison only when target is strictly older;
        equal-after-suffix-strip should not be flagged as a downgrade.
        """
        assert _is_downgrade('0.1.0a1', '0.1.0') is False


class GlobalControllerTests:
    def test_get_controller_is_singleton_within_process(self):
        reset_controller_for_tests()
        a = get_controller()
        b = get_controller()
        assert a is b

    def test_reset_helper_swaps_singleton(self):
        reset_controller_for_tests()
        a = get_controller()
        reset_controller_for_tests()
        b = get_controller()
        assert a is not b


class DefaultsTests:
    def test_default_force_close_timeout_is_30s(self):
        """30 s mirrors uvicorn's default graceful shutdown timeout."""
        assert DEFAULT_FORCE_CLOSE_TIMEOUT_SEC == 30.0
