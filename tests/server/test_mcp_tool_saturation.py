"""Worker contention waits within each call's original deadline."""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from daecore.relay_support import protocol
from daecore.server import tool_codes, tool_runtime


def _wait_until(predicate, *, timeout_sec=5.0):
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(.01)
    return predicate()


def test_twelve_calls_wait_for_eight_workers_and_all_complete(monkeypatch):
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 10.0)
    release = threading.Event()
    started = []
    lock = threading.Lock()

    def execute(index):
        with lock:
            started.append(index)
        assert release.wait(5)
        return index

    with ThreadPoolExecutor(12) as callers:
        first = [callers.submit(tool_runtime.run_mcp_tool, 'health', None, lambda i=i: execute(i))
                 for i in range(8)]
        try:
            assert _wait_until(lambda: len(started) == 8)
            later = [callers.submit(tool_runtime.run_mcp_tool, 'health', None, lambda i=i: execute(i))
                     for i in range(8, 12)]
            time.sleep(.05)
            assert len(started) == protocol.MAX_INFLIGHT_REQUESTS == 8
            assert not any(call.done() for call in later)
        finally:
            release.set()
        assert [call.result(5) for call in (*first, *later)] == list(range(12))
    assert tool_runtime._active_worker_count() == 0


@pytest.mark.parametrize('tool', ['recall', 'remember'])
def test_a_deadline_while_queued_never_executes_or_claims_a_write(monkeypatch, tool):
    release = threading.Event()
    monkeypatch.setattr(protocol, 'MAX_INFLIGHT_REQUESTS', 1)
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 5.0)
    with ThreadPoolExecutor(1) as callers:
        held = callers.submit(tool_runtime.run_mcp_tool, 'health', None, lambda: release.wait(5))
        try:
            assert _wait_until(lambda: tool_runtime._active_worker_count() == 1)
            with tool_runtime.request_deadline(time.perf_counter(), .05):
                with pytest.raises(tool_runtime.MCPError) as caught:
                    tool_runtime.run_mcp_tool(tool, None, lambda: pytest.fail('expired call executed'))
            assert caught.value.code == tool_codes.MCP_TOOL_TIMEOUT_ERROR_CODE
            assert 'nothing was changed' in caught.value.message
            assert 'may or may not' not in caught.value.message
            assert tool_runtime._active_worker_count() == 1
        finally:
            release.set()
        assert held.result(5)
    assert tool_runtime.run_mcp_tool('health', None, lambda: 'next') == 'next'
    assert tool_runtime._active_worker_count() == 0


def test_shutdown_wakes_a_queued_request_without_starting_it(monkeypatch):
    from daecore.server.lifecycle import get_context

    serving = get_context()
    release = threading.Event()
    entered = threading.Event()
    monkeypatch.setattr(protocol, 'MAX_INFLIGHT_REQUESTS', 1)
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 5.0)

    def hold():
        entered.set()
        return release.wait(5)

    with ThreadPoolExecutor(2) as callers:
        held = callers.submit(tool_runtime.run_mcp_tool, 'health', None, hold)
        try:
            assert entered.wait(2)
            queued = callers.submit(tool_runtime.run_mcp_tool, 'health', None,
                                    lambda: pytest.fail('shutdown admitted queued work'))
            with pytest.raises(ExceptionGroup, match='resources remain owned') as failed_close:
                serving.close(timeout=.01)
            assert len(failed_close.value.exceptions) == 1
            assert isinstance(failed_close.value.exceptions[0], TimeoutError)
            with pytest.raises(tool_runtime.MCPError) as caught:
                queued.result(2)
            assert caught.value.data['daemon_stopping'] is True
        finally:
            release.set()
        assert held.result(5)
    serving.close()
    assert tool_runtime._active_worker_count() == 0


def test_expiry_in_a_required_read_cannot_become_a_skipped_check(monkeypatch):
    from daecore.storage.database import ReadPool

    pool = ReadPool(lambda: type('Reader', (), {'close': lambda self: None})(), capacity=1)
    committed = []

    def write():
        try:
            with pool.acquire():
                pass
        except Exception:  # noqa: BLE001 - prove expiry escapes ordinary dependency fallback
            committed.append('check skipped')
        committed.append('written')

    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', .05)
    with pool.acquire():
        with pytest.raises(tool_runtime.MCPError) as caught:
            tool_runtime.run_mcp_tool('remember', None, write)
    pool.close()
    assert caught.value.code == tool_codes.MCP_TOOL_TIMEOUT_ERROR_CODE
    assert committed == []
    assert _wait_until(lambda: tool_runtime._active_worker_count() == 0)


def test_a_write_allowed_to_start_keeps_an_uncertain_timeout(monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace

    from daecore import request_deadline
    from daecore.agent_use import features

    entered, release = threading.Event(), threading.Event()
    changes = []
    bind = features.bind_features
    offset = [0.0]
    clock = SimpleNamespace(perf_counter=lambda: time.perf_counter() + offset[0])
    wait = tool_runtime.wait

    def expire_after_entry(futures, **_kwargs):
        assert entered.wait(5)
        offset[0] = 60.0
        return wait(futures, timeout=.001)

    @contextmanager
    def delayed_binding(value):
        entered.set()
        assert release.wait(10)
        with bind(value):
            yield

    monkeypatch.setattr(features, 'bind_features', delayed_binding)
    monkeypatch.setattr(tool_runtime, 'time', clock)
    monkeypatch.setattr(request_deadline, 'time', clock)
    monkeypatch.setattr(tool_runtime, 'wait', expire_after_entry)
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 30.)
    with ThreadPoolExecutor(1) as caller:
        running = caller.submit(tool_runtime.run_mcp_tool, 'remember', None, lambda: changes.append('committed'))
        try:
            assert entered.wait(2)
            with pytest.raises(tool_runtime.MCPError) as caught:
                running.result(2)
            assert 'may or may not have committed' in caught.value.message
            assert 'nothing was changed' not in caught.value.message
            assert changes == []
        finally:
            release.set()
    assert _wait_until(lambda: tool_runtime._active_worker_count() == 0)
    assert changes == ['committed']


def test_admission_waits_only_for_what_is_left_of_the_deadline(monkeypatch):
    """A call that already spent most of its deadline gives admission only what is left of it."""
    from contextlib import contextmanager

    from daecore.operations import runtime as operations

    scope = operations.operation_scope
    budgets = []

    @contextmanager
    def recording(operation_type, **options):
        budgets.append(options['timeout_sec'])
        with scope(operation_type, **options) as granted:
            yield granted

    monkeypatch.setattr(operations, 'operation_scope', recording)
    with tool_runtime.request_deadline(time.perf_counter() - 4.0, 5.0):
        assert tool_runtime.run_mcp_tool('health', None, lambda: 'served') == 'served'
    assert len(budgets) == 1
    assert 0 < budgets[0] <= 1.0


def test_a_busy_admission_that_outlives_the_deadline_is_a_timeout(monkeypatch):
    """Admission that stayed busy past the deadline, before the body started, ends as a timeout."""
    from contextlib import contextmanager

    from daecore.operations import runtime as operations
    from daecore.operations.errors import OperationRefusal, OperationRefusedError

    wait = tool_runtime.wait
    busy = OperationRefusal(
        code='operation.admission_busy', requested_operation='daecore.mcp.health',
        blocked_by='another active Daecore task', posture='restricted-read', retryable=True,
        retry_after_class='after-active-operation', recovery_action=None, correlation_id=None,
        reason='another Daecore task remained active until the wait ended',
    )

    @contextmanager
    def busy_past_the_deadline(_operation_type, *, timeout_sec, **_options):
        ends = time.perf_counter() + timeout_sec
        while time.perf_counter() <= ends:
            time.sleep(.005)
        raise OperationRefusedError(busy)
        yield  # unreachable: admission refuses before the body

    def until_the_worker_answers(futures, timeout):
        # The worker's own answer decides, not the caller noticing the deadline first.
        return wait(futures)

    monkeypatch.setattr(operations, 'operation_scope', busy_past_the_deadline)
    monkeypatch.setattr(tool_runtime, 'wait', until_the_worker_answers)
    with tool_runtime.request_deadline(time.perf_counter(), .05):
        with pytest.raises(tool_runtime.MCPError) as caught:
            tool_runtime.run_mcp_tool('health', None, lambda: pytest.fail('a refused call ran'))
    assert caught.value.code == tool_codes.MCP_TOOL_TIMEOUT_ERROR_CODE
    assert _wait_until(lambda: tool_runtime._active_worker_count() == 0)
