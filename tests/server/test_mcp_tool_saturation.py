"""Worker contention waits within each call's original deadline."""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from mcp.shared.exceptions import MCPError

from daecore.relay_support import protocol
from daecore.server import tool_codes
from daecore.server.tool_calls import runtime, slots, worker
from tests._helpers.deadlines import use_call_clock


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
        first = [callers.submit(runtime.run_mcp_tool, 'health', None, lambda i=i: execute(i))
                 for i in range(8)]
        try:
            assert _wait_until(lambda: len(started) == 8)
            later = [callers.submit(runtime.run_mcp_tool, 'health', None, lambda i=i: execute(i))
                     for i in range(8, 12)]
            time.sleep(.05)
            assert len(started) == protocol.MAX_INFLIGHT_REQUESTS == 8
            assert not any(call.done() for call in later)
        finally:
            release.set()
        assert [call.result(5) for call in (*first, *later)] == list(range(12))
    assert slots.active() == 0


@pytest.mark.parametrize('tool', ['recall', 'remember'])
def test_a_deadline_while_queued_never_executes_or_claims_a_write(monkeypatch, tool):
    release = threading.Event()
    monkeypatch.setattr(protocol, 'MAX_INFLIGHT_REQUESTS', 1)
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 5.0)
    with ThreadPoolExecutor(1) as callers:
        held = callers.submit(runtime.run_mcp_tool, 'health', None, lambda: release.wait(5))
        try:
            assert _wait_until(lambda: slots.active() == 1)
            with runtime.request_deadline(time.perf_counter(), .05):
                with pytest.raises(MCPError) as caught:
                    runtime.run_mcp_tool(tool, None, lambda: pytest.fail('expired call executed'))
            assert caught.value.code == tool_codes.MCP_TOOL_TIMEOUT_ERROR_CODE
            assert 'nothing was changed' in caught.value.message
            assert 'may or may not' not in caught.value.message
            assert 'unconfirmed' not in caught.value.data
            assert slots.active() == 1
        finally:
            release.set()
        assert held.result(5)
    assert runtime.run_mcp_tool('health', None, lambda: 'next') == 'next'
    assert slots.active() == 0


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
        held = callers.submit(runtime.run_mcp_tool, 'health', None, hold)
        try:
            assert entered.wait(2)
            queued = callers.submit(runtime.run_mcp_tool, 'health', None,
                                    lambda: pytest.fail('shutdown admitted queued work'))
            with pytest.raises(ExceptionGroup, match='resources remain owned') as failed_close:
                serving.close(timeout=.01)
            assert len(failed_close.value.exceptions) == 1
            assert isinstance(failed_close.value.exceptions[0], TimeoutError)
            with pytest.raises(MCPError) as caught:
                queued.result(2)
            assert caught.value.data['code'] == 'service_stopping'
            assert caught.value.data['retry_after_ms'] == protocol.RETRY_AFTER_MS
        finally:
            release.set()
        assert held.result(5)
    serving.close()
    assert slots.active() == 0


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
        with pytest.raises(MCPError) as caught:
            runtime.run_mcp_tool('remember', None, write)
    pool.close()
    assert caught.value.code == tool_codes.MCP_TOOL_TIMEOUT_ERROR_CODE
    assert committed == []
    assert _wait_until(lambda: slots.active() == 0)


def test_a_write_allowed_to_start_keeps_an_uncertain_timeout(monkeypatch):
    entered, release = threading.Event(), threading.Event()
    changes = []
    offset = [0.0]
    wait = worker.wait

    def expire_after_entry(futures, **_kwargs):
        assert entered.wait(5)
        offset[0] = 60.0
        return wait(futures, timeout=.001)

    def write():
        entered.set()
        assert release.wait(10)
        changes.append('committed')

    use_call_clock(monkeypatch, lambda: time.perf_counter() + offset[0])
    monkeypatch.setattr(worker, 'wait', expire_after_entry)
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 30.)
    with ThreadPoolExecutor(1) as caller:
        running = caller.submit(runtime.run_mcp_tool, 'remember', None, write)
        try:
            assert entered.wait(2)
            with pytest.raises(MCPError) as caught:
                running.result(2)
            assert 'may or may not have committed' in caught.value.message
            assert 'nothing was changed' not in caught.value.message
            assert caught.value.data['unconfirmed'] is True
            assert changes == []
        finally:
            release.set()
    assert _wait_until(lambda: slots.active() == 0)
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
    with runtime.request_deadline(time.perf_counter() - 4.0, 5.0):
        assert runtime.run_mcp_tool('health', None, lambda: 'served') == 'served'
    assert len(budgets) == 1
    assert 0 < budgets[0] <= 1.0


def test_a_busy_admission_that_outlives_the_deadline_is_a_timeout(monkeypatch):
    """Admission that stayed busy past the deadline, before the body started, ends as a timeout."""
    from contextlib import contextmanager

    from daecore.operations import runtime as operations
    from daecore.operations.errors import OperationRefusal, OperationRefusedError

    wait = worker.wait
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
    monkeypatch.setattr(worker, 'wait', until_the_worker_answers)
    with runtime.request_deadline(time.perf_counter(), .05):
        with pytest.raises(MCPError) as caught:
            runtime.run_mcp_tool('health', None, lambda: pytest.fail('a refused call ran'))
    assert caught.value.code == tool_codes.MCP_TOOL_TIMEOUT_ERROR_CODE
    assert _wait_until(lambda: slots.active() == 0)
