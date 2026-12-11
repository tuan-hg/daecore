"""Native MCP tool timeout guard tests."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest
from mcp.shared.exceptions import MCPError

from daecore import request_deadline
from daecore.observability.semconv import validate_event_record
from daecore.relay_support import protocol
from daecore.request_deadline import RequestDeadline
from daecore.server import tool_audit, tool_runtime
from daecore.server.lifecycle import get_context as serving_context
from daecore.server.packets import PendingToolResult, RememberPacket, envelope
from daecore.server.tool_codes import (
    MCP_TOOL_ACCELERATOR_ERROR_CODE,
    MCP_TOOL_CONFIG_ERROR_CODE,
    MCP_TOOL_STORE_LOCKED_ERROR_CODE,
    MCP_TOOL_TIMEOUT_ERROR_CODE,
    MCP_TOOL_TIMEOUT_HARD_EXIT_CODE,
    MCP_TOOL_WARMING_ERROR_CODE,
)
from tests._helpers.search_membership import memory_store_stub

#: How long a test waits on a paused worker before its deadline counts from arrival again.
PAUSED_WORKER_SECONDS = 30.0
_REAL_REMAINING = RequestDeadline.remaining


@pytest.fixture(autouse=True)
def _deadlines_count_from_the_body(monkeypatch):
    """Keep a paused worker from deciding a test before its code has run.

    These deadlines are short, and a body that starts after its deadline is
    refused, which has its own test here. The body's own time stays real, and
    a body that never starts still fails once the allowance has passed.
    """
    def remaining_from_the_body(call):
        # The deadline's own clock, which some tests here replace.
        now = request_deadline.time.perf_counter()
        began = getattr(call, 'execution_started_at', None)
        if began is None or now - call.started > PAUSED_WORKER_SECONDS:
            return _REAL_REMAINING(call)
        return max(0.0, began[0] + call.timeout_sec - now) if began else call.timeout_sec

    monkeypatch.setattr(RequestDeadline, 'remaining', remaining_from_the_body)


def _events(tmp_path):
    path = tmp_path / 'mcp_events.jsonl'
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def _await_released_slots():
    deadline = time.monotonic() + 5
    while tool_runtime._active_worker_count() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert tool_runtime._active_worker_count() == 0


@pytest.mark.parametrize('tool', ['annotate_memory', 'recall'])
@pytest.mark.parametrize('state', ['enabled', 'disabled', 'indeterminate', 'unreadable'])
def test_fresh_content_admission_requires_readable_enabled_state(monkeypatch, tool, state):
    from daecore.daemon.quiescence import get_quiescence_controller
    from daecore.operations.context import current_operation_context
    from daecore.operations.contract import Authority, Effect

    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 5.0)
    calls = []

    def sentinel_state(*, scope):
        assert scope == 'user'
        if state == 'unreadable':
            raise OSError('cannot read lifecycle marker')
        return state

    monkeypatch.setattr('daecore.enablement.sentinel_state', sentinel_state)

    def body():
        context = current_operation_context()
        assert context is not None
        if tool == 'annotate_memory':
            context.require(Authority.CANONICAL_STORE, Effect.MUTATE)
        calls.append(tool)
        return 'completed'

    assert current_operation_context() is None
    if state == 'enabled':
        assert tool_runtime.run_mcp_tool(tool, None, body) == 'completed'
        assert calls == [tool]
    else:
        with pytest.raises(MCPError) as raised:
            tool_runtime.run_mcp_tool(tool, None, body)
        assert calls == []
        assert raised.value.data == (
            {'disabled': True, 'retryable': False} if state == 'disabled'
            else {'lifecycle_indeterminate': True, 'retryable': True}
        )
        assert 'maintenance' not in raised.value.message.lower()
    assert tool_runtime.run_mcp_tool('health', None, lambda: 'diagnostic') == 'diagnostic'
    _await_released_slots()
    assert current_operation_context() is None
    assert get_quiescence_controller().snapshot().active_units == ()


def test_lifecycle_read_failure_does_not_interrupt_an_admitted_operation(monkeypatch):
    from daecore.operations.context import current_operation_context
    from daecore.operations.contract import Authority, Effect

    state = ['enabled']
    monkeypatch.setattr('daecore.enablement.sentinel_state', lambda **_kw: state[0])

    def body():
        state[0] = 'indeterminate'
        current_operation_context().require(Authority.CANONICAL_STORE, Effect.MUTATE)
        return 'completed'

    assert tool_runtime.run_mcp_tool('annotate_memory', None, body) == 'completed'
    with pytest.raises(MCPError):
        tool_runtime.run_mcp_tool('annotate_memory', None, lambda: pytest.fail('fresh work ran'))


def _wait_for_worker_entry(monkeypatch, entered):
    from concurrent.futures import ThreadPoolExecutor

    class EnteredExecutor(ThreadPoolExecutor):
        def submit(self, fn, /, *args, **kwargs):
            future = super().submit(fn, *args, **kwargs)
            assert entered.wait(timeout=PAUSED_WORKER_SECONDS), 'worker never entered its native mutation unit'
            return future

    monkeypatch.setattr(tool_runtime, 'ThreadPoolExecutor', EnteredExecutor)


@pytest.mark.parametrize('stage', ['event', 'callback', 'callback-registered'])
@pytest.mark.parametrize('body_ended', [False, True])
def test_containment_setup_failure_exits_only_while_a_real_worker_remains(tmp_path, stage, body_ended):
    script = r'''
import os, sys, threading
import time
from types import SimpleNamespace
from daecore import request_deadline as deadline_owner
from daecore.server import tool_runtime
from mcp.shared.exceptions import MCPError
from daecore.relay_support import protocol
# Admission keeps the whole deadline; the waiter's own wait expires once the body runs.
protocol.TOOL_TIMEOUT_SEC = 30.0
entered, release = threading.Event(), threading.Event()
original_event, original_wait = threading.Event, tool_runtime.wait
offset = [0.0]
tool_runtime.time = SimpleNamespace(perf_counter=lambda: time.perf_counter() + offset[0])
deadline_owner.time = tool_runtime.time
stage, body_ended = sys.argv[1], sys.argv[2] == 'True'
def fail(*args, **kwargs):
    raise MemoryError('containment setup unavailable')
def observe_wait(futures, **kwargs):
    assert entered.wait(30)
    outcome = original_wait(futures, timeout=0.001)
    # Expire the real deadline before injecting containment setup failure;
    # an early waiter wakeup alone is not a request timeout.
    offset[0] = 60.0
    future, = futures
    if body_ended:
        release.set()
        future.result(timeout=30)
    if stage == 'event':
        threading.Event = fail
    else:
        register = future.add_done_callback
        def broken_registration(callback):
            if stage == 'callback-registered':
                register(callback)
            fail()
        future.add_done_callback = broken_registration
    return outcome
def body():
    entered.set()
    assert release.wait(30)
tool_runtime.wait = observe_wait
try:
    tool_runtime.run_mcp_tool('health', None, body)
except MCPError:
    assert body_ended
    assert tool_runtime._active_worker_count() == 0
    print('completed body released', flush=True)
finally:
    threading.Event = original_event
    release.set()
'''
    result = subprocess.run([sys.executable, '-c', script, stage, str(body_ended)],
                            cwd=tmp_path, env=dict(os.environ), capture_output=True, text=True, timeout=120)
    assert result.returncode == (0 if body_ended else MCP_TOOL_TIMEOUT_HARD_EXIT_CODE), result.stderr
    assert result.stdout.strip() == ('completed body released' if body_ended else '')


def test_guard_returns_success_before_deadline(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 0.5)

    wrapped = tool_runtime.mcp_tool_guard('recall')(lambda ctx=None: 'ok')

    assert wrapped() == 'ok'
    assert _events(tmp_path) == []


@pytest.mark.parametrize('finished_late', [False, True])
def test_completed_read_uses_worker_completion_time_and_never_serializes_late(monkeypatch, tmp_path, finished_late):
    from concurrent.futures import ThreadPoolExecutor

    clock = [100.0]
    serialized = []
    exits = []
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setattr(tool_runtime, 'time', SimpleNamespace(perf_counter=lambda: clock[0]))
    from daecore import request_deadline as deadlines
    monkeypatch.setattr(deadlines, 'time', tool_runtime.time)
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 30.0)
    monkeypatch.setattr(os, '_exit', exits.append)

    class CompletedExecutor(ThreadPoolExecutor):
        def submit(self, fn, /, *args, **kwargs):
            future = super().submit(fn, *args, **kwargs)
            # The waiter always sees a completed future, even after the worker
            # itself reports the deadline. A delayed waiter alone is harmless.
            try:
                future.result(timeout=5)
            except tool_runtime.RequestDeadlineExceeded:
                pass
            clock[0] += 60
            return future

    monkeypatch.setattr(tool_runtime, 'ThreadPoolExecutor', CompletedExecutor)

    @tool_runtime.mcp_tool_guard('recall')
    def read() -> RememberPacket:
        if finished_late:
            clock[0] += 60
        return PendingToolResult(envelope('recall', outcome='served', duration_ms=0),
                                 on_serialized=serialized.append)

    if finished_late:
        with pytest.raises(MCPError) as caught:
            read()
        assert caught.value.code == MCP_TOOL_TIMEOUT_ERROR_CODE
        assert serialized == []
    else:
        assert not read().is_error
        assert len(serialized) == 1
    assert len([event for event in _events(tmp_path) if event['kind'] == 'mcp_tool_timed_out']) == int(finished_late)
    assert tool_runtime._active_worker_count() == 0
    assert exits == []
    assert tool_runtime.run_mcp_tool('health', None, lambda: 'healthy') == 'healthy'


@pytest.mark.parametrize('stage', ['validate', 'serialize'])
def test_preparing_a_reply_counts_against_the_deadline_and_holds_the_worker_slot(monkeypatch, tmp_path, stage):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 1.0)
    monkeypatch.setenv('DAECORE_MCP_TIMEOUT_HARD_EXIT_SEC', '5')
    exits = []
    monkeypatch.setattr(os, '_exit', exits.append)
    entered, release = threading.Event(), threading.Event()

    def stall(*_args):
        entered.set()
        assert release.wait(3)

    if stage == 'validate':
        validate = PendingToolResult.validate

        def slow_validate(self, function):
            stall()
            validate(self, function)

        monkeypatch.setattr(PendingToolResult, 'validate', slow_validate)

    @tool_runtime.mcp_tool_guard('recall')
    def read() -> RememberPacket:
        return PendingToolResult(envelope('recall', outcome='served', duration_ms=0),
                                 on_serialized=stall if stage == 'serialize' else None)

    try:
        with pytest.raises(MCPError) as caught:
            read()
        assert caught.value.code == MCP_TOOL_TIMEOUT_ERROR_CODE
        assert entered.is_set()
        assert tool_runtime._active_worker_count() == 1
    finally:
        release.set()
    _await_released_slots()
    assert exits == []


def test_a_reply_that_cannot_be_prepared_counts_as_the_calls_error(monkeypatch, tmp_path):
    from daecore.observability import rolling

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setattr(rolling, 'MCP_CALLS', rolling.RollingWindow())

    def broken(_body):
        raise RuntimeError('the reply could not be prepared')

    @tool_runtime.mcp_tool_guard('recall')
    def read() -> RememberPacket:
        return PendingToolResult(envelope('recall', outcome='served', duration_ms=0), on_serialized=broken)

    with pytest.raises(RuntimeError, match='could not be prepared'):
        read()
    assert rolling.MCP_CALLS.snapshot()['by_outcome'] == {'error:RuntimeError': 1}
    _await_released_slots()


def test_a_stalled_timeout_record_never_holds_a_finished_workers_slot(monkeypatch, tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    clock = [100.0]
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setattr(tool_runtime, 'time', SimpleNamespace(perf_counter=lambda: clock[0]))
    from daecore import request_deadline as deadlines
    monkeypatch.setattr(deadlines, 'time', tool_runtime.time)
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 30.0)
    recording, release, errors = threading.Event(), threading.Event(), []

    def stalled_record(*_args, **_kwargs):
        recording.set()
        release.wait(10)

    monkeypatch.setattr(tool_audit, 'emit_timeout', stalled_record)

    class CompletedExecutor(ThreadPoolExecutor):
        def submit(self, fn, /, *args, **kwargs):
            future = super().submit(fn, *args, **kwargs)
            # The waiter sees a finished future whose own deadline check failed.
            with pytest.raises(tool_runtime.RequestDeadlineExceeded):
                future.result(timeout=5)
            return future

    monkeypatch.setattr(tool_runtime, 'ThreadPoolExecutor', CompletedExecutor)

    @tool_runtime.mcp_tool_guard('recall')
    def late() -> RememberPacket:
        clock[0] += 60
        return PendingToolResult(envelope('recall', outcome='served', duration_ms=0))

    def call():
        try:
            late()
        except MCPError as exc:
            errors.append(exc.code)

    caller = threading.Thread(target=call, daemon=True)
    caller.start()
    try:
        assert recording.wait(5)
        assert tool_runtime._active_worker_count() == 0
    finally:
        release.set()
        caller.join(5)
    assert errors == [MCP_TOOL_TIMEOUT_ERROR_CODE]


def test_completed_mutation_keeps_its_committed_outcome_after_deadline(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    clock = [100.0]
    monkeypatch.setattr(tool_runtime, 'time', SimpleNamespace(perf_counter=lambda: clock[0]))
    from daecore import request_deadline as deadlines
    monkeypatch.setattr(deadlines, 'time', tool_runtime.time)
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 30.0)

    class CompletedExecutor(ThreadPoolExecutor):
        def submit(self, fn, /, *args, **kwargs):
            future = super().submit(fn, *args, **kwargs)
            future.result(timeout=5)
            return future

    monkeypatch.setattr(tool_runtime, 'ThreadPoolExecutor', CompletedExecutor)

    def committed():
        clock[0] += 60
        return 'committed with retry identity'

    assert tool_runtime.run_mcp_tool('annotate_memory', None, committed) == 'committed with retry identity'
    assert tool_runtime._active_worker_count() == 0


def test_a_failed_operation_lock_is_an_operator_error_and_the_tool_never_runs(monkeypatch):
    import errno

    from daecore.operations import lease
    from daecore.server.tool_codes import MCP_TOOL_LOCK_FAULT_ERROR_CODE

    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 5.0)
    original = lease.lock_operations

    def denied(*, exclusive):
        _lock, unlock = original(exclusive=exclusive)

        def lock(_fd):
            # Windows reports a denied lock with EACCES and its own code, which names no holder.
            failure = OSError(errno.EACCES, os.strerror(errno.EACCES))
            failure.winerror = 5
            raise failure

        return lock, unlock

    monkeypatch.setattr(lease, 'lock_operations', denied)
    calls = []
    with pytest.raises(MCPError) as raised:
        tool_runtime.run_mcp_tool('recall', None, lambda: calls.append(True))
    assert calls == []
    assert raised.value.code == MCP_TOOL_LOCK_FAULT_ERROR_CODE
    # The message is the fault's own text, which names the repair the data also carries.
    assert raised.value.message == f"Daecore could not acquire its operation lock (EACCES); {raised.value.data['action']}."
    assert {key: raised.value.data[key] for key in ('code', 'retryable', 'action_by')} == {
        'code': 'operation_lock_failed', 'retryable': False, 'action_by': 'operator'}
    assert 'daecore doctor' in raised.value.data['action']
    _await_released_slots()


@pytest.mark.parametrize('wrapped', [False, True], ids=['direct', 'as-cause'])
def test_a_failed_model_execution_lock_is_the_same_operator_error(monkeypatch, tmp_path, wrapped):
    import errno

    from daecore._exclusive_lock import ExecutionQueueLockError
    from daecore.server.tool_codes import MCP_TOOL_LOCK_FAULT_ERROR_CODE

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 5.0)

    def body(ctx=None):
        fault = ExecutionQueueLockError('native', errno.EACCES, 5)
        if wrapped:
            raise RuntimeError('the query could not be embedded') from fault
        raise fault

    with pytest.raises(MCPError) as caught:
        tool_runtime.mcp_tool_guard('recall')(body)()
    assert caught.value.code == MCP_TOOL_LOCK_FAULT_ERROR_CODE
    assert caught.value.message == f"Daecore could not acquire its model execution lock (EACCES); {caught.value.data['action']}."
    assert {key: caught.value.data[key] for key in ('code', 'retryable', 'action_by')} == {
        'code': 'execution_queue_lock_failed', 'retryable': False, 'action_by': 'operator'}
    _await_released_slots()


def test_gpu_worker_timeout_returns_its_cause_without_arming_daemon_exit(monkeypatch, tmp_path):
    from daecore.inference.sessions.model_worker import _WorkerClient
    from tests._helpers.model_workers import stalled_after_ready

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 3.0)
    exits = []
    monkeypatch.setattr(os, '_exit', exits.append)
    # The child imports only the stand-in's module, never this test's server stack.
    client = _WorkerClient(worker_main=stalled_after_ready, start_timeout_sec=5.)
    try:
        client._start_locked(deadline=time.perf_counter() + 5)
        wrapped = tool_runtime.mcp_tool_guard('recall')(
            lambda ctx=None: client.request('run_session', {}, timeout_sec=.05, start=False,
                                             provider='CUDAExecutionProvider'))
        with pytest.raises(MCPError) as caught:
            wrapped()
        assert caught.value.code == MCP_TOOL_ACCELERATOR_ERROR_CODE
        assert caught.value.data['code'] == 'gpu_execution_timeout'
        assert caught.value.data['provider'] == 'CUDAExecutionProvider'
        assert not exits and not any(event['kind'] == 'mcp_tool_timed_out' for event in _events(tmp_path))
        assert tool_runtime.mcp_tool_guard('recall')(lambda ctx=None: 'still available')() == 'still available'
    finally:
        client.shutdown()


def test_observation_failure_preserves_the_tools_error_packet(monkeypatch, tmp_path):
    from daecore.observability import rolling
    from daecore.server.packets import PendingToolResult, envelope

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setattr(rolling, 'MCP_CALLS', rolling.RollingWindow())
    result = PendingToolResult(envelope('recall', outcome='error', duration_ms=1.0,
                         ok=False, code='composition_failed', error='The lookup failed.')).serialize(time.perf_counter())

    def broken_observation(_):
        raise RuntimeError('observation failed')

    monkeypatch.setattr(tool_audit, 'result_outcome', broken_observation)
    wrapped = tool_runtime.mcp_tool_guard('recall')(lambda ctx=None: result)
    assert wrapped() is result
    assert result.is_error
    assert rolling.MCP_CALLS.snapshot()['by_outcome'] == {'outcome_unavailable': 1}


def test_guard_raises_mcp_error_and_logs_when_tool_exceeds_deadline(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 1.0)
    entered, release, completed = threading.Event(), threading.Event(), threading.Event()
    _wait_for_worker_entry(monkeypatch, entered)

    def _slow(ctx=None):
        entered.set()
        release.wait(timeout=2)
        completed.set()
        return 'too late'

    wrapped = tool_runtime.mcp_tool_guard('recall')(_slow)
    try:
        with pytest.raises(MCPError) as exc_info:
            wrapped()
        # The response must precede the running body's completion. This
        # detects a blocking executor shutdown without a machine-speed bound.
        assert not completed.is_set()
        err = exc_info.value
        assert err.code == MCP_TOOL_TIMEOUT_ERROR_CODE
        assert err.data['tool'] == 'recall'
        assert any(ev['kind'] == 'mcp_tool_timed_out' for ev in _events(tmp_path))
    finally:
        release.set()
        assert completed.wait(timeout=2)


def test_timed_out_worker_remains_in_maintenance_quiescence_until_it_finishes(
    monkeypatch,
    tmp_path,
):
    from daecore.daemon.quiescence import (
        get_quiescence_controller,
        reset_quiescence_controller_for_tests,
    )

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'system-home'))
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path / 'local-app-data'))
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 1.0)
    monkeypatch.setenv('DAECORE_MCP_TIMEOUT_HARD_EXIT_SEC', '2')
    reset_quiescence_controller_for_tests()
    release = threading.Event()
    entered = threading.Event()

    # Exercise a timeout of RUNNING work. OS scheduling before admission is a
    # distinct cancellation case. Allow real admission time, and prove that
    # the body entered before asserting running-worker containment.
    _wait_for_worker_entry(monkeypatch, entered)

    def _blocked(ctx=None):
        entered.set()
        release.wait(timeout=5.0)
        return 'late'

    wrapped = tool_runtime.mcp_tool_guard('recall')(_blocked)
    try:
        with pytest.raises(MCPError):
            wrapped()
        controller = get_quiescence_controller()
        assert dict(controller.snapshot().active_units) == {'mcp-tool-execution': 1}
    finally:
        release.set()
    deadline = time.monotonic() + 1.0
    while controller.snapshot().active_units and time.monotonic() < deadline:
        time.sleep(0.01)

    assert controller.snapshot().active_units == ()


def test_timed_out_worker_schedules_hard_exit_when_still_running(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 1.0)
    monkeypatch.setenv('DAECORE_MCP_TIMEOUT_HARD_EXIT_SEC', '0.03')
    exits: list[int] = []
    release = threading.Event()

    monkeypatch.setattr(os, '_exit', lambda code: exits.append(code))

    def _stuck(ctx=None):
        release.wait(timeout=5.0)
        return 'too late'

    wrapped = tool_runtime.mcp_tool_guard('recall')(_stuck)

    with pytest.raises(MCPError):
        wrapped()

    deadline = time.monotonic() + 0.5
    while not exits and time.monotonic() < deadline:
        time.sleep(0.01)
    release.set()

    assert exits == [MCP_TOOL_TIMEOUT_HARD_EXIT_CODE]
    events = _events(tmp_path)
    assert any(ev['kind'] == 'mcp_tool_timeout_hard_exit' for ev in events)


def test_a_slow_read_keeps_the_daemon_up_for_every_other_session(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.delenv('DAECORE_MCP_TIMEOUT_HARD_EXIT_SEC', raising=False)
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', .1)
    exits: list[int] = []
    monkeypatch.setattr(os, '_exit', exits.append)

    @tool_runtime.mcp_tool_guard('browse')
    def slow(ctx=None):
        time.sleep(5.5)  # past the five seconds a late write gets
        return 'too late'

    with pytest.raises(MCPError) as refused:
        slow()
    assert refused.value.error.code == MCP_TOOL_TIMEOUT_ERROR_CODE

    deadline = time.monotonic() + 10
    while not exits and time.monotonic() < deadline and not any(
            ev['kind'] == 'mcp_tool_late_finished' for ev in _events(tmp_path)):
        time.sleep(0.05)

    assert exits == []
    assert any(ev['kind'] == 'mcp_tool_late_finished' for ev in _events(tmp_path))
    _await_released_slots()


@pytest.mark.parametrize(('tool', 'grace'), [('browse', 60.0), ('recall', 60.0), ('remember', 5.0)])
def test_only_a_late_read_gets_the_long_grace_before_an_exit(tool, grace, monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.delenv('DAECORE_MCP_TIMEOUT_HARD_EXIT_SEC', raising=False)
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', .1)
    monkeypatch.setattr(os, '_exit', lambda code: pytest.fail('a call this short never reaches the exit'))
    release = threading.Event()

    with pytest.raises(MCPError):
        tool_runtime.run_mcp_tool(tool, None, lambda: release.wait(5.0))
    release.set()

    timed_out = next(ev for ev in _events(tmp_path) if ev['kind'] == 'mcp_tool_timed_out')
    assert timed_out['hard_exit_after_sec'] == grace
    _await_released_slots()


def _timed_out_recall(monkeypatch):
    """One recall that runs past its deadline while reranking; returns its error's data."""
    from daecore.stage_timings import stage

    entered, release = threading.Event(), threading.Event()
    _wait_for_worker_entry(monkeypatch, entered)

    def reranks_too_long(ctx=None):
        entered.set()
        with stage('reranking'):
            release.wait(5.0)

    try:
        with pytest.raises(MCPError) as raised:
            tool_runtime.mcp_tool_guard('recall')(reranks_too_long)()
    finally:
        release.set()
        _await_released_slots()
    return raised.value.data


def _short_recalls(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 1.0)
    monkeypatch.setattr(os, '_exit', lambda code: pytest.fail('a released worker never reaches the exit'))


def test_searches_that_keep_running_out_of_time_stop_asking_for_a_retry(monkeypatch, tmp_path):
    """The second recall in a row past its deadline names the step that used the time and sends the operator to
    Doctor; only a recall whose search replied in time ends the run, never one that was refused."""
    from daecore.request_deadline import note_answered

    _short_recalls(monkeypatch, tmp_path)
    first = _timed_out_recall(monkeypatch)
    assert (first['retryable'], first['action_by']) == (True, 'agent')
    assert first['action'] == ('Retry the identical call once. If it times out again, the operator runs '
                               '`daecore doctor`.')
    second = _timed_out_recall(monkeypatch)
    assert (second['retryable'], second['action_by']) == (False, 'operator')
    assert second['action'] == ('2 searches in a row ran out of time in the last 30 minutes, the last spending most '
                                'of its time reranking, so retrying will not help; the operator runs '
                                '`daecore doctor`.')
    # A refused question returns in time without searching, so it says nothing about whether searches answer.
    assert tool_runtime.mcp_tool_guard('recall')(lambda ctx=None: 'refused')() == 'refused'
    assert _timed_out_recall(monkeypatch)['action'].startswith('3 searches in a row ran out of time')

    def replies(ctx=None):
        note_answered()
        return 'in time'

    assert tool_runtime.mcp_tool_guard('recall')(replies)() == 'in time'
    assert _timed_out_recall(monkeypatch)['retryable'] is True


def test_a_timeout_reply_describes_the_run_its_own_record_left(monkeypatch, tmp_path):
    """A search that answers between this timeout's record and its reply does not turn the reply into a retry."""
    from daecore.observability import rolling

    _short_recalls(monkeypatch, tmp_path)
    record = rolling.record_search_timeout
    record(None)

    def then_another_search_answers(stages):
        run = record(stages)
        rolling.record_search_answered()
        return run

    monkeypatch.setattr(rolling, 'record_search_timeout', then_another_search_answers)
    data = _timed_out_recall(monkeypatch)
    assert (data['retryable'], data['action_by']) == (False, 'operator')
    assert data['action'].startswith('2 searches in a row ran out of time')


def test_a_call_past_its_deadline_records_the_step_it_is_stuck_on(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', .1)
    monkeypatch.setattr(os, '_exit', lambda code: pytest.fail('a call this short never reaches the exit'))
    release = threading.Event()

    def the_step_that_stalled():
        release.wait(5.0)

    with pytest.raises(MCPError):
        tool_runtime.run_mcp_tool('browse', None, the_step_that_stalled)
    release.set()

    timed_out = next(ev for ev in _events(tmp_path) if ev['kind'] == 'mcp_tool_timed_out')
    assert 'the_step_that_stalled' in timed_out['stuck_at']
    assert validate_event_record('mcp_events', timed_out) == []
    assert validate_event_record('mcp_events', {**timed_out, 'stuck_at': 7})
    _await_released_slots()


def test_a_stack_that_cannot_be_read_costs_only_the_step_in_the_record(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', .1)
    monkeypatch.setattr(os, '_exit', lambda code: pytest.fail('a call this short never reaches the exit'))
    release = threading.Event()

    def refused():
        raise RuntimeError('an audit hook refused this')

    monkeypatch.setattr(sys, '_current_frames', refused)

    with pytest.raises(MCPError) as timed_out_call:
        tool_runtime.run_mcp_tool('browse', None, lambda: release.wait(5.0))
    assert timed_out_call.value.error.code == MCP_TOOL_TIMEOUT_ERROR_CODE
    assert tool_runtime._active_worker_count() == 1
    release.set()

    timed_out = next(ev for ev in _events(tmp_path) if ev['kind'] == 'mcp_tool_timed_out')
    assert 'stuck_at' not in timed_out
    _await_released_slots()


def test_a_call_that_ended_before_its_stack_was_read_names_no_step(monkeypatch, tmp_path):
    """The wait can report unfinished work just as the worker ends; idle executor code is no stuck step."""
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', .1)
    monkeypatch.setattr(os, '_exit', lambda code: pytest.fail('a finished call never reaches the exit'))
    pools = []

    class SharedPool(ThreadPoolExecutor):
        """Keeps its idle worker after the call, as the pool behind frozen reads does."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            pools.append(self)

        def shutdown(self, *_args, **_kwargs):
            pass

    def wait_outlasted_by_the_worker(futures, **_kwargs):
        time.sleep(.2)
        for future in futures:
            future.result()
        return SimpleNamespace(done=())

    monkeypatch.setattr(tool_runtime, 'ThreadPoolExecutor', SharedPool)
    monkeypatch.setattr(tool_runtime, 'wait', wait_outlasted_by_the_worker)

    try:
        with pytest.raises(MCPError):
            tool_runtime.run_mcp_tool('browse', None, lambda: 'done')
    finally:
        for pool in pools:
            ThreadPoolExecutor.shutdown(pool)

    timed_out = next(ev for ev in _events(tmp_path) if ev['kind'] == 'mcp_tool_timed_out')
    assert 'stuck_at' not in timed_out
    _await_released_slots()


@pytest.mark.parametrize('stalled', ['the record', 'reading the stack'])
def test_a_stalled_timeout_record_never_delays_containment(stalled, monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 1.0)
    monkeypatch.setenv('DAECORE_MCP_TIMEOUT_HARD_EXIT_SEC', '0.03')
    exits, errors, release = [], [], threading.Event()
    stall_over = []

    def stall(result=None):
        # Held until the test ends, so an exit that waited for it could never arrive in time.
        release.wait(60)
        stall_over.append(True)
        return result

    # The exit notes whether the stall had ended by then: containment must never wait for it.
    monkeypatch.setattr(os, '_exit', lambda code: exits.append((code, bool(stall_over))))
    if stalled == 'the record':
        monkeypatch.setattr(tool_audit, 'emit_timeout', lambda *_args, **_kwargs: stall())
    else:
        monkeypatch.setattr(sys, '_current_frames', lambda: stall({}))

    @tool_runtime.mcp_tool_guard('recall')
    def stuck(ctx=None):
        release.wait(60)
        return 'too late'

    def call():
        try:
            stuck()
        except MCPError as exc:
            errors.append(exc.code)

    caller = threading.Thread(target=call, daemon=True)
    caller.start()
    try:
        # Waits for the exit itself, so a paused worker only delays it; the stall above never ends first.
        deadline = time.monotonic() + 30
        while not exits and time.monotonic() < deadline:
            time.sleep(0.01)
        assert exits == [(MCP_TOOL_TIMEOUT_HARD_EXIT_CODE, False)]
    finally:
        release.set()
        caller.join(5)
    assert errors == [MCP_TOOL_TIMEOUT_ERROR_CODE]
    _await_released_slots()


def test_a_stalled_hard_exit_record_never_postpones_the_exit(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 1.0)
    monkeypatch.setenv('DAECORE_MCP_TIMEOUT_HARD_EXIT_SEC', '0.03')
    exits, release, recording = [], threading.Event(), threading.Event()
    monkeypatch.setattr(os, '_exit', exits.append)

    def stalled_record(*_args):
        recording.set()
        release.wait(10)

    monkeypatch.setattr(tool_audit, 'emit_timeout_hard_exit', stalled_record)

    @tool_runtime.mcp_tool_guard('recall')
    def stuck(ctx=None):
        release.wait(10)
        return 'too late'

    try:
        with pytest.raises(MCPError):
            stuck()
        deadline = time.monotonic() + 3
        while not exits and time.monotonic() < deadline:
            time.sleep(0.01)
        assert recording.is_set()
        assert exits == [MCP_TOOL_TIMEOUT_HARD_EXIT_CODE]
    finally:
        release.set()
    _await_released_slots()


@pytest.mark.parametrize('body_ended', [False, True])
@pytest.mark.parametrize('stage', ['construct', 'start'])
def test_watchdog_start_failure_contains_the_timed_out_worker(monkeypatch, body_ended, stage):
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 1.0)
    monkeypatch.setenv('DAECORE_MCP_TIMEOUT_HARD_EXIT_SEC', '5')
    exits, events, futures = [], [], []
    entered, release, callbacks_done = threading.Event(), threading.Event(), threading.Event()
    _wait_for_worker_entry(monkeypatch, entered)
    start = threading.Thread.start
    thread_class = threading.Thread

    def fail_watchdog():
        if body_ended:
            # This observer follows the production release/cancel callback.
            futures[0].add_done_callback(lambda _future: callbacks_done.set())
            release.set()
            assert callbacks_done.wait(5)
        raise (MemoryError if stage == 'construct' else RuntimeError)('thread unavailable')

    def start_worker(thread):
        if thread.name.startswith('daecore-timeout-hard-exit-'):
            fail_watchdog()
        return start(thread)

    def construct(*args, **kwargs):
        if kwargs.get('name', '').startswith('daecore-timeout-hard-exit-'):
            fail_watchdog()
        return thread_class(*args, **kwargs)

    wait = tool_runtime.wait

    def observe_wait(waited, **kwargs):
        futures.extend(waited)
        return wait(waited, **kwargs)

    if stage == 'construct':
        monkeypatch.setattr(threading, 'Thread', construct)
    else:
        monkeypatch.setattr(threading.Thread, 'start', start_worker)
    monkeypatch.setattr(tool_runtime, 'wait', observe_wait)
    monkeypatch.setattr(os, '_exit', exits.append)
    monkeypatch.setattr(tool_audit, 'emit_timeout_hard_exit',
                        lambda name, _client, seconds: events.append((name, seconds)))

    def body():
        entered.set()
        release.wait(5)

    try:
        with pytest.raises(MCPError):
            tool_runtime.run_mcp_tool('health', None, body)
        assert exits == ([] if body_ended else [MCP_TOOL_TIMEOUT_HARD_EXIT_CODE])
        assert events == ([] if body_ended else [('health', 5.0)])
    finally:
        release.set()
        _await_released_slots()


def test_guard_converts_an_index_fault_to_the_unavailable_refusal(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 0.5)

    from daecore.storage.index import errors

    def _broken(ctx=None):
        raise errors.EmbedderMismatchError('index embedder does not match active embedder')

    wrapped = tool_runtime.mcp_tool_guard('recall')(_broken)

    with pytest.raises(MCPError) as exc_info:
        wrapped()

    err = exc_info.value
    # A fault found mid-call gets the refusal every later call gets from the gate.
    assert err.code == MCP_TOOL_WARMING_ERROR_CODE
    assert err.data['failure_class'] == 'index-fault' and err.data['retryable'] is False
    assert err.data['repair'] == 'daecore refresh --all'
    assert err.data['detail'] == 'index embedder does not match active embedder'
    assert any(ev['kind'] == 'mcp_tool_config_error' for ev in _events(tmp_path))


def test_guard_converts_store_fs_refusal(monkeypatch, tmp_path):
    from daecore.storage.database import StoreFsUnsafeError

    # Controlled handlers isolate the outer filesystem/protocol guard from
    # the separately tested durable memory coordinator.
    monkeypatch.setattr('daecore.server.mutations.run_memory_mutation',
                        lambda function, args, kwargs, **_context: function(*args, **kwargs))

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))

    def _unsafe(_ctx=None):
        raise StoreFsUnsafeError(
            'rule=drive-remote; remediation: move it with '
            '`daecore relocate <folder on a fixed local drive>`',
        )

    wrapped = tool_runtime.mcp_tool_guard('remember')(_unsafe)

    with pytest.raises(MCPError) as exc_info:
        wrapped()

    err = exc_info.value
    assert err.code == MCP_TOOL_CONFIG_ERROR_CODE
    assert err.data['error_type'] == 'StoreFsUnsafeError'
    assert 'drive-remote' in err.message
    assert 'daecore relocate' in err.data['action_hint']


def test_guard_rechecks_active_filesystems_on_every_tool_operation(
    monkeypatch,
    tmp_path,
):
    from daecore.storage.database import StoreFsUnsafeError

    monkeypatch.setattr('daecore.server.mutations.run_memory_mutation',
                        lambda function, args, kwargs, **_context: function(*args, **kwargs))
    system_home = tmp_path / 'system'
    config = SimpleNamespace()
    probes = []
    calls = []

    monkeypatch.setattr(serving_context(), 'config', lambda: config)
    monkeypatch.setattr('daecore.paths.home', lambda: system_home)
    monkeypatch.setattr('daecore.memory.forget.forget_watermark', lambda _config, **_kwargs: False)
    monkeypatch.setattr(serving_context(), 'memory_store', lambda **_kwargs: memory_store_stub())

    def guard(checked):
        probes.append(checked)
        if len(probes) > 1:
            raise StoreFsUnsafeError('rule=drive-remote; relocate first')

    monkeypatch.setattr('daecore.storage.database.ensure_active_config_filesystems', guard)
    wrapped = tool_runtime.mcp_tool_guard('remember')(
        lambda ctx=None: calls.append('called') or 'ok',
    )

    assert wrapped() == 'ok'
    with pytest.raises(MCPError) as exc_info:
        wrapped()

    assert calls == ['called']
    assert probes == [config, config]
    assert 'drive-remote' in exc_info.value.message


def test_health_tool_remains_available_without_active_store_preflight(
    monkeypatch,
):
    monkeypatch.setattr(
        'daecore.storage.database.ensure_active_config_filesystems',
        lambda *_args, **_kwargs: pytest.fail('health must remain diagnostic'),
    )

    wrapped = tool_runtime.mcp_tool_guard('health')(lambda ctx=None: 'healthy')

    assert wrapped() == 'healthy'


def test_locked_store_refuses_every_content_tool_structurally(monkeypatch):
    from daecore.security import lock_state

    lock_state.set_locked('test keychain unavailable')
    try:
        wrapped = tool_runtime.mcp_tool_guard('recall')(
            lambda ctx=None: pytest.fail('locked content handler must not run')
        )
        with pytest.raises(MCPError) as exc_info:
            wrapped()
    finally:
        lock_state.clear_locked()

    err = exc_info.value
    assert err.code == MCP_TOOL_STORE_LOCKED_ERROR_CODE
    assert err.data['store_locked'] is True
    assert 'OS keychain' in err.message


def test_locked_store_keeps_health_tool_available(monkeypatch):
    from daecore.security import lock_state

    lock_state.set_locked('test keychain unavailable')
    try:
        wrapped = tool_runtime.mcp_tool_guard('health')(
            lambda ctx=None: 'locked health available'
        )
        assert wrapped() == 'locked health available'
    finally:
        lock_state.clear_locked()


def test_locked_store_precedes_recall_breach_probe(monkeypatch):
    """Locked mode is content-blind, so it cannot inspect breach state first."""
    from daecore.security import lock_state

    monkeypatch.setattr(
        'daecore.assurance.integrity.breach.BreachWatcher',
        lambda _home: pytest.fail('breach state must not be read while locked'),
    )
    wrapped = tool_runtime.mcp_tool_guard(
        'recall', breach_check=True,
    )(lambda ctx=None: 'must not run')
    lock_state.set_locked('test keychain unavailable')
    try:
        with pytest.raises(MCPError) as raised:
            wrapped()
    finally:
        lock_state.clear_locked()
    assert raised.value.data['store_locked'] is True


def test_worker_start_failure_releases_the_reserved_slot(monkeypatch):
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 1.0)
    monkeypatch.setattr(
        serving_context().tool_limits, 'check',
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        tool_runtime.ThreadPoolExecutor,
        'submit',
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            RuntimeError('thread unavailable')
        ),
    )

    with pytest.raises(RuntimeError, match='thread unavailable'):
        tool_runtime.run_mcp_tool('health', None, lambda: 'never ran')

    assert tool_runtime._active_worker_count() == 0


def test_a_timeout_raised_inside_the_tool_is_the_tools_own_error(monkeypatch, tmp_path):
    """Since Python 3.11 a worker's TimeoutError is the futures timeout class; it is not the server deadline."""
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 5.0)
    start = threading.Thread.start

    def start_worker(thread):
        assert not thread.name.startswith('daecore-timeout-hard-exit-'), (
            "the tool's own TimeoutError armed the hard-exit watchdog"
        )
        start(thread)

    monkeypatch.setattr(threading.Thread, 'start', start_worker)

    def _upstream_timeout(ctx=None):
        raise TimeoutError('upstream read timed out')

    with pytest.raises(TimeoutError, match='upstream read timed out'):
        tool_runtime.mcp_tool_guard('recall')(_upstream_timeout)()
    assert not any(event['kind'] == 'mcp_tool_timed_out' for event in _events(tmp_path))
    assert tool_runtime._active_worker_count() == 0


@pytest.mark.parametrize(('configured', 'grace'), [
    ('2', 2.0), ('-1', 0.0), ('1e20', 999_985.0), ('inf', 999_985.0),
    ('nan', 60.0),
])
def test_the_hard_exit_grace_fits_one_platform_wait(monkeypatch, tmp_path, configured, grace):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 1.0)
    monkeypatch.setenv('DAECORE_MCP_TIMEOUT_HARD_EXIT_SEC', configured)
    monkeypatch.setattr(os, '_exit', lambda _code: None)
    entered, release = threading.Event(), threading.Event()
    _wait_for_worker_entry(monkeypatch, entered)

    def _stuck(ctx=None):
        entered.set()
        release.wait(5)

    try:
        with pytest.raises(MCPError):
            tool_runtime.mcp_tool_guard('recall')(_stuck)()
    finally:
        release.set()
    _await_released_slots()

    timed_out = [event for event in _events(tmp_path) if event['kind'] == 'mcp_tool_timed_out']
    assert [event['hard_exit_after_sec'] for event in timed_out] == [grace]
    # The deadline plus any grace the server resolves is one platform wait.
    assert protocol.TOOL_TIMEOUT_SEC + 999_985.0 < threading.TIMEOUT_MAX


@pytest.mark.parametrize('entry', ['timeout', 'failed-wait'])
def test_a_body_that_ends_before_its_watchdog_starts_never_exits_the_daemon(monkeypatch, tmp_path, entry):
    """Completion reaches the watchdog's cancel event first, so even a zero grace sees the body has ended."""
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 1.0 if entry == 'timeout' else 5.0)
    monkeypatch.setenv('DAECORE_MCP_TIMEOUT_HARD_EXIT_SEC', '0')
    monkeypatch.setattr(serving_context().tool_limits, 'check', lambda *_args, **_kwargs: None)
    exits, releases = [], []
    monkeypatch.setattr(os, '_exit', exits.append)
    real_release = tool_runtime._release_worker_slot
    monkeypatch.setattr(tool_runtime, '_release_worker_slot', lambda: (releases.append(1), real_release()))
    entered, release = threading.Event(), threading.Event()
    _wait_for_worker_entry(monkeypatch, entered)
    real_thread, real_wait = threading.Thread, tool_runtime.wait
    event_wait = threading.Event.wait

    def expire_watchdog(event, timeout=None):
        if threading.current_thread().name.startswith('daecore-timeout-hard-exit-'):
            # Force the hardest ordering: expiry as the watchdog starts.
            # The completion callback must already have set its cancel event.
            return event_wait(event, timeout=0)
        return event_wait(event, timeout=timeout)

    monkeypatch.setattr(threading.Event, 'wait', expire_watchdog)

    class _StartsAfterTheBodyEnds:
        def __init__(self, **kwargs):
            self.thread = real_thread(**kwargs)

        def start(self):
            release.set()
            deadline = time.monotonic() + 2
            while not releases and time.monotonic() < deadline:
                time.sleep(0.01)
            self.thread.start()
            self.thread.join(5)
            assert not self.thread.is_alive()

    def _wait_then_arm(futures, timeout):
        # The worker thread exists by now; only the watchdog meets the stand-in.
        monkeypatch.setattr(threading, 'Thread', _StartsAfterTheBodyEnds)
        if entry == 'failed-wait':
            raise OverflowError('the wait failed')
        return real_wait(futures, timeout=timeout)

    monkeypatch.setattr(tool_runtime, 'wait', _wait_then_arm)

    def body():
        entered.set()
        release.wait(5)
        return 'done'

    with pytest.raises(MCPError if entry == 'timeout' else OverflowError):
        tool_runtime.run_mcp_tool('health', None, body)

    assert exits == [] and releases == [1] and tool_runtime._active_worker_count() == 0


def test_a_body_that_reaches_its_start_after_the_deadline_never_runs(monkeypatch):
    """The timeout reply promises nothing changed, so a body past its deadline must not start."""
    from contextlib import contextmanager

    from daecore.operations import runtime as operations

    monkeypatch.setattr(RequestDeadline, 'remaining', _REAL_REMAINING)
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 0.05)
    monkeypatch.setattr(serving_context().tool_limits, 'check', lambda *_args, **_kwargs: None)
    scope, wait, ran = operations.operation_scope, tool_runtime.wait, []

    @contextmanager
    def late_scope(*args, **kwargs):
        with scope(*args, **kwargs) as context:
            time.sleep(0.2)
            yield context

    def worker_decides_first(futures, **_kwargs):
        return wait(futures)

    monkeypatch.setattr(operations, 'operation_scope', late_scope)
    monkeypatch.setattr(tool_runtime, 'wait', worker_decides_first)

    with pytest.raises(MCPError) as caught:
        tool_runtime.run_mcp_tool('health', None, lambda: ran.append('body'))
    assert caught.value.code == MCP_TOOL_TIMEOUT_ERROR_CODE
    _await_released_slots()
    assert ran == []


def test_a_wait_that_fails_after_the_body_ends_releases_its_slot(monkeypatch):
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 1.0)
    monkeypatch.setattr(serving_context().tool_limits, 'check', lambda *_args, **_kwargs: None)

    def _fails_after_the_body(futures, **_kwargs):
        for future in futures:
            future.result()
        raise OverflowError('timeout value is too large')

    monkeypatch.setattr(tool_runtime, 'wait', _fails_after_the_body)

    with pytest.raises(OverflowError):
        tool_runtime.run_mcp_tool('health', None, lambda: 'done')
    assert tool_runtime._active_worker_count() == 0


def test_a_wait_that_fails_contains_a_running_body_as_a_timeout_does(monkeypatch):
    """A body the failed wait left running keeps its slot, deadline and grace; the watchdog then bounds it."""
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 0.5)
    monkeypatch.setenv('DAECORE_MCP_TIMEOUT_HARD_EXIT_SEC', '1')
    monkeypatch.setattr(serving_context().tool_limits, 'check', lambda *_args, **_kwargs: None)
    exits, exited_at, hard_exited = [], [], threading.Event()
    monkeypatch.setattr(os, '_exit', lambda code: (exits.append(code), exited_at.append(time.monotonic()),
                                                   hard_exited.set()))
    entered, release, ended = threading.Event(), threading.Event(), threading.Event()
    waited, failed_at = [], []

    def body():
        entered.set()
        release.wait(5)
        return 'done'

    def _fails_while_running(futures, **_kwargs):
        assert entered.wait(5)
        waited.extend(futures)
        failed_at.append(time.monotonic())
        raise OverflowError('timeout value is too large')

    monkeypatch.setattr(tool_runtime, 'wait', _fails_while_running)

    with pytest.raises(OverflowError):
        tool_runtime.run_mcp_tool('health', None, body)
    assert tool_runtime._active_worker_count() == 1
    # A failed wait is not an expired deadline: nothing exits while the call is inside it.
    assert not hard_exited.wait(0.3)
    assert hard_exited.wait(5) and exits == [MCP_TOOL_TIMEOUT_HARD_EXIT_CODE]
    # A pause only lengthens this, and a body without its grace would exit by the 0.5 s deadline.
    assert exited_at[0] - failed_at[0] >= 0.9
    # Done callbacks run in order, so this one follows the slot release.
    waited[0].add_done_callback(lambda _future: ended.set())
    release.set()
    assert ended.wait(5)
    assert tool_runtime._active_worker_count() == 0
