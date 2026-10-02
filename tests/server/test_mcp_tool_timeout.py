"""Native MCP tool timeout guard tests."""
from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace

import pytest

from daecore.server import tool_runtime
from daecore.server.lifecycle import get_context as serving_context


def _events(tmp_path):
    path = tmp_path / 'mcp_events.jsonl'
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def _wait_for_worker_entry(monkeypatch, entered):
    from concurrent.futures import ThreadPoolExecutor

    class EnteredExecutor(ThreadPoolExecutor):
        def submit(self, fn, /, *args, **kwargs):
            future = super().submit(fn, *args, **kwargs)
            assert entered.wait(timeout=2), 'worker never entered its native mutation unit'
            return future

    monkeypatch.setattr(tool_runtime, 'ThreadPoolExecutor', EnteredExecutor)


def test_guard_returns_success_before_deadline(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setenv('DAECORE_MCP_TOOL_TIMEOUT_SEC', '0.5')

    wrapped = tool_runtime.mcp_tool_guard('recall')(lambda ctx=None: 'ok')

    assert wrapped() == 'ok'
    assert _events(tmp_path) == []


def _stalled_gpu_worker(connection):
    from daecore.inference.accelerator_worker import _PROTOCOL_SCHEMA

    connection.send({'schema': _PROTOCOL_SCHEMA, 'kind': 'ready'})
    connection.recv()
    time.sleep(60)


def test_gpu_worker_timeout_returns_its_cause_without_arming_daemon_exit(monkeypatch, tmp_path):
    from daecore.inference.accelerator_worker import _WorkerClient

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setenv('DAECORE_MCP_TOOL_TIMEOUT_SEC', '3')
    exits = []
    monkeypatch.setattr(tool_runtime, '_hard_exit', exits.append)
    client = _WorkerClient(worker_main=_stalled_gpu_worker, start_timeout_sec=5.)
    try:
        client._start_locked(deadline=time.perf_counter() + 5)
        wrapped = tool_runtime.mcp_tool_guard('recall')(
            lambda ctx=None: client.request('run_session', {}, timeout_sec=.05, start=False,
                                             provider='CUDAExecutionProvider'))
        with pytest.raises(tool_runtime.MCPError) as caught:
            wrapped()
        assert caught.value.code == tool_runtime.MCP_TOOL_ACCELERATOR_ERROR_CODE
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
    monkeypatch.setenv('DAECORE_MCP_TOOL_TIMEOUT_SEC', '0')
    monkeypatch.setattr(rolling, 'MCP_CALLS', rolling.RollingWindow())
    result = PendingToolResult(envelope('recall', outcome='failed', duration_ms=1.0,
                         ok=False, code='test_failure', error='The lookup failed.')).serialize(time.perf_counter())

    def broken_observation(_):
        raise RuntimeError('observation failed')

    monkeypatch.setattr(tool_runtime, '_result_outcome', broken_observation)
    wrapped = tool_runtime.mcp_tool_guard('recall')(lambda ctx=None: result)
    assert wrapped() is result
    assert result.is_error
    assert rolling.MCP_CALLS.snapshot()['by_outcome'] == {'outcome_unavailable': 1}


def test_guard_raises_mcp_error_and_logs_when_tool_exceeds_deadline(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setenv('DAECORE_MCP_TOOL_TIMEOUT_SEC', '0.05')
    entered, release, completed = threading.Event(), threading.Event(), threading.Event()
    _wait_for_worker_entry(monkeypatch, entered)

    def _slow(ctx=None):
        entered.set()
        release.wait(timeout=2)
        completed.set()
        return 'too late'

    wrapped = tool_runtime.mcp_tool_guard('recall')(_slow)
    try:
        with pytest.raises(tool_runtime.MCPError) as exc_info:
            wrapped()
        # The response must precede the running body's completion. This
        # detects a blocking executor shutdown without a machine-speed bound.
        assert not completed.is_set()
        err = exc_info.value
        assert err.code == tool_runtime.MCP_TOOL_TIMEOUT_ERROR_CODE
        assert err.data['tool'] == 'recall'
        assert any(ev['kind'] == 'mcp_tool_timed_out' for ev in _events(tmp_path))
    finally:
        release.set()
        assert completed.wait(timeout=2)


def test_timed_out_worker_remains_in_maintenance_quiescence_until_it_finishes(
    monkeypatch,
    tmp_path,
):
    from daecore.daemon.maintenance.quiescence import (
        get_quiescence_controller,
        reset_quiescence_controller_for_tests,
    )

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'system-home'))
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path / 'local-app-data'))
    monkeypatch.setenv('DAECORE_MCP_TOOL_TIMEOUT_SEC', '0.01')
    monkeypatch.setenv('DAECORE_MCP_TIMEOUT_HARD_EXIT_SEC', '2')
    reset_quiescence_controller_for_tests()
    release = threading.Event()
    entered = threading.Event()

    # Exercise a timeout of RUNNING work. OS scheduling before admission is a
    # distinct cancellation case; a 10ms deadline alone cannot establish that
    # the worker has acquired its real quiescence unit on a loaded machine.
    _wait_for_worker_entry(monkeypatch, entered)

    def _blocked(ctx=None):
        entered.set()
        release.wait(timeout=5.0)
        return 'late'

    wrapped = tool_runtime.mcp_tool_guard('recall')(_blocked)
    try:
        with pytest.raises(tool_runtime.MCPError):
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
    monkeypatch.setenv('DAECORE_MCP_TOOL_TIMEOUT_SEC', '0.01')
    monkeypatch.setenv('DAECORE_MCP_TIMEOUT_HARD_EXIT_SEC', '0.03')
    exits: list[int] = []
    release = threading.Event()

    monkeypatch.setattr(tool_runtime, '_hard_exit', lambda code: exits.append(code))

    def _stuck(ctx=None):
        release.wait(timeout=1.0)
        return 'too late'

    wrapped = tool_runtime.mcp_tool_guard('recall')(_stuck)

    with pytest.raises(tool_runtime.MCPError):
        wrapped()

    deadline = time.monotonic() + 0.5
    while not exits and time.monotonic() < deadline:
        time.sleep(0.01)
    release.set()

    assert exits == [tool_runtime.MCP_TOOL_TIMEOUT_HARD_EXIT_CODE]
    events = _events(tmp_path)
    assert any(ev['kind'] == 'mcp_tool_timeout_hard_exit' for ev in events)


def test_watchdog_start_failure_contains_the_timed_out_worker(monkeypatch):
    exits: list[int] = []
    events: list[tuple[str, str, float]] = []

    class _UnstartableThread:
        def __init__(self, **_kwargs):
            pass

        def start(self):
            raise RuntimeError('thread unavailable')

    monkeypatch.setattr(tool_runtime.threading, 'Thread', _UnstartableThread)
    monkeypatch.setattr(tool_runtime, '_hard_exit', lambda code: exits.append(code))
    monkeypatch.setattr(
        tool_runtime,
        '_emit_tool_timeout_hard_exit_event',
        lambda name, client, seconds: events.append((name, client, seconds)),
    )

    cancel = tool_runtime._schedule_timeout_hard_exit('recall', 'client', 5.0)

    assert isinstance(cancel, threading.Event)
    assert exits == [tool_runtime.MCP_TOOL_TIMEOUT_HARD_EXIT_CODE]
    assert events == [('recall', 'client', 5.0)]


def test_guard_can_be_disabled_with_zero_timeout(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setenv('DAECORE_MCP_TOOL_TIMEOUT_SEC', '0')

    wrapped = tool_runtime.mcp_tool_guard('recall')(
        lambda ctx=None: time.sleep(0.02) or 'ok',
    )

    assert wrapped() == 'ok'
    assert _events(tmp_path) == []


def test_guard_converts_embedder_mismatch_to_actionable_mcp_error(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setenv('DAECORE_MCP_TOOL_TIMEOUT_SEC', '0.5')

    from daecore.storage.index import errors

    def _broken(ctx=None):
        raise errors.EmbedderMismatchError('index embedder does not match active embedder')

    wrapped = tool_runtime.mcp_tool_guard('recall')(_broken)

    with pytest.raises(tool_runtime.MCPError) as exc_info:
        wrapped()

    err = exc_info.value
    assert err.code == tool_runtime.MCP_TOOL_CONFIG_ERROR_CODE
    assert err.data['error_type'] == 'EmbedderMismatchError'
    assert 'daecore refresh' in err.data['action_hint']
    assert any(ev['kind'] == 'mcp_tool_config_error' for ev in _events(tmp_path))


def test_guard_converts_store_fs_refusal_when_timeout_is_disabled(monkeypatch, tmp_path):
    from daecore.storage.database.fs_safety import StoreFsUnsafeError

    # Controlled handlers isolate the outer filesystem/protocol guard from
    # the separately tested durable memory coordinator.
    monkeypatch.setattr('daecore.server.mutations.run_memory_mutation',
                        lambda function, args, kwargs, **_context: function(*args, **kwargs))

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setenv('DAECORE_MCP_TOOL_TIMEOUT_SEC', '0')

    def _unsafe(_ctx=None):
        raise StoreFsUnsafeError(
            'rule=drive-remote; remediation: move it with '
            '`daecore store relocate --to <local path>`',
        )

    wrapped = tool_runtime.mcp_tool_guard('remember')(_unsafe)

    with pytest.raises(tool_runtime.MCPError) as exc_info:
        wrapped()

    err = exc_info.value
    assert err.code == tool_runtime.MCP_TOOL_CONFIG_ERROR_CODE
    assert err.data['error_type'] == 'StoreFsUnsafeError'
    assert 'drive-remote' in err.message
    assert 'daecore store relocate' in err.data['action_hint']


def test_guard_rechecks_active_filesystems_on_every_tool_operation(
    monkeypatch,
    tmp_path,
):
    from daecore.storage.database.fs_safety import StoreFsUnsafeError

    monkeypatch.setattr('daecore.server.mutations.run_memory_mutation',
                        lambda function, args, kwargs, **_context: function(*args, **kwargs))
    system_home = tmp_path / 'system'
    config = SimpleNamespace()
    probes = []
    calls = []

    monkeypatch.setenv('DAECORE_MCP_TOOL_TIMEOUT_SEC', '0')
    monkeypatch.setattr(serving_context(), 'config', lambda: config)
    monkeypatch.setattr('daecore.paths.home', lambda: system_home)
    monkeypatch.setattr(tool_runtime, '_dispatch_autonomous_forget_sweep', lambda: None)

    def guard(path, *, ack_present=False):
        probes.append(path)
        if len(probes) > 1:
            raise StoreFsUnsafeError('rule=drive-remote; relocate first')

    monkeypatch.setattr('daecore.storage.database.fs_safety.ensure_active_store_fs', guard)
    wrapped = tool_runtime.mcp_tool_guard('remember')(
        lambda ctx=None: calls.append('called') or 'ok',
    )

    assert wrapped() == 'ok'
    with pytest.raises(tool_runtime.MCPError) as exc_info:
        wrapped()

    assert calls == ['called']
    assert probes == [system_home, system_home]
    assert 'drive-remote' in exc_info.value.message


def test_health_tool_remains_available_without_active_store_preflight(
    monkeypatch,
):
    monkeypatch.setenv('DAECORE_MCP_TOOL_TIMEOUT_SEC', '0')
    monkeypatch.setattr(tool_runtime, '_dispatch_autonomous_forget_sweep', lambda: None)
    monkeypatch.setattr(
        'daecore.storage.database.fs_safety.ensure_active_store_fs',
        lambda *_args, **_kwargs: pytest.fail('health must remain diagnostic'),
    )

    wrapped = tool_runtime.mcp_tool_guard('health')(lambda ctx=None: 'healthy')

    assert wrapped() == 'healthy'


def test_locked_store_refuses_every_content_tool_structurally(monkeypatch):
    from daecore.security import lock_state

    monkeypatch.setenv('DAECORE_MCP_TOOL_TIMEOUT_SEC', '0')
    lock_state.set_locked('test keychain unavailable')
    try:
        wrapped = tool_runtime.mcp_tool_guard('recall')(
            lambda ctx=None: pytest.fail('locked content handler must not run')
        )
        with pytest.raises(tool_runtime.MCPError) as exc_info:
            wrapped()
    finally:
        lock_state.clear_locked()

    err = exc_info.value
    assert err.code == tool_runtime.MCP_TOOL_STORE_LOCKED_ERROR_CODE
    assert err.data['store_locked'] is True
    assert 'OS keychain' in err.message


def test_locked_store_keeps_health_tool_available(monkeypatch):
    from daecore.security import lock_state

    monkeypatch.setenv('DAECORE_MCP_TOOL_TIMEOUT_SEC', '0')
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
    from daecore.server import tool_runtime

    monkeypatch.setenv('DAECORE_MCP_TOOL_TIMEOUT_SEC', '0')
    monkeypatch.setattr(
        tool_runtime,
        '_assert_recall_breach_gate',
        lambda _name: pytest.fail('breach state must not be read while locked'),
    )
    wrapped = tool_runtime.mcp_tool_guard(
        'recall', breach_check=True,
    )(lambda ctx=None: 'must not run')
    lock_state.set_locked('test keychain unavailable')
    try:
        with pytest.raises(tool_runtime.MCPError) as raised:
            wrapped()
    finally:
        lock_state.clear_locked()
    assert raised.value.data['store_locked'] is True


def test_worker_start_failure_releases_the_reserved_slot(monkeypatch):
    monkeypatch.setenv('DAECORE_MCP_TOOL_TIMEOUT_SEC', '1')
    monkeypatch.setattr(
        tool_runtime,
        '_enforce_public_tool_rate_limit',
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
