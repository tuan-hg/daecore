"""Native MCP tool timeout guard tests."""
from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace

import pytest

from daecore.server import tool_runtime


def _events(tmp_path):
    path = tmp_path / 'mcp_events.jsonl'
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def test_guard_returns_success_before_deadline(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setenv('DAECORE_MCP_TOOL_TIMEOUT_SEC', '0.5')
    tool_runtime._reset_tool_runtime_for_tests()

    wrapped = tool_runtime.mcp_tool_guard('fast_tool')(lambda ctx=None: 'ok')

    assert wrapped() == 'ok'
    assert _events(tmp_path) == []


def test_guard_raises_mcp_error_and_logs_when_tool_exceeds_deadline(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setenv('DAECORE_MCP_TOOL_TIMEOUT_SEC', '0.05')
    tool_runtime._reset_tool_runtime_for_tests()

    def _slow(ctx=None):
        time.sleep(0.2)
        return 'too late'

    wrapped = tool_runtime.mcp_tool_guard('slow_tool')(_slow)
    started = time.perf_counter()

    with pytest.raises(tool_runtime.McpError) as exc_info:
        wrapped()

    elapsed = time.perf_counter() - started
    assert elapsed < 0.18
    err = exc_info.value.error
    assert err.code == tool_runtime.MCP_TOOL_TIMEOUT_ERROR_CODE
    assert err.data['tool'] == 'slow_tool'

    events = _events(tmp_path)
    assert any(ev['kind'] == 'mcp_tool_timed_out' for ev in events)

    time.sleep(0.25)
    tool_runtime._reset_tool_runtime_for_tests()


def test_timed_out_worker_schedules_hard_exit_when_still_running(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setenv('DAECORE_MCP_TOOL_TIMEOUT_SEC', '0.01')
    monkeypatch.setenv('DAECORE_MCP_TIMEOUT_HARD_EXIT_SEC', '0.03')
    tool_runtime._reset_tool_runtime_for_tests()
    exits: list[int] = []
    release = threading.Event()

    monkeypatch.setattr(tool_runtime, '_hard_exit', lambda code: exits.append(code))

    def _stuck(ctx=None):
        release.wait(timeout=1.0)
        return 'too late'

    wrapped = tool_runtime.mcp_tool_guard('stuck_tool')(_stuck)

    with pytest.raises(tool_runtime.McpError):
        wrapped()

    deadline = time.monotonic() + 0.5
    while not exits and time.monotonic() < deadline:
        time.sleep(0.01)
    release.set()

    assert exits == [tool_runtime.MCP_TOOL_TIMEOUT_HARD_EXIT_CODE]
    events = _events(tmp_path)
    assert any(ev['kind'] == 'mcp_tool_timeout_hard_exit' for ev in events)
    tool_runtime._reset_tool_runtime_for_tests()


def test_guard_can_be_disabled_with_zero_timeout(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setenv('DAECORE_MCP_TOOL_TIMEOUT_SEC', '0')
    tool_runtime._reset_tool_runtime_for_tests()

    wrapped = tool_runtime.mcp_tool_guard('disabled_timeout')(
        lambda ctx=None: time.sleep(0.02) or 'ok',
    )

    assert wrapped() == 'ok'
    assert _events(tmp_path) == []


def test_guard_converts_embedder_mismatch_to_actionable_mcp_error(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setenv('DAECORE_MCP_TOOL_TIMEOUT_SEC', '0.5')
    tool_runtime._reset_tool_runtime_for_tests()

    from daecore import storage

    def _broken(ctx=None):
        raise storage.EmbedderMismatchError('index embedder does not match active embedder')

    wrapped = tool_runtime.mcp_tool_guard('brief')(_broken)

    with pytest.raises(tool_runtime.McpError) as exc_info:
        wrapped()

    err = exc_info.value.error
    assert err.code == tool_runtime.MCP_TOOL_CONFIG_ERROR_CODE
    assert err.data['error_type'] == 'EmbedderMismatchError'
    assert 'daecore refresh' in err.data['action_hint']
    assert any(ev['kind'] == 'mcp_tool_config_error' for ev in _events(tmp_path))


def test_guard_converts_store_fs_refusal_when_timeout_is_disabled(monkeypatch, tmp_path):
    from daecore.storage.fs_safety import StoreFsUnsafeError

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setenv('DAECORE_MCP_TOOL_TIMEOUT_SEC', '0')
    tool_runtime._reset_tool_runtime_for_tests()

    def _unsafe(_ctx=None):
        raise StoreFsUnsafeError(
            'rule=drive-remote; remediation: move it with '
            '`daecore store relocate --to <local path>`',
        )

    wrapped = tool_runtime.mcp_tool_guard('remember')(_unsafe)

    with pytest.raises(tool_runtime.McpError) as exc_info:
        wrapped()

    err = exc_info.value.error
    assert err.code == tool_runtime.MCP_TOOL_CONFIG_ERROR_CODE
    assert err.data['error_type'] == 'StoreFsUnsafeError'
    assert 'drive-remote' in err.message
    assert 'daecore store relocate' in err.data['action_hint']


def test_guard_rechecks_active_filesystems_on_every_tool_operation(
    monkeypatch,
    tmp_path,
):
    from daecore import server
    from daecore.storage.fs_safety import StoreFsUnsafeError

    system_home = tmp_path / 'system'
    store_home = tmp_path / 'store'
    config = SimpleNamespace(memory_root=store_home / 'memory')
    probes = []
    calls = []

    monkeypatch.setenv('DAECORE_MCP_TOOL_TIMEOUT_SEC', '0')
    monkeypatch.setattr(server, '_get_config', lambda: config)
    monkeypatch.setattr('daecore.paths.home', lambda: system_home)
    monkeypatch.setattr(tool_runtime, '_dispatch_autonomous_forget_sweep', lambda: None)

    def guard(path, *, ack_present=False):
        probes.append(path)
        if len(probes) > 2:
            raise StoreFsUnsafeError('rule=drive-remote; relocate first')

    monkeypatch.setattr('daecore.storage.fs_safety.ensure_active_store_fs', guard)
    wrapped = tool_runtime.mcp_tool_guard('remember')(
        lambda ctx=None: calls.append('called') or 'ok',
    )

    assert wrapped() == 'ok'
    with pytest.raises(tool_runtime.McpError) as exc_info:
        wrapped()

    assert calls == ['called']
    assert probes[:2] == [system_home, store_home]
    assert 'drive-remote' in exc_info.value.error.message


def test_health_tool_remains_available_without_active_store_preflight(
    monkeypatch,
):
    monkeypatch.setenv('DAECORE_MCP_TOOL_TIMEOUT_SEC', '0')
    monkeypatch.setattr(tool_runtime, '_dispatch_autonomous_forget_sweep', lambda: None)
    monkeypatch.setattr(
        'daecore.storage.fs_safety.ensure_active_store_fs',
        lambda *_args, **_kwargs: pytest.fail('health must remain diagnostic'),
    )

    wrapped = tool_runtime.mcp_tool_guard('health')(lambda ctx=None: 'healthy')

    assert wrapped() == 'healthy'
