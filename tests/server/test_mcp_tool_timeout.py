"""Native MCP tool timeout guard tests."""
from __future__ import annotations

import json
import time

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

    wrapped = tool_runtime.mcp_tool_guard('prepare_agent_context')(_broken)

    with pytest.raises(tool_runtime.McpError) as exc_info:
        wrapped()

    err = exc_info.value.error
    assert err.code == tool_runtime.MCP_TOOL_CONFIG_ERROR_CODE
    assert err.data['error_type'] == 'EmbedderMismatchError'
    assert 'daecore refresh' in err.data['action_hint']
    assert any(ev['kind'] == 'mcp_tool_config_error' for ev in _events(tmp_path))
