"""The relay allowance reaches readiness and actual worker admission unchanged."""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest
from mcp.shared.exceptions import MCPError

from daecore.relay_support import protocol
from daecore.request_deadline import current_deadline
from daecore.server import tool_requests, tool_runtime
from daecore.server.tool_codes import (
    MCP_TOOL_INVALID_ARGUMENTS_ERROR_CODE,
    MCP_TOOL_TIMEOUT_ERROR_CODE,
)


@pytest.mark.parametrize('allowance', [0., 3., 500., 10 ** 400, None])
def test_relay_budget_clamps_daemon_before_worker_execution(allowance):
    params = {'name': 'health', 'arguments': {}}
    if allowance is not None:
        params['_meta'] = {'daecore/toolTimeoutSec': allowance}
    context = SimpleNamespace(method='tools/call', params=params)
    body_calls = []

    def body():
        body_calls.append(current_deadline().timeout_sec)
        return 'ok'

    async def dispatch(_ctx):
        return tool_runtime.run_mcp_tool('health', None, body)

    middleware = tool_requests.ToolRequestMiddleware()
    if allowance == 0:
        with pytest.raises(MCPError) as caught:
            asyncio.run(middleware(context, dispatch))
        assert caught.value.code == MCP_TOOL_TIMEOUT_ERROR_CODE
        assert body_calls == []
    else:
        assert asyncio.run(middleware(context, dispatch)) == 'ok'
        assert body_calls == [min(allowance, protocol.TOOL_TIMEOUT_SEC) if allowance else protocol.TOOL_TIMEOUT_SEC]


@pytest.mark.parametrize('value', [-1, -(10 ** 400), True, '30', None, float('nan'), float('inf')])
def test_invalid_relay_allowance_refuses_without_dispatch(value):
    context = SimpleNamespace(method='tools/call', params={
        'name': 'health', '_meta': {'daecore/toolTimeoutSec': value}})

    async def forbidden(_ctx):
        pytest.fail('invalid budget dispatched')

    with pytest.raises(MCPError) as caught:
        asyncio.run(tool_requests.ToolRequestMiddleware()(context, forbidden))
    assert caught.value.code == MCP_TOOL_INVALID_ARGUMENTS_ERROR_CODE


def test_readiness_wait_spends_relay_allowance_before_a_write(monkeypatch):
    observed = []

    async def ready(timeout):
        observed.append(timeout)
        time.sleep(.03)

    monkeypatch.setattr(tool_requests.content_access, 'wait_similarity_ready_async', ready)
    context = SimpleNamespace(method='tools/call', params={
        'name': 'remember', '_meta': {'daecore/toolTimeoutSec': .01}})

    async def dispatch(_ctx):
        return tool_runtime.run_mcp_tool('remember', None, lambda: pytest.fail('expired write ran'))

    with pytest.raises(MCPError) as caught:
        asyncio.run(tool_requests.ToolRequestMiddleware()(context, dispatch))
    assert 0 <= observed[0] <= .01
    assert caught.value.code == MCP_TOOL_TIMEOUT_ERROR_CODE
    assert 'nothing was changed' in caught.value.message
