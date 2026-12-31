"""The pinned SDK must preserve Daecore's structured refusals."""
from __future__ import annotations

import asyncio
import json
import threading

import anyio
import pytest
from mcp.server.mcpserver import MCPServer
from mcp.shared.exceptions import MCPError

from daecore.relay_support import protocol


def test_rate_limit_is_a_native_sdk_error_with_retry_details(monkeypatch):
    from daecore.server import rate_limit
    from daecore.server.rate_limit import RATE_LIMIT_ERROR_CODE

    app = MCPServer('rate-limit-contract')
    monkeypatch.setattr(rate_limit, 'CALLS_PER_MINUTE', 1)
    limits = rate_limit.MCPRateLimiter()

    @app.tool()
    def probe() -> dict:
        limits.check('recall', None)
        return {'ok': True}

    async def run():
        await app.call_tool('probe', {})
        with pytest.raises(MCPError) as raised:
            await app.call_tool('probe', {})
        assert raised.value.code == RATE_LIMIT_ERROR_CODE
        assert raised.value.data['tool'] == 'recall'
        assert raised.value.data['limit_per_min'] == 1
        assert raised.value.data['retry_after_ms'] > 0

    asyncio.run(run())


def test_native_deadline_refusal_survives_sdk_dispatch_and_late_completion(monkeypatch):
    from daecore.server.lifecycle import close_serving
    from daecore.server.tool_calls.runtime import run_mcp_tool
    from daecore.server.tool_codes import MCP_TOOL_TIMEOUT_ERROR_CODE

    # Long enough for admission on a loaded machine; the body still outlives it.
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 0.5)
    monkeypatch.setenv('DAECORE_MCP_TIMEOUT_HARD_EXIT_SEC', '30')
    entered, release = threading.Event(), threading.Event()
    app = MCPServer('deadline-contract')

    def work():
        entered.set()
        assert release.wait(5)
        return {'ok': True}

    @app.tool()
    def probe() -> dict:
        return run_mcp_tool('health', None, work)

    async def run():
        try:
            with pytest.raises(MCPError) as raised:
                await app.call_tool('probe', {})
            assert entered.is_set()
            assert raised.value.code == MCP_TOOL_TIMEOUT_ERROR_CODE
            assert raised.value.data['tool'] == 'health'
        finally:
            release.set()
            close_serving(timeout=5)

    asyncio.run(run())


@pytest.mark.parametrize('protocol', ['2025-06-18', '2026-07-28'])
def test_rate_limit_code_and_retry_details_reach_the_written_jsonrpc_frame(monkeypatch, protocol):
    from daecore.server import rate_limit
    from daecore.server.rate_limit import RATE_LIMIT_ERROR_CODE
    from daecore.server.response_write import serve_stdio

    app = MCPServer('written-refusal')
    monkeypatch.setattr(rate_limit, 'CALLS_PER_MINUTE', 1)
    limits = rate_limit.MCPRateLimiter()

    @app.tool()
    def probe() -> dict:
        limits.check('recall', None)
        return {'ok': True}

    async def run():
        incoming, read = anyio.create_memory_object_stream(8)
        outgoing, written = anyio.create_memory_object_stream(8)

        class Input:
            def __aiter__(self):
                return self

            async def __anext__(self):
                try:
                    return await read.receive()
                except anyio.EndOfStream:
                    raise StopAsyncIteration from None

        class Output:
            async def write(self, line):
                self.frame = json.loads(line)
                return len(line)

            async def flush(self):
                await outgoing.send(self.frame)

        task = asyncio.create_task(serve_stdio(app, stdin=Input(), stdout=Output()))

        async def send(frame):
            if protocol == '2026-07-28':
                frame.setdefault('params', {})['_meta'] = {
                    'io.modelcontextprotocol/protocolVersion': protocol,
                    'io.modelcontextprotocol/clientInfo': {'name': 'refusal-probe', 'version': '1'},
                    'io.modelcontextprotocol/clientCapabilities': {},
                }
            await incoming.send(json.dumps(frame) + '\n')

        async def receive(request_id):
            while True:
                frame = await asyncio.wait_for(written.receive(), 5)
                if frame.get('id') == request_id:
                    return frame

        try:
            if protocol != '2026-07-28':
                await send({'jsonrpc': '2.0', 'id': 0, 'method': 'initialize', 'params': {
                    'protocolVersion': protocol, 'capabilities': {},
                    'clientInfo': {'name': 'refusal-probe', 'version': '1'},
                }})
                assert 'result' in await receive(0)
                await send({'jsonrpc': '2.0', 'method': 'notifications/initialized'})
            for request_id in (1, 2):
                await send({'jsonrpc': '2.0', 'id': request_id, 'method': 'tools/call',
                            'params': {'name': 'probe', 'arguments': {}}})
                frame = await receive(request_id)
                if request_id == 1:
                    assert 'result' in frame
                else:
                    assert frame['error']['code'] == RATE_LIMIT_ERROR_CODE
                    assert frame['error']['data']['limit_per_min'] == 1
                    assert frame['error']['data']['retry_after_ms'] > 0
        finally:
            await incoming.aclose()
            await asyncio.wait_for(task, 10)
            await read.aclose()
            await outgoing.aclose()
            await written.aclose()

    asyncio.run(run())
