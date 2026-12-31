"""One response clock includes readiness, scheduling and final tool work."""
import asyncio
import json
from types import SimpleNamespace

import pytest

from daecore.relay_support import protocol
from daecore.server import tool_calls
from daecore.server.packets import PendingToolResult, RememberPacket, envelope
from daecore.server.tool_calls import content_access, runtime
from daecore.server.tool_calls.arguments import ToolArguments
from tests._helpers.replies import run_tool_inline


@pytest.mark.parametrize('name,readiness', [('recall', True), ('remember', False)])
def test_request_clock_includes_prewait_scheduling_and_tool_work(monkeypatch, name, readiness):
    clock = [100.0]
    monkeypatch.setattr(runtime.time, 'perf_counter', lambda: clock[0])
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 30.0)
    monkeypatch.setattr(runtime, 'run_mcp_tool', run_tool_inline)
    # This measures the request clock around a controlled handler; registered
    # mutation tests exercise the durable coordinator itself.
    monkeypatch.setattr('daecore.server.mutations.run_memory_mutation',
                        lambda function, args, kwargs, **_context: function(*args, **kwargs))
    # The rolling count and the audit row both follow the reply they
    # describe, so neither can count in it.
    monkeypatch.setattr('daecore.observability.rolling.record_mcp_call',
                        lambda *args: clock.__setitem__(0, clock[0] + 2))

    async def wait(_timeout):
        clock[0] += 7

    monkeypatch.setattr(content_access, 'wait_content_path_ready_async', wait)

    @tool_calls.mcp_tool_guard(name, content_readiness=readiness)
    def operation() -> RememberPacket:
        result = PendingToolResult(envelope(name, outcome='created', duration_ms=0))
        clock[0] += 3  # Work after the tool has prepared its response fields.
        return result

    async def invoke(_ctx):
        clock[0] += 5  # Waiting for the SDK to select a worker.
        return operation()

    arguments = {'recall': {'query': 'q'}, 'remember': {'content': 'x', 'model': None}}[name]
    result = asyncio.run(tool_calls.ToolRequestMiddleware(ToolArguments(content_readiness=frozenset({'recall'})))(
        SimpleNamespace(method='tools/call', params={'name': name, 'arguments': arguments}), invoke,
    ))
    expected = (7 if readiness else 0) + 5 + 3
    assert json.loads(result.content[0].text)['duration_ms'] == expected * 1000


def test_recall_recording_binds_only_the_final_timed_body(monkeypatch):
    from daecore.server import response_write
    from daecore.server.response_write import RESPONSE_WRITE_SCOPE_KEY, ResponseWrite

    clock = [100.0]
    monkeypatch.setattr(runtime.time, 'perf_counter', lambda: clock[0])
    monkeypatch.setattr(runtime, 'run_mcp_tool', run_tool_inline)
    monkeypatch.setattr('daecore.observability.rolling.record_mcp_call', lambda *args: None)
    write = ResponseWrite()
    bindings = []
    monkeypatch.setattr(write, 'prepare', lambda request_id, body, recalled: bindings.append((request_id, body)))

    @tool_calls.mcp_tool_guard('recall')
    def operation() -> RememberPacket:
        result = PendingToolResult(envelope('recall', outcome='served', duration_ms=0))
        response_write.prepare_return(result, bundle={'items': []},
                                     request=SimpleNamespace(scope={RESPONSE_WRITE_SCOPE_KEY: write}),
                                     requester='probe', retrieval_identity='test', eligible=True, request_id=7)
        assert bindings == []
        clock[0] += 3
        return result

    result = operation()
    assert json.loads(result.content[0].text)['duration_ms'] == 3000
    assert bindings == [(7, result.content[0].text)]
