"""An older live relay remains usable after attribution-capable daemon upgrade."""
import asyncio
import json

import pytest
from mcp.client import Client
from mcp.server.mcpserver import Context, MCPServer
from mcp.shared.exceptions import MCPError

from daecore import relay
from daecore.server import tool_runtime
from daecore.server.attribution import resolve_model_attribution
from tests.relay.test_authoring import hook_payload


@pytest.mark.parametrize('mode', ['legacy', '2026-07-28'])
def test_hook_envelope_survives_old_relay_through_real_sdk_ingress(monkeypatch, mode):
    monkeypatch.setattr(tool_runtime, '_TOOL_ARGUMENT_NAMES', {})
    monkeypatch.setattr(tool_runtime, '_CONTENT_READINESS_TOOLS', set())
    app = MCPServer('attribution-upgrade', middleware=[tool_runtime.ToolRequestMiddleware()])

    @app.tool()
    def remember(content: str, model: str | None, ctx: Context) -> dict:
        effective, evidence, notices = resolve_model_attribution(model, ctx, 'remember')
        return {'content': content, 'model': effective, 'evidence': evidence, 'notices': notices}

    @app.tool()
    def recall(query: str) -> dict:
        return {'query': query}

    tool_runtime.harden_registered_tool_arguments(app)
    arguments = relay._authoring_hook(hook_payload(), 'codex')['hookSpecificOutput']['updatedInput']

    async def run():
        async with Client(app, mode=mode, read_timeout_seconds=5) as client:
            # No new relay normalization: the old process forwards this exactly.
            result = await client.call_tool('remember', arguments)
            assert not result.is_error, result
            packet = json.loads(result.content[0].text)
            assert packet['model'] == 'gpt-6-astra'
            assert packet['evidence']['host_report']['tool_call_id'] == 'call-1'
            assert packet['content'] == 'Keep café receipts.'
            with pytest.raises(MCPError) as caught:
                await client.call_tool('remember', {**arguments, 'unexpected': True})
            assert caught.value.data['unknown_arguments'] == ['unexpected']
            with pytest.raises(MCPError) as caught:
                await client.call_tool('recall', {'query': 'q', '__daecore_authoring': {}})
            assert caught.value.data['unknown_arguments'] == ['__daecore_authoring']

    asyncio.run(run())


@pytest.mark.parametrize('mode', ['legacy', '2026-07-28'])
def test_an_additional_host_can_supply_per_call_metadata_without_a_builtin_adapter(monkeypatch, mode):
    monkeypatch.setattr(tool_runtime, '_TOOL_ARGUMENT_NAMES', {})
    monkeypatch.setattr(tool_runtime, '_CONTENT_READINESS_TOOLS', set())
    app = MCPServer('custom-host-attribution', middleware=[tool_runtime.ToolRequestMiddleware()])

    @app.tool()
    def remember(content: str, model: str | None, ctx: Context) -> dict:
        effective, evidence, notices = resolve_model_attribution(model, ctx, 'remember')
        return {'model': effective, 'evidence': evidence, 'notices': notices}

    tool_runtime.harden_registered_tool_arguments(app)
    report = {'host': 'custom-harness', 'basis': 'execution_step', 'model': 'gpt-6-astra',
              'session_id': 'session', 'turn_id': 'turn', 'agent_id': None, 'tool_call_id': 'call'}

    async def run():
        async with Client(app, mode=mode, read_timeout_seconds=5) as client:
            result = await client.call_tool('remember', {'content': 'Third-party integration.', 'model': None},
                                           meta={'daecore/authoring': {'tool': 'remember', 'report': report}})
            packet = json.loads(result.content[0].text)
            assert not result.is_error
            assert packet == {'model': 'gpt-6-astra', 'evidence': {
                'source': 'host_reported', 'declared_model': None, 'host_report': report,
            }, 'notices': []}

    asyncio.run(run())
