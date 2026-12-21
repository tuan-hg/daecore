"""The served application agrees with its own instructions, reference page and dispatch validators."""
from __future__ import annotations

import asyncio
import importlib.util
import json
from functools import wraps
from pathlib import Path
from typing import get_type_hints

import pytest
from mcp.client import Client
from mcp.server.mcpserver import Context, MCPServer
from mcp.shared.exceptions import MCPError

from daecore.agent_use.capabilities import (
    build_adoption_snapshot,
    render_compact_capability_summary,
)
from daecore.server.application import create_application


def listed(app):
    return {tool.name: tool for tool in asyncio.run(app.list_tools())}


def test_import_exposes_no_application_instance():
    from daecore.server import application

    assert not any(isinstance(value, MCPServer) for value in vars(application).values())


def test_constructing_another_application_cannot_change_a_contract():
    first = create_application()
    before = [tool.model_dump() for tool in asyncio.run(first.list_tools())]
    second = create_application()
    assert [tool.model_dump() for tool in asyncio.run(first.list_tools())] == before
    assert [tool.model_dump() for tool in asyncio.run(second.list_tools())] == before


def test_reference_is_the_served_contract_byte_for_byte():
    # `scripts/` is not a package, so import this executable by its file.
    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location('gen_mcp_doc', root / 'scripts/gen_mcp_doc.py')
    gen_mcp_doc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen_mcp_doc)
    assert gen_mcp_doc.render().encode('utf-8') == (root / 'docs/reference/mcp-tools.md').read_bytes()


def test_instructions_and_capability_resource_describe_the_served_tools():
    app = create_application()
    snapshot = build_adoption_snapshot()
    assert render_compact_capability_summary(snapshot) in app.instructions

    async def read():
        async with Client(app) as client:
            result = await client.read_resource('daecore://capabilities')
            return json.loads(result.contents[0].text)

    resource = asyncio.run(read())
    assert resource['catalog_digest'] == snapshot.catalog_digest
    resolved = build_adoption_snapshot(resolve_install_intent=True)
    assert resource['capabilities'] == sorted(resolved.as_dict()['capabilities'], key=lambda item:
                                             ['callable', 'suggest-only', 'report-only', 'unavailable'].index(item['posture']))
    # Installation intent changes posture on read; package selection still binds the map.
    assert {surface['name'] for capability in resource['capabilities'] for surface in capability['surfaces']
            if surface['kind'] == 'mcp'} == set(listed(app))


@pytest.fixture
def dispatch_app(monkeypatch):
    """Replace expensive tool work only; registration, models and middleware stay real."""
    from daecore.server.tools import browse, inspect, recall

    reached = []

    def echo(function):
        @wraps(function)
        def dispatched(**kwargs):
            assert isinstance(kwargs.pop('ctx', None), Context)
            reached.append(function.__name__)
            return {'tool': function.__name__, 'arguments': kwargs}
        dispatched.__annotations__ = get_type_hints(function, include_extras=True)
        return dispatched

    for module, names in ((browse, ('browse', 'fetch_stats')), (inspect, ('inspect',)), (recall, ('recall',))):
        for name in names:
            monkeypatch.setattr(module, name, echo(getattr(module, name)))
    return create_application(), reached


@pytest.mark.parametrize('mode', ['legacy', '2026-07-28'])
def test_unknown_arguments_are_rejected_and_overlapping_valid_calls_keep_their_own(dispatch_app, mode):
    app, reached = dispatch_app

    async def run():
        async with Client(app, mode=mode) as client:
            for value in ('one', None):
                with pytest.raises(MCPError) as error:
                    await client.call_tool('recall', {'query': 'one question', 'surprise': value})
                assert error.value.data['unknown_arguments'] == ['surprise']
                assert 'surprise' not in error.value.data['accepted_arguments']
            invalid = [
                (tool, {'query': {'where': {'surprise': value}}})
                for tool in ('browse', 'fetch_stats') for value in ('one', None)
            ] + [
                ('fetch_stats', {'query': {'group': ['surprise']}}),
                ('fetch_stats', {'query': {'reports': ['surprise']}}),
                ('inspect', {'id': 'mem_12345678', 'include': ['surprise']}),
                ('browse', {'query': {'where': {'created_by': {'surprise': 'one'}}}}),
                ('browse', {'query': {'where': {'links': [{'surprise': False}]}}}),
                # A list is not grouped, and a count is not ordered.
                ('browse', {'query': {'group': ['state']}}), ('fetch_stats', {'query': {'order': 'oldest_first'}}),
            ]
            for name, arguments in invalid:
                result = await client.call_tool(name, arguments)
                assert result.is_error, (name, arguments)
                assert json.loads(result.content[0].text)['error']['code'] == 'invalid_arguments'
            assert reached == []
            calls = [
                ('recall', {'query': 'why', 'workspaces': None}),
                ('browse', {'query': {'where': {'created_by': {'model': None}, 'contains': None}}}),
                ('fetch_stats', {'query': {'where': None, 'group': ['state'], 'reports': ['citations']}}),
                ('inspect', {'id': 'mem_12345678', 'include': ['hashes']}),
            ]
            results = await asyncio.gather(*(client.call_tool(name, arguments) for name, arguments in calls))
            assert all(not result.is_error for result in results)
            bodies = [json.loads(result.content[0].text) for result in results]
            assert [body['tool'] for body in bodies] == [name for name, _arguments in calls]
            assert bodies[0]['arguments']['workspaces'] == 'current'
            assert sorted(reached) == sorted(name for name, _arguments in calls)

    asyncio.run(run())


def test_managed_guidance_carries_the_served_capability_summary():
    from daecore.setup.render import build_render_params, render
    from tests._helpers.relay_install import select_bundled_runtime

    select_bundled_runtime()
    params = build_render_params(daecore_version='test', daemon_port=17424)
    assert (render('{{agent_capability_summary}}', params)
            == render_compact_capability_summary(build_adoption_snapshot()))
