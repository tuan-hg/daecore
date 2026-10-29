"""Serving construction and the real SDK's fixed public inventory."""
import asyncio
import json
from types import SimpleNamespace

import pytest

from daecore.agent_use.capabilities import RESULT_CONTRACTS_URI
from daecore.server import application, lifecycle, model_residency
from daecore.server.tool_inventory import PUBLIC_MCP_TOOL_NAMES
from tests._helpers.serving_index import config_for_index
from tests._server_test_helpers import _BASIC_TOML, configured_server


def test_resident_model_never_reenters_model_staging(tmp_path, monkeypatch):
    from daecore.inference.model import registry

    calls = []
    monkeypatch.setattr(registry, 'register_embed_model', lambda *_a, **_kw: calls.append(True))
    monkeypatch.setattr(model_residency, 'query_path_providers', lambda: ['CPUExecutionProvider'])
    monkeypatch.setattr(model_residency, 'make_embedder', lambda **_kw: SimpleNamespace(
        embed=lambda texts, **_kw: [[1.0, 0.0, 0.0] for _ in texts],
    ))
    with lifecycle.ServingContext(config_for_index(tmp_path / 'index.db')) as serving:
        serving.embed('first query')
        assert len(calls) == 1
        monkeypatch.setattr(registry, 'register_embed_model', lambda *_a, **_kw: pytest.fail('resident model reentered staging'))
        assert serving.embed('second query')


@pytest.mark.parametrize('toml', [_BASIC_TOML, (
    'schema_version = 2\n'
    '[[workspace."ws-test".sources]]\n'
    'name = "decisions"\npath = "docs/decisions"\n'
    '[[workspace."ws-test".sources]]\n'
    'name = "handoffs"\npath = "notes/handoffs"\nfiles = ["/*.md"]\n'
)])
def test_source_configuration_cannot_change_the_tool_inventory(toml):
    server, _ = configured_server(toml)
    tools = asyncio.run(server.mcp.list_tools())
    assert {tool.name for tool in tools} == PUBLIC_MCP_TOOL_NAMES
    for tool in tools:
        if tool.name in ('recall', 'browse', 'recent_context'):
            assert not {'include_candidates', 'include_dormant', 'attention'} & set(tool.input_schema['properties'])
    assert asyncio.run(server.mcp.list_prompts()) == []
    assert {str(resource.uri) for resource in asyncio.run(server.mcp.list_resources())} == {
        'daecore://capabilities', RESULT_CONTRACTS_URI, 'daecore://sources', 'daecore://index/stats',
        'daecore://memory/stats',
    }


def test_source_resource_uses_workspace_authority():
    configured_server(_BASIC_TOML)
    payload = json.loads(application.resource_sources())
    assert payload['source_count'] == 2
    assert {(row['workspace_id'], row['name']) for row in payload['sources']} == {
        ('ws-test', 'lessons'), ('ws-test', 'errors'),
    }
