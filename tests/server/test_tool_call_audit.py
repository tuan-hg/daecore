"""Every tools/call leaves exactly one closed, content-free audit row.

The calls travel over the SDK's in-memory transport to the registered server,
so the rows come from the request middleware exactly as a host's calls would
produce them: successes, empty and refused answers, the SDK's own argument
refusals and an unknown argument name alike.
"""
from __future__ import annotations

import asyncio
import json

import pytest
from mcp.client import Client
from mcp.shared.exceptions import MCPError
from mcp.types import Implementation

from daecore.observability.semconv import validate_event_record
from daecore.paths import home
from daecore.server import application
from daecore.server.tool_inventory import PUBLIC_MCP_TOOL_NAMES
from daecore.server.tool_runtime import write_audit_tools
from tests._helpers.evidence_ids import shown
from tests.server.test_tool_scenarios import DECISION, GUIDE_ID, MODEL, _project
from tests.server.test_tool_scenarios import world as world

pytestmark = pytest.mark.usefixtures('canonical_store_authority')

# Values that must never reach a row, whatever argument carries them.
SECRET = 'confidential-argument-value'


def _rows() -> list[dict]:
    path = home() / 'mcp_events.jsonl'
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    return [row for row in rows if row['kind'] in {'read_audit', 'write_audit'}]


def test_every_tool_call_leaves_one_closed_content_free_row(world):  # noqa: F811 - imported pytest fixture
    calls: list[tuple[str, str, str | None]] = []

    async def session():
        async with Client(application.mcp, read_timeout_seconds=60,
                          client_info=Implementation(name='Audit Agent', version='1')) as client:
            async def call(name: str, **arguments) -> dict:
                result = await client.call_tool(name, arguments)
                packet = json.loads(result.content[0].text)
                calls.append((name, packet['outcome'], None if packet['ok'] else packet['code']))
                return packet

            saved = await call('remember', content=DECISION, model=MODEL, citations=[
                {'target_id': shown(GUIDE_ID), 'target_quote': 'Restores must finish within an hour.'}])
            _project(world, saved['id'])
            other = await call('remember', content='The cache rebuild starts at 02:00.', model=MODEL)
            twin = await call('remember', content='Cache rebuilds begin at 2am every night.', model=MODEL)
            await call('recall', query='Why is the cache rebuilt nightly?', workspaces='all')
            await call('recall', query='cache rebuilt nightly', as_of='2020-01-01T00:00:00Z')
            await call('timeline', query='cache rebuild', match='all')
            await call('recent_context')
            await call('browse', filters={'id_prefix': ['mem_'], 'contains': SECRET})
            await call('fetch_stats', filters={'id_prefix': ['mem_']})
            await call('explore_link', root=saved['id'], workspaces='all')
            detail = await call('inspect', id=saved['id'])
            await call('inspect', id='mem_' + '0' * 16)
            await call('update_citations', id=saved['id'], model=MODEL,
                       citations_revision=detail['inspection']['record']['citations_revision'],
                       add=[{'target_id': shown(GUIDE_ID)}])
            await call('annotate_memory', target_memory_id=saved['id'], model=MODEL, content=SECRET)
            replaced = await call('supersede_memory', target_memory_id=other['id'], model=MODEL,
                                  correction_reason=SECRET, new_content='The cache rebuild starts at 03:00.')
            await call('revert_correction', correction_id=replaced['correction_id'], model=MODEL)
            await call('merge_memories', target_memory_ids=[other['id'], twin['id']], model=MODEL,
                       new_content='Cache rebuilds start at 02:00.', correction_reason='Same start time.')
            await call('health')

            # Refused before any tool body: an unknown argument name, then an
            # argument value the SDK's own validation rejects.
            with pytest.raises(MCPError):
                await client.call_tool('recall', {'query': 'cache', 'qeury': SECRET})
            calls.append(('recall', 'refused', 'invalid_arguments'))
            result = await client.call_tool('browse', {'order': 7})
            assert result.is_error
            calls.append(('browse', 'refused', 'invalid_arguments'))

    asyncio.run(session())
    assert {name for name, _outcome, _code in calls} == set(PUBLIC_MCP_TOOL_NAMES)
    rows = _rows()
    assert [(row['tool'], row['outcome'], row.get('code')) for row in rows] == calls
    for row in rows:
        assert row['kind'] == ('write_audit' if row['tool'] in write_audit_tools() else 'read_audit')
        assert validate_event_record('mcp_events', row) == [], row
        assert row['requester'] == 'audit-agent' and row['client_id'].startswith('audit-agent:')
        assert SECRET not in json.dumps(row) and 'nightly' not in json.dumps(row)
    by_tool = {}
    for row in rows:
        by_tool.setdefault(row['tool'], []).append(row)
    assert [row['as_of'] for row in by_tool['recall']] == [False, True, False]
    assert by_tool['recall'][2]['rejected_arguments'] == ['qeury']
    assert by_tool['browse'][0]['filter_keys'] == ['contains', 'id_prefix']
    assert by_tool['annotate_memory'][0]['operation'] == 'add'
    assert all(row['response_bytes'] > 0 for row in rows if row.get('code') != 'invalid_arguments'
               or row['tool'] == 'browse')
    assert by_tool['recall'][0]['records_read'] >= 1
