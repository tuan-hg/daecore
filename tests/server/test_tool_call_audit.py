"""Every tools/call leaves exactly one closed, content-free audit row.

The calls travel over the SDK's in-memory transport to the registered server,
so the rows come from the request middleware exactly as a host's calls would
produce them: successes, empty and refused answers, the SDK's own argument
refusals and an unknown argument name alike.
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from mcp.client import Client
from mcp.shared.exceptions import MCPError
from mcp.types import Implementation

from daecore.memory.canonical.errors import MemoryStoreWriteError
from daecore.memory.canonical.retry_outcomes import MutationRetryError
from daecore.observability.semconv import validate_event_record
from daecore.paths import home
from daecore.server import application
from daecore.server.tool_inventory import PUBLIC_MCP_TOOL_NAMES, write_audit_tools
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
        async with Client(application.create_application(application.AgentFeatures(classifier_installed=True)), read_timeout_seconds=60,
                          client_info=Implementation(name='Audit Agent', version='1')) as client:
            async def call(name: str, **arguments) -> dict:
                result = await client.call_tool(name, arguments)
                packet = json.loads(result.content[0].text)
                calls.append((name, packet['outcome'], packet['error']['code'] if result.is_error else None))
                return packet

            saved = await call('remember', content=DECISION, model=MODEL, citations=[
                {'target_id': shown(GUIDE_ID), 'target_quote': 'Restores must finish within an hour.'}])
            _project(world, saved['id'])
            other = await call('remember', content='The cache rebuild starts at 02:00.', model=MODEL)
            twin = await call('remember', content='Cache rebuilds begin at 2am every night.', model=MODEL)
            await call('recall', query='Why is the cache rebuilt nightly?', workspaces='all')
            await call('recent_context')
            await call('browse', query={'where': {'id_prefix': ['mem_'], 'contains': SECRET}})
            await call('fetch_stats', query={'where': {'id_prefix': ['mem_']}})
            await call('explore_link', root=saved['id'], workspaces='all')
            detail = await call('inspect', id=saved['id'])
            await call('inspect', id='mem_' + '0' * 16)
            updated = await call('update_citations', id=saved['id'], model=MODEL,
                       memory_revision=detail['memory_revision'],
                       add=[{'target_id': shown(GUIDE_ID), 'target_quote': 'Rebuild the cache nightly.'}])
            await call('annotate_memory', id=saved['id'], model=MODEL, content=SECRET,
                       memory_revision=updated['memory_revision'])
            replaced = await call('correct_memory', operation='replace', model=MODEL,
                                  targets=[{'id': other['id'], 'memory_revision': other['memory_revision']}],
                                  correction_reason=SECRET, new_content='The cache rebuild starts at 03:00.')
            reverted = await call('revert_correction', correction_id=replaced['correction_id'], model=MODEL)
            await call('correct_memory', operation='merge', model=MODEL,
                       targets=[{'id': other['id'], 'memory_revision': reverted['memory_revisions'][other['id']]},
                                {'id': twin['id'], 'memory_revision': twin['memory_revision']}],
                       new_content='Cache rebuilds start at 02:00.', correction_reason='Same start time.')
            await call('health')

            # Refused before any tool body: an unknown argument name, then an
            # argument value the tool's own validation rejects without repeating it.
            with pytest.raises(MCPError):
                await client.call_tool('recall', {'query': 'cache', 'qeury': SECRET})
            calls.append(('recall', 'refused', 'invalid_arguments'))
            result = await client.call_tool('browse', {'query': {'order': [SECRET]}})
            assert result.is_error and SECRET not in result.content[0].text
            assert json.loads(result.content[0].text)['error']['code'] == 'invalid_arguments'
            calls.append(('browse', 'refused', 'invalid_arguments'))
            # A malformed page token is the caller's to fix, so the reply refuses it.
            result = await client.call_tool('browse', {'cursor': 'not-a-cursor'})
            refused = json.loads(result.content[0].text)
            assert (refused['outcome'], refused['error']['code']) == ('refused', 'invalid_cursor')
            calls.append(('browse', 'refused', 'invalid_cursor'))

    asyncio.run(session())
    assert {name for name, _outcome, _code in calls} == set(PUBLIC_MCP_TOOL_NAMES)
    rows = _rows()
    assert [(row['tool'], row['outcome'], row.get('code')) for row in rows] == calls
    from daecore.observability.usage import read_usage

    usage = read_usage(home())
    assert usage['all_time']['calls'] == usage['recent']['calls'] == len(calls)
    # Status's "agent tool errors" count leaves the caller's refused requests out.
    assert usage['recent']['errors'] == sum(outcome == 'error' for _name, outcome, _code in calls)
    assert {row['name'] for row in usage['all_time']['by_tool']} == set(PUBLIC_MCP_TOOL_NAMES)
    assert usage['all_time']['by_agent'][0]['name'] == 'audit-agent'
    for row in rows:
        assert row['kind'] == ('write_audit' if row['tool'] in write_audit_tools() else 'read_audit')
        assert validate_event_record('mcp_events', row) == [], row
        assert row['requester'] == 'audit-agent' and row['client_id'].startswith('audit-agent:')
        assert SECRET not in json.dumps(row) and 'nightly' not in json.dumps(row)
    by_tool = {}
    for row in rows:
        by_tool.setdefault(row['tool'], []).append(row)
    assert not any('as_of' in row for row in by_tool['recall'])
    assert by_tool['recall'][1]['rejected_arguments'] == ['qeury']
    assert by_tool['browse'][0]['query_keys'] == ['where']
    assert by_tool['browse'][0]['filter_keys'] == ['contains', 'id_prefix']
    assert by_tool['annotate_memory'][0]['operation'] == 'add'
    assert [row['operation'] for row in by_tool['correct_memory']] == ['replace', 'merge']
    assert all(row['response_bytes'] > 0 for row in rows if row.get('code') != 'invalid_arguments'
               or row['tool'] == 'browse')
    recalled = by_tool['recall'][0]
    from daecore.stage_timings import STAGES

    for measured in (recalled, by_tool['remember'][0]):
        assert set(measured['call_stages']) == {name + '_ms' for name in STAGES}
        assert all(value >= 0 for value in measured['call_stages'].values())
    assert 'call_stages' not in by_tool['recall'][1]  # refused before the guard
    assert recalled['records_read'] >= 1
    # How its search went reaches the written row: the selection, how many cleared the bar, and whether
    # anything reduced coverage.
    assert isinstance(recalled['selection'], str) and 0 <= recalled['qualified'] <= recalled['records_read']
    assert isinstance(recalled['degraded'], bool) and all(name.endswith('_ms') for name in recalled['stages'])


@pytest.mark.parametrize('tool,arguments,expected', [
    ('annotate_memory', {'operation': 'acknowledge'}, 'acknowledge'),
    ('annotate_memory', {}, 'add'),
    ('annotate_memory', {'operation': SECRET}, 'invalid'),
    ('correct_memory', {'operation': 'retire'}, 'retire'),
    ('correct_memory', {}, 'invalid'),
])
def test_a_write_row_names_the_operation_its_call_chose(tool, arguments, expected):
    from daecore.server.tool_audit import CallAudit, emit_call_audit

    emit_call_audit(CallAudit(tool, arguments, ran=True, outcome='completed'), None, result=None, failure=None,
                    duration_ms=1.0, registered=True)
    row = _rows()[-1]
    assert (row['tool'], row['operation']) == (tool, expected)
    assert SECRET not in json.dumps(row)


def test_a_codex_write_records_the_model_its_call_carried(world):  # noqa: F811 - imported pytest fixture
    from daecore.observability.rolling import health_windows

    def reported() -> int:
        by_client = health_windows()['write_attribution']['by_client']
        return by_client.get('codex-mcp-client', {}).get('host_reported', 0)

    before = reported()

    async def session():
        async with Client(application.create_application(application.AgentFeatures(classifier_installed=True)), read_timeout_seconds=60,
                          client_info=Implementation(name='codex-mcp-client', version='0.160.1')) as client:
            written = await client.call_tool('remember', {'content': 'Codex settled the cache start time.', 'model': None},
                                             meta={'callId': 'exec-1', 'x-codex-turn-metadata': {
                                                 'session_id': 's-1', 'thread_id': 's-1', 'turn_id': 't-1',
                                                 'model': 'gpt-6.1-sol', 'reasoning_effort': 'medium'}})
            saved = json.loads(written.content[0].text)
            shown = await client.call_tool('inspect', {'id': saved['id'], 'include': ['events']})
            return written.is_error, saved, json.loads(shown.content[0].text)

    failed, saved, shown = asyncio.run(session())
    assert not failed, saved
    assert not {notice['code'] for notice in saved.get('notices', [])} & {
        'authoring_model_unknown', 'authoring_model_evidence_unavailable', 'authoring_model_conflict'}
    assert shown['created_by'] == {'client': 'codex-mcp-client', 'model': 'gpt-6.1-sol'}
    assert 'host_reported' in json.dumps(shown['events'])
    [row] = [row for row in _rows() if row['tool'] == 'remember']
    assert (row['requester'], row['attribution_source']) == ('codex-mcp-client', 'host_reported')
    assert reported() == before + 1


@pytest.mark.parametrize('failure,outcome,code', [
    (lambda: MutationRetryError('mutation_in_progress', 'A mutation holds this slot.', retryable=True),
     'error', 'mutation_in_progress'),
    (lambda: MemoryStoreWriteError('persistence unconfirmed'), 'error', 'mutation_outcome_unconfirmed'),
])
def test_a_write_that_fails_after_attribution_keeps_its_source(world, monkeypatch, failure, outcome, code):  # noqa: F811 - imported pytest fixture
    from daecore.observability.rolling import health_windows
    from daecore.server import mutations

    class FailingInvocation:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            raise failure()

        def __exit__(self, *exc_info):
            return False

    monkeypatch.setattr(mutations, 'MutationInvocation', FailingInvocation)
    before = health_windows()['write_attribution']['by_client'].get('codex-mcp-client', {}).get('host_reported', 0)

    async def session():
        async with Client(application.create_application(application.AgentFeatures(classifier_installed=True)), read_timeout_seconds=60,
                          client_info=Implementation(name='codex-mcp-client', version='0.160.1')) as client:
            result = await client.call_tool('remember', {'content': 'A write whose outcome is lost.', 'model': None},
                                            meta={'callId': 'exec-2', 'x-codex-turn-metadata': {
                                                'session_id': 's-2', 'thread_id': 's-2', 'turn_id': 't-2',
                                                'model': 'gpt-6.1-sol', 'reasoning_effort': 'medium'}})
            return json.loads(result.content[0].text)

    packet = asyncio.run(session())
    assert (packet['outcome'], packet['error']['code']) == (outcome, code)
    [row] = [row for row in _rows() if row['tool'] == 'remember']
    assert (row['outcome'], row['code'], row['attribution_source']) == (outcome, code, 'host_reported')
    assert health_windows()['write_attribution']['by_client']['codex-mcp-client']['host_reported'] == before + 1


_RAW_SESSION = r"""
import anyio, asyncio, json
from daecore.relay_support import protocol
from daecore.server.response_write import serve_stdio
import daecore.server.application as application

async def main():
    incoming, read = anyio.create_memory_object_stream(16)
    outgoing, written = anyio.create_memory_object_stream(16)
    class Input:
        def __aiter__(self): return self
        async def __anext__(self):
            try: return await read.receive()
            except anyio.EndOfStream: raise StopAsyncIteration
    class Output:
        async def write(self, line):
            self.frame = json.loads(line)
            return len(line)
        async def flush(self):
            await outgoing.send(self.frame)
    task = asyncio.create_task(serve_stdio(application.create_application(application.AgentFeatures(classifier_installed=True)), stdin=Input(), stdout=Output()))
    async def send(frame):
        if PROTOCOL == '2026-07-28':
            frame.setdefault('params', {}).setdefault('_meta', {}).update({
                'io.modelcontextprotocol/protocolVersion': protocol._DAEMON_MCP_PROTOCOL_VERSION,
                'io.modelcontextprotocol/clientInfo': {'name': 'probe', 'version': '1'},
                'io.modelcontextprotocol/clientCapabilities': {},
            })
        await incoming.send(json.dumps(frame) + '\n')
    async def answer(request_id):
        while True:
            frame = await asyncio.wait_for(written.receive(), 30)
            if frame.get('id') == request_id:
                return frame
    codes = []
    try:
        if PROTOCOL != '2026-07-28':
            await send({'jsonrpc': '2.0', 'id': 0, 'method': 'initialize', 'params': {
                'protocolVersion': PROTOCOL, 'capabilities': {}, 'clientInfo': {'name': 'probe', 'version': '1'}}})
            await answer(0)
            await send({'jsonrpc': '2.0', 'method': 'notifications/initialized'})
        for request_id, params in enumerate(PARAMS, 1):
            await send({'jsonrpc': '2.0', 'id': request_id, 'method': 'tools/call', 'params': params})
            codes.append((await answer(request_id))['error']['code'])
    finally:
        await incoming.aclose()
        await asyncio.wait_for(task, 10)
    print(json.dumps(codes))

anyio.run(main)
"""

# Refused by the SDK before any tool runs: no usable name, or a continuation
# state the request-state boundary cannot unseal.
_REFUSED_BEFORE_DISPATCH = [
    {'arguments': {}},
    {'name': None, 'arguments': {}},
    {'name': ['health']},
    {'name': 'health', 'arguments': {}, 'requestState': 'not-a-sealed-state'},
]


@pytest.mark.parametrize('protocol', ['2025-06-18', '2026-07-28'])
def test_requests_the_sdk_refuses_before_dispatch_leave_one_refused_row(tmp_path, protocol):
    root = Path(__file__).resolve().parents[2]
    env = {**os.environ, 'PYTHONPATH': str(root / 'src'), 'DAECORE_HOME': str(tmp_path / 'home')}
    script = f'PROTOCOL = {protocol!r}\nPARAMS = {_REFUSED_BEFORE_DISPATCH!r}\n' + _RAW_SESSION
    result = subprocess.run([sys.executable, '-c', script], env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, (result.stdout, result.stderr[-6000:])
    assert json.loads(result.stdout.strip().splitlines()[-1]) == [-32602] * 4
    rows = [json.loads(line) for line in (tmp_path / 'home' / 'mcp_events.jsonl').read_text(encoding='utf-8')
            .splitlines() if line.strip()]
    rows = [row for row in rows if row['kind'] in {'read_audit', 'write_audit'}]
    assert [(row['tool'], row['outcome'], row['code']) for row in rows] == [
        ('unregistered', 'refused', 'invalid_params')] * 3 + [('health', 'refused', 'invalid_params')]
    assert all(validate_event_record('mcp_events', row) == [] for row in rows)
