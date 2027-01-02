"""An unknown argument name refuses with the accepted set, before dispatch.

Every registered tool forbids unknown arguments, but that rejection happens
inside the SDK's argument validation: before the tool body, before
``mcp_tool_guard``, and before any audit row. The caller learns only that a
field was "not permitted" and never which fields the tool does accept, and
the server keeps no record that the call happened at all. The middleware
therefore screens argument NAMES against the published schema first, so the
one failure that teaches the caller nothing becomes both instructive and
visible. It then checks VALUES with the tool's own validation, because the
SDK's error text would repeat what the caller sent.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from mcp.client import Client
from mcp.server.mcpserver import MCPServer
from mcp.shared.exceptions import MCPError
from mcp.types import Implementation

from daecore.relay_support import protocol
from daecore.relay_support.protocol import EPISODE_META_KEY
from daecore.server import tool_calls
from daecore.server.tool_calls import content_access
from daecore.server.tool_calls.arguments import ToolArguments
from daecore.server.tool_codes import MCP_TOOL_INVALID_ARGUMENTS_ERROR_CODE
from tests._helpers.memory_revisions import ABSENT_REVISION


def _rows(home: Path) -> list[dict]:
    path = home / 'mcp_events.jsonl'
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]


CORRECT_MEMORY_SCHEMA = {'type': 'object', 'additionalProperties': False, 'properties': {
    name: {'type': 'string'}
    for name in ('operation', 'targets', 'correction_reason', 'new_content', 'citations', 'model')}}


def _schema_in(text: str) -> dict:
    """The argument schema a refusal's sentence ends with."""
    return json.loads(text[text.index('{'):])


def _ctx(tool: str, arguments: dict | None):
    params: dict = {'name': tool}
    if arguments is not None:
        params['arguments'] = arguments
    return SimpleNamespace(method='tools/call', params=params)


@pytest.fixture
def armed(monkeypatch):
    """Registry armed with one tool, and the request path otherwise inert."""
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 30.0)
    return tool_calls.ToolRequestMiddleware(ToolArguments(
        schemas={'correct_memory': CORRECT_MEMORY_SCHEMA}, content_readiness=frozenset({'correct_memory'}),
    ))



def _invoke(middleware, ctx, call_next):
    return asyncio.run(middleware(ctx, call_next))


@pytest.mark.parametrize('audit_fails', [False, True], ids=['audit-written', 'audit-unavailable'])
def test_unknown_argument_refuses_before_the_tool_runs(armed, tmp_path, monkeypatch, audit_fails):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))

    async def wait_for_readiness(_timeout):  # pragma: no cover - must not run
        raise AssertionError('invalid call waited for model readiness')

    monkeypatch.setattr(content_access, 'wait_content_path_ready_async', wait_for_readiness)
    if audit_fails:
        from daecore.observability import event_log

        def append_event(*_args, **_kwargs):
            raise OSError('audit output unavailable')

        monkeypatch.setattr(event_log, 'append_mcp_event', append_event)
    reached = []

    async def call_next(_ctx):
        reached.append(True)
        return 'dispatched'

    with pytest.raises(MCPError) as caught:
        _invoke(armed, _ctx('correct_memory', {
            'targets': [{'id': 'mem_' + 'a' * 64, 'memory_revision': ABSENT_REVISION}],
            'correction_reason': 'wrong',
            'corrected_content': 'the fix',
        }), call_next)

    assert not reached, 'the tool ran despite an unknown argument'
    assert caught.value.code == MCP_TOOL_INVALID_ARGUMENTS_ERROR_CODE
    message = caught.value.error.message
    assert 'corrected_content' in message, message
    # The whole point: the caller is told what IS accepted.
    assert 'new_content' in message, message
    assert 'targets' in message, message
    # Nothing is proposed: `corrected_content` is nearest `correction_reason`, not the intended
    # `new_content`, so a confident suggestion would send the caller to the wrong argument.
    assert 'did you mean' not in message.lower(), message
    data = caught.value.error.data
    assert data['unknown_arguments'] == ['corrected_content']
    assert 'new_content' in data['accepted_arguments']
    # A caller whose host shows an older description has no other current copy of the schema,
    # and hosts show the model the message, so it is there as well as in the data.
    assert data['arguments_schema'] == CORRECT_MEMORY_SCHEMA
    assert _schema_in(message) == CORRECT_MEMORY_SCHEMA, message
    assert (data['code'], data['retryable'], data['action_by']) == ('invalid_arguments', False, 'agent')
    assert 're-read' not in data['action'], data


def test_unknown_argument_leaves_an_audit_row(armed, tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))

    async def call_next(_ctx):  # pragma: no cover - must not run
        raise AssertionError('dispatched')

    with pytest.raises(MCPError):
        _invoke(armed, _ctx('correct_memory', {'corrected_content': 'secret body', 'model': None}), call_next)

    rows = _rows(tmp_path)
    assert [row['kind'] for row in rows] == ['write_audit'], rows
    row = rows[0]
    assert row['tool'] == 'correct_memory'
    assert (row['outcome'], row['code'], row['level']) == ('refused', 'invalid_arguments', 'warn')
    assert row['rejected_arguments'] == ['corrected_content']
    assert row['arguments'] == ['model']
    # Content-free, like every other audit row: names only argument keys.
    assert 'secret body' not in json.dumps(row)


def test_known_arguments_dispatch_unchanged(armed, tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))

    async def call_next(_ctx):
        return 'dispatched'

    result = _invoke(armed, _ctx('correct_memory', {
        'operation': 'replace', 'targets': [{'id': 'mem_' + 'a' * 64, 'memory_revision': ABSENT_REVISION}],
        'correction_reason': 'why',
        'new_content': 'corrected',
    }), call_next)

    assert result == 'dispatched'
    [row] = _rows(tmp_path)
    assert row['outcome'] == 'completed' and 'rejected_arguments' not in row
    assert row['arguments'] == ['correction_reason', 'new_content', 'operation', 'targets']


def test_tool_absent_from_the_registry_passes_through(armed, tmp_path, monkeypatch):
    """The screen never invents a contract for a tool it has not been told about."""
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))

    async def call_next(_ctx):
        return 'dispatched'

    assert _invoke(armed, _ctx('not_registered', {'anything': 1}), call_next) == 'dispatched'


def test_non_mapping_arguments_pass_through(armed, tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))

    async def call_next(_ctx):
        return 'dispatched'

    assert _invoke(armed, _ctx('correct_memory', None), call_next) == 'dispatched'


def test_screen_is_armed_from_the_published_schema() -> None:
    """The accepted set is the schema clients are served, not a second list."""
    import daecore.server.application as srv

    app = srv.create_application()
    tools = {tool.name: tool for tool in asyncio.run(app.list_tools())}
    assert app.tool_arguments.schemas, 'hardening did not arm the screen'
    assert set(app.tool_arguments.schemas) == set(tools)
    assert set(app.tool_arguments.validation) == set(tools)
    for name, tool in tools.items():
        assert app.tool_arguments.schemas[name] == tool.input_schema, name


def test_a_caller_with_an_older_description_can_rebuild_the_call_from_the_refusal(monkeypatch, tmp_path) -> None:
    """A host can keep a session's first tool descriptions after an update replaced the server.

    Such a caller sends arguments the tool no longer takes. Either refusal, for a name the tool
    dropped or for a key a nested argument dropped, must carry the whole served schema: the stale
    description is the only other copy the caller has.
    """
    import daecore.server.application as srv

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    app = srv.create_application()
    served = {tool.name: tool.input_schema for tool in asyncio.run(app.list_tools())}
    middleware = tool_calls.ToolRequestMiddleware(app.tool_arguments)

    async def call_next(_ctx):  # pragma: no cover - a refusal never dispatches
        raise AssertionError('a refused call reached its tool')

    with pytest.raises(MCPError) as caught:
        _invoke(middleware, _ctx('fetch_stats', {'filters': {'state': 'all'}, 'group_by': ['state']}), call_next)
    assert _schema_in(caught.value.error.message.split('It accepts: ', 1)[1]) == served['fetch_stats']
    assert caught.value.error.data['arguments_schema'] == served['fetch_stats']

    result = _invoke(middleware, _ctx('fetch_stats', {'query': {'filters': {'state': 'all'}}}), call_next)
    error = json.loads(result.content[0].text)['error']
    assert error['code'] == 'invalid_arguments' and error['message'].startswith('query.filters:'), error
    assert _schema_in(error['action']) == served['fetch_stats'], error
    # The longest schema still leaves a refusal far inside one reply.
    assert max(len(json.dumps(schema).encode()) for schema in served.values()) < 12_000



@pytest.mark.parametrize('mode', ['legacy', '2026-07-28'])
def test_argument_refusal_survives_sdk_transport_and_valid_retry(monkeypatch, tmp_path, mode):
    """Exercise the real middleware and SDK validator through both wire protocols.

    An unknown name refuses as a protocol error listing the accepted names. A missing or wrong-typed value
    refuses as the tool's own reply, naming the field and the rule but never the value sent.
    """
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    app = MCPServer('argument-refusal', middleware=[tool_calls.ToolRequestMiddleware()])
    reached = []

    @app.tool()
    def probe(value: int) -> dict:
        reached.append(value)
        return {'value': value}

    tool_calls.harden_registered_tool_arguments(app)

    async def run():
        async with Client(
            app, mode=mode, read_timeout_seconds=5,
            client_info=Implementation(name='Argument Client', version='1'),
        ) as client:
            with pytest.raises(MCPError) as caught:
                await client.call_tool(
                    'probe', {'value': 7, 'wrong_name': 'private argument value'},
                    meta={EPISODE_META_KEY: 'ep-argument-retry'},
                )
            assert caught.value.code == MCP_TOOL_INVALID_ARGUMENTS_ERROR_CODE
            assert caught.value.data['unknown_arguments'] == ['wrong_name']
            assert caught.value.data['accepted_arguments'] == ['value']
            (listed,) = (await client.list_tools()).tools
            assert caught.value.data['arguments_schema'] == listed.input_schema
            assert _schema_in(str(caught.value).split('It accepts: ', 1)[1]) == listed.input_schema
            assert 'private argument value' not in str(caught.value)
            assert not reached
            rows = _rows(tmp_path)
            assert len(rows) == 1
            assert rows[0]['requester'] == 'argument-client'
            assert rows[0]['client_id'] == 'argument-client:ep-argument-retry'
            assert (rows[0]['outcome'], rows[0]['rejected_arguments']) == ('refused', ['wrong_name'])

            for arguments, rule in (({}, 'Field required'),
                                    ({'value': 'private value SECRET-7f3a'}, 'Input should be a valid integer')):
                result = await client.call_tool('probe', arguments)
                assert result.is_error
                text = result.content[0].text
                assert 'SECRET-7f3a' not in text
                body = json.loads(text)
                assert body['outcome'] == 'refused'
                assert body['error']['code'] == 'invalid_arguments'
                assert (body['error']['retryable'], body['error']['action_by']) == (False, 'agent')
                assert body['error']['message'].startswith(f'value: {rule}'), body
                assert _schema_in(body['error']['action']) == listed.input_schema, body
                assert not reached

            result = await client.call_tool('probe', {'value': 7})
            assert not result.is_error
            assert reached == [7]
            # Every call left exactly one row, the SDK's own refusals included.
            rows = _rows(tmp_path)
            assert [(row['kind'], row['outcome'], row.get('code')) for row in rows] == [
                ('read_audit', 'refused', 'invalid_arguments'),
                ('read_audit', 'refused', 'invalid_arguments'),
                ('read_audit', 'refused', 'invalid_arguments'),
                ('read_audit', 'completed', None),
            ]
            assert 'private argument value' not in json.dumps(rows) and 'SECRET-7f3a' not in json.dumps(rows)
            assert all(row['response_bytes'] > 0 for row in rows[1:])

    asyncio.run(run())
