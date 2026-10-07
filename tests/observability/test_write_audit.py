"""Write-audit rows: one per public write-tool call, content-free."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture(autouse=True)
def _audit_boundary(monkeypatch):
    # These unit fixtures exercise the content-free audit around arbitrary
    # handlers. Real keyed writes are covered by the registered-tool suite.
    monkeypatch.setattr('daecore.server.mutations.run_memory_mutation',
                        lambda function, args, kwargs, **_context: function(*args, **kwargs))


def _rows(home: Path) -> list[dict]:
    path = home / 'mcp_events.jsonl'
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]


def test_write_audit_tools_are_the_six_public_write_tools() -> None:
    """The set is derived from the operation registry; this pins what the
    registry currently says so a mutating entrypoint cannot appear or vanish
    from the audit unnoticed."""
    from daecore.server.tool_runtime import write_audit_tools

    assert write_audit_tools() == frozenset({
        'remember',
        'supersede_memory',
        'merge_memories',
        'annotate_memory',
        'revert_correction',
        'update_citations',
    })


def _through_middleware(tool_name: str, call):
    """Run ``call`` as the SDK would, inside the request middleware."""
    from daecore.server import tool_runtime

    async def call_next(_ctx):
        return call()

    ctx = SimpleNamespace(method='tools/call', params={'name': tool_name, 'arguments': {}})
    return asyncio.run(tool_runtime.ToolRequestMiddleware()(ctx, call_next))


@pytest.fixture
def unscreened(monkeypatch):
    """These handlers take no published arguments, so no name is screened."""
    from daecore.server import tool_runtime

    monkeypatch.setattr(tool_runtime, '_TOOL_ARGUMENT_NAMES', {})


def test_guarded_write_tool_leaves_one_completed_row(tmp_path, monkeypatch, unscreened) -> None:
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    from daecore.server import tool_runtime

    monkeypatch.setattr(
        tool_runtime, 'run_mcp_tool', lambda name, ctx, fn, **kw: fn(),
    )

    @tool_runtime.mcp_tool_guard('remember')
    def remember(content: str, ctx=None) -> str:
        return f'stored {content}'

    assert _through_middleware('remember', lambda: remember('x', ctx=None)) == 'stored x'
    assert remember('y', ctx=None) == 'stored y', 'a call outside a request writes no row'
    rows = _rows(tmp_path)
    assert [row['kind'] for row in rows] == ['write_audit']
    row = rows[0]
    assert row['tool'] == 'remember'
    assert row['outcome'] == 'completed'
    assert row['requester'] == 'unknown'
    assert row['client_id'].startswith('unknown:')
    assert isinstance(row['duration_ms'], int | float)
    # Content-free: the row names no memory, query, or body.
    assert 'x' not in json.dumps({k: v for k, v in row.items() if k != 'timestamp'})


def test_guarded_write_tool_records_the_error_outcome_and_reraises(
    tmp_path, monkeypatch, unscreened,
) -> None:
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    from daecore.server import tool_runtime

    monkeypatch.setattr(
        tool_runtime, 'run_mcp_tool', lambda name, ctx, fn, **kw: fn(),
    )

    @tool_runtime.mcp_tool_guard('supersede_memory')
    def supersede_memory(target: str, ctx=None) -> str:
        raise ValueError('target is not current')

    with pytest.raises(ValueError):
        _through_middleware('supersede_memory', lambda: supersede_memory('mem_x', ctx=None))
    rows = _rows(tmp_path)
    assert len(rows) == 1
    assert rows[0]['tool'] == 'supersede_memory'
    assert (rows[0]['outcome'], rows[0]['code'], rows[0]['level']) == ('error', 'ValueError', 'warn')
    assert 'target is not current' not in json.dumps(rows[0])


def _as_sdk(call):
    """The SDK answers a tool's non-MCP exception with an error reply."""
    def answer():
        try:
            return call()
        except Exception as exc:  # noqa: BLE001 - mirrors the SDK's conversion
            return {'content': [{'type': 'text', 'text': f'Error executing tool: {exc}'}], 'isError': True}
    return answer


def test_an_exception_answered_as_an_error_reply_keeps_its_class(tmp_path, monkeypatch, unscreened) -> None:
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    from daecore.server import tool_runtime

    monkeypatch.setattr(tool_runtime, 'run_mcp_tool', lambda name, ctx, fn, **kw: fn())

    @tool_runtime.mcp_tool_guard('recall')
    def recall(query: str, ctx=None) -> str:
        raise LookupError('index unreadable')

    _through_middleware('recall', _as_sdk(lambda: recall('q', ctx=None)))
    [row] = _rows(tmp_path)
    assert (row['kind'], row['outcome'], row['code']) == ('read_audit', 'error', 'LookupError')
    assert 'index unreadable' not in json.dumps(row)


def test_a_reply_that_fails_to_serialize_is_not_recorded_as_served(tmp_path, monkeypatch, unscreened) -> None:
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    from daecore.server import tool_runtime
    from daecore.server.packets import PendingToolResult

    monkeypatch.setattr(tool_runtime, 'run_mcp_tool', lambda name, ctx, fn, **kw: fn())

    @tool_runtime.mcp_tool_guard('recall')
    def recall(query: str, ctx=None) -> dict:
        return PendingToolResult({'tool': 'recall', 'ok': True, 'outcome': 'served', 'items': [object()]},
                                 audit={'records_read': 1})

    _through_middleware('recall', _as_sdk(lambda: recall('q', ctx=None)))
    [row] = _rows(tmp_path)
    assert (row['outcome'], row['code']) == ('error', 'TypeError')
    assert 'records_read' not in row


@pytest.mark.parametrize('params', [{'arguments': {}}, {'name': None, 'arguments': {}}, {'name': ['recall']}])
def test_a_call_without_a_usable_tool_name_is_audited_as_refused(tmp_path, monkeypatch, params) -> None:
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    from mcp_types.jsonrpc import INVALID_PARAMS

    from daecore.server import tool_runtime

    monkeypatch.setattr(tool_runtime, '_TOOL_ARGUMENT_NAMES', {'recall': frozenset({'query'})})

    async def call_next(_ctx):
        # The SDK validates a request's parameters after the middleware runs.
        raise tool_runtime.MCPError(code=INVALID_PARAMS, message='Invalid request parameters')

    with pytest.raises(tool_runtime.MCPError):
        asyncio.run(tool_runtime.ToolRequestMiddleware()(
            SimpleNamespace(method='tools/call', params=params), call_next))
    [row] = _rows(tmp_path)
    assert (row['kind'], row['tool'], row['outcome'], row['code']) == (
        'read_audit', 'unregistered', 'refused', 'invalid_params')


def test_a_runtime_refusal_records_its_error_code(tmp_path, monkeypatch, unscreened) -> None:
    """Every refusal the runtime raises is an ``MCPError``; the code is what
    separates a throttled or fenced call from a failure in the audit."""
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    from daecore.server import tool_runtime

    def refuse(name, ctx, fn, **kw):
        raise tool_runtime.MCPError(
            code=tool_runtime.MCP_TOOL_OPERATION_REFUSED_ERROR_CODE,
            message='operation refused',
        )

    monkeypatch.setattr(tool_runtime, 'run_mcp_tool', refuse)

    @tool_runtime.mcp_tool_guard('merge_memories')
    def merge_memories(ctx=None) -> str:
        return 'never reached'

    with pytest.raises(tool_runtime.MCPError):
        _through_middleware('merge_memories', lambda: merge_memories(ctx=None))
    [row] = _rows(tmp_path)
    assert (row['kind'], row['outcome'], row['code']) == ('write_audit', 'error', 'operation_refused')


def test_read_tools_write_a_read_audit_row(tmp_path, monkeypatch, unscreened) -> None:
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    from daecore.server import tool_runtime

    monkeypatch.setattr(
        tool_runtime, 'run_mcp_tool', lambda name, ctx, fn, **kw: fn(),
    )

    @tool_runtime.mcp_tool_guard('recall')
    def recall(query: str, ctx=None) -> str:
        return 'evidence'

    assert _through_middleware('recall', lambda: recall('q', ctx=None)) == 'evidence'
    assert [row['kind'] for row in _rows(tmp_path)] == ['read_audit']


def test_read_audit_rows_carry_session_identity_and_degradation(
    tmp_path, monkeypatch,
) -> None:
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    from daecore.observability.event_log import append_mcp_event

    assert append_mcp_event(
        'read_audit',
        'info',
        tool='recall',
        records_read=3,
        scores=[0.8],
        scope={'memory_membership': 'installation_global'},
        requester='claude-code',
        client_id='claude-code:06ddf322',
        degraded=True,
        degradation_reason='rerank-failed',
        duration_ms=12.5,
    )
    [row] = _rows(tmp_path)
    assert row['client_id'] == 'claude-code:06ddf322'
    assert row['degraded'] is True
    assert row['degradation_reason'] == 'rerank-failed'
