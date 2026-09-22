"""Write-audit rows: one per public write-tool call, content-free."""
from __future__ import annotations

import json
from pathlib import Path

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


def test_guarded_write_tool_leaves_one_completed_row(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    from daecore.server import tool_runtime

    monkeypatch.setattr(
        tool_runtime, 'run_mcp_tool', lambda name, ctx, fn, **kw: fn(),
    )

    @tool_runtime.mcp_tool_guard('remember')
    def remember(content: str, ctx=None) -> str:
        return f'stored {content}'

    assert remember('x', ctx=None) == 'stored x'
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
    tmp_path, monkeypatch,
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
        supersede_memory('mem_x', ctx=None)
    rows = _rows(tmp_path)
    assert len(rows) == 1
    assert rows[0]['tool'] == 'supersede_memory'
    assert rows[0]['outcome'] == 'error:ValueError'


def test_a_runtime_refusal_records_its_error_code(tmp_path, monkeypatch) -> None:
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
        merge_memories(ctx=None)
    [row] = _rows(tmp_path)
    assert row['outcome'] == (
        f'error:MCPError:{tool_runtime.MCP_TOOL_OPERATION_REFUSED_ERROR_CODE}'
    )


def test_read_tools_do_not_write_a_write_audit_row(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    from daecore.server import tool_runtime

    monkeypatch.setattr(
        tool_runtime, 'run_mcp_tool', lambda name, ctx, fn, **kw: fn(),
    )

    @tool_runtime.mcp_tool_guard('recall')
    def recall(query: str, ctx=None) -> str:
        return 'evidence'

    assert recall('q', ctx=None) == 'evidence'
    assert _rows(tmp_path) == []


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
