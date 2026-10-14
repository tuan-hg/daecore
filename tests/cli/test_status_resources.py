"""The compact surface retains model identities and honest measurement states."""
from __future__ import annotations

import io
from dataclasses import replace

import pytest

from daecore.cli.commands.status import render_status
from tests._helpers.status import status_snapshot


@pytest.mark.parametrize('width', [32, 60, 100])
@pytest.mark.parametrize('encoding', ['ascii', 'utf-8'])
def test_resource_content_survives_narrow_and_plain_terminals(monkeypatch, width, encoding):
    monkeypatch.setenv('COLUMNS', str(width))
    snapshot = status_snapshot()
    snapshot = replace(snapshot, version='0.2.0',
        daemon=replace(snapshot.daemon, execution_profile={'mode': 'cpu'}, uptime_sec=3600, rss_bytes=256 * 1024**2),
        models=replace(snapshot.models, roles=(
            {'role': 'embedder', 'model_id': 'EmbeddingGemma', 'state': 'ready'},
            {'role': 'reranker', 'model_id': 'Ettin', 'state': 'not-applicable'},
            {'role': 'classifier', 'model_id': 'GLiClass', 'state': 'missing'},
        )),
        resources={'disk': {'state': 'unavailable', 'detail': 'Not yet measured by Daecore.'}},
        tool_usage={'state': 'not_started', 'detail': 'Tracking starts with the first recorded MCP call.'})
    buffer = io.BytesIO()
    with io.TextIOWrapper(buffer, encoding=encoding, errors='strict') as stream:
        render_status(snapshot, verbose=True, stream=stream)
        stream.flush()
        text = buffer.getvalue().decode(encoding)
    for name in ('EmbeddingGemma', 'Ettin', 'GLiClass'):
        assert name in text
    flattened = ' '.join(text.split())
    assert 'disabled for this profile' in flattened
    assert 'not yet measured' in flattened and 'not yet recorded' in flattened
    assert '60 min' in flattened and '256 MiB RSS' in flattened
    assert '\x1b' not in text


def test_usage_window_and_lifetime_are_distinct_and_unattributed_calls_stay_unknown(capsys):
    snapshot = status_snapshot()
    snapshot = replace(snapshot, tool_usage={
        'state': 'available', 'started_at': 1700000000, 'coverage': 'Recorded MCP calls only.',
        'recent': {'calls': 4, 'tools': 2, 'complete_window': False},
        'all_time': {'calls': 100, 'duration_ms': 200,
                     'by_tool': [{'name': 'recall', 'calls': 100, 'duration_ms': 200}],
                     'by_outcome': [{'name': 'served', 'calls': 100}],
                     'by_agent': [{'name': 'unknown', 'calls': 100}]},
    })
    render_status(snapshot)
    ordinary = capsys.readouterr().out
    assert '4 calls' in ordinary and 'last 24 hours' in ordinary and 'partial coverage' in ordinary
    assert '100 calls' not in ordinary
    render_status(snapshot, verbose=True)
    detailed = capsys.readouterr().out
    assert '100 calls' in detailed and '2.0 ms average' in detailed and 'unknown' in detailed


@pytest.mark.parametrize(('scope', 'runtime', 'daemon', 'expected'), [
    ({}, {}, {}, 'Online'),
    ({'user_disabled': True}, {}, {}, 'Disabled'),
    ({'user_sentinel_state': 'unavailable'}, {}, {}, 'Scope unavailable'),
    ({}, {'repair_needed': True}, {}, 'runtime repair required'),
    ({}, {}, {'locked': True}, 'Locked'),
    ({}, {}, {'state': 'stopped'}, 'Stopped'),
    ({}, {}, {'recall_ready': False}, 'recall warming'),
    ({}, {'state': 'draining'}, {}, 'Draining'),
    ({}, {'state': 'starting'}, {'state': 'stopped'}, 'Starting'),
    ({}, {'state': 'orphan'}, {'state': 'stopped'}, 'runtime ownership unresolved'),
    ({}, {'state': 'down'}, {}, 'Service running'),
])
def test_compact_state_preserves_exceptional_states(scope, runtime, daemon, expected, capsys):
    snapshot = status_snapshot()
    render_status(replace(snapshot, workspace=replace(snapshot.workspace, **scope),
                          runtime=replace(snapshot.runtime, **runtime), daemon=replace(snapshot.daemon, **daemon)))
    rendered = capsys.readouterr().out
    assert expected in rendered
    assert 'runtime  up' not in rendered and 'scope  enabled' not in rendered


@pytest.mark.parametrize(('calls', 'tools', 'expected'), [(0, 0, '0 calls'), (1, 1, '1 call'), (2, 2, '2 calls')])
def test_tool_use_grammar(calls, tools, expected):
    stream = io.StringIO()
    render_status(replace(status_snapshot(), tool_usage={
        'state': 'available', 'recent': {'calls': calls, 'tools': tools, 'complete_window': True},
    }), stream=stream)
    from daecore.operations.registry import MCP_ENTRYPOINT_OPERATION_TYPES

    text = ' '.join(stream.getvalue().split())
    assert f'last 24 hours {expected} ' in text
    assert f'{tools} of {len(MCP_ENTRYPOINT_OPERATION_TYPES)} tools' in text
