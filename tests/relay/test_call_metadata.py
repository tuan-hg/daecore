"""The relay forwards a host's per-call metadata untouched beside its own stamps."""
from __future__ import annotations

from copy import deepcopy

import pytest

from tests.relay._support import FakeTransport, load_relay, run_pump

CODEX_META = {
    'progressToken': 'p',
    'callId': 'exec-1',
    'x-codex-turn-metadata': {'session_id': 's-1', 'thread_id': 's-1', 'turn_id': 't-1',
                              'model': 'gpt-6.1-sol', 'reasoning_effort': 'medium'},
}


def _forwarded(frame):
    transport = FakeTransport()
    responses = run_pump(load_relay(), [frame], transport)
    assert responses == [{'jsonrpc': '2.0', 'id': frame['id'], 'result': {'echo': 'tools/call'}}]
    [sent] = [row for row in transport.calls if row.get('method') == 'tools/call']
    return sent


def test_host_call_metadata_reaches_the_daemon_beside_the_relay_stamps():
    arguments = {'content': 'A decision worth keeping.', 'model': None}
    frame = {'jsonrpc': '2.0', 'id': 1, 'method': 'tools/call',
             'params': {'name': 'remember', 'arguments': deepcopy(arguments), '_meta': deepcopy(CODEX_META)}}
    sent = _forwarded(frame)
    assert sent['params']['arguments'] == arguments
    meta = sent['params']['_meta']
    assert {key: meta[key] for key in CODEX_META} == CODEX_META
    assert isinstance(meta['daecore/episode'], str) and meta['cwd']


@pytest.mark.parametrize('name', [None, [], {}, 7])
def test_invalid_tool_names_still_reach_the_normal_protocol_validator(name):
    frame = {'jsonrpc': '2.0', 'id': 1, 'method': 'tools/call', 'params': {'name': name, 'arguments': {}}}
    before = deepcopy(frame)
    sent = _forwarded(frame)
    assert {key: value for key, value in sent.items() if key != 'params'} == {
        key: value for key, value in before.items() if key != 'params'
    }
    assert {key: value for key, value in sent['params'].items() if key != '_meta'} == before['params']
    assert set(sent['params']['_meta']) == {
        'cwd', 'daecore/episode', 'io.modelcontextprotocol/protocolVersion',
        'io.modelcontextprotocol/clientInfo', 'io.modelcontextprotocol/clientCapabilities',
    }
