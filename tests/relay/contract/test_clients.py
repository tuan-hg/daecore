"""Real client and server implementations on opposite sides of the compiled relay."""
from __future__ import annotations

import subprocess
import sys
from uuid import UUID

import pytest

from tests._helpers.processes import kill_process_tree
from tests.relay.contract._peer import DISCOVERY, INFO, MCP, serving
from tests.relay.contract._process import WAIT, Host, result


def test_request_metadata_and_workspace_stay_separate(relay):
    metadata = {
        'progressToken': 'p', 'callId': 'exec-1',
        'x-codex-turn-metadata': {'session_id': 's-1', 'thread_id': 's-1', 'turn_id': 't-1',
                                  'model': 'test-model', 'reasoning_effort': 'medium'},
    }
    arguments = {'content': 'A decision worth keeping. 🧭', 'model': None}
    with serving(relay) as peer, relay.connect(url=peer.url) as host:
        host.send('notifications/initialized')
        host.raw(b'{"jsonrpc":"2.0","id":19,"result":{}}\n')
        assert host.call('tools/call', 1, name='remember', arguments=arguments, _meta=metadata) == result(1, {'echo': 1})
        host.raw(b'{"jsonrpc":"2.0","method":"tools/list","id":2}\n')
        assert host.read() == result(2, {'echo': 2})
        sent, = peer.matching('tools/call')
        second, = peer.matching('tools/list')
        assert sent['params']['arguments'] == arguments
        meta = sent['params']['_meta']
        assert {key: meta[key] for key in metadata} == metadata
        assert meta['cwd'] == str(relay.workspace.resolve())
        assert UUID(meta['daecore/episode']).version == 4
        assert second['params']['_meta']['daecore/episode'] == meta['daecore/episode']
        assert second['params']['_meta']['cwd'] == meta['cwd']
        assert not peer.matching('notifications/initialized')


@pytest.mark.parametrize('name', [None, [], {}, 7])
def test_invalid_tool_names_reach_the_protocol_validator_without_a_header(relay, name):
    with serving(relay) as peer, relay.connect(url=peer.url) as host:
        assert host.call('tools/call', 1, name=name, arguments={}) == result(1, {'echo': 1})
        sent, = peer.matching('tools/call')
        meta = sent['params'].pop('_meta')
        assert sent == {'jsonrpc': '2.0', 'id': 1, 'method': 'tools/call', 'params': {'name': name, 'arguments': {}}}
        assert 0 < meta['daecore/toolTimeoutSec'] <= 30
        assert set(meta) == {'cwd', 'daecore/episode', 'daecore/toolTimeoutSec', MCP + 'protocolVersion',
                             MCP + 'clientInfo', MCP + 'clientCapabilities'}


_CLIENT = r"""
import os, sys
import anyio
from mcp import Client, StdioServerParameters

async def main():
    server = StdioServerParameters(command=sys.argv[1], args=sys.argv[2:], env=dict(os.environ))
    async with Client(server) as client:
        assert client.session.protocol_version == '2026-07-28', client.session.protocol_version
        assert client.session.server_capabilities.tools.list_changed is True
        assert [tool.name for tool in (await client.list_tools()).tools] == ['recall']
        async with client.listen(tools_list_changed=True) as subscription:
            assert subscription.honored.tools_list_changed is True
            await client.call_tool('recall', {})
            print('"switch"', flush=True)
            assert input() == 'ready'
            assert [tool.name for tool in (await client.list_tools()).tools] == ['recall']
            with anyio.fail_after(10):
                await subscription.__anext__()
    print('"received"', flush=True)

anyio.run(main)
"""


def test_a_real_modern_client_hears_the_new_service_on_the_same_connection(relay):
    def respond(handler, frame):
        value = dict(DISCOVERY) if frame['method'] == 'server/discover' else {
            'resultType': 'complete', '_meta': {MCP + 'serverInfo': INFO},
        }
        if frame['method'] == 'tools/list':
            value['tools'] = [{'name': 'recall', 'inputSchema': {'type': 'object'}}]
        elif frame['method'] == 'tools/call':
            value['content'] = [{'type': 'text', 'text': 'served'}]
        if frame['method'] != 'tools/call':
            value.update(ttlMs=0, cacheScope='private')
        handler.reply(result(frame['id'], value))
        return True

    with serving(relay) as peer:
        peer.respond = respond
        with subprocess.Popen([sys.executable, '-I', '-c', _CLIENT, *relay.command],
                              cwd=relay.workspace, env=relay.environment(peer.url),
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE) as client:
            try:
                control = Host(client)
                assert control.read() == 'switch'
                peer.replace()
                control.raw(b'ready\n')
                assert control.read() == 'received'
                assert client.wait(timeout=WAIT) == 0
                control.reader.join(WAIT)
                assert not control.reader.is_alive()
            finally:
                if client.poll() is None:
                    kill_process_tree(client)
        assert len(peer.matching('tools/call')) == 1
