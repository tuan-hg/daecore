"""A modern host hears of a daemon swap on the stream it opened, which the relay holds for it."""
from __future__ import annotations

import os
import subprocess
import sys
import threading

from tests.relay._concurrency import answer, cancelled, pump, request
from tests.relay._support import DISCOVER_RESULT, RELAY_FILE, load_relay, stub_reachable_daemon

_SUBSCRIPTION = 'io.modelcontextprotocol/subscriptionId'


def listen(rid, **notifications):
    return {'jsonrpc': '2.0', 'id': rid, 'method': 'subscriptions/listen', 'params': {'notifications': notifications}}


def _answering_post(posted=None):
    def post(_url, frame, **_kwargs):
        if posted is not None:
            posted.append(frame['method'])
        return answer(frame, DISCOVER_RESULT if frame['method'] == 'server/discover' else None)

    return post


def _nudges(host):
    return [frame for frame in host.replies if frame.get('method') == 'notifications/tools/list_changed']


def _acknowledgment(host, rid):
    def found():
        return next((frame for frame in host.replies
                     if frame.get('method') == 'notifications/subscriptions/acknowledged'
                     and frame['params']['_meta'][_SUBSCRIPTION] == rid), None)

    host.wait(lambda: found() is not None)
    return found()


def _swappable(relay, monkeypatch):
    stub_reachable_daemon(relay, monkeypatch)
    generation = ['first']
    monkeypatch.setattr(relay, '_daemon_generation_from_pidfile', lambda _url: generation[0])
    return generation


def test_discovery_offers_the_tool_refresh_the_relay_delivers():
    relay = load_relay()
    discovered = {'capabilities': {'tools': {'extra': 1}, 'resources': {}}, 'instructions': 'text', 'ttlMs': 5}

    def post(_url, frame, **_kwargs):
        return answer(frame, discovered)

    with pump(relay, post) as host:
        host.send(request(1, 'server/discover'))
        result = host.reply(1)['result']

    assert result == {**discovered, 'capabilities': {'tools': {'extra': 1, 'listChanged': True}, 'resources': {}}}
    assert discovered['capabilities']['tools'] == {'extra': 1}


def test_a_listen_is_answered_here_and_never_reaches_the_daemon():
    relay = load_relay()
    posted = []

    with pump(relay, _answering_post(posted)) as host:
        host.send(listen('stream', toolsListChanged=True))
        acknowledged = _acknowledgment(host, 'stream')
        host.send(request(1, 'tools/list'))
        host.reply(1)

    assert acknowledged['params']['notifications'] == {'toolsListChanged': True}
    assert 'subscriptions/listen' not in posted
    assert not any(frame.get('id') == 'stream' for frame in host.replies)  # Held open, never answered.


def test_a_listen_is_answered_while_the_daemon_is_away(monkeypatch):
    relay = load_relay()
    monkeypatch.setattr(relay, 'native_lifecycle_disabled', lambda: True)

    with pump(relay, _answering_post()) as host:
        host.send(listen('stream', toolsListChanged=True))
        assert _acknowledgment(host, 'stream')['params']['notifications'] == {'toolsListChanged': True}


def test_a_listen_for_changes_nothing_emits_acknowledges_none_of_them(monkeypatch):
    relay = load_relay()
    generation = _swappable(relay, monkeypatch)

    with pump(relay, _answering_post()) as host:
        host.send(listen('stream', resourcesListChanged=True, resourceSubscriptions=['daecore://capabilities']))
        assert _acknowledgment(host, 'stream')['params']['notifications'] == {}
        host.send(request(1, 'tools/list'))
        host.reply(1)
        generation[0] = 'second'
        host.send(request(2, 'tools/list'))
        host.reply(2)

    assert _nudges(host) == []


def test_a_daemon_swap_reaches_each_stream_tagged_with_its_request(monkeypatch):
    relay = load_relay()
    generation = _swappable(relay, monkeypatch)

    with pump(relay, _answering_post()) as host:
        host.send(listen('one', toolsListChanged=True))
        host.send(listen(2, toolsListChanged=True))
        _acknowledgment(host, 'one')
        _acknowledgment(host, 2)
        host.send(request(3, 'tools/list'))
        host.reply(3)
        assert _nudges(host) == []
        generation[0] = 'second'
        host.send(request(4, 'tools/list'))
        host.reply(4)

    assert sorted(str(frame['params']['_meta'][_SUBSCRIPTION]) for frame in _nudges(host)) == ['2', 'one']


def test_a_modern_host_with_no_stream_hears_nothing_it_did_not_ask_for(monkeypatch):
    relay = load_relay()
    generation = _swappable(relay, monkeypatch)

    with pump(relay, _answering_post()) as host:
        host.send(request(1, 'tools/list'))
        host.reply(1)
        generation[0] = 'second'
        host.send(request(2, 'tools/list'))
        host.reply(2)

    assert _nudges(host) == []


def test_a_host_that_shook_hands_keeps_the_direct_nudge(monkeypatch):
    relay = load_relay()
    generation = _swappable(relay, monkeypatch)

    with pump(relay, _answering_post()) as host:
        host.send(request(0, 'initialize'))
        host.reply(0)
        host.send(request(1, 'tools/list'))
        host.reply(1)
        generation[0] = 'second'
        host.send(request(2, 'tools/list'))
        host.reply(2)

    assert _nudges(host) == [{'jsonrpc': '2.0', 'method': 'notifications/tools/list_changed'}]


def test_cancelling_a_listen_ends_its_stream_and_frees_its_id(monkeypatch):
    relay = load_relay()
    generation = _swappable(relay, monkeypatch)

    with pump(relay, _answering_post()) as host:
        host.send(listen('stream', toolsListChanged=True))
        _acknowledgment(host, 'stream')
        host.send(request('stream', 'tools/list'))  # An open stream keeps its id from being reused.
        host.send(request(1, 'tools/list'))
        host.reply(1)
        assert not any(frame.get('id') == 'stream' for frame in host.replies)
        host.send(cancelled('stream'))
        host.wait(lambda: cancelled('stream') in host.consumed)
        generation[0] = 'second'
        host.send(request(2, 'tools/list'))
        host.reply(2)
        assert _nudges(host) == []
        host.send(request('stream', 'tools/list'))
        assert 'result' in host.reply('stream')


def test_a_held_stream_uses_no_sender_slot():
    relay = load_relay()
    entered = [threading.Event() for _ in range(9)]
    release = threading.Event()

    def post(_url, frame, **_kwargs):
        if frame['method'] == 'server/discover':
            return answer(frame, DISCOVER_RESULT)
        entered[frame['id']].set()
        assert release.wait(5)
        return answer(frame)

    with pump(relay, post) as host:
        try:
            host.send(listen('stream', toolsListChanged=True))
            _acknowledgment(host, 'stream')
            for rid in range(1, 9):
                host.send(request(rid))
            assert all(event.wait(3) for event in entered[1:])
        finally:
            release.set()


_DRIVER = r"""
import importlib.util, sys
spec = importlib.util.spec_from_file_location('relay_under_test', sys.argv[1])
relay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(relay)
reads_after_call = [None]

def generation(_url):
    # The relay reads the pidfile once as the call's answer arrives; the swap follows it.
    if reads_after_call[0] is None:
        return 'first'
    reads_after_call[0] += 1
    return 'first' if reads_after_call[0] == 1 else 'second'

relay._daemon_generation_from_pidfile = generation
relay.native_lifecycle_disabled = lambda: False
relay._update_in_progress = lambda: False
info = {'io.modelcontextprotocol/serverInfo': {'name': 'daecore', 'version': '9'}}

def post(_url, frame, **_kwargs):
    method = frame['method']
    if method == 'server/discover':
        result = {'resultType': 'complete', 'supportedVersions': ['2026-07-28'], 'capabilities': {'tools': {}},
                  'ttlMs': 0, 'cacheScope': 'private', '_meta': info}
    elif method == 'tools/list':
        tool = {'name': 'recall', 'inputSchema': {'type': 'object'}}
        result = {'resultType': 'complete', 'tools': [tool], 'ttlMs': 0, 'cacheScope': 'private', '_meta': info}
    else:
        reads_after_call[0] = 0
        result = {'resultType': 'complete', 'content': [{'type': 'text', 'text': 'served'}], '_meta': info}
    return [{'jsonrpc': '2.0', 'id': frame['id'], 'result': result}]

relay.post_jsonrpc = post
relay.run_relay(url='https://127.0.0.1:1/mcp', host='127.0.0.1', port=1, timeout=10.0)
"""

_MODERN_CLIENT = r"""
import os, sys
import anyio
from mcp import Client, StdioServerParameters

async def main():
    server = StdioServerParameters(command=sys.executable, args=['-c', os.environ['RELAY_DRIVER'], sys.argv[1]],
                                   env=dict(os.environ))
    async with Client(server) as client:
        assert client.session.protocol_version == '2026-07-28', client.session.protocol_version
        assert client.session.server_capabilities.tools.list_changed is True
        assert [tool.name for tool in (await client.list_tools()).tools] == ['recall']
        async with client.listen(tools_list_changed=True) as subscription:
            assert subscription.honored.tools_list_changed is True
            await client.call_tool('recall', {})
            assert [tool.name for tool in (await client.list_tools()).tools] == ['recall']
            with anyio.fail_after(10):
                event = await subscription.__anext__()
            print('heard', type(event).__name__)
    print('modern-client-ok')

anyio.run(main)
"""


def test_a_real_modern_client_hears_a_swap_over_real_pipes():
    """The MCP SDK's own client negotiates, listens and is told, through the generated relay."""
    env = {**os.environ, 'RELAY_DRIVER': _DRIVER}
    env.pop('PYTHONPATH', None)
    done = subprocess.run([sys.executable, '-c', _MODERN_CLIENT, str(RELAY_FILE)],
                          capture_output=True, text=True, timeout=60, env=env)

    assert done.returncode == 0, (done.stdout, done.stderr[-3000:])
    assert 'modern-client-ok' in done.stdout
