"""The same host transcript must work against either command."""
from __future__ import annotations

import json
from pathlib import Path
from uuid import UUID

from daecore.server.tool_inventory import PUBLIC_MCP_TOOL_NAMES
from tests.relay.contract._peer import DISCOVERY, INFO, INSTRUCTIONS, MCP, VERSION, serving
from tests.relay.contract._process import WAIT, result


def test_legacy_handshake_and_attribution(relay):
    client = {'name': 'library', 'version': '3', 'title': 'Reader'}
    caps = {'roots': {'listChanged': True}}
    with serving(relay) as peer, relay.connect(url=peer.url, client='Devin') as host:
        host.raw(b'\nnot JSON\n[]\nnull\n{}\n{"method":"tools/list","id":true}\n')
        init = host.call('initialize', 0, clientInfo=client, capabilities=caps, protocolVersion='2025-06-18')
        assert init == result(0, {
            'protocolVersion': '2025-06-18', 'instructions': INSTRUCTIONS, 'serverInfo': INFO,
            'capabilities': {
                'tools': {'listChanged': True}, 'prompts': {'listChanged': False},
                'resources': {'listChanged': False, 'subscribe': False},
            },
        })
        host.send('notifications/initialized')
        host.raw(b'{"jsonrpc":"2.0","id":1,"result":{}}\n')
        assert host.call('ping', 1) == result(1, {})
        args = {'query': 'café ∑\nline two', 'workspace': 'other', 'limit': 12}
        meta = {'other': ['kept'], 'cwd': 'forged', 'daecore/episode': 'forged', 'progressToken': 7}
        assert host.call('tools/call', 'q', name='recall', arguments=args, _meta=meta) == result('q', {'echo': 'q'})
        assert host.call('resources/read', 2, uri='daecore://capabilities') == result(2, {'echo': 2})
        assert host.call('prompts/get', 3, name='help') == result(3, {'echo': 3})

        request, = peer.matching('tools/call')
        forwarded = request['params']['_meta']
        episode = forwarded['daecore/episode']
        assert UUID(episode).version == 4
        assert Path(forwarded['cwd']).resolve() == relay.workspace.resolve()
        assert request == {
            'jsonrpc': '2.0', 'id': 'q', 'method': 'tools/call',
            'params': {'name': 'recall', 'arguments': args, '_meta': {
                **meta, 'cwd': forwarded['cwd'], 'daecore/episode': episode,
                MCP + 'protocolVersion': VERSION, MCP + 'clientInfo': {**client, 'name': 'Devin'},
                MCP + 'clientCapabilities': caps,
                'daecore/toolTimeoutSec': forwarded['daecore/toolTimeoutSec'],
            }},
        }
        assert 0 < forwarded['daecore/toolTimeoutSec'] <= 30
        assert all(f['params']['_meta']['daecore/episode'] == episode for f in peer.current.frames)
        assert [f['method'] for f in peer.current.frames] == [
            'server/discover', 'tools/call', 'resources/read', 'prompts/get',
        ]


def test_modern_discovery_streams_and_client_fields(relay):
    with serving(relay) as peer, relay.connect(url=peer.url) as host:
        meta = {MCP + 'clientInfo': INFO, MCP + 'clientCapabilities': {'experimental': {'x': {}}}}
        actual = host.call('server/discover', 'discover', _meta=meta)
        assert actual == result('discover', {
            **DISCOVERY, 'capabilities': {**DISCOVERY['capabilities'], 'tools': {'listChanged': True}},
        })
        sent = peer.current.frames[-1]['params']['_meta']
        assert {key: sent[key] for key in meta} == meta
        for rid, requested, honored in [('t', True, {'toolsListChanged': True}), ('u', False, {})]:
            host.send('subscriptions/listen', rid, notifications={
                'toolsListChanged': requested, 'resourcesListChanged': True,
            })
            assert host.read() == {
                'jsonrpc': '2.0', 'method': 'notifications/subscriptions/acknowledged',
                'params': {'_meta': {MCP + 'subscriptionId': rid}, 'notifications': honored},
            }
        host.send('notifications/cancelled', requestId='t')
        assert host.call('ping', 't') == result('t', {})
        assert not peer.matching('subscriptions/listen')


def test_sse_preserves_progress_and_only_the_first_matching_reply(relay):
    progress = {'jsonrpc': '2.0', 'method': 'notifications/progress', 'params': {'progressToken': 9, 'progress': 1}}
    answer = result(7, {'content': [{'type': 'text', 'text': 'résumé'}], 'isError': False})

    def stream(handler, request):
        if request['method'] == 'tools/call':
            frames = [result('7', {}), progress, result(8, {}), answer, result(7, {'wrong': True})]
            data = ''.join(f'event: message\ndata: {json.dumps(frame)}\n\n' for frame in frames)
            return handler.reply(data.encode(), media='text/event-stream')
        return False

    with serving(relay) as peer, relay.connect(url=peer.url) as host:
        peer.respond = stream
        host.send('tools/call', 7, name='health', _meta={'progressToken': 9})
        assert host.read() == progress
        assert host.read() == answer
        assert host.call('ping', 8) == result(8, {})


def test_every_public_tool_and_resource_round_trips_opaque_payloads(relay):
    requests = [
        ('resources/list', {'cursor': 'next'}),
        ('resources/templates/list', {}),
        ('resources/read', {'uri': 'daecore://capabilities'}),
        ('prompts/list', {}),
        ('prompts/get', {'name': 'help', 'arguments': {'topic': 'citation'}}),
    ]
    for name in sorted(PUBLIC_MCP_TOOL_NAMES):
        requests.append(('tools/call', {
            'name': name, 'arguments': {'name': name, 'data': ['雪', 1, None, False, {'key': 'x' * 65536}]},
        }))

    def answer(rid):
        return result(rid, {
            'resultType': 'complete', 'content': [{'type': 'text', 'text': 'α' * 65536}],
            'isError': bool(rid % 2), '_meta': {'daecore/content-publication': f'publication-{rid}'},
        })

    def respond(handler, frame):
        if frame['method'] != 'server/discover':
            return handler.reply(answer(frame['id']))
        return False

    with serving(relay) as peer, relay.connect(url=peer.url) as host:
        peer.respond = respond
        for rid, (method, params) in enumerate(requests):
            assert host.call(method, rid, **params) == answer(rid)
        sent = [f for f in peer.current.frames if f['method'] != 'server/discover']
        assert len(sent) == len(requests)
        for rid, (method, params) in enumerate(requests):
            assert (sent[rid]['id'], sent[rid]['method']) == (rid, method)
            assert {k: v for k, v in sent[rid]['params'].items() if k != '_meta'} == params


def test_unsafe_names_never_reach_headers_or_execute(relay):
    with serving(relay) as peer, relay.connect(url=peer.url) as host:
        for i, (method, key) in enumerate([
            ('tools/call', 'name'), ('prompts/get', 'name'), ('resources/read', 'uri'),
        ]):
            for name in ['bad\r\nX-Test: true', 'emoji 🎚', 'bad\x00']:
                failed = host.call(method, i, **{key: name})
                assert failed['error']['code'] == -32602
                assert 'Mcp-Name' in failed['error']['message']
            assert not peer.matching(method)
        assert host.call('tools/list', 9) == result(9, {'echo': 9})


def test_two_clients_have_separate_scope_and_lifetime(relay):
    second = relay.workspace.parent / 'other'
    second.mkdir()
    with serving(relay, ttl=9) as peer:
        with relay.connect(url=peer.url) as a:
            assert peer.current.acquired.wait(WAIT)
            peer.current.acquired.clear()
            with relay.connect(url=peer.url, cwd=second) as b:
                assert peer.current.acquired.wait(WAIT)
                for h in [a, b]:
                    assert h.call('tools/list', 'same') == result('same', {'echo': 'same'})
                first, other = [f['params']['_meta'] for f in peer.matching('tools/list')]
                assert [Path(m['cwd']).resolve() for m in (first, other)] == [
                    relay.workspace.resolve(), second.resolve(),
                ]
                assert first['daecore/episode'] != other['daecore/episode']
                assert peer.current.count() == 2
            assert peer.current.count() == 1
            lease_a, lease_b = peer.current.leases
            assert peer.current.releases == [lease_b]
            peer.current.renewed.clear()
            assert peer.current.renewed.wait(WAIT)
            assert peer.current.renewals[-1] == lease_a
            assert a.call('tools/list', 1) == result(1, {'echo': 1})
        assert peer.current.count() == 0
        assert peer.current.releases == [lease_b, lease_a]
