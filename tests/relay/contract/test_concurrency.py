"""Coordinate real requests at the service, without racing a timer."""
from __future__ import annotations

from threading import Event, Lock

from tests.relay.contract._peer import MCP, serving
from tests.relay.contract._process import WAIT, result


def test_full_queue_drains_out_of_order_and_eof_waits_for_work(relay):
    entered = [Event() for _ in range(9)]
    finish = [Event() for _ in entered]
    lock = Lock()
    active = set()

    def hold(handler, frame):
        if frame['method'] != 'tools/call':
            return False
        rid = frame['id']
        with lock:
            assert rid not in active and len(active) < 8
            active.add(rid)
        entered[rid].set()
        assert finish[rid].wait(WAIT)
        with lock:
            active.remove(rid)
        return handler.reply(result(rid, {'finished': rid}))

    with serving(relay) as peer:
        peer.respond = hold
        with relay.connect(url=peer.url) as host:
            try:
                for rid in range(8):
                    host.send('tools/call', rid, name='recall')
                assert all(event.wait(WAIT) for event in entered[:8])
                host.send('tools/call', 8, name='recall')
                host.process.stdin.close()
                for rid in [7, 8, *reversed(range(7))]:
                    assert entered[rid].wait(WAIT)
                    finish[rid].set()
                    assert host.read() == result(rid, {'finished': rid})
            finally:
                for event in finish:
                    event.set()
        assert sorted(f['id'] for f in peer.matching('tools/call')) == list(range(9))


def test_active_duplicate_cancellation_and_id_reuse(relay):
    started = Event()
    disconnected = Event()

    def block(handler, frame):
        if frame['method'] != 'tools/call' or frame['params']['name'] != 'remember':
            return False
        started.set()
        try:
            assert handler.connection.recv(1) == b''
        except (ConnectionResetError, ConnectionAbortedError):
            pass
        handler.close_connection = True
        disconnected.set()
        return True

    with serving(relay) as peer:
        peer.respond = block
        with relay.connect(url=peer.url) as host:
            host.send('tools/call', 1, name='remember')
            assert started.wait(WAIT)
            host.send('tools/call', 1, name='duplicate')
            host.send('notifications/cancelled', requestId=True)
            assert host.call('tools/call', '1', name='health') == result('1', {'echo': '1'})
            assert not disconnected.is_set()
            host.send('notifications/cancelled', requestId=1)
            assert disconnected.wait(WAIT)
            assert host.call('tools/call', 1, name='recall') == result(1, {'echo': 1})
        assert [f['params']['name'] for f in peer.matching('tools/call')] == ['remember', 'health', 'recall']


def test_cancelled_read_cannot_settle_reused_id_with_stale_data(relay):
    pending, finish = Event(), Event()

    def hold(handler, frame):
        if frame['method'] != 'resources/list':
            return False
        pending.set()
        assert finish.wait(WAIT)
        return handler.reply(result('x', {'stale': True}))

    with serving(relay) as peer, relay.connect(url=peer.url) as host:
        peer.respond = hold
        try:
            host.send('resources/list', 'x')
            assert pending.wait(WAIT)
            host.send('notifications/cancelled', requestId='x')
            assert host.call('tools/list', 'x') == result('x', {'echo': 'x'})
        finally:
            finish.set()


def test_initialize_orders_frames_and_replaces_client_identity(relay):
    started, finish = Event(), Event()

    def block(handler, frame):
        if frame['method'] == 'tools/list':
            started.set()
            assert finish.wait(WAIT)
        return False

    with serving(relay) as peer, relay.connect(url=peer.url) as host:
        peer.respond = block
        try:
            host.send('tools/list', 1)
            assert started.wait(WAIT)
            host.send('initialize', 2, clientInfo={'name': 'new', 'version': '2'})
            host.send('tools/call', 3, name='health')
        finally:
            finish.set()
        assert host.read() == result(1, {'echo': 1})
        init = host.read()
        assert init['id'] == 2 and 'serverInfo' in init['result']
        assert host.read() == result(3, {'echo': 3})
        frame, = peer.matching('tools/call')
        assert frame['params']['_meta'][MCP + 'clientInfo'] == {'name': 'new', 'version': '2'}
