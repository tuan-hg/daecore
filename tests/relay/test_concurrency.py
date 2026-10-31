"""Concurrent host traffic, generation ownership, and independent settlement."""
from __future__ import annotations

import io
import json
import queue
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler
from types import SimpleNamespace

import pytest

from tests.relay._attachment_support import TicketVerifier, current_pidfile_document, write_pidfile
from tests.relay._support import DISCOVER_RESULT, load_relay, run_http_server, stub_reachable_daemon


def request(rid, method='tools/call'):
    return {'jsonrpc': '2.0', 'id': rid, 'method': method, 'params': {'name': 'health'}}


class Host:
    def __init__(self):
        self.input = queue.Queue()
        self.output = io.StringIO()
        self.changed = threading.Condition()
        self.replies = []
        self.consumed = []

    def send(self, frame):
        self.input.put(frame)

    def __iter__(self):
        while (frame := self.input.get()) is not None:
            with self.changed:
                self.consumed.append(frame)
                self.changed.notify_all()
            yield json.dumps(frame) + '\n'

    def write(self, value):
        with self.changed:
            self.output.write(value)
            self.replies.append(json.loads(value))
            self.changed.notify_all()

    def flush(self):
        pass

    def wait(self, predicate):
        with self.changed:
            assert self.changed.wait_for(predicate, timeout=5), self.replies

    def reply(self, rid):
        self.wait(lambda: any(f.get('id') == rid for f in self.replies))
        return next(f for f in self.replies if f.get('id') == rid)


@contextmanager
def pump(relay, post, *, timeout=5, observer=None, url='http://x/mcp', port=1):
    host = Host()
    errors = []
    relay.post_jsonrpc = post

    def run():
        try:
            relay.run_relay(host, host, url=url, host='127.0.0.1', port=port,
                            timeout=timeout, observer=observer)
        except BaseException as exc:  # noqa: BLE001 - propagate thread failures to the test
            errors.append(exc)

    thread = threading.Thread(target=run)
    thread.start()
    try:
        yield host
    finally:
        host.input.put(None)
        thread.join(7)
        assert not thread.is_alive(), 'EOF did not drain the admitted calls'
        assert not errors


def answer(frame, result=None):
    return [{'jsonrpc': '2.0', 'id': frame['id'], 'result': result or {'ok': frame['id']}}]


def test_eight_posts_overlap_ninth_waits_and_replies_correlate(monkeypatch):
    relay = load_relay()
    entered = [threading.Event() for _ in range(10)]
    release = [threading.Event() for _ in range(10)]
    posted = []

    def post(_url, frame, **_kwargs):
        if frame['method'] == 'server/discover':
            return answer(frame, DISCOVER_RESULT)
        rid = frame['id']
        posted.append(rid)
        entered[rid].set()
        assert release[rid].wait(5)
        # A response for another POST must not settle that host request.
        return answer(request(99), {'wrong': True}) + answer(frame)

    with pump(relay, post) as host:
        try:
            host.send(request(0, 'initialize'))
            assert 'result' in host.reply(0)
            for rid in range(1, 9):
                host.send(request(rid))
            assert all(event.wait(3) for event in entered[1:9])
            host.send(request(9))
            host.wait(lambda: any(f['id'] == 9 for f in host.consumed))
            assert not entered[9].wait(0.05)
            release[8].set()
            assert host.reply(8)['result'] == {'ok': 8}
            assert entered[9].wait(3)
            for rid in (9, 7, 6, 5, 4, 3, 2, 1):
                release[rid].set()
                assert host.reply(rid)['result'] == {'ok': rid}
        finally:
            for event in release:
                event.set()
    assert sorted(posted) == list(range(1, 10))
    assert [f['id'] for f in host.replies] == [0, 8, 9, 7, 6, 5, 4, 3, 2, 1]


def test_initialize_is_a_barrier_and_cancellation_is_read_without_stopping_work():
    relay = load_relay()
    discovering = threading.Event()
    discovered = threading.Event()
    called = threading.Event()
    release = threading.Event()

    def post(_url, frame, **_kwargs):
        if frame['method'] == 'server/discover':
            discovering.set()
            assert discovered.wait(5)
            return answer(frame, DISCOVER_RESULT)
        called.set()
        assert release.wait(5)
        return answer(frame)

    with pump(relay, post) as host:
        try:
            host.send(request(0, 'initialize'))
            host.send(request(1))
            assert discovering.wait(3)
            assert not called.is_set()
            assert host.replies == []
            discovered.set()
            assert called.wait(3)
            assert host.replies[0]['id'] == 0
            cancel = {'jsonrpc': '2.0', 'method': 'notifications/cancelled',
                      'params': {'requestId': 1}}
            host.send(cancel)
            host.wait(lambda: cancel in host.consumed)
            assert len(host.replies) == 1
            release.set()
            assert 'result' in host.reply(1)
        finally:
            discovered.set()
            release.set()


def test_same_generation_failure_preserves_peer_and_old_success_does_not_close_outage(monkeypatch):
    relay = load_relay()
    stub_reachable_daemon(relay, monkeypatch)
    relay._daemon_generation_from_pidfile = lambda _url: 'same-daemon'
    entered = threading.Event()
    release = threading.Event()
    events = []

    def post(_url, frame, **_kwargs):
        if frame['method'] == 'server/discover':
            return answer(frame, DISCOVER_RESULT)
        if frame['id'] == 1:
            entered.set()
            assert release.wait(5)
        if frame['id'] == 2:
            raise relay._DaemonUnreachable('read timeout')
        return answer(frame)

    with pump(relay, post, observer=lambda event, **_kw: events.append(event)) as host:
        try:
            host.send(request(0, 'initialize'))
            host.reply(0)
            host.send(request(1))
            assert entered.wait(3)
            host.send(request(2))
            assert 'error' in host.reply(2)
            assert not any(f.get('id') == 1 for f in host.replies)
            release.set()
            assert 'result' in host.reply(1)
            assert events == ['outage']
            host.send(request(3))
            assert 'result' in host.reply(3)
        finally:
            release.set()
    assert events == ['outage', 'recovered']


def test_generation_change_fails_ambiguous_tool_and_replays_only_protocol_read(monkeypatch):
    relay = load_relay()
    stub_reachable_daemon(relay, monkeypatch)
    generation = ['old']
    relay._daemon_generation_from_pidfile = lambda _url: generation[0]
    entered = [threading.Event(), threading.Event()]
    release = threading.Event()
    posted = []

    def post(_url, frame, *, generation=None, **_kwargs):
        if frame['method'] == 'server/discover':
            return answer(frame, DISCOVER_RESULT)
        posted.append((frame['id'], generation))
        if generation == 'old':
            entered[frame['id'] - 1].set()
            assert release.wait(5)
        return answer(frame, {'generation': generation})

    with pump(relay, post) as host:
        try:
            host.send(request(0, 'initialize'))
            host.reply(0)
            host.send(request(1))
            host.send(request(2, 'tools/list'))
            assert all(e.wait(3) for e in entered)
            generation[0] = 'new'
            host.send(request(3))
            assert 'error' in host.reply(1)
            assert host.reply(3)['result'] == {'generation': 'new'}
            # Reuse the failed call's id while its previous sender is still running.
            host.send(request(1))
            host.wait(lambda: len([f for f in host.replies if f.get('id') == 1]) == 2)
            release.set()
            assert host.reply(2)['result'] == {'generation': 'new'}
        finally:
            release.set()
    assert sorted(posted) == [(1, 'new'), (1, 'old'), (2, 'new'), (2, 'old'), (3, 'new')]
    assert len([f for f in host.replies if f.get('id') == 1]) == 2


def test_duplicate_active_id_does_not_dispatch_a_second_tool():
    relay = load_relay()
    entered = threading.Event()
    release = threading.Event()
    posted = []

    def post(_url, frame, **_kwargs):
        if frame['method'] == 'server/discover':
            return answer(frame, DISCOVER_RESULT)
        posted.append(frame['id'])
        entered.set()
        assert release.wait(5)
        return answer(frame)

    with pump(relay, post) as host:
        try:
            host.send(request(1))
            assert entered.wait(3)
            host.send(request(1))
            host.send(request(2, 'ping'))
            host.reply(2)  # The duplicate was consumed before this local reply.
            release.set()
            assert 'result' in host.reply(1)
        finally:
            release.set()
    assert posted == [1]


@pytest.mark.parametrize('failure', ['refused', 'timeout'])
def test_tool_replay_requires_proven_non_execution(monkeypatch, failure):
    relay = load_relay()
    stub_reachable_daemon(relay, monkeypatch)
    relay._daemon_generation_from_pidfile = lambda _url: 'same'
    posted = []

    def post(_url, frame, **_kwargs):
        if frame['method'] == 'server/discover':
            return answer(frame, DISCOVER_RESULT)
        posted.append(frame['id'])
        if len(posted) == 1:
            raise relay._DaemonUnreachable(failure, never_sent=failure == 'refused')
        return answer(frame)

    with pump(relay, post) as host:
        host.send(request(1))
        reply = host.reply(1)
    assert posted == ([1, 1] if failure == 'refused' else [1])
    assert ('result' in reply) == (failure == 'refused')


def test_expiring_discovery_leader_does_not_expire_its_later_peer():
    relay = load_relay()
    now = [0.0]
    relay.time = SimpleNamespace(monotonic=lambda: now[0])
    discovering = threading.Event()
    joined = threading.Event()
    release = threading.Event()
    posted = []

    class ObservedFuture(relay.Future):
        def result(self, timeout=None):
            joined.set()
            return super().result(timeout=timeout)

    relay.Future = ObservedFuture

    def post(_url, frame, **kwargs):
        if frame['method'] == 'server/discover':
            discovering.set()
            assert release.wait(5)
            return answer(frame, DISCOVER_RESULT)
        posted.append((frame['id'], kwargs['timeout']))
        return answer(frame)

    with pump(relay, post, timeout=2) as host:
        try:
            host.send(request(1))
            assert discovering.wait(3)
            now[0] = 1
            host.send(request(2))
            assert joined.wait(3)
            now[0] = 2.5
            release.set()
            assert 'error' in host.reply(1)
            assert 'result' in host.reply(2)
            host.send(request(3))
            assert 'result' in host.reply(3)
        finally:
            release.set()
    assert posted == [(2, 0.5), (3, 2.0)]


def test_eight_calls_cross_real_pinned_http_with_independent_tickets(monkeypatch, tmp_path):
    relay = load_relay()
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    tickets = TicketVerifier('concurrent-secret')
    calls = []
    changed = threading.Condition()
    release = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def reply(self, status, payload):
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.reply(200, {'pid': 4321, 'version': '0.0.0-test', 'drain': {}})

        def do_POST(self):
            body = self.rfile.read(int(self.headers['Content-Length']))
            if self.path == relay.ATTACH_ROUTE_CHALLENGE:
                self.reply(*tickets.challenge(body))
                return
            if not tickets.accept(self.headers.get('Authorization')):
                self.reply(401, relay.unauthenticated_jsonrpc_error(None))
                return
            frame = json.loads(body)
            if frame['method'] == 'server/discover':
                self.reply(200, answer(frame, DISCOVER_RESULT)[0])
                return
            with changed:
                calls.append(frame['id'])
                changed.notify_all()
            assert release.wait(5)
            self.reply(200, answer(frame)[0])

    with run_http_server(Handler) as (address, port):
        write_pidfile(tmp_path, current_pidfile_document(port=port, attach_token='concurrent-secret'))
        with pump(relay, relay.post_jsonrpc, url=f'https://{address}:{port}/mcp', port=port) as host:
            try:
                host.send(request(0, 'initialize'))
                assert 'result' in host.reply(0)
                for rid in range(1, 9):
                    host.send(request(rid))
                with changed:
                    assert changed.wait_for(lambda: len(calls) == 8, timeout=4), calls
                release.set()
                assert all('result' in host.reply(rid) for rid in range(1, 9))
            finally:
                release.set()
    assert sorted(calls) == list(range(1, 9))
    assert tickets.accepted == 9  # One discover and eight independently authenticated calls.
    assert len(tickets.spent) == 9


def test_discovery_from_a_replaced_daemon_never_supplies_the_host_handshake(monkeypatch):
    relay = load_relay()
    stub_reachable_daemon(relay, monkeypatch)
    generation = ['old']
    relay._daemon_generation_from_pidfile = lambda _url: generation[0]
    probes = []

    def post(_url, frame, *, generation=None, **_kwargs):
        probes.append(generation)
        if generation == 'old':
            relay._daemon_generation_from_pidfile = lambda _url: 'new'
        return answer(frame, {'instructions': generation, 'capabilities': {'tools': {}}})

    with pump(relay, post) as host:
        host.send(request(0, 'initialize'))
        assert host.reply(0)['result']['instructions'] == 'new'
    assert probes == ['old', 'new']


def test_sender_allocation_failure_settles_only_that_request():
    relay = load_relay()
    original = relay.ThreadPoolExecutor
    posted = []

    class FailsOnce(original):
        def submit(self, fn, *args, **kwargs):
            if not hasattr(self, 'failed'):
                self.failed = True
                raise RuntimeError('cannot allocate a sender')
            return super().submit(fn, *args, **kwargs)

    relay.ThreadPoolExecutor = FailsOnce

    def post(_url, frame, **_kwargs):
        if frame['method'] == 'server/discover':
            return answer(frame, DISCOVER_RESULT)
        posted.append(frame['id'])
        return answer(frame)

    with pump(relay, post) as host:
        host.send(request(1))
        assert 'error' in host.reply(1)
        host.send(request(2))
        assert 'result' in host.reply(2)
    assert posted == [2]


@pytest.mark.parametrize('queued_method', ['tools/call', 'initialize'])
def test_waiting_for_capacity_spends_the_original_timeout(queued_method):
    relay = load_relay()
    entered = [threading.Event() for _ in range(8)]
    release = threading.Event()
    posted = []

    def post(_url, frame, **_kwargs):
        if frame['method'] == 'server/discover':
            return answer(frame, DISCOVER_RESULT)
        posted.append(frame['id'])
        entered[frame['id'] - 1].set()
        assert release.wait(5)
        return answer(frame)

    with pump(relay, post, timeout=0.25) as host:
        try:
            host.send(request(0, 'initialize'))
            host.reply(0)
            for rid in range(1, 9):
                host.send(request(rid))
            assert all(event.wait(3) for event in entered)
            host.send(request(9, queued_method))
            assert 'error' in host.reply(9)
            assert not release.is_set()
            assert sorted(posted) == list(range(1, 9))
        finally:
            release.set()
