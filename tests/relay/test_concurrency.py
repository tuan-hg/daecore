"""Concurrent host traffic, generation ownership, and independent settlement."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler
from types import SimpleNamespace

import pytest

from tests.relay._attachment_support import TicketVerifier, current_pidfile_document, write_pidfile
from tests.relay._concurrency import answer, cancelled, pump, request
from tests.relay._support import DISCOVER_RESULT, load_relay, run_http_server, stub_reachable_daemon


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


def test_initialize_is_an_ordered_barrier():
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
            assert host.reply(3)['result'] == {'generation': 'new'}
            assert not any(f.get('id') == 1 for f in host.replies)
            # The old sender owns dispatch proof until its transport settles.
            # Its late success must fail back, never be replayed as a tool.
            release.set()
            assert 'error' in host.reply(1)
            host.send(request(1))
            host.wait(lambda: len([f for f in host.replies if f.get('id') == 1]) == 2)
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


def test_duplicate_of_an_active_id_waits_for_no_capacity():
    """At full capacity the reader drops it at once, rather than stall and then refuse a live request."""
    relay = load_relay()
    entered = [threading.Event() for _ in range(10)]
    release = threading.Event()

    def post(_url, frame, **_kwargs):
        if frame['method'] == 'server/discover':
            return answer(frame, DISCOVER_RESULT)
        entered[frame['id']].set()
        assert release.wait(5)
        return answer(frame)

    with pump(relay, post) as host:
        try:
            for rid in range(1, 9):
                host.send(request(rid))
            assert all(event.wait(3) for event in entered[1:9])
            host.send(request(1))
            host.send(request(9))
            host.wait(lambda: any(f['id'] == 9 for f in host.consumed))
            release.set()
            assert all('result' in host.reply(rid) for rid in range(1, 10))
        finally:
            release.set()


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


def _pinned_daemon(relay, tickets, on_call):
    """A daemon stand-in that proves its ticket, answers discovery and hands each call to ``on_call``."""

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
            on_call(self, frame)

    return Handler


def test_eight_calls_cross_real_pinned_http_with_independent_tickets(monkeypatch, tmp_path):
    relay = load_relay()
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    tickets = TicketVerifier('concurrent-secret')
    calls = []
    changed = threading.Condition()
    release = threading.Event()

    def on_call(handler, frame):
        with changed:
            calls.append(frame['id'])
            changed.notify_all()
        assert release.wait(30)
        handler.reply(200, answer(frame)[0])

    with run_http_server(_pinned_daemon(relay, tickets, on_call)) as (address, port):
        write_pidfile(tmp_path, current_pidfile_document(port=port, attach_token='concurrent-secret'))
        with pump(relay, relay.post_jsonrpc, timeout=30, url=f'https://{address}:{port}/mcp', port=port) as host:
            try:
                host.send(request(0, 'initialize'))
                assert 'result' in host.reply(0)
                for rid in range(1, 9):
                    host.send(request(rid))
                with changed:
                    arrived = changed.wait_for(lambda: len(calls) == 8, timeout=30)
                # Name the stalled step: challenges answered, tickets accepted, relay replies.
                assert arrived, {'calls': calls, 'challenges': tickets.challenges,
                                 'accepted': tickets.accepted, 'replies': host.replies}
                release.set()
                assert all('result' in host.reply(rid) for rid in range(1, 9))
            finally:
                release.set()
    assert sorted(calls) == list(range(1, 9))
    assert tickets.accepted == 9  # One discover and eight independently authenticated calls.
    assert len(tickets.spent) == 9


def test_cancelling_a_call_closes_its_real_connection_and_answers_nothing(monkeypatch, tmp_path):
    """The daemon sees the connection end, the slot comes back, and no outage is reported."""
    relay = load_relay()
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    tickets = TicketVerifier('cancel-secret')
    entered, closed = threading.Event(), threading.Event()
    events = []

    def on_call(handler, frame):
        if frame['id'] != 1:
            handler.reply(200, answer(frame)[0])
            return
        entered.set()
        handler.connection.settimeout(20)
        try:
            handler.connection.recv(1)
        except TimeoutError:
            return
        except OSError:
            pass
        closed.set()
        handler.close_connection = True

    def observer(event, **_fields):
        events.append(event)

    with run_http_server(_pinned_daemon(relay, tickets, on_call)) as (address, port):
        write_pidfile(tmp_path, current_pidfile_document(port=port, attach_token='cancel-secret'))
        with pump(relay, relay.post_jsonrpc, timeout=30, url=f'https://{address}:{port}/mcp', port=port,
                  observer=observer) as host:
            host.send(request(0, 'initialize'))
            assert 'result' in host.reply(0)
            host.send(request(1))
            assert entered.wait(10)
            host.send(cancelled(1))
            assert closed.wait(10)
            host.send(request(2))
            assert 'result' in host.reply(2)
    assert [frame['id'] for frame in host.replies] == [0, 2]
    assert events == []


def test_a_call_cancelled_before_its_post_sends_no_content(monkeypatch, tmp_path):
    relay = load_relay()
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    tickets = TicketVerifier('cancel-secret')
    posted = []
    cancellation = relay.Cancellation()
    cancellation.request()

    with run_http_server(_pinned_daemon(relay, tickets, lambda _handler, frame: posted.append(frame))) as (address, port):
        write_pidfile(tmp_path, current_pidfile_document(port=port, attach_token='cancel-secret'))
        url = f'https://{address}:{port}/mcp'
        with pytest.raises(relay._DaemonUnreachable) as refused:
            relay.post_jsonrpc(url, request(1), timeout=10, cancellation=cancellation)
    assert not refused.value.never_sent  # A cancel never turns into permission to replay.
    assert posted == []


def test_a_cancel_closes_the_connection_before_it_can_wait_on_the_host():
    """Leaving the state lock can write to a host that has stopped reading."""
    relay = load_relay()
    frame = request(1)
    at_write = []

    class Host:
        def write(self, _text):
            at_write.append((attempt.cancellation.requested, state.live(attempt), state.attempt(frame)))

        def flush(self):
            pass

    endpoint = relay.RelayEndpoint('http://x/mcp', '127.0.0.1', 1, 60.0, True)
    state = relay._RelayState(out=Host(), timeout=5.0, endpoint=endpoint)
    state.initialize_request = {'id': 0}
    attempt = state.observe_downstream(frame)
    state._announcement.set()

    state.cancel(1)

    assert at_write == [(True, False, None)]
    assert 1 not in state.pending


def test_a_cancelled_attempt_reads_as_gone_before_its_id_is_freed():
    """The close comes first, and that cut must not look like an outage while the reader waits."""
    relay = load_relay()
    state = relay._RelayState(timeout=5.0)
    frame = request(1)
    attempt = state.observe_downstream(frame)

    attempt.cancellation.request()

    assert 1 in state.pending
    assert state.attempt(frame) is None
    assert not state.live(attempt)


def test_a_late_answer_to_a_cancelled_request_never_settles_its_reused_id():
    relay = load_relay()
    entered, release = threading.Event(), threading.Event()

    def post(_url, frame, **_kwargs):
        if frame['method'] == 'server/discover':
            return answer(frame, DISCOVER_RESULT)
        if frame['method'] == 'tools/list':
            entered.set()
            assert release.wait(5)
            return answer(frame, {'answer': 'late'})
        return answer(frame, {'answer': 'current'})

    with pump(relay, post) as host:
        try:
            host.send(request(1, 'tools/list'))
            assert entered.wait(3)
            host.send(cancelled(1))
            host.wait(lambda: cancelled(1) in host.consumed)
            host.send(request(1, 'resources/list'))
            assert host.reply(1)['result'] == {'answer': 'current'}
            release.set()
        finally:
            release.set()
    assert [frame['id'] for frame in host.replies] == [1]


@pytest.mark.parametrize('params', [
    {'requestId': 9}, {'requestId': ['listed']}, {'requestId': {'nested': 1}}, {'requestId': True}, {}, 'text', None,
])
def test_a_cancellation_naming_no_pending_request_changes_nothing(params):
    relay = load_relay()
    entered, release = threading.Event(), threading.Event()

    def post(_url, frame, **_kwargs):
        if frame['method'] == 'server/discover':
            return answer(frame, DISCOVER_RESULT)
        entered.set()
        assert release.wait(5)
        return answer(frame)

    with pump(relay, post) as host:
        try:
            host.send(request(1))
            assert entered.wait(3)
            host.send({'jsonrpc': '2.0', 'method': 'notifications/cancelled', 'params': params})
            host.send(request(2, 'ping'))
            assert 'result' in host.reply(2)  # The reader outlived the frame, whatever it named.
            release.set()
            assert 'result' in host.reply(1)
        finally:
            release.set()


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
