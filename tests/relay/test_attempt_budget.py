"""Recovery keeps dispatch proof and the original caller's execution allowance."""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

from tests.relay._concurrency import answer, pump, request
from tests.relay._support import DISCOVER_RESULT, load_relay, stub_reachable_daemon


def test_recovery_probes_nothing_after_a_host_write_outlasts_the_request(monkeypatch):
    """Leaving ``refresh``'s lock runs the tool announcement, which can block on the host."""
    relay = load_relay()
    stub_reachable_daemon(relay, monkeypatch)
    now = [100.0]
    probes = []
    monkeypatch.setattr(relay, 'time', SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(relay, 'tcp_alive', lambda *_a, **_k: probes.append('tcp') or True)

    class BlockedHost:
        def write(self, _text):
            now[0] += 10.0

        def flush(self):
            pass

    endpoint = relay.RelayEndpoint('http://x/mcp', '127.0.0.1', 1, 60.0, True)
    state = relay._RelayState(out=BlockedHost(), timeout=5.0, endpoint=endpoint)
    state.tool_subscriptions.add('listening')
    frame = request(1, 'ping')
    attempt = state.observe_downstream(frame)
    checked = attempt.remaining

    def worker_asks_while_refresh_holds_the_lock():
        left = checked()
        state._announcement.set()
        return left

    attempt.remaining = worker_asks_while_refresh_holds_the_lock

    relay._recover_unreachable_daemon(frame, state)

    assert probes == []


def test_peer_observing_replacement_does_not_settle_a_proved_unsent_call(monkeypatch):
    relay = load_relay()
    stub_reachable_daemon(relay, monkeypatch)
    generation = ['old']
    monkeypatch.setattr(relay, '_daemon_generation_from_pidfile', lambda _url: generation[0])
    monkeypatch.setattr(relay, '_secret_credential', lambda *_a, **_k: 'secret')
    entered, release = threading.Event(), threading.Event()
    posted = []
    held_thread = []

    def ticket(*_a, **_kw):
        if held_thread and threading.get_ident() == held_thread[0] and not entered.is_set():
            entered.set()
            assert release.wait(5)
        return 'ticket', None

    def send(_url, frame, **kwargs):
        if prepare := kwargs.get('prepare_body'):
            prepare()
        if frame['method'] == 'server/discover':
            return answer(frame, DISCOVER_RESULT)
        posted.append((frame['id'], generation[0]))
        return answer(frame)

    real_post = relay.post_jsonrpc

    def post(url, frame, **kwargs):
        if frame['id'] == 1 and not held_thread:
            held_thread.append(threading.get_ident())
        return real_post(url, frame, **kwargs)

    monkeypatch.setattr(relay, 'acquire_ticket_detail', ticket)
    monkeypatch.setattr(relay, '_post_jsonrpc_once', send)
    with pump(relay, post) as host:
        try:
            host.send(request(0, 'initialize'))
            assert 'result' in host.reply(0)
            host.send(request(1))
            assert entered.wait(3)
            generation[0] = 'new'
            host.send(request(2))
            assert 'result' in host.reply(2)
            assert not any(f.get('id') == 1 for f in host.replies)
            release.set()
            assert 'result' in host.reply(1)
        finally:
            release.set()
    assert sorted(posted) == [(1, 'new'), (2, 'new')]


@pytest.mark.parametrize('expire', [False, True])
def test_ticket_time_is_spent_before_the_tool_allowance_is_stamped(monkeypatch, expire):
    relay = load_relay()
    monkeypatch.setattr(relay, '_secret_credential', lambda *_a, **_k: 'secret')
    now = [time.monotonic()]
    original = now[0]
    # Replace this isolated bundle's clock, not the process-wide time module.
    from types import SimpleNamespace
    monkeypatch.setattr(relay, 'time', SimpleNamespace(monotonic=lambda: now[0]))
    sent = []

    def ticket(*_a, **_kw):
        now[0] += 3 if expire else 1
        return 'ticket', None

    monkeypatch.setattr(relay, 'acquire_ticket_detail', ticket)
    def send(_url, payload, *, prepare_body, **_kwargs):
        prepare_body()
        sent.append(payload.copy())
        return []

    monkeypatch.setattr(relay, '_post_jsonrpc_once', send)
    frame = request(1)
    if expire:
        with pytest.raises(relay._DaemonUnreachable) as caught:
            relay.post_jsonrpc('https://localhost:7424/mcp', frame, timeout=15,
                               execution_deadline=original + 2)
        assert caught.value.never_sent
        assert sent == []
    else:
        relay.post_jsonrpc('https://localhost:7424/mcp', frame, timeout=15,
                           execution_deadline=original + 2)
        assert sent[0]['params']['_meta']['daecore/toolTimeoutSec'] == pytest.approx(1)


def test_sender_capacity_wait_spends_the_allowance_sent_to_the_daemon(monkeypatch):
    from types import SimpleNamespace

    relay = load_relay()
    monkeypatch.setattr(relay, '_secret_credential', lambda *_a, **_k: None)
    offset = [0.]
    monkeypatch.setattr(relay, 'time', SimpleNamespace(monotonic=lambda: time.monotonic() + offset[0]))
    all_entered, queued, release = threading.Event(), threading.Event(), threading.Event()
    posted, lock = {}, threading.Lock()
    real_semaphore = threading.BoundedSemaphore

    class ObservedCapacity:
        def __init__(self, value):
            self.semaphore, self.acquisitions = real_semaphore(value), 0

        def acquire(self, **kwargs):
            self.acquisitions += 1
            if self.acquisitions == 9:
                queued.set()
            return self.semaphore.acquire(**kwargs)

        def release(self):
            self.semaphore.release()

    monkeypatch.setattr(relay.threading, 'BoundedSemaphore', ObservedCapacity)

    def send(_url, frame, **kwargs):
        if frame['method'] == 'server/discover':
            return answer(frame, DISCOVER_RESULT)
        kwargs['prepare_body']()
        with lock:
            posted[frame['id']] = frame['params']['_meta']['daecore/toolTimeoutSec']
            if len(posted) == 8:
                all_entered.set()
        assert release.wait(5)
        return answer(frame)

    monkeypatch.setattr(relay, '_post_jsonrpc_once', send)
    with pump(relay, relay.post_jsonrpc, timeout=45) as host:
        try:
            for rid in range(1, 9):
                host.send(request(rid))
            assert all_entered.wait(3)
            host.send(request(9))
            assert queued.wait(3)
            offset[0] = 20.
            release.set()
            assert 'result' in host.reply(9)
        finally:
            release.set()
    assert 0 < posted[9] <= 10.
    assert all(20 < posted[rid] <= 30 for rid in range(1, 9))
