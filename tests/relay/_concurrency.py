"""Scripted host boundary shared by relay concurrency regressions."""
from __future__ import annotations

import io
import json
import queue
import threading
from contextlib import contextmanager


def request(rid, method='tools/call'):
    return {'jsonrpc': '2.0', 'id': rid, 'method': method, 'params': {'name': 'health'}}


def cancelled(rid):
    return {'jsonrpc': '2.0', 'method': 'notifications/cancelled', 'params': {'requestId': rid}}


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
            assert self.changed.wait_for(predicate, timeout=30), self.replies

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
        thread.join(40)
        assert not thread.is_alive(), 'EOF did not drain the admitted calls'
        assert not errors


def answer(frame, result=None):
    return [{'jsonrpc': '2.0', 'id': frame['id'], 'result': result or {'ok': frame['id']}}]
