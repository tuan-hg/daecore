"""Pidfile publication proves the listener belongs to the serving process."""
from __future__ import annotations

import http.client
import json
import threading
import time
from types import SimpleNamespace

import pytest

from daecore.daemon_process import start as daemon_start


class _Response:
    def __init__(self, payload: dict):
        self._payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self, _limit: int) -> bytes:
        return json.dumps(self._payload).encode('utf-8')


def test_listener_ownership_requires_matching_health_pid(monkeypatch):
    monkeypatch.setattr(
        'daecore.relay_support.identity.urlopen',
        lambda *_a, **_k: _Response({
            'version': 'test', 'pid': 42, 'drain': {'state': 'active'},
        }),
    )

    assert daemon_start._daemon_listener_owned('127.0.0.1', 7424, expected_pid=42, certificate='fixture certificate')
    assert not daemon_start._daemon_listener_owned('127.0.0.1', 7424, expected_pid=43, certificate='fixture certificate')


def test_listener_ownership_rejects_a_non_daecore_response(monkeypatch):
    monkeypatch.setattr(
        'daecore.relay_support.identity.urlopen',
        lambda *_a, **_k: _Response({'pid': 42}),
    )

    assert not daemon_start._daemon_listener_owned('127.0.0.1', 7424, expected_pid=42, certificate='fixture certificate')


def test_listener_ownership_rejects_malformed_json(monkeypatch):
    class _Malformed(_Response):
        def read(self, _limit: int) -> bytes:
            return b'{broken'

    monkeypatch.setattr('daecore.relay_support.identity.urlopen', lambda *_a, **_k: _Malformed({}))

    assert not daemon_start._daemon_listener_owned('127.0.0.1', 7424, expected_pid=42, certificate='fixture certificate')


def test_listener_ownership_retries_during_partial_http_startup(monkeypatch):
    def partial_response(*_args, **_kwargs):
        raise http.client.BadStatusLine('GET /health HTTP/1.1')

    monkeypatch.setattr('daecore.relay_support.identity.urlopen', partial_response)

    assert not daemon_start._daemon_listener_owned('127.0.0.1', 7424, expected_pid=42, certificate='fixture certificate')


@pytest.mark.parametrize(('window', 'published'), [('0.5', False), ('3', True)])
def test_publication_waits_as_long_as_a_spawner_does(monkeypatch, window, published):
    """A daemon slower to listen than a fixed cutoff, but inside the window its
    spawner waits, must still publish; one past that window publishes nothing."""
    monkeypatch.setenv('DAECORE_SPAWN_TIMEOUT', window)
    answers_at = time.monotonic() + 1.0
    monkeypatch.setattr(
        daemon_start, '_daemon_listener_owned', lambda *_a, **_k: time.monotonic() >= answers_at,
    )
    notes = []
    monkeypatch.setattr(daemon_start, 'daemon_note', lambda *args, **kwargs: notes.append((args, kwargs)))
    released = []
    startup = daemon_start.DaemonStartup(
        '127.0.0.1', 7424, None, SimpleNamespace(release=lambda: released.append(True)),
    )
    startup.startup_cancel = threading.Event()
    startup.certificate = 'fixture certificate'
    lifetimes = []
    monkeypatch.setattr(startup, '_publish_pidfile', lambda: True)
    monkeypatch.setattr(startup, '_start_lifetime', lambda value: lifetimes.append(value) and False)

    startup.publish()

    assert lifetimes == [published]
    assert released == [True]
    assert bool(notes) is not published
    if notes:
        assert notes[0][0][1] == f'127.0.0.1:7424 was not live within {float(window):g}s'
