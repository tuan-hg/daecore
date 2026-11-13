"""Pidfile publication proves the listener belongs to the serving process."""
from __future__ import annotations

import http.client
import json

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
