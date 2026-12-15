"""The startup helper's listener identity and credential diagnostics."""
from __future__ import annotations

import io
import json
import time
import urllib.error
import urllib.request
from types import SimpleNamespace

import pytest

from tests.relay._attachment_support import (
    TOKEN,
    current_pidfile_document,
    write_pidfile,
)
from tests.relay._support import LOOPBACK, load_relay

_URL = f"http://{LOOPBACK}:7424/mcp"
_FRAME = {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {}}


@pytest.fixture
def relay(monkeypatch, tmp_path):
    module = load_relay("daecore_relay_transport_auth")
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    # Secret resolution binds the pidfile PID to the listener's health.
    monkeypatch.setattr(
        module, "read_daemon_health",
        lambda *_a, **_k: {"pid": 4321, "version": "0.0.0-test", "drain": {}},
    )
    return module


class _Ok(io.BytesIO):
    status = 200
    headers = {"Content-Type": "application/json"}

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


def _ok_frame(frame_id):
    return _Ok(json.dumps({"jsonrpc": "2.0", "id": frame_id, "result": {}}).encode())


def _http_error(url, code, body: dict) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        url, code, "refused", {"Content-Type": "application/json"},
        io.BytesIO(json.dumps(body).encode()),
    )


class _FakeDaemon:
    """Scriptable listener: answers challenges for ``secret`` and records frames.

    ``on_frame`` decides each ``/mcp`` POST given the presented ticket.
    """

    def __init__(self, relay, *, secret: str | None = TOKEN, challenge_status: int = 200):
        self.relay = relay
        self.secret = secret
        self.challenge_status = challenge_status
        self.challenges: list[str] = []
        self.frames: list[str | None] = []
        self.content_bytes = 0
        self.on_frame = lambda ticket: _ok_frame(5)

    def __call__(self, request: urllib.request.Request, timeout=None, *, certificate=None, cancellation=None, before_send=None, on_connect=None):
        if before_send is not None:
            request.data = before_send()
        if request.selector.endswith(self.relay.ATTACH_ROUTE_CHALLENGE):
            client_nonce = json.loads(request.data.decode())["nonce"]
            self.challenges.append(client_nonce)
            if self.challenge_status != 200:
                raise _http_error(request.full_url, self.challenge_status, {"error": "no"})
            answer = self.relay.challenge_answer(self.secret or "squatter", client_nonce, 0)
            return _Ok(json.dumps({"nonce": answer}).encode())
        self.frames.append(request.get_header("Authorization"))
        self.content_bytes += len(request.data or b"")
        return self.on_frame(request.get_header("Authorization"))

    def ticket_of(self, authorization: str | None):
        return None if authorization is None else self.relay.parse_ticket(authorization.split(" ", 1)[1])


def test_a_draining_pidfile_still_grants_no_lease_credentials(relay, monkeypatch, tmp_path):
    write_pidfile(tmp_path, current_pidfile_document(state=relay.PIDFILE_STATE_DRAINING))

    assert relay.attachment_credentials(LOOPBACK, 7424) is None
    assert relay.daemon_secret_for(LOOPBACK, 7424) == TOKEN


def test_a_busy_daemon_proves_its_secret_within_a_destructive_budget(relay, monkeypatch, tmp_path):
    """One late health answer leaves a daemon unproven; a stopping caller's budget waits it out."""
    write_pidfile(tmp_path, current_pidfile_document())
    answers = iter([None, None, {"pid": 4321, "version": "0.0.0-test", "drain": {}}])
    monkeypatch.setattr(relay, "read_daemon_health", lambda *_a, **_k: next(answers))
    monkeypatch.setattr(relay, "tcp_alive", lambda *_a, **_k: True)
    monkeypatch.setattr(relay, "time", SimpleNamespace(monotonic=time.monotonic, sleep=lambda _s: None))

    assert relay.daemon_secret_for(LOOPBACK, 7424) is None
    assert relay.daemon_secret_for(LOOPBACK, 7424, timeout=5.0) == TOKEN


def test_acquire_ticket_detail_names_why_a_listener_is_unproven(relay, monkeypatch):
    daemon = _FakeDaemon(relay, challenge_status=404)
    monkeypatch.setattr(relay, "urlopen", daemon)
    assert relay.acquire_ticket_detail(LOOPBACK, 7424, TOKEN) == (None, relay.TICKET_NO_ROUTE)

    monkeypatch.setattr(relay, "urlopen", _FakeDaemon(relay, secret="squatter"))
    assert relay.acquire_ticket_detail(LOOPBACK, 7424, TOKEN) == (None, relay.TICKET_UNPROVEN)

    def refused(*_a, **_k):
        raise urllib.error.URLError(ConnectionRefusedError())

    monkeypatch.setattr(relay, "urlopen", refused)
    assert relay.acquire_ticket_detail(LOOPBACK, 7424, TOKEN) == (None, relay.TICKET_UNREACHABLE)

    monkeypatch.setattr(relay, "urlopen", lambda *_a, **_k: _Ok(b"not json"))
    assert relay.acquire_ticket_detail(LOOPBACK, 7424, TOKEN) == (None, relay.TICKET_MALFORMED)

    monkeypatch.setattr(relay, "urlopen", _FakeDaemon(relay))
    ticket, reason = relay.acquire_ticket_detail(LOOPBACK, 7424, TOKEN)
    assert reason == relay.TICKET_OK and relay.parse_ticket(ticket) is not None
