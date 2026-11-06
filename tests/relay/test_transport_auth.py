"""The relay proves the daemon before every frame and settles the typed 401.

No content leaves without a proved secret: the secret comes from one pidfile
snapshot bound to the listener's health PID, and each frame first challenges
the listener and is sent only when the server proof matches. A listener that
cannot be proved receives nothing and the frame is `_DaemonUnreachable` with
`never_sent` set. A respawned daemon mints a new secret, so an unproven
challenge re-reads the pidfile once. A typed 401 is the gate refusing before
dispatch, so the relay re-reads the pidfile, mints a fresh ticket, and resends
once; a second refusal reaches the host as the daemon's reconnect error.
"""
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


def _mac_secret_of(relay, daemon: _FakeDaemon, authorization: str, candidates) -> str | None:
    client_nonce, server_nonce, mac = daemon.ticket_of(authorization)
    for candidate in candidates:
        if mac == relay.client_ticket_mac(candidate, client_nonce, server_nonce):
            return candidate
    return None


@pytest.mark.parametrize('boundary', ['before_challenge', 'after_challenge', 'credential_refresh'])
def test_generation_binding_never_sends_content_to_a_successor(relay, monkeypatch, tmp_path, boundary):
    write_pidfile(tmp_path, current_pidfile_document())
    daemon = _FakeDaemon(relay)
    generation = ['old']
    monkeypatch.setattr(relay, '_daemon_generation_from_pidfile', lambda _url: generation[0])

    def transport(request, **kwargs):
        result = daemon(request, **kwargs)
        if boundary == 'after_challenge':
            generation[0] = 'new'
        return result

    def reject(_ticket):
        generation[0] = 'new'
        raise _http_error(_URL, 401, relay.unauthenticated_jsonrpc_error(5))

    monkeypatch.setattr(relay, 'urlopen', transport)
    if boundary == 'before_challenge':
        generation[0] = 'new'
    elif boundary == 'credential_refresh':
        daemon.on_frame = reject
    with pytest.raises(relay._DaemonUnreachable) as error:
        relay.post_jsonrpc(_URL, _FRAME, timeout=5, generation='old')
    assert error.value.never_sent
    assert len(daemon.frames) == (1 if boundary == 'credential_refresh' else 0)
    assert len(daemon.challenges) == (0 if boundary == 'before_challenge' else 1)


def test_every_frame_carries_a_fresh_ticket_bound_to_the_pidfile_secret(
    relay, monkeypatch, tmp_path,
):
    write_pidfile(tmp_path, current_pidfile_document())
    daemon = _FakeDaemon(relay)
    monkeypatch.setattr(relay, "urlopen", daemon)

    relay.post_jsonrpc(_URL, _FRAME, timeout=5.0)
    relay.post_jsonrpc(_URL, _FRAME, timeout=5.0)

    tickets = [daemon.ticket_of(seen) for seen in daemon.frames]
    assert len(daemon.challenges) == 2
    assert all(t is not None for t in tickets)
    assert tickets[0] != tickets[1]
    for (client_nonce, server_nonce, mac), sent_nonce in zip(
        tickets, daemon.challenges, strict=True,
    ):
        assert client_nonce == sent_nonce
        assert mac == relay.client_ticket_mac(TOKEN, client_nonce, server_nonce)
        assert TOKEN not in mac


class TestUnproven:
    def test_a_listener_with_the_wrong_secret_receives_zero_content_bytes(
        self, relay, monkeypatch, tmp_path,
    ):
        write_pidfile(tmp_path, current_pidfile_document())
        daemon = _FakeDaemon(relay, secret="squatter")
        monkeypatch.setattr(relay, "urlopen", daemon)

        with pytest.raises(relay._DaemonUnreachable) as refused:
            relay.post_jsonrpc(_URL, _FRAME, timeout=5.0)

        assert refused.value.never_sent is True
        assert "unproven" in str(refused.value)
        assert daemon.frames == [] and daemon.content_bytes == 0
        # One re-read of the pidfile yielded the same secret: no third try.
        assert len(daemon.challenges) == 1

    def test_a_listener_without_the_challenge_route_receives_nothing(
        self, relay, monkeypatch, tmp_path,
    ):
        write_pidfile(tmp_path, current_pidfile_document())
        daemon = _FakeDaemon(relay, challenge_status=404)
        monkeypatch.setattr(relay, "urlopen", daemon)

        with pytest.raises(relay._DaemonUnreachable) as refused:
            relay.post_jsonrpc(_URL, _FRAME, timeout=5.0)

        assert refused.value.never_sent is True
        assert daemon.frames == []

    def test_without_a_proved_pidfile_no_frame_is_sent_at_all(self, relay, monkeypatch):
        daemon = _FakeDaemon(relay)
        monkeypatch.setattr(relay, "urlopen", daemon)

        with pytest.raises(relay._DaemonUnreachable) as refused:
            relay.post_jsonrpc(_URL, _FRAME, timeout=5.0)

        assert refused.value.never_sent is True
        assert daemon.frames == [] and daemon.challenges == []

    def test_an_endpoint_the_pidfile_did_not_publish_gets_neither_secret_nor_content(
        self, relay, monkeypatch, tmp_path,
    ):
        write_pidfile(tmp_path, current_pidfile_document())
        daemon = _FakeDaemon(relay)
        monkeypatch.setattr(relay, "urlopen", daemon)

        with pytest.raises(relay._DaemonUnreachable):
            relay.post_jsonrpc(
                f"http://{LOOPBACK}:7999/mcp", _FRAME, timeout=5.0,
            )

        assert daemon.challenges == [] and daemon.frames == []

    def test_a_respawned_daemon_with_a_new_secret_is_picked_up_without_a_restart(
        self, relay, monkeypatch, tmp_path,
    ):
        """The cached secret belongs to the previous run; one re-read recovers."""
        write_pidfile(tmp_path, current_pidfile_document())
        daemon = _FakeDaemon(relay)
        monkeypatch.setattr(relay, "urlopen", daemon)
        relay.post_jsonrpc(_URL, _FRAME, timeout=5.0)

        # The daemon exited and respawned: new secret in the pidfile, new
        # secret behind the challenge, same endpoint.
        write_pidfile(tmp_path, current_pidfile_document(attach_token="second-run"))
        daemon.secret = "second-run"

        frames = relay.post_jsonrpc(_URL, _FRAME, timeout=5.0)

        assert frames[0].get("result") == {}
        assert len(daemon.frames) == 2
        assert _mac_secret_of(relay, daemon, daemon.frames[1], [TOKEN, "second-run"]) == "second-run"


class TestTyped401:
    def test_a_refused_ticket_is_resent_once_with_a_fresh_ticket(self, relay, monkeypatch, tmp_path):
        """An expired or evicted challenge is not a reason to tell the host to reconnect."""
        write_pidfile(tmp_path, current_pidfile_document())
        daemon = _FakeDaemon(relay)
        monkeypatch.setattr(relay, "urlopen", daemon)
        refusals = {"count": 0}

        def on_frame(_authorization):
            if refusals["count"] == 0:
                refusals["count"] += 1
                raise _http_error(_URL, 401, relay.unauthenticated_jsonrpc_error(5))
            return _ok_frame(5)

        daemon.on_frame = on_frame

        frames = relay.post_jsonrpc(_URL, _FRAME, timeout=5.0)

        assert frames[0].get("result") == {}
        assert len(daemon.frames) == 2
        assert daemon.ticket_of(daemon.frames[0]) != daemon.ticket_of(daemon.frames[1])

    def test_a_rotated_secret_behind_a_401_is_picked_up_on_the_resend(
        self, relay, monkeypatch, tmp_path,
    ):
        write_pidfile(tmp_path, current_pidfile_document())
        daemon = _FakeDaemon(relay)
        monkeypatch.setattr(relay, "urlopen", daemon)

        def on_frame(authorization):
            if _mac_secret_of(relay, daemon, authorization, [TOKEN, "rotated"]) == TOKEN:
                # The daemon was replaced between the relay's read and this POST.
                write_pidfile(tmp_path, current_pidfile_document(attach_token="rotated"))
                daemon.secret = "rotated"
                raise _http_error(_URL, 401, relay.unauthenticated_jsonrpc_error(5))
            return _ok_frame(5)

        daemon.on_frame = on_frame

        frames = relay.post_jsonrpc(_URL, _FRAME, timeout=5.0)

        assert frames[0].get("result") == {}
        assert _mac_secret_of(relay, daemon, daemon.frames[1], [TOKEN, "rotated"]) == "rotated"

    def test_a_second_refusal_is_delivered_as_the_reconnect_error(
        self, relay, monkeypatch, tmp_path,
    ):
        write_pidfile(tmp_path, current_pidfile_document())
        daemon = _FakeDaemon(relay)
        monkeypatch.setattr(relay, "urlopen", daemon)

        def on_frame(_authorization):
            raise _http_error(_URL, 401, relay.unauthenticated_jsonrpc_error(5))

        daemon.on_frame = on_frame

        frames = relay.post_jsonrpc(_URL, _FRAME, timeout=5.0)

        assert len(daemon.frames) == 2
        assert frames[0]["id"] == 5 and relay.is_unauthenticated_refusal(frames[0])

    def test_an_untyped_401_is_delivered_without_any_resend(self, relay, monkeypatch, tmp_path):
        write_pidfile(tmp_path, current_pidfile_document())
        daemon = _FakeDaemon(relay)
        monkeypatch.setattr(relay, "urlopen", daemon)

        def on_frame(_authorization):
            raise _http_error(
                _URL, 401, {"jsonrpc": "2.0", "id": 5, "error": {"code": -32000, "message": "no"}},
            )

        daemon.on_frame = on_frame

        frames = relay.post_jsonrpc(_URL, _FRAME, timeout=5.0)

        assert len(daemon.frames) == 1
        assert frames[0]["error"]["code"] == -32000


def test_a_draining_daemon_is_addressed_with_a_ticket_and_classified_as_draining(
    relay, monkeypatch, tmp_path,
):
    """The auth gate is outermost: only an authenticated frame reaches the drain
    refusal, so the secret must resolve for a draining pidfile too."""
    write_pidfile(tmp_path, current_pidfile_document(state=relay.PIDFILE_STATE_DRAINING))
    daemon = _FakeDaemon(relay)
    monkeypatch.setattr(relay, "urlopen", daemon)

    def on_frame(_authorization):
        raise _http_error(_URL, 503, {"error": relay.DRAIN_REFUSAL_ERROR})

    daemon.on_frame = on_frame

    with pytest.raises(relay._DaemonUnreachable) as unreachable:
        relay.post_jsonrpc(_URL, _FRAME, timeout=5.0)

    assert unreachable.value.draining is True and unreachable.value.never_sent is True
    assert daemon.frames and daemon.frames[0] is not None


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


def test_attachment_requests_carry_a_ticket_and_no_raw_secret(relay, monkeypatch):
    daemon = _FakeDaemon(relay)
    daemon.on_frame = lambda _auth: _Ok(b"{}")
    monkeypatch.setattr(relay, "urlopen", daemon)

    status, _body = relay._post_attachment(
        LOOPBACK, 7424, relay.ATTACH_ROUTE_RENEW, TOKEN, {}, timeout=1.0,
    )

    assert status == 200
    assert daemon.ticket_of(daemon.frames[0]) is not None
    assert TOKEN not in (daemon.frames[0] or "")


def test_attachment_requests_to_an_unproven_listener_send_nothing(relay, monkeypatch):
    daemon = _FakeDaemon(relay, secret="squatter")
    monkeypatch.setattr(relay, "urlopen", daemon)

    status, body = relay._post_attachment(
        LOOPBACK, 7424, relay.ATTACH_ROUTE_RENEW, TOKEN, {}, timeout=1.0,
    )

    assert status == 0 and "unproven" in body["error"]
    assert daemon.frames == []


class TestExplicitEndpoint:
    """An operator-named endpoint is the operator's decision, not a squatter."""

    def test_a_bare_frame_goes_to_an_explicit_endpoint_without_a_local_secret(
        self, relay, monkeypatch,
    ):
        daemon = _FakeDaemon(relay)
        monkeypatch.setattr(relay, "urlopen", daemon)

        frames = relay.post_jsonrpc(
            _URL, _FRAME, timeout=5.0, explicit=True,
        )

        assert frames[0]["id"] == 5
        assert daemon.frames == [None] and daemon.challenges == []

    def test_run_relay_marks_a_caller_supplied_url_as_explicit(self, relay):
        assert _URL not in relay._EXPLICIT_URLS
        try:
            relay.run_relay(
                io.StringIO(""), io.StringIO(), url=_URL, host=LOOPBACK, port=7424, timeout=1.0,
            )
        except Exception:  # noqa: BLE001 - only the marking is under test
            pass
        assert _URL in relay._EXPLICIT_URLS

    def test_run_relay_leaves_a_resolved_default_endpoint_unmarked(self, relay):
        assert _URL not in relay._EXPLICIT_URLS
        try:
            relay.run_relay(
                io.StringIO(""), io.StringIO(), url=_URL, host=LOOPBACK, port=7424,
                timeout=1.0, explicit=False,
            )
        except Exception:  # noqa: BLE001 - only the marking is under test
            pass
        assert _URL not in relay._EXPLICIT_URLS

    def test_the_far_gates_refusal_reaches_the_host_unchanged(self, relay, monkeypatch):
        daemon = _FakeDaemon(relay)
        monkeypatch.setattr(relay, "urlopen", daemon)

        def on_frame(_authorization):
            raise _http_error(_URL, 401, relay.unauthenticated_jsonrpc_error(5))

        daemon.on_frame = on_frame

        frames = relay.post_jsonrpc(
            _URL, _FRAME, timeout=5.0, explicit=True,
        )

        assert relay.is_unauthenticated_refusal(frames[0])
        assert daemon.frames == [None]
