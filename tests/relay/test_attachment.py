"""Conversation attachment acquire, renewal, release, and endpoint safety."""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler

import pytest

from daecore.daemon import pidfile as daemon_pidfile
from daecore.relay_support import conversation, identity, protocol, startup, transport
from tests.relay._attachment_support import TOKEN, TicketVerifier
from tests.relay._http import install_json_transport
from tests.relay._support import load_relay as _load_relay
from tests.relay._support import run_http_server


@pytest.fixture
def relay():
    return _load_relay()


class _AttachmentHandler(BaseHTTPRequestHandler):
    token = ""
    seen: list[str] = []
    renewals = 0

    def do_GET(self):  # noqa: N802 - stdlib handler contract
        if self.path != "/health":
            self.send_response(404)
            self.end_headers()
            return
        body = json.dumps(
            {
                "pid": os.getpid(),
                "version": "test",
                "drain": {},
            }
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):  # noqa: N802 - stdlib handler contract
        length = int(self.headers.get("Content-Length", "0") or 0)
        body = self.rfile.read(length) if length else b""
        if self.path == protocol.ATTACH_ROUTE_CHALLENGE:
            # Credential acquisition is not attachment traffic; it never
            # enters ``seen`` so the lease sequence below stays observable.
            status, answer = type(self).verifier.challenge(body)
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(answer).encode("utf-8"))
            return
        type(self).seen.append(self.path)
        payload = {}
        if not type(self).verifier.accept(self.headers.get("Authorization")):
            self.send_response(403)
        elif self.path == "/attach/renew":
            type(self).renewals += 1
            self.send_response(200)
            payload = {"expires_in_sec": 3.0}
        elif self.path == "/attach":
            self.send_response(200)
            payload = {
                "attachment_id": "attachment-under-test",
                "expires_in_sec": 3.0,
            }
        elif self.path == "/attach/release":
            self.send_response(200)
        else:
            self.send_response(404)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(payload).encode("utf-8"))

    def log_message(self, *_args):
        pass


@contextlib.contextmanager
def _attachment_daemon(seen: list[str], token: str):
    class Handler(_AttachmentHandler):
        pass

    Handler.token = token
    Handler.verifier = TicketVerifier(token)
    Handler.seen = seen
    Handler.renewals = 0
    with run_http_server(Handler) as (_host, port):
        yield port, Handler


def _wait_for(predicate, timeout: float = 30.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def test_conversation_attachment_acquires_renews_and_releases(
    monkeypatch,
    tmp_path,
):
    seen: list[str] = []
    token = "session-token"
    with _attachment_daemon(seen, token) as (port, handler):
        monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
        daemon_pidfile.write_pidfile(
            tmp_path / "daemon.pid",
            daemon_pidfile.running_record(
                pid=os.getpid(),
                host="127.0.0.1",
                port=port,
                started_at=time.time(),
                version="test",
                runtime_fingerprint="test",
                python_executable=sys.executable,
                config="test",
                attach_token=token,
                tls_certificate=handler.tls_certificate,
            ),
        )
        def incoming():
            assert _wait_for(lambda: handler.renewals >= 1)
            return
            yield  # Keep stdin open until the real worker has renewed.

        transport.run_relay(
            incoming(), io.StringIO(), url=f'https://127.0.0.1:{port}/mcp',
            host='127.0.0.1', port=port, timeout=1.0, spawn_timeout=1.0,
            hold_conversation=True, allow_spawn=False,
        )

    assert seen[0] == "/attach"
    assert "/attach/renew" in seen
    assert seen[-1] == "/attach/release"


def test_conversation_attachment_reacquires_after_renewal_fails(monkeypatch):
    posts: list[tuple[str, str | None]] = []
    attachment = conversation.ConversationAttachment("127.0.0.1", 7424, 1.0)
    monkeypatch.setattr(
        identity,
        "attachment_credentials",
        lambda *_args: ("127.0.0.1", 7424, TOKEN),
    )

    def _post(_host, _port, path, _token, payload, *, timeout):
        posts.append((path, payload.get("attachment_id")))
        if path == "/attach":
            count = sum(item[0] == "/attach" for item in posts)
            if count == 2:
                attachment._stop.set()
            return 200, {"attachment_id": f"lease-{count}", "expires_in_sec": 3.0}
        return (404, {}) if path == "/attach/renew" else (200, {})

    install_json_transport(
        monkeypatch,
        lambda path, payload, timeout: _post("127.0.0.1", 7424, path, TOKEN, payload, timeout=timeout),
    )
    monkeypatch.setattr(
        attachment._stop,
        "wait",
        lambda _delay: attachment._stop.is_set(),
    )

    attachment._run()

    assert [path for path, _ in posts].count("/attach") == 2
    assert ("/attach/release", "lease-1") in posts


def test_conversation_attachment_survives_an_expiry_beyond_float_range(monkeypatch):
    attachment = conversation.ConversationAttachment("127.0.0.1", 7424, 1.0)
    monkeypatch.setattr(
        identity,
        "attachment_credentials",
        lambda *_args: ("127.0.0.1", 7424, TOKEN),
    )
    huge = 10**400  # a JSON integer that float() cannot represent

    def _post(_host, _port, path, _token, _payload, *, timeout):
        if path == "/attach":
            return 200, {"attachment_id": "lease", "expires_in_sec": huge}
        if path == "/attach/renew":
            attachment._stop.set()
            return 200, {"expires_in_sec": huge}
        return 200, {}

    delays: list[float] = []

    def _wait(delay):
        delays.append(delay)
        return attachment._stop.is_set()

    install_json_transport(
        monkeypatch,
        lambda path, payload, timeout: _post("127.0.0.1", 7424, path, TOKEN, payload, timeout=timeout),
    )
    monkeypatch.setattr(attachment._stop, "wait", _wait)

    attachment._run()

    # Both the acquired and the renewed lease fall back to the default renewal interval.
    assert delays[:2] == [30.0, 30.0]


def test_conversation_attachment_reports_each_acquisition_and_renewal(monkeypatch):
    events: list[str] = []
    attachment = conversation.ConversationAttachment(
        "127.0.0.1", 7424, 1.0, on_available=lambda: events.append("attached"),
    )
    monkeypatch.setattr(
        identity,
        "attachment_credentials",
        lambda *_args: ("127.0.0.1", 7424, TOKEN),
    )

    def _post(_host, _port, path, _token, _payload, *, timeout):
        events.append(path)
        if events.count("/attach/renew") == 2:
            attachment._stop.set()
        return 200, {"attachment_id": "lease", "expires_in_sec": 3.0}

    install_json_transport(
        monkeypatch,
        lambda path, payload, timeout: _post("127.0.0.1", 7424, path, TOKEN, payload, timeout=timeout),
    )
    monkeypatch.setattr(attachment._stop, "wait", lambda _delay: attachment._stop.is_set())

    attachment._run()

    assert events[:6] == [
        "/attach", "attached", "/attach/renew", "attached", "/attach/renew", "attached",
    ]


@pytest.mark.parametrize('version', [protocol.UPDATE_WINDOW_VERSION, True, 99, None])
def test_frozen_availability_announces_tools_without_acquiring_a_lease(monkeypatch, version):
    available, posts = [], []
    attachment = conversation.ConversationAttachment('127.0.0.1', 7424, 1,
                                                    on_available=lambda: available.append(True))
    monkeypatch.setattr(identity, 'attachment_credentials', lambda *_: ('127.0.0.1', 7424, TOKEN))

    def refused(path, payload, timeout):
        posts.append(path)
        attachment._stop.set()
        return 503, {'capabilities': {protocol.UPDATE_WINDOW_CAPABILITY: version}}

    install_json_transport(monkeypatch, refused)
    attachment._run()
    assert available == ([True] if type(version) is int and version == protocol.UPDATE_WINDOW_VERSION else [])
    assert posts == ['/attach']
    assert attachment._lease is None


def test_a_later_disable_releases_the_conversation_lease(monkeypatch):
    posts: list[str] = []
    disabled: list[bool] = []
    attachment = conversation.ConversationAttachment("127.0.0.1", 7424, 1.0)
    monkeypatch.setattr(
        identity,
        "attachment_credentials",
        lambda *_args: ("127.0.0.1", 7424, TOKEN),
    )
    monkeypatch.setattr(startup, "native_lifecycle_disabled", lambda: bool(disabled))

    def _post(_host, _port, path, _token, _payload, *, timeout):
        posts.append(path)
        if path == "/attach":
            disabled.append(True)  # the operator disables while the lease is held
            return 200, {"attachment_id": "lease", "expires_in_sec": 3.0}
        attachment._stop.set()
        return 200, {}

    install_json_transport(
        monkeypatch,
        lambda path, payload, timeout: _post("127.0.0.1", 7424, path, TOKEN, payload, timeout=timeout),
    )
    monkeypatch.setattr(attachment._stop, "wait", lambda _delay: attachment._stop.is_set())

    attachment._run()

    assert posts == ["/attach", "/attach/release"]


def test_disabled_conversation_is_neither_probed_nor_held(monkeypatch):
    attachment = conversation.ConversationAttachment("127.0.0.1", 7424, 1.0)
    monkeypatch.setattr(startup, "native_lifecycle_disabled", lambda: True)
    for owner, name in (
        (identity, "attachment_credentials"), (identity, "tcp_alive"), (startup, "maybe_spawn_daemon"),
    ):
        monkeypatch.setattr(
            owner, name,
            lambda *_a, _name=name, **_k: pytest.fail(f"disabled worker called {_name}"),
        )
    waits: list[float] = []

    def _wait(delay):
        waits.append(delay)
        if len(waits) >= 2:
            attachment._stop.set()
            return True
        return False

    monkeypatch.setattr(attachment._stop, "wait", _wait)

    attachment._run()

    assert waits == [0.5, 1.0]


def test_unavailable_attachment_boundary_backs_off_instead_of_busy_polling(
    monkeypatch,
):
    waits: list[float] = []
    monkeypatch.setattr(
        identity,
        "attachment_credentials",
        lambda *_args, **_kwargs: None,
    )
    attachment = conversation.ConversationAttachment(
        "127.0.0.1",
        7424,
        1.0,
    )

    def _wait(delay):
        waits.append(delay)
        if len(waits) >= 2:
            attachment._stop.set()
            return True
        return False

    monkeypatch.setattr(attachment, "_ensure_daemon", lambda: None)
    monkeypatch.setattr(attachment._stop, "wait", _wait)

    attachment._run()

    assert waits == [0.5, 1.0]


def test_attachment_auto_spawn_stops_after_one_bounded_recovery_episode(
    monkeypatch, capsys,
):
    attempts: list[float] = []
    monkeypatch.setenv("DAECORE_LAUNCHER_SPAWN_BUDGET_SEC", "30")
    attachment = conversation.ConversationAttachment(
        "127.0.0.1", 7424, 60.0,
    )
    monkeypatch.setattr(identity, "tcp_alive", lambda *_a, **_k: False)
    monkeypatch.setattr(startup, "native_lifecycle_disabled", lambda: False)
    monkeypatch.setattr(startup, "update_in_progress", lambda _home: False)
    monkeypatch.setattr(
        startup,
        "maybe_spawn_daemon",
        lambda _host, _port, timeout, **_kwargs: attempts.append(timeout) or False,
    )

    for _ in range(10):
        attachment._ensure_daemon()

    assert len(attempts) == 3
    assert all(timeout <= attachment._spawn_budget_sec for timeout in attempts)
    assert capsys.readouterr().err.count("Daecore stopped restarting itself") == 1


def test_a_peers_start_is_never_charged_as_the_workers_own_attempt(monkeypatch, capsys):
    """Waiting behind another start in this relay, such as the handshake's, must
    not count as the worker's attempt, nor report a give-up while it runs."""
    attempts: list[float] = []
    in_flight, peer_holds_election = [True], [False]
    monkeypatch.setenv("DAECORE_LAUNCHER_SPAWN_BUDGET_SEC", "30")
    attachment = conversation.ConversationAttachment("127.0.0.1", 7424, 60.0)
    monkeypatch.setattr(identity, "tcp_alive", lambda *_a, **_k: False)
    monkeypatch.setattr(startup, "native_lifecycle_disabled", lambda: False)
    monkeypatch.setattr(startup, "update_in_progress", lambda _home: False)
    monkeypatch.setattr(startup, "spawn_in_flight", lambda: in_flight[0])

    def _spawn(_host, _port, timeout, *, wait_for_peer=True):
        assert wait_for_peer is False
        if peer_holds_election[0]:
            return None
        attempts.append(timeout)
        return False

    monkeypatch.setattr(startup, "maybe_spawn_daemon", _spawn)

    for _ in range(10):
        attachment._ensure_daemon()
    # A peer takes the election between the worker's check and its own acquisition.
    in_flight[0], peer_holds_election[0] = False, True
    attachment._ensure_daemon()
    assert attempts == []
    assert "Daecore stopped restarting itself" not in capsys.readouterr().err

    peer_holds_election[0] = False
    attachment._ensure_daemon()
    assert len(attempts) == 1 and attempts[0] > 29.0


def test_a_start_running_on_another_thread_is_not_waited_for_when_asked(monkeypatch):
    entered, release = threading.Event(), threading.Event()

    @contextlib.contextmanager
    def _held_election(_home):
        entered.set()
        release.wait(5)
        yield False

    monkeypatch.setattr(startup, "daemon_spawn_election", _held_election)
    peer = threading.Thread(target=startup.maybe_spawn_daemon, args=("127.0.0.1", 1, 1.0), daemon=True)
    peer.start()
    try:
        assert entered.wait(5)
        assert startup.spawn_in_flight()
        assert startup.maybe_spawn_daemon("127.0.0.1", 1, 5.0, wait_for_peer=False) is None
    finally:
        release.set()
        peer.join(10)


def test_successful_attachment_reopens_the_budget_for_a_later_outage(monkeypatch):
    attempts: list[float] = []
    monkeypatch.setenv("DAECORE_LAUNCHER_SPAWN_BUDGET_SEC", "30")
    attachment = conversation.ConversationAttachment(
        "127.0.0.1", 7424, 1.0,
    )
    monkeypatch.setattr(identity, "tcp_alive", lambda *_a, **_k: False)
    monkeypatch.setattr(startup, "native_lifecycle_disabled", lambda: False)
    monkeypatch.setattr(startup, "update_in_progress", lambda _home: False)
    monkeypatch.setattr(
        startup,
        "maybe_spawn_daemon",
        lambda _host, _port, timeout, **_kwargs: attempts.append(timeout) or False,
    )

    for _ in range(4):
        attachment._ensure_daemon()
    attachment._reset_spawn_budget()
    attachment._ensure_daemon()

    assert len(attempts) == 4


def test_close_catches_a_lease_published_at_the_join_boundary(monkeypatch):
    releases: list[str] = []
    attachment = conversation.ConversationAttachment(
        "127.0.0.1", 7424, 1.0,
    )

    class _Thread:
        def join(self, *, timeout):
            assert timeout == conversation._ATTACH_CLOSE_WAIT_SEC
            attachment._lease = ("127.0.0.1", 7424, "late-lease", TOKEN)

    def _post(_host, _port, path, _token, payload, *, timeout):
        assert timeout == conversation._ATTACH_RELEASE_TIMEOUT_SEC
        if path == "/attach/release":
            releases.append(payload["attachment_id"])
        return 200, {}

    attachment._thread = _Thread()
    install_json_transport(
        monkeypatch,
        lambda path, payload, timeout: _post("127.0.0.1", 7424, path, TOKEN, payload, timeout=timeout),
    )

    attachment.close()

    assert releases == ["late-lease"]


def _endpoint_resolver(kind):
    """The endpoint ladder as the process-control owner and the relay expose it."""
    if kind == "control":
        from daecore.daemon import process_control

        return process_control.resolve_endpoint
    return _load_relay()._resolve_daemon_url


@pytest.mark.parametrize("kind", ["control", "relay"])
def test_pidfile_ipv6_host_is_bracketed(monkeypatch, tmp_path, kind):
    home = tmp_path / "home"
    home.mkdir()
    payload = {"schema": daemon_pidfile.PIDFILE_SCHEMA, "pid": 123, "host": "::1", "port": 7424}
    (home / "daemon.pid").write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setenv("DAECORE_HOME", str(home))
    monkeypatch.delenv("DAECORE_DAEMON_URL", raising=False)
    resolve = _endpoint_resolver(kind)

    url, host, port, explicit = resolve()

    assert url == "https://[::1]:7424/mcp"
    assert (host, port, explicit) == ("::1", 7424, False)


@pytest.mark.parametrize("kind", ["control", "relay"])
def test_boolean_pidfile_port_falls_back_to_default(monkeypatch, tmp_path, kind):
    home = tmp_path / "home"
    home.mkdir()
    payload = {"schema": daemon_pidfile.PIDFILE_SCHEMA, "pid": 123, "host": "127.0.0.1", "port": True}
    (home / "daemon.pid").write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setenv("DAECORE_HOME", str(home))
    monkeypatch.setenv("DAECORE_DAEMON_PORT", "7424")
    monkeypatch.delenv("DAECORE_DAEMON_URL", raising=False)
    resolve = _endpoint_resolver(kind)

    assert resolve() == (
        "https://127.0.0.1:7424/mcp",
        "127.0.0.1",
        7424,
        False,
    )


@pytest.mark.parametrize("kind", ["control", "relay"])
def test_out_of_range_default_port_is_refused(monkeypatch, tmp_path, kind):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("DAECORE_HOME", str(home))
    monkeypatch.setenv("DAECORE_DAEMON_PORT", "0")
    monkeypatch.delenv("DAECORE_DAEMON_URL", raising=False)
    resolve = _endpoint_resolver(kind)

    with pytest.raises(ValueError, match="between 1 and 65535"):
        resolve()


@pytest.mark.parametrize("kind", ["control", "relay"])
def test_invalid_explicit_endpoint_is_refused(monkeypatch, tmp_path, kind):
    monkeypatch.setenv("DAECORE_DAEMON_URL", "https://127.0.0.1:0/mcp")
    resolve = _endpoint_resolver(kind)

    with pytest.raises(ValueError, match="between 1 and 65535"):
        resolve()


def test_explicit_endpoint_recovery_never_starts_a_local_daemon(monkeypatch):
    relay_module = _load_relay()
    frame = {"jsonrpc": "2.0", "id": 7, "method": "tools/list"}
    state = relay_module._RelayState()
    state.observe_downstream(frame)
    out = io.StringIO()
    monkeypatch.setattr(relay_module, "tcp_alive", lambda *_a, **_k: False)
    monkeypatch.setattr(
        relay_module,
        "maybe_spawn_daemon",
        lambda *_a, **_k: pytest.fail("explicit endpoint must not spawn"),
    )

    recovered = relay_module._recover_unreachable_daemon(
        "http://remote.example:7424/mcp",
        "remote.example",
        7424,
        frame,
        state,
        {"id": None, "timeout": 5.0},
        out,
        5.0,
        allow_spawn=False,
    )

    assert recovered is False
    response = json.loads(out.getvalue())
    assert response["id"] == 7
    assert response["error"]["code"] == -32000
    assert "retry" in response["error"]["message"]


def test_native_free_relay_treats_non_utf8_pidfile_as_unreadable(
    monkeypatch,
    tmp_path,
):
    home = tmp_path / "home"
    home.mkdir()
    (home / "daemon.pid").write_bytes(b"\xff\xfe")
    monkeypatch.setenv("DAECORE_HOME", str(home))
    monkeypatch.delenv("DAECORE_DAEMON_URL", raising=False)
    relay_module = _load_relay()

    assert relay_module._read_pidfile_record() is None
    assert relay_module._resolve_daemon_url() == (
        "https://127.0.0.1:7424/mcp",
        "127.0.0.1",
        7424,
        False,
    )
