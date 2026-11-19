"""Authenticated readiness polling and non-execution drain classification."""

from __future__ import annotations

import contextlib
import json
import time
from http.server import BaseHTTPRequestHandler

import pytest

from daecore.daemon import pidfile as daemon_pidfile
from daecore.relay_support.protocol import (
    TICKET_MALFORMED,
    TICKET_NO_ROUTE,
    TICKET_TIMED_OUT,
    TICKET_UNPROVEN,
    TICKET_UNREACHABLE,
)
from tests.relay._attachment_support import TOKEN, TicketVerifier
from tests.relay._attachment_support import (
    current_pidfile_document as _current_document,
)
from tests.relay._attachment_support import write_pidfile as _write_pidfile
from tests.relay._support import LOOPBACK, run_http_server
from tests.relay._support import load_relay as _load_relay


@pytest.fixture
def relay():
    return _load_relay()


# --------------------------------------------------------------------------- #
# Stub daemon harness (real sockets, ephemeral port).
# --------------------------------------------------------------------------- #


class _StubHandler(BaseHTTPRequestHandler):
    """Minimal stdlib daemon stand-in; subclasses implement ``do_POST``."""

    seen: list

    def log_message(self, *args):  # noqa: A003 - stdlib hook, silence the access log
        pass

    def do_GET(self):  # noqa: N802 - stdlib handler contract
        if self.path == "/health":
            self._reply_json(
                200,
                {
                    "pid": 4321,
                    "version": "test",
                    "drain": {},
                },
            )
            return
        self._reply_json(404, {"error": "not found"})

    # The stub holds the published secret and answers the credential
    # challenge exactly as the daemon does; subclasses implement
    # ``handle_post`` for the route under test.
    verifier = TicketVerifier(TOKEN)

    def do_POST(self):  # noqa: N802 - stdlib handler contract
        if self.path == "/attach/challenge":
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length else b""
            status, answer = type(self).verifier.challenge(body)
            self._reply_json(status, answer)
            return
        self.handle_post()

    def _record(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length).decode("utf-8") if length else ""
        try:
            body = json.loads(raw) if raw else None
        except ValueError:
            body = raw
        request = {
            "path": self.path,
            # The credential is a single-use ticket; record which secret it
            # proved rather than the ticket bytes.
            "token": (
                TOKEN
                if type(self).verifier.accept(self.headers.get("Authorization"))
                else None
            ),
            "content_type": self.headers.get("Content-Type"),
            "body": body,
        }
        self.seen.append(request)
        return request

    def _reply(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _reply_json(self, status: int, payload: dict) -> None:
        self._reply(status, json.dumps(payload).encode("utf-8"), "application/json")


@contextlib.contextmanager
def _stub_daemon(handler_cls):
    with run_http_server(handler_cls) as endpoint:
        yield endpoint


def _readiness_daemon(seen: list, payload: dict, *, first: dict | None = None):
    class _Readiness(_StubHandler):
        def handle_post(self):
            self._record()
            self._reply_json(200, {"readiness": first if first is not None and len(seen) == 1 else payload})

    _Readiness.seen = seen
    return _Readiness


def _refusing_daemon(seen: list, status: int, body: bytes, content_type: str):
    class _Refusing(_StubHandler):
        def handle_post(self):
            self._record()
            self._reply(status, body, content_type)

    _Refusing.seen = seen
    return _Refusing


def _scripted_daemon(seen: list, answers: list):
    class _Scripted(_StubHandler):
        def handle_post(self):
            self._record()
            self._reply_json(*answers.pop(0))

    _Scripted.seen = seen
    return _Scripted


class _SleepClock:
    """A clock that moves only when the code under test sleeps."""

    def __init__(self):
        self.now = 1000.0
        self.slept = []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds

    def __getattr__(self, name):
        return getattr(time, name)


class _AnswerClock(_SleepClock):
    """A sleep clock that also keeps each pause taken after the daemon received a readiness request."""

    def __init__(self, seen: list):
        super().__init__()
        self.seen = seen
        self.after_request = []

    def sleep(self, seconds):
        if self.seen:
            self.after_request.append(seconds)
        super().sleep(seconds)


def _wait_through_a_refusal(relay, monkeypatch, tmp_path, refusal: dict):
    """Wait on a daemon that refuses readiness with ``refusal``: the answer, its requests and later pauses."""
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    seen: list = []
    clock = _AnswerClock(seen)
    monkeypatch.setattr(relay, "time", clock)
    handler = _refusing_daemon(seen, 503, json.dumps(refusal).encode("utf-8"), "application/json")
    with _stub_daemon(handler) as (host, port):
        _write_pidfile(tmp_path, _current_document(host=host, port=port))
        readiness = relay._wait_daemon_ready(host, port, 30.0)
    return readiness, seen, clock.after_request


def _end_exchanges_after_the_first_answer(relay, monkeypatch, seen: list, reason: str) -> None:
    """Keep the real exchange until the daemon has answered, then end each one with ``reason``."""
    real = relay.credential_header_detail

    def exchange(*args, **kwargs):
        return (None, reason) if seen else real(*args, **kwargs)

    monkeypatch.setattr(relay, "credential_header_detail", exchange)


# --------------------------------------------------------------------------- #
# (c) The authenticated readiness boundary.
# --------------------------------------------------------------------------- #


def test_attach_ready_authenticates_with_the_pidfile_token_and_returns_terminal_phase(
    relay,
    monkeypatch,
    tmp_path,
):
    """The poll carries the published token and stops at a terminal phase.

    Possession of the token proves the caller can read the installation's
    pidfile -- the same user-scoped trust plane as the store itself.
    """
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    seen: list = []
    ready = {"phase": "ready", "posture": "model-free"}
    with _stub_daemon(_readiness_daemon(seen, ready)) as (host, port):
        _write_pidfile(tmp_path, _current_document(host=host, port=port))
        started = time.monotonic()
        readiness = relay._wait_daemon_ready(host, port, 30.0)
        elapsed = time.monotonic() - started

    assert readiness == ready
    assert elapsed < 10.0, "a terminal phase must not burn the whole budget"
    assert len(seen) == 1
    assert seen[0]["path"] == "/attach/ready"
    assert seen[0]["token"] == TOKEN
    assert seen[0]["content_type"] == "application/json"
    # The long-poll hint is capped so one request can never outlive the budget.
    assert 0 < seen[0]["body"]["wait_sec"] <= 55.0


def test_attach_ready_returns_a_failed_boundary_payload_unchanged(
    relay,
    monkeypatch,
    tmp_path,
):
    """A failed boundary is an answer, not an error: the caller names the repair."""
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    seen: list = []
    failed = {
        "phase": "failed",
        "posture": "model-backed",
        "failure_class": "embedder_unavailable",
        "repair": "daecore update",
        "detail": "no execution profile",
    }
    with _stub_daemon(_readiness_daemon(seen, failed)) as (host, port):
        _write_pidfile(tmp_path, _current_document(host=host, port=port))
        readiness = relay._wait_daemon_ready(host, port, 30.0)

    assert readiness == failed
    assert len(seen) == 1


def test_attach_ready_stops_polling_a_draining_daemon(
    relay,
    monkeypatch,
    tmp_path,
):
    """A known drain cannot become ready again in the current process."""
    readiness, seen, pauses = _wait_through_a_refusal(relay, monkeypatch, tmp_path, {
        "error": "daemon draining",
        "state": "draining",
        "retryable": True,
    })

    assert readiness is None
    # The refusal ends the wait at once: one request and no pause after it, however slow the machine.
    assert len(seen) == 1
    assert pauses == []


def test_attach_ready_stops_polling_during_maintenance(
    relay,
    monkeypatch,
    tmp_path,
):
    readiness, seen, pauses = _wait_through_a_refusal(relay, monkeypatch, tmp_path, {
        "kind": "daecore.lifecycle.maintenance",
        "error": "installation maintenance is active",
    })

    assert readiness is None
    assert len(seen) == 1
    assert pauses == []


def test_attach_ready_returns_the_last_non_terminal_phase_at_budget_expiry(
    relay,
    monkeypatch,
    tmp_path,
):
    """A daemon still starting yields its latest phase, never a silent None.

    Collapsing a known-but-non-terminal phase to None would hide a daemon that
    is progressing from one that never published a boundary at all.
    """
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    clock = _SleepClock()
    monkeypatch.setattr(relay, "time", clock)
    seen: list = []
    starting = {"phase": "starting", "posture": "unknown"}
    latest = {**starting, "detail": "loading recall services"}
    deadline = clock.monotonic() + 3.0
    with _stub_daemon(_readiness_daemon(seen, latest, first=starting)) as (host, port):
        _write_pidfile(tmp_path, _current_document(host=host, port=port))
        readiness = relay._wait_daemon_ready(host, port, 3.0)

    assert readiness == latest
    assert clock.monotonic() >= deadline
    assert len(seen) > 1, "a non-terminal phase must keep polling within the budget"


@pytest.mark.parametrize("reason", [TICKET_TIMED_OUT, TICKET_UNREACHABLE])
def test_a_challenge_nobody_answered_keeps_the_last_phase(relay, monkeypatch, tmp_path, reason):
    """The last look of a wait gets moments, so missing it says nothing about the daemon."""
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    monkeypatch.setattr(relay, "time", _SleepClock())
    seen: list = []
    _end_exchanges_after_the_first_answer(relay, monkeypatch, seen, reason)
    starting = {"phase": "starting", "posture": "unknown"}
    with _stub_daemon(_readiness_daemon(seen, starting)) as (host, port):
        _write_pidfile(tmp_path, _current_document(host=host, port=port))
        assert relay._wait_daemon_ready(host, port, 3.0) == starting

    assert len(seen) == 1


@pytest.mark.parametrize("reason", [TICKET_NO_ROUTE, TICKET_MALFORMED, TICKET_UNPROVEN])
def test_a_listener_that_answers_without_the_proof_ends_the_wait(
    relay,
    monkeypatch,
    tmp_path,
    reason,
):
    """That answer shows this is not a daemon to wait on, whatever it said before."""
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    seen: list = []
    _end_exchanges_after_the_first_answer(relay, monkeypatch, seen, reason)
    starting = {"phase": "starting", "posture": "unknown"}
    with _stub_daemon(_readiness_daemon(seen, starting)) as (host, port):
        _write_pidfile(tmp_path, _current_document(host=host, port=port))
        assert relay._wait_daemon_ready(host, port, 30.0) is None

    assert len(seen) == 1


def test_five_refused_credentials_end_the_wait(relay, monkeypatch, tmp_path):
    """A stale secret never authenticates, so the wait stops instead of spending its budget."""
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    seen: list = []
    with _stub_daemon(_refusing_daemon(seen, 401, b"{}", "application/json")) as (host, port):
        _write_pidfile(tmp_path, _current_document(host=host, port=port))
        assert relay._wait_daemon_ready(host, port, 30.0) is None

    assert len(seen) == 5


def test_an_answer_forgives_earlier_refused_credentials(relay, monkeypatch, tmp_path):
    """Only consecutive refusals prove a stale secret, so six in all do not end this wait."""
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    seen: list = []
    ready = {"phase": "ready", "posture": "model-free"}
    answers = [
        (401, {}), (403, {}), (401, {}),
        (200, {"readiness": {"phase": "starting"}}),
        (403, {}), (401, {}), (403, {}),
        (200, {"readiness": ready}),
    ]
    with _stub_daemon(_scripted_daemon(seen, answers)) as (host, port):
        _write_pidfile(tmp_path, _current_document(host=host, port=port))
        assert relay._wait_daemon_ready(host, port, 30.0) == ready

    assert not answers


def test_a_health_miss_sleeps_no_longer_than_the_budget_left(relay, monkeypatch, tmp_path):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    _write_pidfile(tmp_path, _current_document(host=LOOPBACK, port=7424))
    clock = _SleepClock()
    monkeypatch.setattr(relay, "time", clock)
    monkeypatch.setattr(relay, "read_daemon_health", lambda *_args, **_kwargs: None)

    assert relay._wait_daemon_ready(LOOPBACK, 7424, 0.35) is None

    assert clock.slept == pytest.approx([0.2, 0.15])


@pytest.mark.parametrize(
    ("label", "document"),
    [
        ("bare-int", "4321"),
        ("pre-schema-dict", json.dumps({"pid": 4321, "host": LOOPBACK, "port": 7424})),
        ("unsupported-schema", json.dumps({"schema": 99, "pid": 4321})),
    ],
)
def test_attach_ready_skips_the_boundary_for_an_untrusted_pidfile(
    relay,
    monkeypatch,
    tmp_path,
    label,
    document,
):
    """No current-schema pidfile means no boundary to wait on -- and no request.

    A legacy or newer daemon publishes no attach token, so polling it would
    only burn the budget before the caller falls back to legacy behavior.
    """
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    seen: list = []
    with _stub_daemon(_readiness_daemon(seen, {"phase": "ready"})) as (host, port):
        _write_pidfile(tmp_path, document)
        started = time.monotonic()
        readiness = relay._wait_daemon_ready(host, port, 30.0)
        elapsed = time.monotonic() - started

    assert readiness is None, label
    assert seen == [], "an untrusted pidfile must not be polled"
    assert elapsed < 10.0


def test_attach_ready_never_polls_without_a_token_and_gives_the_budget_back(
    relay,
    monkeypatch,
    tmp_path,
):
    """A current document missing its token cannot authenticate; it must not try."""
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    document = json.dumps(
        {
            "schema": daemon_pidfile.PIDFILE_SCHEMA,
            "state": "running",
            "pid": 4321,
            "host": LOOPBACK,
            "port": 7424,
        }
    )
    seen: list = []
    with _stub_daemon(_readiness_daemon(seen, {"phase": "ready"})) as (host, port):
        _write_pidfile(tmp_path, document)
        readiness = relay._wait_daemon_ready(host, port, 0.5)

    assert readiness is None
    assert seen == []


def test_attach_ready_never_sends_a_local_token_to_a_different_endpoint(
    relay,
    monkeypatch,
    tmp_path,
):
    """An explicit foreign URL cannot borrow this home's bearer token."""
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    seen: list = []
    with _stub_daemon(_readiness_daemon(seen, {"phase": "ready"})) as (host, port):
        _write_pidfile(
            tmp_path,
            _current_document(host="192.0.2.10", port=port),
        )
        readiness = relay._wait_daemon_ready(host, port, 30.0)

    assert readiness is None
    assert seen == []


def test_attach_ready_never_discloses_a_stale_token_after_port_reuse(
    relay,
    monkeypatch,
    tmp_path,
):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    _write_pidfile(tmp_path, _current_document())
    monkeypatch.setattr(
        relay,
        "read_daemon_health",
        lambda *_a, **_k: {"pid": 9999, "version": "other", "drain": {}},
    )
    monkeypatch.setattr(
        relay,
        "urlopen",
        lambda *_a, **_k: pytest.fail("bearer token was sent to a reused port"),
    )

    assert relay._wait_daemon_ready(LOOPBACK, 7424, 0.1) is None


def test_local_identity_binds_health_pid_to_the_pidfile(relay, monkeypatch):
    monkeypatch.setattr(
        relay,
        "read_daemon_health",
        lambda *_a, **_k: {
            "pid": 4242,
            "version": "0.2.0",
            "drain": {},
        },
    )
    monkeypatch.setattr(
        relay,
        "_read_pidfile_record",
        lambda: {
            "kind": "current",
            "state": "running",
            "fields": {
                "pid": 4242,
                "host": "127.0.0.1",
                "port": 7424,
            },
        },
    )

    assert relay._local_daemon_identity("127.0.0.1", 7424) is True

    monkeypatch.setattr(
        relay,
        "read_daemon_health",
        lambda *_a, **_k: {
            "pid": 9999,
            "version": "foreign",
            "drain": {},
        },
    )
    assert relay._local_daemon_identity("127.0.0.1", 7424) is False


def test_attachment_credentials_refuse_a_different_loopback_listener(
    relay,
    monkeypatch,
    tmp_path,
):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    _write_pidfile(
        tmp_path,
        _current_document(host="localhost", port=7424),
    )
    monkeypatch.setattr(
        relay,
        "read_daemon_health",
        lambda *_a, **_k: {"pid": 4321, "version": "test", "drain": {}},
    )

    assert relay.attachment_credentials("127.0.0.1", 7424) is None
    assert relay.attachment_credentials("::1", 7424) is None
    assert relay.attachment_credentials("localhost", 7424) == (
        "localhost",
        7424,
        TOKEN,
    )


def test_attachment_credentials_reject_port_reuse_before_disclosing_the_token(
    relay,
    monkeypatch,
    tmp_path,
):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    _write_pidfile(tmp_path, _current_document(pid=4321))
    monkeypatch.setattr(
        relay,
        "read_daemon_health",
        lambda *_a, **_k: {"pid": 9999, "version": "other", "drain": {}},
    )

    assert relay.attachment_credentials("127.0.0.1", 7424) is None


def test_attach_ready_posts_to_the_endpoint_that_published_the_token(
    relay,
    monkeypatch,
    tmp_path,
):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    _write_pidfile(
        tmp_path,
        _current_document(host="::1", port=7424),
    )
    requested_urls: list[str] = []

    class _Response:
        status = 200

        def __init__(self, body: bytes) -> None:
            self._body = body

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, _limit=None):
            return self._body

    def _urlopen(request, *, timeout, certificate=None, on_connect=None):
        del timeout
        requested_urls.append(request.full_url)
        if request.full_url.endswith("/attach/challenge"):
            client_nonce = json.loads(request.data.decode("utf-8"))["nonce"]
            return _Response(json.dumps({
                "nonce": relay.challenge_answer(TOKEN, client_nonce, 0),
            }).encode("utf-8"))
        return _Response(b'{"readiness":{"phase":"ready","posture":"model-free"}}')

    monkeypatch.setattr(relay, "urlopen", _urlopen)
    monkeypatch.setattr(
        relay,
        "read_daemon_health",
        lambda *_a, **_k: {"pid": 4321, "version": "test", "drain": {}},
    )

    assert relay._wait_daemon_ready("127.0.0.1", 7424, 1.0) is None
    assert requested_urls == []
    assert relay._wait_daemon_ready("::1", 7424, 1.0) == {
        "phase": "ready",
        "posture": "model-free",
    }
    # The challenge and the poll both go to the endpoint the pidfile named,
    # never to the loopback spelling the caller used.
    assert requested_urls == [
        "https://[::1]:7424/attach/challenge",
        "https://[::1]:7424/attach/ready",
    ]


def test_attachment_credentials_reject_a_boolean_port(
    relay,
    monkeypatch,
    tmp_path,
):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    _write_pidfile(tmp_path, _current_document(port=True))

    assert relay.attachment_credentials("127.0.0.1", 1) is None


@pytest.mark.parametrize(
    "read",
    [
        lambda relay: relay._daemon_generation_from_pidfile("https://127.0.0.1:7424/mcp"),
        lambda relay: relay._local_daemon_identity("127.0.0.1", 7424),
        lambda relay: relay._wait_daemon_ready("127.0.0.1", 7424, 5.0),
        lambda relay: relay.attachment_credentials("127.0.0.1", 7424),
    ],
    ids=["generation", "identity", "readiness", "credentials"],
)
def test_a_published_port_beyond_float_range_is_unusable(relay, monkeypatch, tmp_path, read):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    # Serialized as Infinity, which JSON decoding also yields for 1e400.
    _write_pidfile(tmp_path, _current_document(port=float("inf")))
    monkeypatch.setattr(
        relay, "read_daemon_health", lambda *_a, **_k: {"pid": 4321, "version": "x", "drain": {}},
    )

    assert read(relay) in (None, False)


def test_attachment_credentials_reject_a_non_ascii_token(
    relay,
    monkeypatch,
    tmp_path,
):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    _write_pidfile(tmp_path, _current_document(attach_token="caf\u00e9"))

    assert relay.attachment_credentials("127.0.0.1", 7424) is None


def test_attachment_posts_to_the_endpoint_that_published_the_token(
    relay,
    monkeypatch,
):
    posts: list[tuple[str, int, str]] = []
    monkeypatch.setattr(
        relay,
        "attachment_credentials",
        lambda *_args: ("::1", 7424, TOKEN),
    )

    def _post(host, port, path, _token, _payload, *, timeout):
        posts.append((host, port, path))
        if path == "/attach":
            return 200, {
                "attachment_id": "attachment-under-test",
                "expires_in_sec": 90.0,
            }
        return 200, {}

    monkeypatch.setattr(relay, "_post_attachment", _post)
    attachment = relay.ConversationAttachment("127.0.0.1", 7424, 1.0)

    def _stop_after_acquire(_timeout):
        attachment._stop.set()
        return True

    monkeypatch.setattr(attachment._stop, "wait", _stop_after_acquire)
    attachment._run()

    assert posts == [
        ("::1", 7424, "/attach"),
        ("::1", 7424, "/attach/release"),
    ]


def test_explicit_endpoint_attachment_worker_never_probes_or_spawns(relay, monkeypatch):
    attachment = relay.ConversationAttachment(
        "remote.example",
        7424,
        1.0,
        allow_spawn=False,
    )
    monkeypatch.setattr(
        relay,
        "tcp_alive",
        lambda *_a, **_k: pytest.fail("explicit endpoint was locally probed"),
    )
    monkeypatch.setattr(
        relay,
        "maybe_spawn_daemon",
        lambda *_a, **_k: pytest.fail("explicit endpoint was locally spawned"),
    )

    attachment._ensure_daemon()


def test_attach_ready_returns_within_its_budget_when_no_pidfile_appears(
    relay,
    monkeypatch,
    tmp_path,
):
    """The window between spawn and first publish must expire, never hang."""
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    assert not (tmp_path / "daemon.pid").exists()

    started = time.monotonic()
    readiness = relay._wait_daemon_ready(LOOPBACK, 7424, 0.5)
    elapsed = time.monotonic() - started

    assert readiness is None
    assert elapsed < 10.0, "the readiness wait must be bounded by its budget"


def test_attach_ready_exhausts_a_nonpositive_budget_immediately(relay, monkeypatch, tmp_path):
    """A caller with no budget left gets an answer, not a negative-timeout poll."""
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    _write_pidfile(tmp_path, _current_document())

    started = time.monotonic()
    assert relay._wait_daemon_ready(LOOPBACK, 7424, 0.0) is None
    assert time.monotonic() - started < 5.0


# --------------------------------------------------------------------------- #
# (d) Drain refusal classification.
# --------------------------------------------------------------------------- #

DRAIN_BODY = json.dumps({"error": "daemon draining", "state": "draining"}).encode("utf-8")


def _post(relay, host, port, timeout=5.0):
    from unittest.mock import patch

    record = relay.parse_pidfile_document(_current_document(host=host, port=port))
    with patch.object(relay, '_read_pidfile_record', return_value=record):
        return relay.post_jsonrpc(
            f"https://{host}:{port}/mcp",
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "recall", "arguments": {}},
            },
            timeout=timeout,
            # An explicit fixture endpoint still carries its local pin.
            explicit=True,
        )


def test_attach_drain_refusal_is_classified_as_provably_never_sent(relay):
    """The drain gate refuses BEFORE dispatch, so the tool provably never ran.

    That is the same non-execution proof as a refused connection, and it is
    what lets recovery deliver the frame exactly once to a successor daemon
    instead of failing it back to the host with retry-me.
    """
    seen: list = []
    with _stub_daemon(
        _refusing_daemon(seen, 503, DRAIN_BODY, "application/json"),
    ) as (host, port):
        with pytest.raises(relay._DaemonUnreachable) as exc:
            _post(relay, host, port)

    assert exc.value.never_sent is True
    assert "daemon draining" in str(exc.value)
    assert len(seen) == 1


def test_attach_unrelated_503_is_answered_not_reclassified(relay):
    """Only the drain gate's own body proves non-execution.

    Any other 503 may have reached a dispatching daemon, so it stays on the
    answer path -- reclassifying it would authorise replaying a call that
    might already have applied.
    """
    body = json.dumps({"error": "server overloaded", "state": "running"}).encode("utf-8")
    seen: list = []
    with _stub_daemon(_refusing_daemon(seen, 503, body, "application/json")) as (host, port):
        frames = _post(relay, host, port)

    assert frames == [{"error": "server overloaded", "state": "running"}]


def test_attach_unparseable_503_is_neither_drain_nor_a_forged_frame(relay):
    """A 503 with no JSON body yields no frames -- and no non-execution claim."""
    seen: list = []
    with _stub_daemon(
        _refusing_daemon(seen, 503, b"service unavailable", "text/plain"),
    ) as (host, port):
        frames = _post(relay, host, port)

    assert frames == []


def test_attach_drain_refusal_survives_an_sse_content_type(relay):
    """The drain gate is a transport refusal; its body is JSON whatever the
    endpoint's normal content type is."""
    seen: list = []
    with _stub_daemon(
        _refusing_daemon(seen, 503, DRAIN_BODY, "text/event-stream"),
    ) as (host, port):
        with pytest.raises(relay._DaemonUnreachable) as exc:
            _post(relay, host, port)

    assert exc.value.never_sent is True
