"""Relay attach boundary: pidfile mirror, readiness wait, drain classification.

Three seams the relay depends on and cannot import its way to:

* ``_parse_pidfile_document`` is a hand-maintained COPY of
  ``daecore.daemon.pidfile.parse_pidfile_document``. The relay may not import
  ``daecore`` (that re-locks a venv ``.pyd``), so nothing but a test keeps the
  two in step. The mirror battery below feeds one identical raw document to
  both parsers and compares every field, including the shapes a released
  daemon no longer writes.
* ``_wait_daemon_ready`` long-polls the daemon's authenticated readiness
  boundary. A bound TCP port is not readiness, and the attach token that
  authenticates the poll is published only in a current-schema pidfile.
* ``_post_jsonrpc`` classifies a drain refusal. HTTP 503 with the drain gate's
  body proves the tool never ran, which is what makes exactly-once
  re-delivery to a successor daemon safe.

Sections (c) and (d) drive a real ``BaseHTTPRequestHandler`` on an ephemeral
loopback port rather than stubbing ``urlopen``: the header envelope, the
request body and the HTTPError path are exactly what a stub would paper over.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from daecore.daemon import pidfile as daemon_pidfile
from daecore.scripts import mcp_relay
from tests.server.mcp_launcher_test_support import load_launcher

ROOT = Path(__file__).resolve().parents[2]
RELAY_FILE = ROOT / "src" / "daecore" / "scripts" / "mcp_relay.py"

LOOPBACK = "127.0.0.1"
TOKEN = "attach-token-under-test"


def _load_relay():
    """Import the relay module by file path (no package import)."""
    spec = importlib.util.spec_from_file_location(
        "daecore_mcp_relay_attach_test", RELAY_FILE,
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def relay():
    return _load_relay()


# --------------------------------------------------------------------------- #
# Pidfile documents.
# --------------------------------------------------------------------------- #

def _current_document(**overrides) -> str:
    """A schema-current pidfile document, serialised the way the daemon does."""
    record = daemon_pidfile.running_record(
        pid=4321,
        host=LOOPBACK,
        port=7424,
        started_at=1_700_000_000.5,
        tool_timeout_sec=30.0,
        version="0.0.0-test",
        runtime_fingerprint="fingerprint-under-test",
        python_executable=sys.executable,
        config=None,
        attach_token=TOKEN,
    )
    record.update(overrides)
    return json.dumps(record, indent=2, default=str)


def _write_pidfile(home: Path, document: str) -> Path:
    home.mkdir(parents=True, exist_ok=True)
    path = home / "daemon.pid"
    path.write_text(document, encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# (a) Document classification.
# --------------------------------------------------------------------------- #

def test_attach_parse_reads_a_bare_integer_as_a_legacy_running_daemon(relay):
    """A pre-schema daemon wrote nothing but its pid; it still classifies."""
    record = relay._parse_pidfile_document("4321")

    assert record == {
        "kind": "legacy",
        "schema": None,
        "state": "running",
        "pid": 4321,
        "fields": {"pid": 4321},
    }


def test_attach_parse_tolerates_whitespace_around_a_bare_integer(relay):
    """The daemon wrote-then-renamed, but a reader may still see stray newlines."""
    assert relay._parse_pidfile_document("  4321\n")["pid"] == 4321


def test_attach_parse_surfaces_the_current_schema_fields_verbatim(relay):
    """``fields`` is the relay's only route to host/port/timeout/attach token."""
    record = relay._parse_pidfile_document(_current_document())

    assert record["kind"] == "current"
    assert record["schema"] == relay._PIDFILE_SCHEMA
    assert record["state"] == "running"
    assert record["pid"] == 4321
    assert record["fields"]["attach_token"] == TOKEN
    assert record["fields"]["host"] == LOOPBACK
    assert record["fields"]["port"] == 7424
    assert record["fields"]["tool_timeout_sec"] == 30.0


def test_attach_parse_classifies_a_pre_schema_dict_as_legacy(relay):
    """A rich dict with no ``schema`` key predates the versioned contract."""
    document = json.dumps({"pid": 4321, "host": LOOPBACK, "port": 7424})

    record = relay._parse_pidfile_document(document)

    assert record["kind"] == "legacy"
    assert record["schema"] is None
    assert record["fields"]["host"] == LOOPBACK


def test_attach_parse_classifies_a_newer_schema_as_unsupported(relay):
    """A future daemon is readable enough to replace, never enough to trust."""
    document = json.dumps({"schema": relay._PIDFILE_SCHEMA + 1, "pid": 4321})

    record = relay._parse_pidfile_document(document)

    assert record["kind"] == "unsupported"
    assert record["schema"] == relay._PIDFILE_SCHEMA + 1


@pytest.mark.parametrize("document", [
    json.dumps({"schema": 1, "pid": 4321}),
    json.dumps({"schema": "2", "pid": 4321}),
    json.dumps({"schema": 1.5, "pid": 4321}),
])
def test_attach_parse_refuses_a_schema_value_no_release_ever_wrote(relay, document):
    """Neither current nor newer: refuse to classify rather than guess."""
    assert relay._parse_pidfile_document(document) is None


@pytest.mark.parametrize("document", [
    "",
    "   ",
    "\n\t ",
    "{not json",
    '{"schema": 2, "pid": 4321',
])
def test_attach_parse_treats_an_unreadable_document_as_absent(relay, document):
    """A mid-write or truncated file must read as absent, never as a daemon."""
    assert relay._parse_pidfile_document(document) is None


@pytest.mark.parametrize("document", ["null", "[4321]", '"4321"', "12.5", "true"])
def test_attach_parse_refuses_json_that_is_not_a_document(relay, document):
    """Valid JSON that is not an object carries no pidfile fields."""
    assert relay._parse_pidfile_document(document) is None


@pytest.mark.parametrize(("raw_pid", "expected"), [
    ("4321", 4321),      # a string pid coerces
    (4321.9, 4321),      # a float truncates, it does not round
    (None, None),        # an explicit null is absent, not zero
    ("not-a-pid", None),
    ([4321], None),
])
def test_attach_parse_coerces_the_pid_without_inventing_one(relay, raw_pid, expected):
    document = json.dumps({"schema": relay._PIDFILE_SCHEMA, "pid": raw_pid})

    assert relay._parse_pidfile_document(document)["pid"] == expected


def test_attach_parse_defaults_a_missing_pid_to_absent(relay):
    document = json.dumps({"schema": relay._PIDFILE_SCHEMA, "host": LOOPBACK})

    assert relay._parse_pidfile_document(document)["pid"] is None


@pytest.mark.parametrize("state", [None, "", 7, {"phase": "running"}])
def test_attach_parse_defaults_an_unusable_state_to_running(relay, state):
    """A state a reader cannot use must not silently read as draining."""
    document = json.dumps({"schema": relay._PIDFILE_SCHEMA, "pid": 4321, "state": state})

    assert relay._parse_pidfile_document(document)["state"] == "running"


def test_attach_parse_keeps_a_declared_state(relay):
    document = _current_document(state=daemon_pidfile.STATE_DRAINING)

    assert relay._parse_pidfile_document(document)["state"] == "draining"


# --------------------------------------------------------------------------- #
# (b) Exact mirror compatibility with the daemon-side authority.
# --------------------------------------------------------------------------- #

def _assert_mirrors(relay, raw: str) -> dict | None:
    """Feed ONE identical document to both parsers and compare every field.

    Both sides are compared on the same string so this assertion isolates the
    parser contract from file-I/O behavior; both file readers independently
    enforce UTF-8.
    """
    mine = relay._parse_pidfile_document(raw)
    theirs = daemon_pidfile.parse_pidfile_document(raw)
    if theirs is None:
        assert mine is None, f"relay classified a document the daemon refuses: {mine!r}"
        return None
    assert mine is not None, "relay refused a document the daemon classifies"
    assert mine["kind"] == theirs.kind
    assert mine["schema"] == theirs.schema
    assert mine["state"] == theirs.state
    assert mine["pid"] == theirs.pid
    assert mine["fields"] == theirs.fields
    return mine


def test_attach_mirror_pins_the_schema_constant_to_the_daemon_authority(relay):
    """The mirrored constant is what decides current vs unsupported on both ends."""
    assert relay._PIDFILE_SCHEMA == daemon_pidfile.PIDFILE_SCHEMA


def test_attach_mirror_agrees_on_a_daemon_written_running_document(relay, tmp_path):
    """The exact bytes ``write_pidfile`` publishes for a live daemon."""
    record = daemon_pidfile.running_record(
        pid=os.getpid(),
        host=LOOPBACK,
        port=7424,
        started_at=time.time(),
        tool_timeout_sec=45.0,
        version="0.0.0-test",
        runtime_fingerprint="fingerprint-under-test",
        python_executable=sys.executable,
        config=str(tmp_path / "daecore.toml"),
        attach_token=daemon_pidfile.mint_attach_token(),
        process_executable=sys.executable,
    )
    path = tmp_path / "daemon.pid"
    daemon_pidfile.write_pidfile(path, record)

    mirrored = _assert_mirrors(relay, path.read_text(encoding="utf-8"))

    assert mirrored["kind"] == "current"
    assert mirrored["state"] == daemon_pidfile.STATE_RUNNING
    assert mirrored["fields"]["attach_token"] == record["attach_token"]


def test_attach_mirror_agrees_on_a_transitioned_draining_document(relay, tmp_path):
    """A state transition rewrites the whole document; identity must survive."""
    path = tmp_path / "daemon.pid"
    daemon_pidfile.write_pidfile(path, daemon_pidfile.running_record(
        pid=os.getpid(),
        host=LOOPBACK,
        port=7424,
        started_at=time.time(),
        tool_timeout_sec=None,
        version="0.0.0-test",
        runtime_fingerprint="fingerprint-under-test",
        python_executable=sys.executable,
        config=None,
        attach_token=TOKEN,
    ))
    daemon_pidfile.transition_state(path, daemon_pidfile.STATE_DRAINING, pid=os.getpid())

    mirrored = _assert_mirrors(relay, path.read_text(encoding="utf-8"))

    assert mirrored["state"] == daemon_pidfile.STATE_DRAINING
    assert mirrored["fields"]["host"] == LOOPBACK
    assert mirrored["fields"]["attach_token"] == TOKEN


@pytest.mark.parametrize("document", [
    "4321",
    "  4321\n",
    "0",
    "-1",
    json.dumps({"pid": 4321, "host": LOOPBACK, "port": 7424, "version": "0.0.0"}),
    json.dumps({"pid": 4321, "state": "draining", "host": LOOPBACK}),
    json.dumps({"schema": 3, "pid": 4321, "host": LOOPBACK}),
    json.dumps({"schema": 99}),
    json.dumps({"schema": 1, "pid": 4321}),
    json.dumps({"schema": "2", "pid": 4321}),
    json.dumps({"schema": 2, "pid": "4321", "state": ""}),
    json.dumps({"schema": 2, "pid": None}),
    json.dumps({"schema": 2, "pid": 4321, "state": 7}),
    json.dumps([{"schema": 2, "pid": 4321}]),
    "null",
    "{not json",
    "",
    "   ",
])
def test_attach_mirror_agrees_field_for_field_across_every_document_shape(relay, document):
    """The battery the hand-maintained copy is pinned by.

    Every shape a released daemon wrote, plus the refusal branches where a
    drifting copy would otherwise disagree silently.
    """
    _assert_mirrors(relay, document)


# --------------------------------------------------------------------------- #
# Stub daemon harness (real sockets, ephemeral port).
# --------------------------------------------------------------------------- #

class _StubHandler(BaseHTTPRequestHandler):
    """Minimal stdlib daemon stand-in; subclasses implement ``do_POST``."""

    seen: list

    def log_message(self, *args):  # noqa: A003 - stdlib hook, silence the access log
        pass

    def do_GET(self):  # noqa: N802 - stdlib handler contract
        if self.path == '/health':
            self._reply_json(200, {
                'pid': 4321,
                'version': 'test',
                'drain': {},
            })
            return
        self._reply_json(404, {'error': 'not found'})

    def _record(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length).decode("utf-8") if length else ""
        try:
            body = json.loads(raw) if raw else None
        except ValueError:
            body = raw
        request = {
            "path": self.path,
            "token": self.headers.get("X-Daecore-Attach"),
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
    server = ThreadingHTTPServer((LOOPBACK, 0), handler_cls)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_address[0], server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


def _readiness_daemon(seen: list, payload: dict):
    class _Readiness(_StubHandler):
        def do_POST(self):
            self._record()
            self._reply_json(200, {"readiness": payload})

    _Readiness.seen = seen
    return _Readiness


def _refusing_daemon(seen: list, status: int, body: bytes, content_type: str):
    class _Refusing(_StubHandler):
        def do_POST(self):
            self._record()
            self._reply(status, body, content_type)

    _Refusing.seen = seen
    return _Refusing


# --------------------------------------------------------------------------- #
# (c) The authenticated readiness boundary.
# --------------------------------------------------------------------------- #

def test_attach_ready_authenticates_with_the_pidfile_token_and_returns_terminal_phase(
    relay, monkeypatch, tmp_path,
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
    relay, monkeypatch, tmp_path,
):
    """A failed boundary is an answer, not an error: the caller names the repair."""
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    seen: list = []
    failed = {
        "phase": "failed",
        "posture": "model-backed",
        "failure_class": "embedder_unavailable",
        "repair": "daecore models prepare",
        "detail": "no execution profile",
    }
    with _stub_daemon(_readiness_daemon(seen, failed)) as (host, port):
        _write_pidfile(tmp_path, _current_document(host=host, port=port))
        readiness = relay._wait_daemon_ready(host, port, 30.0)

    assert readiness == failed
    assert len(seen) == 1


def test_attach_ready_stops_polling_a_draining_daemon(
    relay, monkeypatch, tmp_path,
):
    """A known drain cannot become ready again in the current process."""
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    seen: list = []
    body = json.dumps({
        "error": "daemon draining",
        "state": "draining",
        "retryable": True,
    }).encode("utf-8")
    handler = _refusing_daemon(seen, 503, body, "application/json")
    with _stub_daemon(handler) as (host, port):
        _write_pidfile(tmp_path, _current_document(host=host, port=port))
        started = time.monotonic()
        readiness = relay._wait_daemon_ready(host, port, 30.0)
        elapsed = time.monotonic() - started

    assert readiness is None
    assert elapsed < 2.0
    assert len(seen) == 1


def test_attach_ready_stops_polling_during_maintenance(
    relay, monkeypatch, tmp_path,
):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    seen: list = []
    body = json.dumps({
        "kind": "daecore.lifecycle.maintenance",
        "error": "installation maintenance is active",
    }).encode("utf-8")
    handler = _refusing_daemon(seen, 503, body, "application/json")
    with _stub_daemon(handler) as (host, port):
        _write_pidfile(tmp_path, _current_document(host=host, port=port))
        started = time.monotonic()
        readiness = relay._wait_daemon_ready(host, port, 30.0)
        elapsed = time.monotonic() - started

    assert readiness is None
    assert elapsed < 2.0
    assert len(seen) == 1


def test_attach_ready_returns_the_last_non_terminal_phase_at_budget_expiry(
    relay, monkeypatch, tmp_path,
):
    """A daemon still starting yields its latest phase, never a silent None.

    Collapsing a known-but-non-terminal phase to None would hide a daemon that
    is progressing from one that never published a boundary at all.
    """
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    seen: list = []
    starting = {"phase": "starting", "posture": "unknown"}
    with _stub_daemon(_readiness_daemon(seen, starting)) as (host, port):
        _write_pidfile(tmp_path, _current_document(host=host, port=port))
        readiness = relay._wait_daemon_ready(host, port, 0.5)

    assert readiness == starting
    assert seen, "a non-terminal phase must keep polling within the budget"


@pytest.mark.parametrize(("label", "document"), [
    ("bare-int", "4321"),
    ("pre-schema-dict", json.dumps({"pid": 4321, "host": LOOPBACK, "port": 7424})),
    ("unsupported-schema", json.dumps({"schema": 99, "pid": 4321})),
])
def test_attach_ready_skips_the_boundary_for_an_untrusted_pidfile(
    relay, monkeypatch, tmp_path, label, document,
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
    relay, monkeypatch, tmp_path,
):
    """A current document missing its token cannot authenticate; it must not try."""
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    document = json.dumps({
        "schema": daemon_pidfile.PIDFILE_SCHEMA,
        "state": "running",
        "pid": 4321,
        "host": LOOPBACK,
        "port": 7424,
    })
    seen: list = []
    with _stub_daemon(_readiness_daemon(seen, {"phase": "ready"})) as (host, port):
        _write_pidfile(tmp_path, document)
        readiness = relay._wait_daemon_ready(host, port, 0.5)

    assert readiness is None
    assert seen == []


def test_attach_ready_never_sends_a_local_token_to_a_different_endpoint(
    relay, monkeypatch, tmp_path,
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
    relay, monkeypatch, tmp_path,
):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    _write_pidfile(tmp_path, _current_document())
    monkeypatch.setattr(
        relay, '_read_daemon_health',
        lambda *_a, **_k: {'pid': 9999, 'version': 'other', 'drain': {}},
    )
    monkeypatch.setattr(
        relay, 'urlopen',
        lambda *_a, **_k: pytest.fail('bearer token was sent to a reused port'),
    )

    assert relay._wait_daemon_ready(LOOPBACK, 7424, 0.1) is None


def test_local_identity_binds_health_pid_to_the_pidfile(relay, monkeypatch):
    monkeypatch.setattr(
        relay,
        '_read_daemon_health',
        lambda *_a, **_k: {
            'pid': 4242,
            'version': '0.2.0',
            'drain': {},
        },
    )
    monkeypatch.setattr(
        relay,
        '_read_pidfile_record',
        lambda: {
            'kind': 'current',
            'state': 'running',
            'fields': {
                'pid': 4242,
                'host': '127.0.0.1',
                'port': 7424,
            },
        },
    )

    assert relay._local_daemon_identity('127.0.0.1', 7424) is True

    monkeypatch.setattr(
        relay,
        '_read_daemon_health',
        lambda *_a, **_k: {
            'pid': 9999,
            'version': 'foreign',
            'drain': {},
        },
    )
    assert relay._local_daemon_identity('127.0.0.1', 7424) is False


def test_attachment_credentials_accept_equivalent_loopback_spellings(
    relay, monkeypatch, tmp_path,
):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    _write_pidfile(
        tmp_path,
        _current_document(host="localhost", port=7424),
    )
    monkeypatch.setattr(
        relay, '_read_daemon_health',
        lambda *_a, **_k: {'pid': 4321, 'version': 'test', 'drain': {}},
    )

    assert relay._attachment_credentials("127.0.0.1", 7424) == (
        "localhost", 7424, TOKEN,
    )


def test_attachment_credentials_reject_port_reuse_before_disclosing_the_token(
    relay, monkeypatch, tmp_path,
):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    _write_pidfile(tmp_path, _current_document(pid=4321))
    monkeypatch.setattr(
        relay, '_read_daemon_health',
        lambda *_a, **_k: {'pid': 9999, 'version': 'other', 'drain': {}},
    )

    assert relay._attachment_credentials('127.0.0.1', 7424) is None


def test_attach_ready_posts_to_the_endpoint_that_published_the_token(
    relay, monkeypatch, tmp_path,
):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    _write_pidfile(
        tmp_path,
        _current_document(host="::1", port=7424),
    )
    requested_urls: list[str] = []

    class _Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return (
                b'{"readiness":{"phase":"ready",'
                b'"posture":"model-free"}}'
            )

    def _urlopen(request, *, timeout):
        del timeout
        requested_urls.append(request.full_url)
        return _Response()

    monkeypatch.setattr(relay, 'urlopen', _urlopen)
    monkeypatch.setattr(
        relay, '_read_daemon_health',
        lambda *_a, **_k: {'pid': 4321, 'version': 'test', 'drain': {}},
    )

    assert relay._wait_daemon_ready("127.0.0.1", 7424, 1.0) == {
        "phase": "ready",
        "posture": "model-free",
    }
    assert requested_urls == ['http://[::1]:7424/attach/ready']


def test_attachment_credentials_reject_a_boolean_port(
    relay, monkeypatch, tmp_path,
):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    _write_pidfile(tmp_path, _current_document(port=True))

    assert relay._attachment_credentials("127.0.0.1", 1) is None


def test_attachment_credentials_reject_a_non_ascii_token(
    relay, monkeypatch, tmp_path,
):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    _write_pidfile(tmp_path, _current_document(attach_token="caf\u00e9"))

    assert relay._attachment_credentials("127.0.0.1", 7424) is None


def test_attachment_posts_to_the_endpoint_that_published_the_token(
    relay, monkeypatch,
):
    posts: list[tuple[str, int, str]] = []
    monkeypatch.setattr(
        relay,
        '_attachment_credentials',
        lambda *_args: ('::1', 7424, TOKEN),
    )

    def _post(host, port, path, _token, _payload, *, timeout):
        posts.append((host, port, path))
        if path == '/attach':
            return 200, {
                'attachment_id': 'attachment-under-test',
                'expires_in_sec': 90.0,
            }
        return 200, {}

    monkeypatch.setattr(relay, '_post_attachment', _post)
    attachment = relay._ConversationAttachment('127.0.0.1', 7424, 1.0)

    def _stop_after_acquire(_timeout):
        attachment._stop.set()
        return True

    monkeypatch.setattr(attachment._stop, 'wait', _stop_after_acquire)
    attachment._run()

    assert posts == [
        ('::1', 7424, '/attach'),
        ('::1', 7424, '/attach/release'),
    ]


def test_explicit_endpoint_attachment_worker_never_probes_or_spawns(relay, monkeypatch):
    attachment = relay._ConversationAttachment(
        'remote.example', 7424, 1.0, allow_spawn=False,
    )
    monkeypatch.setattr(
        relay,
        '_tcp_alive',
        lambda *_a, **_k: pytest.fail('explicit endpoint was locally probed'),
    )
    monkeypatch.setattr(
        relay,
        '_maybe_spawn_daemon',
        lambda *_a, **_k: pytest.fail('explicit endpoint was locally spawned'),
    )

    attachment._ensure_daemon()


def test_attach_ready_returns_within_its_budget_when_no_pidfile_appears(
    relay, monkeypatch, tmp_path,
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
    return relay._post_jsonrpc(
        f"http://{host}:{port}/mcp",
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
         "params": {"name": "recall", "arguments": {}}},
        session_id="session-under-test",
        timeout=timeout,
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
        frames, session_id = _post(relay, host, port)

    assert frames == [{"error": "server overloaded", "state": "running"}]
    assert session_id == "session-under-test"


def test_attach_unparseable_503_is_neither_drain_nor_a_forged_frame(relay):
    """A 503 with no JSON body yields no frames -- and no non-execution claim."""
    seen: list = []
    with _stub_daemon(
        _refusing_daemon(seen, 503, b"service unavailable", "text/plain"),
    ) as (host, port):
        frames, session_id = _post(relay, host, port)

    assert frames == []
    assert session_id == "session-under-test"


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


class _AttachmentHandler(BaseHTTPRequestHandler):
    token = ''
    seen: list[str] = []
    renewals = 0

    def do_GET(self):  # noqa: N802 - stdlib handler contract
        if self.path != '/health':
            self.send_response(404)
            self.end_headers()
            return
        body = json.dumps({
            'pid': os.getpid(),
            'version': 'test',
            'drain': {},
        }).encode('utf-8')
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):  # noqa: N802 - stdlib handler contract
        type(self).seen.append(self.path)
        payload = {}
        if self.headers.get('X-Daecore-Attach') != type(self).token:
            self.send_response(403)
        elif self.path == '/attach/renew':
            type(self).renewals += 1
            self.send_response(200)
            payload = {'expires_in_sec': 3.0}
        elif self.path == '/attach':
            self.send_response(200)
            payload = {
                'attachment_id': 'attachment-under-test',
                'expires_in_sec': 3.0,
            }
        elif self.path == '/attach/release':
            self.send_response(200)
        else:
            self.send_response(404)
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(json.dumps(payload).encode('utf-8'))

    def log_message(self, *_args):
        pass


@contextlib.contextmanager
def _attachment_daemon(seen: list[str], token: str):
    class Handler(_AttachmentHandler):
        pass

    Handler.token = token
    Handler.seen = seen
    Handler.renewals = 0
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_address[1], Handler
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


def _wait_for(predicate, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def test_conversation_attachment_acquires_renews_and_releases(
    monkeypatch, tmp_path,
):
    seen: list[str] = []
    token = 'session-token'
    with _attachment_daemon(seen, token) as (port, handler):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        daemon_pidfile.write_pidfile(
            tmp_path / 'daemon.pid',
            daemon_pidfile.running_record(
                pid=os.getpid(),
                host='127.0.0.1',
                port=port,
                started_at=time.time(),
                tool_timeout_sec=30.0,
                version='test',
                runtime_fingerprint='test',
                python_executable=sys.executable,
                config='test',
                attach_token=token,
            ),
        )
        attachment = mcp_relay._ConversationAttachment(
            '127.0.0.1', port, 1.0,
        )
        attachment.start()
        assert _wait_for(lambda: handler.renewals >= 1)
        attachment.close()

    assert seen[0] == '/attach'
    assert '/attach/renew' in seen
    assert seen[-1] == '/attach/release'


def test_conversation_attachment_reacquires_after_renewal_fails(monkeypatch):
    posts: list[tuple[str, str | None]] = []
    attachment = mcp_relay._ConversationAttachment('127.0.0.1', 7424, 1.0)
    monkeypatch.setattr(
        mcp_relay, '_attachment_credentials',
        lambda *_args: ('127.0.0.1', 7424, TOKEN),
    )

    def _post(_host, _port, path, _token, payload, *, timeout):
        posts.append((path, payload.get('attachment_id')))
        if path == '/attach':
            count = sum(item[0] == '/attach' for item in posts)
            if count == 2:
                attachment._stop.set()
            return 200, {'attachment_id': f'lease-{count}', 'expires_in_sec': 3.0}
        return (404, {}) if path == '/attach/renew' else (200, {})

    monkeypatch.setattr(mcp_relay, '_post_attachment', _post)
    monkeypatch.setattr(
        attachment._stop, 'wait', lambda _delay: attachment._stop.is_set(),
    )

    attachment._run()

    assert [path for path, _ in posts].count('/attach') == 2
    assert ('/attach/release', 'lease-1') in posts


def test_run_relay_releases_the_conversation_attachment_on_eof(monkeypatch):
    events: list[str] = []

    class _Attachment:
        def __init__(self, *_args, **_kwargs):
            events.append('init')

        def start(self):
            events.append('start')

        def close(self):
            events.append('close')

    monkeypatch.setattr(mcp_relay, '_ConversationAttachment', _Attachment)

    mcp_relay.run_relay(
        io.StringIO(''),
        io.StringIO(),
        url='http://127.0.0.1:7424/mcp',
        host='127.0.0.1',
        port=7424,
        timeout=1.0,
        spawn_timeout=1.0,
        hold_conversation=True,
        allow_spawn=True,
    )

    assert events == ['init', 'start', 'close']


def test_unavailable_attachment_boundary_backs_off_instead_of_busy_polling(
    monkeypatch,
):
    waits: list[float] = []
    monkeypatch.setattr(
        mcp_relay,
        '_attachment_credentials',
        lambda *_args, **_kwargs: None,
    )
    attachment = mcp_relay._ConversationAttachment(
        '127.0.0.1', 7424, 1.0,
    )
    def _wait(delay):
        waits.append(delay)
        if len(waits) >= 2:
            attachment._stop.set()
            return True
        return False

    monkeypatch.setattr(attachment, '_ensure_daemon', lambda: None)
    monkeypatch.setattr(attachment._stop, 'wait', _wait)

    attachment._run()

    assert waits == [0.5, 1.0]


@pytest.mark.parametrize('kind', ['launcher', 'relay'])
def test_pidfile_ipv6_host_is_bracketed(monkeypatch, tmp_path, kind):
    home = tmp_path / 'home'
    home.mkdir()
    payload = {'pid': 123, 'host': '::1', 'port': 7424}
    (home / 'daemon.pid').write_text(json.dumps(payload), encoding='utf-8')
    monkeypatch.setenv('DAECORE_HOME', str(home))
    monkeypatch.delenv('DAECORE_DAEMON_URL', raising=False)
    module = load_launcher(monkeypatch, tmp_path) if kind == 'launcher' else _load_relay()

    url, host, port, explicit = module._resolve_daemon_url()

    assert url == 'http://[::1]:7424/mcp'
    assert (host, port, explicit) == ('::1', 7424, False)


@pytest.mark.parametrize('kind', ['launcher', 'relay'])
def test_boolean_pidfile_port_falls_back_to_default(monkeypatch, tmp_path, kind):
    home = tmp_path / 'home'
    home.mkdir()
    payload = {'pid': 123, 'host': '127.0.0.1', 'port': True}
    (home / 'daemon.pid').write_text(json.dumps(payload), encoding='utf-8')
    monkeypatch.setenv('DAECORE_HOME', str(home))
    monkeypatch.setenv('DAECORE_DAEMON_PORT', '7424')
    monkeypatch.delenv('DAECORE_DAEMON_URL', raising=False)
    module = load_launcher(monkeypatch, tmp_path) if kind == 'launcher' else _load_relay()

    assert module._resolve_daemon_url() == (
        'http://127.0.0.1:7424/mcp', '127.0.0.1', 7424, False,
    )


@pytest.mark.parametrize('kind', ['launcher', 'relay'])
def test_out_of_range_default_port_is_refused(monkeypatch, tmp_path, kind):
    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(home))
    monkeypatch.setenv('DAECORE_DAEMON_PORT', '0')
    monkeypatch.delenv('DAECORE_DAEMON_URL', raising=False)
    module = load_launcher(monkeypatch, tmp_path) if kind == 'launcher' else _load_relay()

    with pytest.raises(ValueError, match='between 1 and 65535'):
        module._resolve_daemon_url()


@pytest.mark.parametrize('kind', ['launcher', 'relay'])
def test_invalid_explicit_endpoint_is_refused(monkeypatch, tmp_path, kind):
    monkeypatch.setenv('DAECORE_DAEMON_URL', 'http://127.0.0.1:0/mcp')
    module = load_launcher(monkeypatch, tmp_path) if kind == 'launcher' else _load_relay()

    with pytest.raises(ValueError, match='between 1 and 65535'):
        module._resolve_daemon_url()


def test_explicit_endpoint_recovery_never_starts_a_local_daemon(monkeypatch):
    relay_module = _load_relay()
    frame = {'jsonrpc': '2.0', 'id': 7, 'method': 'tools/list'}
    state = relay_module._RelayState()
    state.observe_downstream(frame)
    out = io.StringIO()
    monkeypatch.setattr(relay_module, '_tcp_alive', lambda *_a, **_k: False)
    monkeypatch.setattr(
        relay_module, '_maybe_spawn_daemon',
        lambda *_a, **_k: pytest.fail('explicit endpoint must not spawn'),
    )

    recovered = relay_module._recover_unreachable_daemon(
        'http://remote.example:7424/mcp', 'remote.example', 7424,
        frame, state, {'id': None, 'timeout': 5.0}, out, 5.0,
        allow_spawn=False,
    )

    assert recovered is False
    response = json.loads(out.getvalue())
    assert response['id'] == 7
    assert response['error']['code'] == -32000
    assert 'retry' in response['error']['message']


def test_native_free_relay_treats_non_utf8_pidfile_as_unreadable(
    monkeypatch, tmp_path,
):
    home = tmp_path / 'home'
    home.mkdir()
    (home / 'daemon.pid').write_bytes(b'\xff\xfe')
    monkeypatch.setenv('DAECORE_HOME', str(home))
    monkeypatch.delenv('DAECORE_DAEMON_URL', raising=False)
    relay_module = _load_relay()

    assert relay_module._read_pidfile_record() is None
    assert relay_module._resolve_daemon_url() == (
        'http://127.0.0.1:7424/mcp', '127.0.0.1', 7424, False,
    )
