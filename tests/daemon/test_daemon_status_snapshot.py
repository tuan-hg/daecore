from __future__ import annotations

import io
import json
import os
import subprocess
import sys

import pytest

from daecore.daemon.status import (
    HEALTH_PROBE_TIMEOUT_SEC,
    build_snapshot,
)


def _pidfile(home, *, pid: int = 12345, host: str = "127.0.0.1", token="token") -> None:
    (home / "daemon.pid").write_text(
        json.dumps(
            {
                "schema": 3,
                "state": "running",
                "pid": pid,
                "host": host,
                "port": 7423,
                "version": "0.2.0",
                "runtime_fingerprint": "runtime-a",
                "started_at": 900.0,
                "attach_token": token,
                "tls_certificate": "fixture-certificate",
            }
        ),
        encoding="utf-8",
    )


def _serve_health(monkeypatch, payload):
    """Feed wire bytes through the real health decoder and snapshot identity check."""
    from daecore.relay_support import identity

    seen = []
    monkeypatch.setattr(identity, "credential_header_detail", lambda *a, **kw: ({}, None))

    def urlopen(request, *, timeout, certificate=None):
        seen.append((request.host, timeout))
        if isinstance(payload, Exception):
            raise payload
        response = io.BytesIO(json.dumps(payload).encode())
        response.status = 200
        return response

    monkeypatch.setattr("daecore.relay_support.identity.urlopen", urlopen)
    return seen


def test_empty_home_is_bounded_and_does_not_create_files(tmp_path) -> None:
    before = tuple(tmp_path.iterdir())
    snapshot = build_snapshot(daecore_home=tmp_path, now=1000.0)
    assert snapshot["alive"] is False
    assert snapshot["pid"] is None
    assert snapshot["health_error"] is None
    assert tuple(tmp_path.iterdir()) == before


def test_live_pid_without_heartbeat_still_gets_one_identity_probe(
    tmp_path,
    monkeypatch,
) -> None:
    _pidfile(tmp_path)
    monkeypatch.setattr("daecore.relay_support.processes.pid_is_alive", lambda _pid: True)
    _serve_health(monkeypatch, {
            "pid": 12345,
            "version": "0.2.1",
            "drain": {"state": "active"},
            "models_warm": True,
            "accelerator": {"label": "CPU"},
        })

    snapshot = build_snapshot(daecore_home=tmp_path, now=1000.0)

    assert snapshot["alive"] is True
    assert snapshot["version"] == "0.2.1"
    assert snapshot["models_warm"] is True


@pytest.mark.skipif(os.name != "nt", reason="a Windows process object outlives its exit")
def test_a_daemon_that_exited_reads_stopped_while_a_handle_keeps_its_pid(tmp_path, monkeypatch) -> None:
    daemon = subprocess.Popen([sys.executable, "-c", "pass"])
    daemon.wait(timeout=60)
    _pidfile(tmp_path, pid=daemon.pid)
    # A listener answering on the old port must not bring a stopped daemon back.
    probed = _serve_health(monkeypatch, {"pid": daemon.pid, "version": "0.2.1", "drain": {"state": "active"}})

    assert build_snapshot(daecore_home=tmp_path, now=1000.0)["alive"] is False
    assert probed == []


@pytest.mark.skipif(os.name != "nt", reason="the System process refuses inspection")
def test_a_daemon_that_cannot_be_inspected_still_gets_its_identity_probe(tmp_path, monkeypatch) -> None:
    _pidfile(tmp_path, pid=4)
    _serve_health(monkeypatch, {"pid": 4, "version": "0.2.1", "drain": {"state": "active"}})

    assert build_snapshot(daecore_home=tmp_path, now=1000.0)["alive"] is True


def test_live_pid_with_stale_heartbeat_still_gets_one_identity_probe(tmp_path, monkeypatch):
    _pidfile(tmp_path)
    (tmp_path / "daemon.last_seen").write_text("1", encoding="utf-8")
    monkeypatch.setattr("daecore.relay_support.processes.pid_is_alive", lambda pid: True)
    calls = _serve_health(monkeypatch, {"pid": 12345, "version": "0.2.1", "drain": {"state": "active"}})
    snapshot = build_snapshot(daecore_home=tmp_path, now=1000.0)
    assert snapshot["alive"] is True
    assert snapshot["version"] == "0.2.1"
    assert calls == [("127.0.0.1:7423", HEALTH_PROBE_TIMEOUT_SEC)]


def test_live_pid_stays_visible_when_the_health_probe_times_out(
    tmp_path,
    monkeypatch,
) -> None:
    _pidfile(tmp_path)
    monkeypatch.setattr("daecore.relay_support.processes.pid_is_alive", lambda _pid: True)
    _serve_health(monkeypatch, TimeoutError("busy"))

    snapshot = build_snapshot(daecore_home=tmp_path, now=1000.0)

    assert snapshot["alive"] is True
    assert snapshot["health_error"] == "TimeoutError"


@pytest.mark.parametrize("reason, alive, error", [
    ("timed-out", True, "TimeoutError"),
    ("unreachable", False, "daemon_credential_unproven"),
    ("unproven", False, "daemon_credential_unproven"),
    ("malformed", False, "daemon_credential_unproven"),
    ("no-route", False, "daemon_credential_unproven"),
])
def test_only_a_listener_out_of_time_keeps_an_unproven_daemon_visible(tmp_path, monkeypatch, reason, alive, error):
    from daecore.relay_support import identity

    monkeypatch.setattr(identity, "credential_header_detail", lambda *_a, **_k: (None, reason))
    _pidfile(tmp_path, token="run-secret")
    monkeypatch.setattr("daecore.relay_support.processes.pid_is_alive", lambda _pid: True)
    snapshot = build_snapshot(daecore_home=tmp_path, now=1000.0)
    assert snapshot["alive"] is alive
    assert snapshot["health_error"] == error


def test_health_probe_uses_the_bounded_one_second_budget(monkeypatch, tmp_path):
    _pidfile(tmp_path)
    monkeypatch.setattr("daecore.relay_support.processes.pid_is_alive", lambda pid: True)
    observed = _serve_health(monkeypatch, {"pid": 12345, "version": "0.2.1", "drain": {}})
    assert build_snapshot(daecore_home=tmp_path)["alive"] is True
    assert observed == [("127.0.0.1:7423", HEALTH_PROBE_TIMEOUT_SEC)]


def test_health_probe_mints_a_ticket_from_the_pidfile_secret(monkeypatch, tmp_path) -> None:

    from daecore.relay_support import protocol

    seen = []

    class Response:
        status = 200

        def __init__(self, body: bytes) -> None:
            self._body = body

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, _limit):
            return self._body

    def _urlopen(request, *, timeout, certificate=None, on_connect=None):
        if request.selector.endswith(protocol.ATTACH_ROUTE_CHALLENGE):
            client_nonce = json.loads(request.data.decode())["nonce"]
            return Response(json.dumps({
                "nonce": protocol.challenge_answer("run-secret", client_nonce, 0),
            }).encode())
        seen.append(request.get_header("Authorization"))
        return Response(b'{"pid": 12345}')

    monkeypatch.setattr("daecore.relay_support.identity.urlopen", _urlopen)

    monkeypatch.setattr("daecore.relay_support.processes.pid_is_alive", lambda pid: True)
    _pidfile(tmp_path, token="run-secret")
    build_snapshot(daecore_home=tmp_path)
    assert len(seen) == 1
    assert protocol.parse_ticket(seen[0].split(" ", 1)[1]) is not None


def test_health_probe_reports_an_unproven_listener_instead_of_reading_its_public_tier(
    monkeypatch, tmp_path,
) -> None:

    from daecore.relay_support import protocol

    seen = []

    class Response:
        status = 200

        def __init__(self, body: bytes) -> None:
            self._body = body

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, _limit):
            return self._body

    def _urlopen(request, *, timeout, certificate=None, on_connect=None):
        if request.selector.endswith(protocol.ATTACH_ROUTE_CHALLENGE):
            client_nonce = json.loads(request.data.decode())["nonce"]
            return Response(json.dumps({
                "nonce": protocol.challenge_answer("squatter", client_nonce, 0),
            }).encode())
        seen.append(request.get_header("Authorization"))
        return Response(b'{"pid": 12345}')

    monkeypatch.setattr("daecore.relay_support.identity.urlopen", _urlopen)

    # A listener that cannot prove the secret its pidfile publishes is a fact
    # about the daemon, not a reason to read its public tier as if healthy.
    _pidfile(tmp_path, token="run-secret")
    monkeypatch.setattr("daecore.relay_support.processes.pid_is_alive", lambda pid: True)
    snapshot = build_snapshot(daecore_home=tmp_path)
    assert snapshot["alive"] is False
    assert snapshot["health_error"] == "daemon_credential_unproven"
    assert seen == []


@pytest.mark.parametrize("payload", [b"[]", b"null", b"not-json"])
def test_health_probe_rejects_malformed_or_non_object_payloads(
    monkeypatch,
    payload, tmp_path,
) -> None:

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, _limit):
            return payload

    monkeypatch.setattr("daecore.relay_support.identity.urlopen", lambda *_args, **_kwargs: Response())

    from daecore.relay_support import identity

    _pidfile(tmp_path)
    monkeypatch.setattr(identity, "credential_header_detail", lambda *a, **kw: ({}, None))
    monkeypatch.setattr("daecore.relay_support.processes.pid_is_alive", lambda pid: True)
    snapshot = build_snapshot(daecore_home=tmp_path)
    assert snapshot["alive"] is False
    assert snapshot["health_error"] == "daemon_health_invalid"


def test_foreign_health_cannot_claim_the_daemon(tmp_path, monkeypatch) -> None:
    _pidfile(tmp_path)
    monkeypatch.setattr("daecore.relay_support.processes.pid_is_alive", lambda _pid: True)
    _serve_health(monkeypatch, {"pid": 999, "version": "foreign", "drain": {}})

    snapshot = build_snapshot(daecore_home=tmp_path, now=1000.0)

    assert snapshot["alive"] is False
    assert snapshot["health_error"] == "daemon_identity_mismatch"


def test_a_pre_schema_pidfile_never_claims_a_running_daemon(tmp_path, monkeypatch) -> None:
    """A bare-integer pidfile is not a record even when that pid is alive:
    its endpoint is never probed, and the snapshot still says a pidfile is
    present that this runtime cannot read, so status does not report an
    empty home."""
    (tmp_path / "daemon.pid").write_text("12345", encoding="utf-8")
    monkeypatch.setattr("daecore.relay_support.processes.pid_is_alive", lambda _pid: True)
    _serve_health(monkeypatch, AssertionError("must not probe"))

    snapshot = build_snapshot(daecore_home=tmp_path, now=1000.0)

    assert snapshot["alive"] is False
    assert snapshot["pid"] is None
    assert snapshot["health_error"] == "daemon_pidfile_unreadable"


def test_non_loopback_pidfile_endpoint_is_never_probed(tmp_path, monkeypatch) -> None:
    _pidfile(tmp_path, host="example.invalid")
    monkeypatch.setattr("daecore.relay_support.processes.pid_is_alive", lambda _pid: True)
    calls = _serve_health(monkeypatch, {})

    snapshot = build_snapshot(daecore_home=tmp_path, now=1000.0)

    assert calls == []
    assert snapshot["alive"] is True
    assert snapshot["health_error"] == "daemon_endpoint_not_loopback"


@pytest.mark.parametrize("token", [None, ""])
def test_a_missing_pidfile_secret_refuses_before_health_read(tmp_path, monkeypatch, token):
    _pidfile(tmp_path, token=token)
    monkeypatch.setattr("daecore.relay_support.processes.pid_is_alive", lambda pid: True)
    seen = _serve_health(monkeypatch, AssertionError("must not probe"))
    snapshot = build_snapshot(daecore_home=tmp_path)
    assert snapshot["alive"] is False
    assert snapshot["health_error"] == "daemon_identity_unavailable"
    assert seen == []
