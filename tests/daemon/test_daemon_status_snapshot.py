from __future__ import annotations

import json

import pytest

from daecore.daemon.status import (
    HEALTH_PROBE_TIMEOUT_SEC,
    build_snapshot,
)


def _pidfile(home, *, pid: int = 12345, host: str = "127.0.0.1") -> None:
    (home / "daemon.pid").write_text(
        json.dumps(
            {
                "schema": 2,
                "state": "running",
                "pid": pid,
                "host": host,
                "port": 7423,
                "version": "0.2.0",
                "runtime_fingerprint": "runtime-a",
                "started_at": 900.0,
                "attach_token": "token",
            }
        ),
        encoding="utf-8",
    )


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
    monkeypatch.setattr("daecore.daemon.filelock.pid_is_alive", lambda _pid: True)
    monkeypatch.setattr(
        "daecore.daemon.status._fetch_health",
        lambda _host, _port: {
            "pid": 12345,
            "version": "0.2.1",
            "drain": {"state": "active"},
            "models_warm": True,
            "accelerator": {"label": "CPU"},
        },
    )

    snapshot = build_snapshot(daecore_home=tmp_path, now=1000.0)

    assert snapshot["alive"] is True
    assert snapshot["version"] == "0.2.1"
    assert snapshot["models_warm"] is True


def test_live_pid_with_stale_heartbeat_still_gets_one_identity_probe(
    tmp_path,
    monkeypatch,
) -> None:
    _pidfile(tmp_path)
    (tmp_path / "daemon.last_seen").write_text(
        "1",
        encoding="utf-8",
    )
    monkeypatch.setattr("daecore.daemon.filelock.pid_is_alive", lambda _pid: True)
    calls = []

    def _health(host, port):
        calls.append((host, port))
        return {"pid": 12345, "version": "0.2.1", "drain": {"state": "active"}}

    monkeypatch.setattr("daecore.daemon.status._fetch_health", _health)

    snapshot = build_snapshot(daecore_home=tmp_path, now=1000.0)

    assert snapshot["alive"] is True
    assert snapshot["version"] == "0.2.1"
    assert calls == [("127.0.0.1", 7423)]


def test_live_pid_stays_visible_when_the_health_probe_times_out(
    tmp_path,
    monkeypatch,
) -> None:
    _pidfile(tmp_path)
    monkeypatch.setattr("daecore.daemon.filelock.pid_is_alive", lambda _pid: True)
    monkeypatch.setattr(
        "daecore.daemon.status._fetch_health",
        lambda *_args: (_ for _ in ()).throw(TimeoutError("busy")),
    )

    snapshot = build_snapshot(daecore_home=tmp_path, now=1000.0)

    assert snapshot["alive"] is True
    assert snapshot["health_error"] == "TimeoutError"


def test_health_probe_uses_the_bounded_one_second_budget(monkeypatch) -> None:
    from daecore.daemon.status import _fetch_health

    observed = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, _limit):
            return b'{"pid": 12345}'

    def _urlopen(_request, *, timeout):
        observed.append(timeout)
        return Response()

    monkeypatch.setattr("urllib.request.urlopen", _urlopen)

    assert _fetch_health("127.0.0.1", 7423) == {"pid": 12345}
    assert observed == [HEALTH_PROBE_TIMEOUT_SEC]


@pytest.mark.parametrize("payload", [b"[]", b"not-json"])
def test_health_probe_rejects_malformed_or_non_object_payloads(
    monkeypatch,
    payload,
) -> None:
    from daecore.daemon.status import _fetch_health

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, _limit):
            return payload

    monkeypatch.setattr("urllib.request.urlopen", lambda *_args, **_kwargs: Response())

    with pytest.raises(ValueError):
        _fetch_health("127.0.0.1", 7423)


def test_foreign_health_cannot_claim_the_daemon(tmp_path, monkeypatch) -> None:
    _pidfile(tmp_path)
    monkeypatch.setattr("daecore.daemon.filelock.pid_is_alive", lambda _pid: True)
    monkeypatch.setattr(
        "daecore.daemon.status._fetch_health",
        lambda *_args: {"pid": 999, "version": "foreign", "drain": {}},
    )

    snapshot = build_snapshot(daecore_home=tmp_path, now=1000.0)

    assert snapshot["alive"] is False
    assert snapshot["health_error"] == "daemon_identity_mismatch"


def test_legacy_pid_reuse_cannot_claim_a_running_daemon(tmp_path, monkeypatch) -> None:
    (tmp_path / "daemon.pid").write_text("12345", encoding="utf-8")
    monkeypatch.setattr("daecore.daemon.filelock.pid_is_alive", lambda _pid: True)
    monkeypatch.setattr(
        "daecore.daemon.status._fetch_health",
        lambda *_args: (_ for _ in ()).throw(AssertionError("must not probe")),
    )

    snapshot = build_snapshot(daecore_home=tmp_path, now=1000.0)

    assert snapshot["alive"] is False
    assert snapshot["health_error"] == "daemon_identity_unavailable"


def test_non_loopback_pidfile_endpoint_is_never_probed(tmp_path, monkeypatch) -> None:
    _pidfile(tmp_path, host="example.invalid")
    monkeypatch.setattr("daecore.daemon.filelock.pid_is_alive", lambda _pid: True)
    calls = []
    monkeypatch.setattr(
        "daecore.daemon.status._fetch_health",
        lambda *args: calls.append(args),
    )

    snapshot = build_snapshot(daecore_home=tmp_path, now=1000.0)

    assert calls == []
    assert snapshot["alive"] is True
    assert snapshot["health_error"] == "daemon_endpoint_not_loopback"


def test_non_object_health_response_is_an_explicit_identity_failure(
    tmp_path,
    monkeypatch,
) -> None:
    _pidfile(tmp_path)
    monkeypatch.setattr("daecore.daemon.filelock.pid_is_alive", lambda _pid: True)
    monkeypatch.setattr("daecore.daemon.status._fetch_health", lambda *_args: None)

    snapshot = build_snapshot(daecore_home=tmp_path, now=1000.0)

    assert snapshot["alive"] is False
    assert snapshot["health_error"] == "daemon_health_invalid"
