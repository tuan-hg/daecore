from __future__ import annotations

from tests.daemon.test_daemon_status_snapshot import _pidfile


def test_runtime_fields_come_from_the_single_health_response(tmp_path, monkeypatch) -> None:
    _pidfile(tmp_path, pid=9)
    monkeypatch.setattr("daecore.daemon.filelock.pid_is_alive", lambda _pid: True)
    monkeypatch.setattr(
        "daecore.daemon.status._fetch_health",
        lambda *_args: {
            "pid": 9,
            "version": "test",
            "drain": {"state": "active"},
            "models_warm": True,
            "accelerator": {"label": "DirectML"},
            "attachments": {"keep_running": False},
            "readiness": {"phase": "ready", "posture": "full"},
            "execution_profile": {"mode": "gpu"},
        },
    )

    from daecore.daemon.status import build_snapshot

    snapshot = build_snapshot(daecore_home=tmp_path)
    assert snapshot["models_warm"] is True
    assert snapshot["accelerator"]["label"] == "DirectML"
    assert snapshot["attachments"] == {"keep_running": False}
    assert snapshot["readiness"]["phase"] == "ready"
    assert snapshot["execution_profile"]["mode"] == "gpu"


def test_runtime_fields_are_unknown_when_stopped(tmp_path) -> None:
    from daecore.daemon.status import build_snapshot

    snapshot = build_snapshot(daecore_home=tmp_path)
    assert snapshot["models_warm"] is None
    assert snapshot["accelerator"] is None
    assert snapshot["attachments"] is None
    assert snapshot["readiness"] is None
