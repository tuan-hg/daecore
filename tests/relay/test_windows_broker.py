"""Windows Job Object escape for demand-started daemon processes."""
from __future__ import annotations

import json
import os
import subprocess
from types import SimpleNamespace

from tests.relay._support import load_relay


def test_broker_uses_the_base_interpreter_not_a_venv_redirector(
    monkeypatch, tmp_path,
):
    relay = load_relay("daecore_mcp_relay_broker_python")
    base = tmp_path / "python.exe"
    windowless = tmp_path / "pythonw.exe"
    base.write_bytes(b"")
    windowless.write_bytes(b"")
    monkeypatch.setattr(relay.sys, "_base_executable", str(base))
    monkeypatch.setattr(relay.sys, "executable", str(tmp_path / "venv" / "python.exe"))

    assert relay._broker_python() == windowless


def test_spawn_request_creation_prunes_only_stale_owned_residue(
    monkeypatch, tmp_path,
):
    relay = load_relay("daecore_mcp_relay_request_cleanup")
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    directory = tmp_path / "relay"
    directory.mkdir()
    stale = directory / ".daemon-spawn-old.json"
    fresh = directory / ".daemon-spawn-current.json"
    foreign = directory / "operator.json"
    for path in (stale, fresh, foreign):
        path.write_text("{}", encoding="utf-8")
    old = relay.time.time() - relay._SPAWN_REQUEST_STALE_SEC - 1
    os.utime(stale, (old, old))

    next_path = relay._spawn_request_path()

    assert not stale.exists()
    assert fresh.exists()
    assert foreign.exists()
    assert next_path.parent == directory
    assert next_path.name.startswith(".daemon-spawn-")


def test_job_hosted_spawn_uses_the_wmi_broker(monkeypatch, tmp_path):
    relay = load_relay("daecore_mcp_relay_job_route")
    boot_log = tmp_path / "daemon-boot.log"
    handle = boot_log.open("ab")
    captured: dict = {}

    monkeypatch.setattr(relay, "_windows_process_in_job", lambda: True)

    broker_process = object()

    def broker(cmd, *, env, cwd, boot_log_path):
        captured.update(
            cmd=cmd, env=env, cwd=cwd, boot_log_path=boot_log_path,
        )
        return True, broker_process

    monkeypatch.setattr(relay, "_spawn_via_windows_broker", broker)
    monkeypatch.setattr(
        subprocess,
        "Popen",
        lambda *_a, **_k: (_ for _ in ()).throw(
            AssertionError("a job-hosted process must not spawn directly")
        ),
    )

    accepted, process = relay.spawn_daemon_process(
        ["daemon", "serve"],
        env={"DAECORE_HOME": str(tmp_path)},
        cwd=str(tmp_path),
        boot_log=handle,
    )

    assert accepted is True
    assert process.process is broker_process
    assert captured["env"].pop(relay.SPAWN_OUTCOME_ENV) == str(process.path)
    process.close()
    assert handle.closed
    assert captured == {
        "cmd": ["daemon", "serve"],
        "env": {"DAECORE_HOME": str(tmp_path)},
        "cwd": str(tmp_path),
        "boot_log_path": str(boot_log),
    }


def test_job_broker_preparation_failure_is_a_clean_spawn_refusal(
    monkeypatch, tmp_path,
):
    relay = load_relay("daecore_mcp_relay_job_refusal")
    handle = (tmp_path / "daemon-boot.log").open("ab")
    monkeypatch.setattr(relay, "_windows_process_in_job", lambda: True)
    monkeypatch.setattr(
        relay,
        "_spawn_via_windows_broker",
        lambda *_a, **_k: (_ for _ in ()).throw(OSError("home is unavailable")),
    )

    accepted, process = relay.spawn_daemon_process(
        ["daemon", "serve"], env={}, cwd=None, boot_log=handle,
    )

    assert accepted is False
    assert process is None
    assert handle.closed


def test_wmi_command_exposes_only_the_private_request_path(
    monkeypatch, tmp_path,
):
    relay = load_relay("daecore_mcp_relay_wmi_request")
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    monkeypatch.setattr("shutil.which", lambda _name: "powershell.exe")
    observed: dict = {}

    def fake_run(args, **kwargs):
        request_files = list((tmp_path / "relay").glob(".daemon-spawn-*.json"))
        assert len(request_files) == 1
        observed["request"] = request_files[0]
        observed["payload"] = json.loads(
            request_files[0].read_text(encoding="utf-8")
        )
        observed["args"] = args
        observed["env"] = kwargs["env"]
        return SimpleNamespace(returncode=3)

    monkeypatch.setattr(subprocess, "run", fake_run)
    accepted, process = relay._spawn_via_windows_broker(
        ["daemon", "serve"],
        env={"DAECORE_PRIVATE_TEST_VALUE": "not-for-the-process-list"},
        cwd=str(tmp_path),
        boot_log_path=str(tmp_path / "daemon-boot.log"),
    )

    assert accepted is False
    assert process is None
    assert observed["payload"]["env"] == {
        "DAECORE_PRIVATE_TEST_VALUE": "not-for-the-process-list",
    }
    visible = " ".join(observed["args"]) + observed["env"][
        "DAECORE_WMI_SPAWN_COMMAND"
    ]
    assert "not-for-the-process-list" not in visible
    assert not observed["request"].exists()


def test_broker_consumes_request_and_spawns_the_exact_child(
    monkeypatch, tmp_path,
):
    relay = load_relay("daecore_mcp_relay_broker_child")
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    boot_log = tmp_path / "daemon-boot.log"
    request = relay._write_spawn_request(
        ["daemon", "serve", "--port", "7424"],
        env={"DAECORE_HOME": str(tmp_path), "TOKEN": "private"},
        cwd=str(tmp_path),
        boot_log_path=str(boot_log),
    )
    captured: dict = {}

    def fake_popen(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        assert kwargs["stderr"].closed is False
        return SimpleNamespace(pid=17)

    monkeypatch.setattr(subprocess, "Popen", fake_popen)

    assert relay._run_daemon_spawn_broker(request) == 0
    assert not request.exists(), "the environment-bearing request is one-shot"
    result = json.loads(
        relay._spawn_result_path(request).read_text(encoding="utf-8")
    )
    assert result == {"schema": 1, "accepted": True, "pid": 17}
    assert captured["cmd"] == ["daemon", "serve", "--port", "7424"]
    assert captured["kwargs"]["env"] == {
        "DAECORE_HOME": str(tmp_path), "TOKEN": "private",
    }
    assert captured["kwargs"]["cwd"] == str(tmp_path)
    assert captured["kwargs"]["stderr"].closed is True
    if os.name == "nt":
        flags = captured["kwargs"]["creationflags"]
        assert flags & subprocess.CREATE_NO_WINDOW
        assert flags & subprocess.CREATE_NEW_PROCESS_GROUP


def test_wmi_broker_returns_a_monitor_for_the_spawned_child(
    monkeypatch, tmp_path,
):
    relay = load_relay("daecore_mcp_relay_broker_monitor")
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    monkeypatch.setattr("shutil.which", lambda _name: "powershell.exe")
    monkeypatch.setattr(
        relay,
        "_WindowsPidProcess",
        lambda pid: SimpleNamespace(pid=pid, poll=lambda: None),
    )

    def fake_run(*_args, **_kwargs):
        request = next((tmp_path / "relay").glob(".daemon-spawn-*.json"))
        request.unlink()
        relay._write_spawn_result(request, pid=41)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", fake_run)

    accepted, process = relay._spawn_via_windows_broker(
        ["daemon", "serve"], env={}, cwd=None, boot_log_path=None,
    )

    assert accepted is True
    assert process.pid == 41
    assert not list((tmp_path / "relay").glob(".daemon-spawn-*.json"))


def test_broker_refuses_and_removes_a_malformed_request(tmp_path):
    relay = load_relay("daecore_mcp_relay_bad_broker_request")
    request = tmp_path / ".daemon-spawn-invalid.json"
    request.write_text('{"schema": 1, "cmd": []}', encoding="utf-8")

    assert relay._run_daemon_spawn_broker(request) == 2
    assert not request.exists()
