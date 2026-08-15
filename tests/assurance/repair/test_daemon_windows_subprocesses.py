from __future__ import annotations

import subprocess
from types import SimpleNamespace

import pytest


def test_daemon_repairs_do_not_allocate_windows_consoles(monkeypatch):
    from daecore.assurance.repair.actions import daemon

    calls: list[tuple[list[str], dict[str, object]]] = []
    monkeypatch.setattr(daemon.sys, "platform", "win32")
    monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)

    def _run(command, **kwargs):
        calls.append((command, kwargs))
        if command[0] == "tasklist":
            return SimpleNamespace(returncode=0, stdout="pythonw.exe 1234")
        if command[0] == "netstat":
            return SimpleNamespace(
                returncode=0,
                stdout="TCP 127.0.0.1:7424 0.0.0.0:0 LISTENING 1234",
            )
        return SimpleNamespace(returncode=0, stdout="")

    monkeypatch.setattr(daemon.subprocess, "run", _run)

    assert daemon._pid_exists(1234)
    assert daemon._find_pid_owning_port("127.0.0.1", 7424) == 1234

    monkeypatch.setattr(daemon.os, "kill", lambda *_args: None)
    ticks = iter((0.0, 1.0, 2.0, 3.0))
    monkeypatch.setattr(daemon.time, "monotonic", lambda: next(ticks))
    with pytest.raises(RuntimeError, match="did not exit"):
        daemon._terminate_pid(1234, timeout=0.0)

    assert {command[0] for command, _kwargs in calls} == {
        "tasklist",
        "taskkill",
        "netstat",
    }
    assert all(
        kwargs["creationflags"] == subprocess.CREATE_NO_WINDOW
        for _command, kwargs in calls
    )
