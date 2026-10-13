"""Process liveness and termination through the process-control owner.

Real child processes prove the cross-platform contract; the Windows
process-object semantics are proved against real handles. Two Windows
fallbacks that no real process can reproduce in a test (an undecidable
process wait and a termination that ``os.kill`` cannot deliver) are injected
through Win32 calls and exercised through the public process-control API.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time

import pytest

from daecore.daemon import process_control as control


def _sleeping_child() -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def test_process_alive_tracks_a_real_child():
    child = _sleeping_child()
    try:
        assert control.process_alive(child.pid) is True
        child.kill()
        child.wait(timeout=60)
        assert control.wait_for_process_exit(child.pid, timeout_sec=5.0) is True
        assert control.process_alive(child.pid) is False
    finally:
        child.kill()
        child.wait(timeout=60)


def test_an_exited_child_no_one_has_waited_on_is_not_alive():
    """A stopped child stays addressable until its parent reaps it.

    On POSIX ``os.kill(pid, 0)`` keeps succeeding for that process, so a
    caller holding only the pid would read a daemon it spawned as running
    long after it stopped. Nothing here waits on the child before asking,
    which is exactly the position such a caller is in.
    """
    child = _sleeping_child()
    try:
        child.kill()
        deadline = time.monotonic() + 10.0
        while control.process_alive(child.pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert control.process_alive(child.pid) is False
    finally:
        child.wait()


def test_nonpositive_pids_are_never_alive():
    assert control.process_alive(0) is False
    assert control.process_alive(-1) is False


def test_terminate_stops_a_proven_child_and_reports_its_exit():
    child = _sleeping_child()
    try:
        assert control.terminate(child.pid) is True
        assert control.process_alive(child.pid) is False
    finally:
        child.kill()
        child.wait(timeout=60)


@pytest.mark.skipif(os.name != "nt", reason="Windows process-object semantics")
class WindowsProcessObjectTests:
    def test_exited_process_whose_handle_is_still_open_reads_dead(self):
        """Windows keeps the process object and pid valid while any handle stays
        open, so ``OpenProcess`` succeeding is not liveness. ``Popen`` holds its
        handle past ``wait()``, which reproduces the state exactly."""
        proc = subprocess.Popen([sys.executable, "-c", "pass"])
        try:
            proc.wait(timeout=60)
            assert proc.returncode is not None
            assert control.process_alive(proc.pid) is False
        finally:
            proc.kill()
            proc.wait(timeout=60)

    def test_running_process_reads_alive(self):
        assert control.process_alive(os.getpid()) is True

    def test_pid_that_cannot_exist_reads_dead(self):
        assert control.process_alive(0x7FFFFFFC) is False

    def test_a_process_this_client_cannot_inspect_reads_alive(self):
        """ERROR_ACCESS_DENIED means the process exists but a sandboxed client
        cannot open it; the System process (pid 4) is such a process for an
        unelevated user and simply alive for an elevated one."""
        assert control.process_alive(4) is True


@pytest.fixture
def windows_kernel(monkeypatch):
    """Fault the Win32 calls, while process-control's handle policy still runs."""
    import ctypes
    from types import SimpleNamespace
    from unittest.mock import Mock

    kernel = SimpleNamespace(
        OpenProcess=Mock(return_value=1234), CloseHandle=Mock(return_value=1),
        WaitForSingleObject=Mock(return_value=0xFFFFFFFF),
        TerminateProcess=Mock(return_value=1),
    )
    monkeypatch.setattr(ctypes, "WinDLL", lambda *a, **kw: kernel)
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(kernel32=kernel))
    return kernel


@pytest.mark.skipif(os.name != "nt", reason="Windows process API fault injection")
class WindowsApiFailureTests:
    def test_executable_lookup_keeps_the_query_only_access_mask(self, monkeypatch, windows_kernel):
        from types import SimpleNamespace

        from daecore.config import authority_config_path
        from daecore.relay_support import identity, protocol

        windows_kernel.OpenProcess.return_value = 0
        payload = dict(pid=123, host="127.0.0.1", port=12345,
                       config=str(authority_config_path()))
        monkeypatch.setattr(control, "pidfile_record", lambda: SimpleNamespace(kind="current", fields=payload))
        monkeypatch.setattr(control, "process_alive", lambda pid: True)
        monkeypatch.setattr(identity, "tcp_alive", lambda *a: True)
        monkeypatch.setattr(control, "daemon_health", lambda *a: dict(
            pid=123, version="test", drain={}, protocol_version=protocol.RELAY_PROTOCOL_VERSION,
        ))
        assert control.daemon_trusted("127.0.0.1", 12345, explicit_url=False, adopt_compatible=True)
        windows_kernel.OpenProcess.assert_called_once_with(0x1000, False, 123)

    def test_undecidable_wait_stays_on_the_alive_side(self, windows_kernel):
        assert control.process_alive(123) is True
        windows_kernel.WaitForSingleObject.assert_called_once_with(1234, 0)
        windows_kernel.CloseHandle.assert_called_once_with(1234)

    def test_terminate_uses_the_windows_fallback_when_sigterm_does_not_stop(self, monkeypatch, windows_kernel):
        from unittest.mock import Mock

        monkeypatch.setattr(os, "kill", Mock(side_effect=OSError("access denied")))
        monkeypatch.setattr(control, "wait_for_process_exit", Mock(side_effect=[False, True]))
        assert control.terminate(4321) is True
        windows_kernel.OpenProcess.assert_called_once_with(0x0001, False, 4321)
        windows_kernel.TerminateProcess.assert_called_once_with(1234, 1)
        windows_kernel.CloseHandle.assert_called_once_with(1234)

    def test_taskkill_fallback_never_opens_a_console_window(self, monkeypatch, windows_kernel):
        from unittest.mock import Mock

        captured = {}
        monkeypatch.setattr(os, "kill", Mock(side_effect=OSError("access denied")))
        monkeypatch.setattr(control, "wait_for_process_exit", Mock(side_effect=[False, True]))
        windows_kernel.OpenProcess.return_value = 0
        monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)

        def fake_run(command, **kwargs):
            captured.update(command=command, kwargs=kwargs)
            return type("Completed", (), {"returncode": 0})()

        monkeypatch.setattr(subprocess, "run", fake_run)
        assert control.terminate(4321) is True
        from daecore.subprocesses import executable_path

        assert captured["command"] == [executable_path("taskkill"), "/PID", "4321", "/T", "/F"]
        assert captured["kwargs"]["creationflags"] == 0x08000000
