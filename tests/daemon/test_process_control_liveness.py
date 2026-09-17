"""Process liveness and termination through the process-control owner.

Real child processes prove the cross-platform contract; the Windows
process-object semantics are proved against real handles. Two Windows
fallbacks that no real process can reproduce in a test (an undecidable
process wait and a termination that ``os.kill`` cannot deliver) are pinned
on the owner's internal seams and are the only private names reached here.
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


@pytest.mark.skipif(os.name != "nt", reason="Windows fallbacks no real process reproduces")
class WindowsInternalSeamTests:
    """Internal seams of the owner: the only private names this suite reaches."""

    def test_executable_lookup_keeps_the_query_only_access_mask(self, monkeypatch):
        # The liveness path widened its mask to add SYNCHRONIZE. Every other
        # handle consumer must keep asking for only what it reads: a wider
        # mask fails with ACCESS_DENIED on a sandboxed client and silently
        # loses the interpreter evidence a pidfile without one relies on.
        import ctypes

        requested: list[int] = []
        real_windll = ctypes.WinDLL

        class _Recording:
            def __init__(self, name, **kwargs):
                self._real = real_windll(name, **kwargs)

            def OpenProcess(self, access, inherit, pid):  # noqa: N802 - Win32 name
                requested.append(access)
                return 0

            def __getattr__(self, name):
                return getattr(self._real, name)

        monkeypatch.setattr(ctypes, "WinDLL", _Recording)

        assert control._process_executable(123) is None
        assert requested == [control._PROCESS_QUERY_LIMITED_INFORMATION]

    def test_undecidable_wait_stays_on_the_alive_side(self, monkeypatch):
        # WAIT_FAILED (or any unrecognised wait result) proves nothing. Reporting
        # dead there would let a second daemon spawn past the pidfile ownership
        # check; reporting alive only costs another wait.
        monkeypatch.setattr(control, "_windows_liveness_handle_with_error", lambda pid: (1234, 0))
        monkeypatch.setattr(control, "_close_windows_handle", lambda _handle: None)
        monkeypatch.setattr(control, "_windows_process_object_exited", lambda _handle: None)

        assert control.process_alive(123)

    def test_terminate_uses_the_windows_fallback_when_sigterm_does_not_stop(self, monkeypatch):
        wait_results = iter([False, True])
        calls = []
        monkeypatch.setattr(
            os, "kill", lambda pid, sig: (_ for _ in ()).throw(OSError("access denied")),
        )
        monkeypatch.setattr(
            control, "wait_for_process_exit", lambda pid, timeout_sec: next(wait_results),
        )
        monkeypatch.setattr(
            control, "_terminate_pid_windows", lambda pid: calls.append(("windows", pid)) or True,
        )

        assert control.terminate(4321) is True
        assert calls == [("windows", 4321)]

    def test_taskkill_fallback_never_opens_a_console_window(self, monkeypatch):
        captured = {}
        monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)

        def fake_run(command, **kwargs):
            captured.update(command=command, kwargs=kwargs)
            return type("Completed", (), {"returncode": 0})()

        monkeypatch.setattr(subprocess, "run", fake_run)

        assert control._taskkill_pid_windows(4321) is True
        assert captured["command"] == ["taskkill", "/PID", "4321", "/T", "/F"]
        assert captured["kwargs"]["creationflags"] == 0x08000000
