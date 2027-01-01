"""Process liveness and termination through their public owners.

Real child processes prove the cross-platform contract; the Windows
process-object semantics are proved against real handles. The one Windows
fallback no real process can reproduce in a test, an undecidable process
wait, is injected through Win32 calls and exercised through the public
API. A platform that cannot pin a process, such as macOS,
is simulated.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time

import psutil
import pytest

from daecore.daemon import replacement, trust
from daecore.relay_support import processes


def _sleeping_child() -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def test_process_alive_tracks_a_real_child():
    child = _sleeping_child()
    try:
        assert processes.pid_is_alive(child.pid) is True
        child.kill()
        child.wait(timeout=60)
        assert processes.wait_for_process_exit(child.pid, timeout_sec=5.0) is True
        assert processes.pid_is_alive(child.pid) is False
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
        while processes.pid_is_alive(child.pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert processes.pid_is_alive(child.pid) is False
    finally:
        child.wait()


def test_nonpositive_pids_are_never_alive():
    assert processes.pid_is_alive(0) is False
    assert processes.pid_is_alive(-1) is False


def test_terminate_stops_a_proven_child_and_reports_its_exit():
    child = _sleeping_child()
    try:
        assert replacement.terminate(child.pid, processes.process_start_token(child.pid)) is True
        assert processes.pid_is_alive(child.pid) is False
    finally:
        child.kill()
        child.wait(timeout=60)


def test_terminate_never_signals_a_process_that_now_holds_the_pid():
    """Another start token on the PID means the proven daemon already exited."""
    child = _sleeping_child()
    try:
        assert replacement.terminate(child.pid, processes.process_start_token(os.getpid())) is True
        assert processes.pid_is_alive(child.pid) is True
    finally:
        child.kill()
        child.wait(timeout=60)


@pytest.mark.parametrize("start", [None, "not-a-start-token"])
def test_terminate_without_a_published_token_only_waits(monkeypatch, start):
    child = _sleeping_child()
    try:
        monkeypatch.setattr(processes, "wait_for_process_exit", lambda pid: not processes.pid_is_alive(pid))
        assert replacement.terminate(child.pid, start) is False
        assert processes.pid_is_alive(child.pid) is True
    finally:
        child.kill()
        child.wait(timeout=60)


def test_terminate_reports_a_reaped_daemon_as_stopped():
    child = _sleeping_child()
    start = processes.process_start_token(child.pid)
    child.kill()
    child.wait(timeout=60)
    assert replacement.terminate(child.pid, start) is True


@pytest.mark.parametrize("exits", [True, False])
def test_a_linux_process_nothing_can_pin_is_never_signalled(monkeypatch, exits):
    """A Linux kernel without process descriptors pins nothing, so the exit is only awaited."""
    from types import SimpleNamespace

    tokens = iter(["42000123", ""] if exits else [])
    # No pidfd_open, so nothing pins the process, and no kill: a signal would raise.
    monkeypatch.setattr(processes, "os", SimpleNamespace(name="posix"))
    monkeypatch.setattr(processes, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(processes, "process_start_token", lambda _pid: next(tokens, "42000123"))
    assert processes.stop_process(4321, "42000123", timeout=0.3) is exits


@pytest.mark.parametrize(("observed", "signalled", "stopped"), [
    # Its start still matches: it is signalled, and it is gone once its token reads as exited.
    (["42000123", ""], True, True),
    # It ignores the signal for the whole wait.
    (["42000123"], True, False),
    # The number now names another process: the one named has exited, and nothing is sent.
    (["99000999"], False, True),
    # Its start cannot be read: nothing proves which process the number names.
    ([None], False, False),
], ids=["stops", "survives", "number reused", "unobservable"])
def test_macos_signals_only_the_process_whose_start_it_just_read(monkeypatch, observed, signalled, stopped):
    """macOS has nothing that pins a process, so the start token is read right before the signal."""
    import signal
    from types import SimpleNamespace

    tokens, sent = iter(observed), []
    monkeypatch.setattr(processes, "os", SimpleNamespace(name="posix", kill=lambda pid, signum: sent.append((pid, signum))))
    monkeypatch.setattr(processes, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(processes, "process_start_token", lambda _pid: next(tokens, observed[-1]))
    assert processes.stop_process(4321, "42000123", timeout=0.3) is stopped
    assert sent == ([(4321, signal.SIGTERM)] if signalled else [])


def test_a_macos_process_that_exits_under_the_signal_reads_as_stopped(monkeypatch):
    from types import SimpleNamespace

    def gone(_pid, _signum):
        raise ProcessLookupError

    monkeypatch.setattr(processes, "os", SimpleNamespace(name="posix", kill=gone))
    monkeypatch.setattr(processes, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(processes, "process_start_token", lambda _pid: "42000123")
    assert processes.stop_process(4321, "42000123", timeout=0.3) is True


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
            assert processes.pid_is_alive(proc.pid) is False
        finally:
            proc.kill()
            proc.wait(timeout=60)

    def test_running_process_reads_alive(self):
        assert processes.pid_is_alive(os.getpid()) is True

    def test_pid_that_cannot_exist_reads_dead(self):
        assert processes.pid_is_alive(0x7FFFFFFC) is False

    def test_every_process_has_a_start_although_windows_hides_many(self):
        """Without administrator rights, a user may open only about half of them."""
        unread = [pid for pid in psutil.pids() if processes.process_start_token(pid) is None]
        # One that ended during the first look reads as ended now.
        assert [pid for pid in unread if processes.process_start_token(pid) is None] == []

    def test_a_hidden_process_has_its_true_start_and_its_end_stays_unproven(self, monkeypatch):
        def refuse(pid, **_kwargs):
            raise PermissionError(13, "Access is denied", None, 5)

        child = _sleeping_child()
        try:
            start = processes.process_start_token(child.pid)
            monkeypatch.setattr(processes, "pinned_windows_process", refuse)
            assert processes.process_start_token(child.pid) == start
        finally:
            child.kill()
            child.wait(timeout=60)
        assert processes.process_start_token(child.pid) is None
        assert processes.pid_is_alive(child.pid) is True

    def test_a_process_this_client_cannot_inspect_reads_alive(self):
        """ERROR_ACCESS_DENIED means the process exists but a sandboxed client
        cannot open it; the System process (pid 4) is such a process for an
        unelevated user and simply alive for an elevated one."""
        assert processes.pid_is_alive(4) is True


@pytest.fixture
def windows_kernel(monkeypatch):
    """Fault the Win32 calls, while the handle policy still runs."""
    import ctypes
    from types import SimpleNamespace
    from unittest.mock import Mock

    kernel = SimpleNamespace(
        OpenProcess=Mock(return_value=1234), CloseHandle=Mock(return_value=1),
        GetProcessTimes=Mock(return_value=1), WaitForSingleObject=Mock(return_value=0xFFFFFFFF),
        TerminateProcess=Mock(return_value=1), QueryFullProcessImageNameW=Mock(return_value=0),
        NtQuerySystemInformation=Mock(return_value=0xC0000001),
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
        monkeypatch.setattr(trust, "pidfile_record", lambda: SimpleNamespace(kind="current", fields=payload))
        monkeypatch.setattr(processes, "pid_is_alive", lambda pid: True)
        monkeypatch.setattr(identity, "tcp_alive", lambda *a: True)
        monkeypatch.setattr(trust, "daemon_health", lambda *a: dict(
            pid=123, version="test", drain={}, protocol_version=protocol.RELAY_PROTOCOL_VERSION,
        ))
        assert trust.daemon_trusted("127.0.0.1", 12345, explicit_url=False, adopt_compatible=True)
        windows_kernel.OpenProcess.assert_called_once_with(0x1000, False, 123)

    @pytest.mark.parametrize(("error", "alive"), [(87, False), (5, True), (8, True)],
                             ids=["no such process", "access denied", "another failure"])
    def test_only_a_pid_the_system_says_is_gone_reads_dead(self, monkeypatch, windows_kernel, error, alive):
        import ctypes

        windows_kernel.OpenProcess.return_value = 0
        monkeypatch.setattr(ctypes, "get_last_error", lambda: error)
        assert processes.pid_is_alive(123) is alive

    def test_undecidable_wait_stays_on_the_alive_side(self, windows_kernel):
        assert processes.pid_is_alive(123) is True
        windows_kernel.WaitForSingleObject.assert_called_once_with(1234, 0)
        windows_kernel.CloseHandle.assert_called_once_with(1234)
