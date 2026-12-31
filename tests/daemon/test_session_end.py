"""The service hears the end of the user's session: through a window on Windows, elsewhere through signals."""
from __future__ import annotations

import os
import signal
import threading

import pytest

from daecore.daemon_process import session_end

windows_only = pytest.mark.skipif(os.name != 'nt', reason='Windows session messages')
QUERY_END_SESSION, END_SESSION = 0x0011, 0x0016


def _user32():
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.WinDLL('user32')
    user32.FindWindowExW.argtypes = [wintypes.HWND, wintypes.HWND, wintypes.LPCWSTR, wintypes.LPCWSTR]
    user32.FindWindowExW.restype = wintypes.HWND
    user32.SendMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    user32.SendMessageW.restype = ctypes.c_ssize_t
    return user32


def _own_window():
    """This process's top-level window; a running installation has one of the same class."""
    import ctypes
    from ctypes import wintypes

    user32, window, owner = _user32(), None, wintypes.DWORD()
    while window := user32.FindWindowExW(None, window, session_end.WINDOW_CLASS, None):
        user32.GetWindowThreadProcessId(wintypes.HWND(window), ctypes.byref(owner))
        if owner.value == os.getpid():
            return window
    return None


@windows_only
def test_the_window_runs_the_stop_before_it_answers_that_the_session_may_end():
    ran = []
    with session_end.heard(lambda: ran.append(threading.current_thread().name)):
        window, send = _own_window(), _user32().SendMessageW
        assert send(window, QUERY_END_SESSION, 0, 0) == 1  # Daecore never holds up a restart.
        send(window, END_SESSION, 0, 0)  # The session goes on after all.
        assert ran == []
        send(window, END_SESSION, 1, 0)
        assert ran == ['daecore-session-end']
    assert _own_window() is None


@windows_only
def test_the_service_hears_after_the_apps_that_could_start_it_again():
    """Windows ends processes from high levels to low, and each one starts at 0x280."""
    import ctypes
    from ctypes import wintypes

    level, flags = wintypes.DWORD(), wintypes.DWORD()
    with session_end.heard(lambda: None):
        assert ctypes.WinDLL('kernel32').GetProcessShutdownParameters(ctypes.byref(level), ctypes.byref(flags))
    assert 0x100 <= level.value < 0x280


@windows_only
def test_a_second_service_life_in_one_process_can_listen_again():
    for _ in range(2):
        with session_end.heard(lambda: None):
            assert _own_window() is not None
        assert _own_window() is None


@windows_only
def test_a_window_that_cannot_open_does_not_keep_the_service_from_serving(monkeypatch):
    monkeypatch.setattr(session_end, 'WINDOW_CLASS', object())  # Not a name that Windows can take.
    monkeypatch.setattr(threading, 'excepthook', lambda _failure: None)
    entered = threading.Event()

    def serve():
        with session_end.heard(lambda: None):
            entered.set()

    threading.Thread(target=serve, daemon=True).start()
    assert entered.wait(10)


@pytest.mark.skipif(os.name == 'nt', reason='POSIX stop signals')
def test_a_service_started_with_nohup_outlives_its_terminal_but_hears_the_session_end():
    ran = threading.Event()
    before = signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        with session_end.heard(ran.set):
            os.kill(os.getpid(), signal.SIGHUP)
            assert not ran.wait(.2)
            os.kill(os.getpid(), signal.SIGTERM)
            assert ran.wait(10)
        assert signal.getsignal(signal.SIGHUP) == signal.SIG_IGN
    finally:
        signal.signal(signal.SIGHUP, before)
