"""Hear that the user's session is ending while there is still time to close memory."""
from __future__ import annotations

import os
import signal
import threading
from contextlib import contextmanager

from daecore.daemon_process.notes import daemon_note

WINDOW_CLASS = 'DaecoreSessionEnd'
_THREAD = 'daecore-session-end'
_QUERY_END_SESSION, _QUIT, _END_SESSION = 0x0011, 0x0012, 0x0016
# Every process starts at level 0x280, and Windows ends high levels first. The service hears after the agent apps:
# a relay that is still running would start it again, and that start would use up the record this stop leaves.
_AFTER_THE_APPS, _WITHOUT_A_DIALOG = 0x200, 0x1


@contextmanager
def heard(ending):
    """Run ``ending`` when the system ends the user's session. It then has only a few seconds.

    Enter this on the main thread, the only one that may take signals.
    """
    with _hidden_window(ending) if os.name == 'nt' else _signals(ending):
        yield


@contextmanager
def _signals(ending):
    """Hear SIGTERM, and SIGHUP too: systemd sends both, one directly after the other, to end a login session."""
    # A service started with nohup goes on without its terminal.
    numbers = [number for number in (signal.SIGTERM, signal.SIGHUP) if signal.getsignal(number) != signal.SIG_IGN]

    def hear(*_):
        for number in numbers:
            signal.signal(number, signal.SIG_IGN)
        # Not on this thread: the signal may have interrupted it while it holds a lock that the stop needs.
        threading.Thread(target=ending, name=_THREAD, daemon=True).start()

    before = [signal.signal(number, hear) for number in numbers]
    try:
        yield
    finally:
        for number, handler in zip(numbers, before, strict=True):
            signal.signal(number, handler)


@contextmanager
def _hidden_window(ending):
    """Hear through a window. Windows tells a process that has loaded user32 in no other way."""
    import ctypes

    settled = threading.Event()
    pump = threading.Thread(target=_pump, args=(ending, settled), name=_THREAD, daemon=True)
    pump.start()
    settled.wait()
    try:
        yield
    finally:
        ctypes.WinDLL('user32').PostThreadMessageW(pump.native_id, _QUIT, 0, 0)
        pump.join()


def _pump(ending, settled):
    """Own the window and pass it its messages until told to quit. The service starts with or without it."""
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.WinDLL('user32', use_last_error=True)
    try:
        instance, _procedure = _register(user32, ending)  # Windows calls the procedure for as long as this runs.
        window = _open(user32, instance)
    finally:
        settled.set()
    message = wintypes.MSG()
    while window and user32.GetMessageW(ctypes.byref(message), None, 0, 0) > 0:
        user32.DispatchMessageW(ctypes.byref(message))
    user32.DestroyWindow(wintypes.HWND(window))
    user32.UnregisterClassW(WINDOW_CLASS, instance)


def _register(user32, ending):
    """Describe the window to Windows; returns the program it belongs to and the procedure that takes its messages."""
    import ctypes
    from ctypes import wintypes

    message_types = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    procedure_type = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, *message_types)
    user32.DefWindowProcW.argtypes, user32.DefWindowProcW.restype = message_types, ctypes.c_ssize_t

    @procedure_type
    def on_message(window, message, wparam, lparam):
        if message == _QUERY_END_SESSION:
            return 1
        if message == _END_SESSION:
            if wparam:
                ending()  # Windows may end the process as soon as this returns.
            return 0
        return user32.DefWindowProcW(window, message, wparam, lparam)

    class WindowClass(ctypes.Structure):
        _fields_ = [('style', wintypes.UINT), ('procedure', procedure_type), ('class_extra', ctypes.c_int),
                    ('window_extra', ctypes.c_int), ('instance', wintypes.HINSTANCE), ('icon', wintypes.HANDLE),
                    ('cursor', wintypes.HANDLE), ('background', wintypes.HANDLE), ('menu', wintypes.LPCWSTR),
                    ('name', wintypes.LPCWSTR)]

    kernel32 = ctypes.WinDLL('kernel32')
    kernel32.GetModuleHandleW.restype = wintypes.HMODULE
    instance = wintypes.HINSTANCE(kernel32.GetModuleHandleW(None))
    user32.RegisterClassW(ctypes.byref(WindowClass(procedure=on_message, instance=instance, name=WINDOW_CLASS)))
    kernel32.SetProcessShutdownParameters(_AFTER_THE_APPS, _WITHOUT_A_DIALOG)
    return instance, on_message


def _open(user32, instance):
    """An ordinary top-level window that is never shown. A message-only window is not told about the session."""
    import ctypes
    from ctypes import wintypes

    user32.CreateWindowExW.restype = wintypes.HWND
    window = user32.CreateWindowExW(0, WINDOW_CLASS, None, 0, 0, 0, 0, 0, None, None, instance, None)
    if not window:
        daemon_note('warn', 'the end of the session cannot be heard', detail=str(ctypes.WinError(ctypes.get_last_error())))
    return window


__all__ = ['WINDOW_CLASS', 'heard']
