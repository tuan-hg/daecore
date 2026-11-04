"""What the operating system can say about one process, and stopping exactly that process.

Whether it still runs, when it started, and a stop pinned to that start. Stdlib only, so the standalone relay,
the daemon and every command read a process the same way.
"""
from __future__ import annotations

import contextlib
import os
import sys
import time
import uuid
from pathlib import Path

# The largest PID the process probes accept: a Windows DWORD, a POSIX pid_t.
PID_MAX = 0xFFFFFFFF if os.name == "nt" else 2**31 - 1


def pid_is_alive(pid) -> bool:
    """Whether ``pid`` names a live process, probed with the minimal right.

    Windows: ``OpenProcess(SYNCHRONIZE)``; a handle means alive and is closed
    at once. Never ``os.kill`` there: signal 0 can terminate the target instead
    of probing it. POSIX: ``os.kill(pid, 0)``; ``ProcessLookupError`` is gone,
    ``PermissionError`` is alive but unsignalable, a clean return is alive.
    Non-integer, boolean, non-positive and out-of-range values are never alive.
    """
    if isinstance(pid, bool) or not isinstance(pid, int) or not 0 < pid <= PID_MAX:
        return False
    if os.name == "nt":
        import ctypes

        synchronize = 0x00100000  # SYNCHRONIZE
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        handle = kernel32.OpenProcess(synchronize, False, pid)
        if not handle:
            return False
        kernel32.CloseHandle(handle)
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


@contextlib.contextmanager
def pinned_windows_process(pid: int, *, terminate: bool = True):
    """Pin a Windows process object for identity checks and termination."""
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.GetProcessTimes.argtypes = [wintypes.HANDLE, *([ctypes.POINTER(wintypes.FILETIME)] * 4)]
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    # Reading identity must not require termination rights: Windows can deny
    # those for a process already exiting while its query handle still proves exit.
    handle = kernel.OpenProcess(0x00100000 | 0x1000 | int(terminate), False, pid)
    if not handle:
        if ctypes.get_last_error() == 87:
            raise ProcessLookupError(pid)
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        times = [wintypes.FILETIME() for _ in range(4)]
        if not kernel.GetProcessTimes(handle, *(ctypes.byref(value) for value in times)):
            raise ctypes.WinError(ctypes.get_last_error())
        start = str((times[0].dwHighDateTime << 32) | times[0].dwLowDateTime)
        yield kernel, handle, start
    finally:
        kernel.CloseHandle(handle)


def process_start_token(pid: int) -> str | None:
    """A start token, empty for a confirmed exit, or None if unobservable."""
    try:
        if os.name == 'nt':
            with pinned_windows_process(pid, terminate=False) as (kernel, handle, start):
                return '' if kernel.WaitForSingleObject(handle, 0) == 0 else start
        if sys.platform == 'darwin':
            import ctypes
            import errno

            # proc_pidinfo(PROC_PIDTBSDINFO), from sys/proc_info.h.
            class BsdInfo(ctypes.Structure):
                _fields_ = [
                    ('flags', ctypes.c_uint32), ('status', ctypes.c_uint32),
                    ('exit_status', ctypes.c_uint32), ('pid', ctypes.c_uint32),
                    ('parent', ctypes.c_uint32), ('credentials', ctypes.c_uint32 * 7),
                    ('command', ctypes.c_char * 16), ('name', ctypes.c_char * 32),
                    ('terminal', ctypes.c_uint32 * 6),
                    ('start_seconds', ctypes.c_uint64), ('start_microseconds', ctypes.c_uint64),
                ]

            library = ctypes.CDLL('/usr/lib/libproc.dylib', use_errno=True)
            query = library.proc_pidinfo
            query.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int]
            query.restype = ctypes.c_int
            info = BsdInfo()
            if query(pid, 3, 0, ctypes.byref(info), ctypes.sizeof(info)) != ctypes.sizeof(info):
                # It answers ESRCH once the process is gone and reaped.
                return '' if ctypes.get_errno() == errno.ESRCH else None
            if info.status == 5:  # SZOMB
                return ''
            if info.pid != pid or not info.start_seconds or info.start_microseconds >= 1_000_000:
                return None
            return str(info.start_seconds * 1_000_000 + info.start_microseconds)
        # Linux start ticks plus boot identity survive PID reuse and reboot.
        stat = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        if stat[0] == 'Z':
            return ''
        return Path('/proc/sys/kernel/random/boot_id').read_text().strip() + ':' + stat[19]
    except ProcessLookupError:
        return ''
    except (OSError, ValueError, IndexError):
        if os.name != 'nt':
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return ''
            except OSError:
                pass
        # A failed Windows OpenProcess/GetProcessTimes query is not proof of
        # exit. The handle helper reports only ERROR_INVALID_PARAMETER as gone.
        return None


def valid_process_start_token(token) -> bool:
    """Only a native token can prove that a pidfile names another incarnation."""
    if not isinstance(token, str):
        return False
    ticks = token
    if os.name != 'nt' and sys.platform != 'darwin':
        boot, separator, ticks = token.partition(':')
        try:
            if not separator or str(uuid.UUID(boot)) != boot:
                return False
        except ValueError:
            return False
    return (
        0 < len(ticks) <= 20 and ticks.isascii() and ticks.isdecimal()
        and str(int(ticks)) == ticks and 0 < int(ticks) < 2**64
    )


def stop_process(pid: int, start: str, *, timeout: float) -> bool:
    """Stop the process ``pid`` that started at ``start``; True once it is gone.

    The process is pinned before it is signalled, by a handle on Windows and a
    pidfd on Linux, and its start token is rechecked through that pin, so a
    PID that now names another process is never signalled: the process
    ``start`` names has already exited. Where nothing can pin it (macOS, or a
    kernel without pidfds) no signal is safe, so its exit is only awaited. An
    unobservable token signals nothing.
    """
    import signal

    if os.name == 'nt':
        try:
            with pinned_windows_process(pid) as (kernel, handle, observed):
                if observed != start or kernel.WaitForSingleObject(handle, 0) == 0:
                    return True
                kernel.TerminateProcess(handle, 1)
                return kernel.WaitForSingleObject(handle, int(timeout * 1000)) == 0
        except ProcessLookupError:
            return True
        except OSError:
            return False
    pin = None
    try:
        if hasattr(os, 'pidfd_open'):
            try:
                pin = os.pidfd_open(pid)
            except ProcessLookupError:
                return True
            except OSError:
                pass
        if pin is not None:
            import select

            observed = process_start_token(pid)
            if observed is None:
                return False
            if observed != start:
                return True
            signal.pidfd_send_signal(pin, signal.SIGTERM)
            return bool(select.select([pin], [], [], timeout)[0])
        deadline = time.monotonic() + timeout
        while process_start_token(pid) in (start, None):
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.1)
        return True
    except ProcessLookupError:
        return True
    except OSError:
        return False
    finally:
        if pin is not None:
            os.close(pin)
