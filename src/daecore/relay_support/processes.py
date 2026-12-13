"""What the operating system can say about one process, and stopping exactly that process.

Whether it still runs, when it started, and a stop pinned to that start. Stdlib only, so the standalone relay,
the daemon and every command read a process the same way.
"""
from __future__ import annotations

import contextlib
import os
import stat
import sys
import time
import uuid
from pathlib import Path

from daecore import file_probe
from daecore.relay_support import windows_images

# The largest PID the process probes accept: a Windows DWORD, a POSIX pid_t.
PID_MAX = 0xFFFFFFFF if os.name == "nt" else 2**31 - 1

# Short enough for Linux's 15-byte task name. A name identifies a role
# to the operator. It is never proof of process ownership.
HOST_IMAGE = 'Daecore.exe' if os.name == 'nt' else 'daecore-host'
RELAY_IMAGE = 'daecore-relay.exe' if os.name == 'nt' else 'daecore-relay'
CPU_WORKER = 'daecore-cpu'
GPU_WORKER = 'daecore-gpu'
FILE_CHECK = 'daecore-workspace'


def named_interpreter(python: Path, *, relay: bool = False) -> Path:
    """Use only another name for the exact interpreter the launcher selected.

    A POSIX service uses a relative link inside its own virtual environment.
    A Windows image must match the complete file derived from this Python
    or be a hard link to it. A display name never selects another interpreter.
    """
    if not python.is_absolute() or not python.name:
        return python
    alias = python.with_name(RELAY_IMAGE if relay else HOST_IMAGE)
    try:
        info = alias.lstat()
        if os.name != 'nt' and not relay:
            if not stat.S_ISLNK(info.st_mode) or os.readlink(alias) != python.name:
                return python
            info = alias.stat()
        if (not stat.S_ISREG(info.st_mode) or not info.st_ino
                or getattr(info, 'st_file_attributes', 0) & 0x400):
            return python
        if os.name == 'nt':
            # A ._pth file beside the executable or DLL overrides Python's
            # import path. A different name must neither add nor drop one.
            overrides = (python.with_suffix('._pth'), alias.with_suffix('._pth'), python.with_name('python314._pth'))
            if any(file_probe.path_exists(path, follow_symlinks=False) for path in overrides):
                return python
        if os.path.samestat(info, python.stat()):
            return alias
        if os.name == 'nt' and python.name.lower() == ('pythonw.exe' if relay else 'python.exe'):
            title = windows_images.WINDOWS_CONNECTION if relay else windows_images.WINDOWS_SERVICE
            expected = windows_images.labeled_interpreter(python, title)
            if expected and windows_images.matches_image(alias, expected):
                return alias
    except OSError:
        pass
    return python


def pid_is_alive(pid) -> bool:
    """Whether ``pid`` names a process that has not exited, without touching it.

    The start token is the one reading of a process, so only a confirmed exit
    counts as gone. A pid staying addressable proves less: Windows keeps a
    process object and its pid valid while any handle to it stays open, and
    POSIX ``os.kill(pid, 0)`` keeps succeeding for a child that exited and was
    not yet reaped. Either would read a stopped process as running forever.

    Anything undecidable reads as alive, such as a process a sandboxed client
    may not inspect. Reading a live daemon as dead could start a second one,
    while reading a dead one as alive only costs a wait. Non-integer, boolean,
    non-positive and out-of-range values are never alive.
    """
    if isinstance(pid, bool) or not isinstance(pid, int) or not 0 < pid <= PID_MAX:
        return False
    return process_start_token(pid) != ''


def wait_for_process_exit(pid: int, timeout_sec: float = 3.0) -> bool:
    """Poll until a process exits."""
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if not pid_is_alive(pid):
            return True
        time.sleep(0.1)
    return not pid_is_alive(pid)


def process_executable(pid: int) -> str | None:
    """The program ``pid`` runs, or None where it cannot be read."""
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel.QueryFullProcessImageNameW.argtypes = [
            wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD),
        ]
        # Reading a property needs only the query right.
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return None
        try:
            size = wintypes.DWORD(32768)
            buffer = ctypes.create_unicode_buffer(size.value)
            found = kernel.QueryFullProcessImageNameW(handle, 0, buffer, ctypes.byref(size))
            return buffer.value if found else None
        finally:
            kernel.CloseHandle(handle)
    try:
        return os.readlink(Path('/proc') / str(pid) / 'exe')
    except OSError:
        return None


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
    ``start`` names has already exited. macOS has nothing that pins a process,
    so there the token is read immediately before the signal
    (:func:`signal_unpinned`). On a Linux kernel without pidfds no signal is
    sent and the exit is only awaited. An unobservable token signals nothing.
    """
    if os.name == 'nt':
        return _stop_windows_process(pid, start, timeout)
    pin = None
    try:
        if sys.platform == 'darwin':
            import signal

            return signal_unpinned(pid, start, signal.SIGTERM, timeout=timeout)
        if hasattr(os, 'pidfd_open'):
            try:
                pin = os.pidfd_open(pid)
            except ProcessLookupError:
                return True
            except OSError:
                pass
        return _await_exit(pid, start, timeout) if pin is None else _signal_pinned(pin, pid, start, timeout)
    except ProcessLookupError:
        return True
    except OSError:
        return False
    finally:
        if pin is not None:
            os.close(pin)


def _stop_windows_process(pid: int, start: str, timeout: float) -> bool:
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


def _signal_pinned(pin: int, pid: int, start: str, timeout: float) -> bool:
    """Signal the process a pidfd holds, once its start still matches."""
    import select
    import signal

    observed = process_start_token(pid)
    if observed is None:
        return False
    if observed != start:
        return True
    signal.pidfd_send_signal(pin, signal.SIGTERM)
    return bool(select.select([pin], [], [], timeout)[0])


def signal_unpinned(pid: int, start: str, signum: int, *, timeout: float) -> bool:
    """Signal the macOS process ``pid`` that started at ``start``; True once it is gone.

    macOS has no handle or descriptor that holds a process's number, so the start
    token is read immediately before the signal and nothing is sent unless it still
    matches. One gap remains that a pin would close: the process could exit, and
    its number pass to a new process, in the time between that read and the
    signal. The alternative, never signalling, left an interrupted update unable
    to stop the process it had started (decided 2026-12-09). A caller that owns
    the process object, or can ask the process to exit by itself, still does
    that first.
    """
    observed = process_start_token(pid)
    if observed is None:
        return False
    if observed != start:
        return True
    os.kill(pid, signum)
    return _await_exit(pid, start, timeout)


def _await_exit(pid: int, start: str, timeout: float) -> bool:
    """Wait for the process ``start`` names to be gone, sending nothing."""
    deadline = time.monotonic() + timeout
    while process_start_token(pid) in (start, None):
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.1)
    return True
