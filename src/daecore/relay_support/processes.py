"""Check process identity and stop only the observed process."""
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
CPU_WORKER = 'daecore-cpu'
GPU_WORKER = 'daecore-gpu'


def _interpreter_info(python, alias):
    info = alias.lstat()
    if os.name != 'nt':
        if not stat.S_ISLNK(info.st_mode) or os.readlink(alias) != python.name:
            return None
        info = alias.stat()
    if not stat.S_ISREG(info.st_mode) or not info.st_ino:
        return None
    if getattr(info, 'st_file_attributes', 0) & 0x400:
        return None
    return info


def _has_path_override(python, alias):
    if os.name != 'nt':
        return False
    # A renamed executable must neither add nor drop an import-path override.
    overrides = (python.with_suffix('._pth'), alias.with_suffix('._pth'), python.with_name('python314._pth'))
    return any(file_probe.path_exists(path, follow_symlinks=False) for path in overrides)


def _matches_label(python, alias):
    if os.name != 'nt' or python.name.lower() != 'python.exe':
        return False
    expected = windows_images.labeled_interpreter(python, windows_images.WINDOWS_SERVICE)
    return bool(expected and windows_images.matches_image(alias, expected))


def named_interpreter(python: Path) -> Path:
    """Use only an alias or a verified labeled copy of the selected interpreter."""
    if not python.is_absolute() or not python.name:
        return python
    alias = python.with_name(HOST_IMAGE)
    try:
        info = _interpreter_info(python, alias)
        if info is None or _has_path_override(python, alias):
            return python
        if os.path.samestat(info, python.stat()) or _matches_label(python, alias):
            return alias
    except OSError:
        pass
    return python


def pid_is_alive(pid) -> bool:
    """A PID can outlive its process. Treat an unreadable start token as still running."""
    if isinstance(pid, bool) or not isinstance(pid, int):
        return False
    if not 0 < pid <= PID_MAX:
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


def _process_kernel():
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.GetProcessTimes.argtypes = [wintypes.HANDLE, *([ctypes.POINTER(wintypes.FILETIME)] * 4)]
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    return kernel


@contextlib.contextmanager
def pinned_windows_process(pid: int, *, terminate: bool = True):
    """Pin a Windows process object for identity checks and termination."""
    import ctypes
    from ctypes import wintypes

    kernel = _process_kernel()
    # Request termination rights only for stops. A query can still prove exit.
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


def _darwin_start_token(pid):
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
        # It answers ESRCH from early in the exit, shortly before the files close and the parent can collect it.
        return '' if ctypes.get_errno() == errno.ESRCH else None
    if info.status == 5:  # SZOMB
        return ''
    if info.pid != pid:
        return None
    if not info.start_seconds or info.start_microseconds >= 1_000_000:
        return None
    return str(info.start_seconds * 1_000_000 + info.start_microseconds)


def _windows_starts():
    """The start of every process by its number. Windows lists them even to a user who may not open them."""
    import ctypes
    from ctypes import wintypes

    class Entry(ctypes.Structure):
        # SYSTEM_PROCESS_INFORMATION up to the process number.
        _fields_ = [
            ('next', wintypes.ULONG), ('threads', wintypes.ULONG), ('counters', ctypes.c_ulonglong * 3),
            ('start', ctypes.c_ulonglong), ('times', ctypes.c_ulonglong * 2), ('name_size', wintypes.ULONG),
            ('name', ctypes.c_void_p), ('priority', wintypes.LONG), ('pid', ctypes.c_void_p),
        ]

    query = ctypes.WinDLL('ntdll').NtQuerySystemInformation
    query.argtypes = [wintypes.ULONG, ctypes.c_void_p, wintypes.ULONG, ctypes.POINTER(wintypes.ULONG)]
    query.restype = wintypes.ULONG
    size, status = wintypes.ULONG(), 0xC0000004
    while status == 0xC0000004:  # STATUS_INFO_LENGTH_MISMATCH
        # Each answer names the size it needs. The rest is for processes that start meanwhile.
        buffer = ctypes.create_string_buffer(size.value + 0x10000)
        status = query(5, buffer, len(buffer), ctypes.byref(size))  # SystemProcessInformation
    starts, offset = {}, 0
    while not status:
        entry = Entry.from_buffer(buffer, offset)
        starts[entry.pid] = entry.start
        if not entry.next:
            break
        offset += entry.next
    return starts


def _unreadable_start(pid):
    if os.name == 'nt':
        start = _windows_starts().get(pid)
        # Its absence from the list is insufficient proof of exit.
        return str(start) if start else None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return ''
    except OSError:
        pass
    return None


def process_start_token(pid: int) -> str | None:
    """A start token, empty for a confirmed exit, or None if unobservable."""
    try:
        if os.name == 'nt':
            with pinned_windows_process(pid, terminate=False) as (kernel, handle, start):
                return '' if kernel.WaitForSingleObject(handle, 0) == 0 else start
        if sys.platform == 'darwin':
            return _darwin_start_token(pid)
        # Linux start ticks plus boot identity survive PID reuse and reboot.
        stat = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        if stat[0] == 'Z':
            return ''
        return Path('/proc/sys/kernel/random/boot_id').read_text().strip() + ':' + stat[19]
    except ProcessLookupError:
        return ''
    except (OSError, ValueError, IndexError):
        return _unreadable_start(pid)


def _valid_ticks(ticks):
    return (
        0 < len(ticks) <= 20 and ticks.isascii() and ticks.isdecimal()
        and str(int(ticks)) == ticks and 0 < int(ticks) < 2**64
    )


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
    return _valid_ticks(ticks)


def stop_process(pid: int, start: str, *, timeout: float) -> bool:
    """Stop only the matching process. Without a Linux pidfd we can only wait."""
    if os.name == 'nt':
        return _stop_windows_process(pid, start, timeout)
    pin = None
    try:
        if sys.platform == 'darwin':
            import signal

            return signal_unpinned(pid, start, signal.SIGTERM, timeout=timeout)
        pin = _linux_pidfd(pid)
        return _await_exit(pid, start, timeout) if pin is None else _signal_pinned(pin, pid, start, timeout)
    except ProcessLookupError:
        return True
    except OSError:
        return False
    finally:
        if pin is not None:
            os.close(pin)


def _linux_pidfd(pid):
    if not hasattr(os, 'pidfd_open'):
        return None
    try:
        return os.pidfd_open(pid)
    except ProcessLookupError:
        raise
    except OSError:
        return None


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
    """macOS has no process pin. Recheck the token immediately before signalling."""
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
