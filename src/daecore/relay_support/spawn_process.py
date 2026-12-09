"""Native process identity, publication exclusion and safe spawn-tree termination."""
from __future__ import annotations

import contextlib
import errno
import os
import sys
import time
from pathlib import Path

from daecore.relay_support import identity, processes, protocol


def _spawn_descendants(record: dict, *, stopped_root: bool = False) -> list[dict]:
    """Include Windows venv redirectors' children, with their own identities."""
    if os.name != 'nt' or not record.get('start'):
        return []
    import ctypes
    from ctypes import wintypes

    class Entry(ctypes.Structure):
        _fields_ = [
            ('size', wintypes.DWORD), ('usage', wintypes.DWORD), ('pid', wintypes.DWORD),
            ('heap', ctypes.c_size_t), ('module', wintypes.DWORD), ('threads', wintypes.DWORD),
            ('parent', wintypes.DWORD), ('priority', wintypes.LONG), ('flags', wintypes.DWORD),
            ('exe', wintypes.WCHAR * 260),
        ]

    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    kernel.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(Entry)]
    kernel.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(Entry)]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    snapshot = kernel.CreateToolhelp32Snapshot(2, 0)
    if snapshot == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    parents = {}
    try:
        entry = Entry()
        entry.size = ctypes.sizeof(entry)
        present = kernel.Process32FirstW(snapshot, ctypes.byref(entry))
        while present:
            parents.setdefault(entry.parent, []).append(entry.pid)
            present = kernel.Process32NextW(snapshot, ctypes.byref(entry))
        if ctypes.get_last_error() != 18:  # ERROR_NO_MORE_FILES
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        kernel.CloseHandle(snapshot)
    found = []
    pending = [record]
    seen = {record['pid']}
    while pending:
        parent = pending.pop()
        if not (stopped_root and parent is record) and processes.process_start_token(parent['pid']) != parent['start']:
            continue
        for pid in parents.get(parent['pid'], []):
            if pid in seen:
                continue
            seen.add(pid)
            start = processes.process_start_token(pid)
            if start is None:
                raise OSError('daemon child identity could not be verified')
            if start and int(start) >= int(parent['start']):
                child = {'pid': pid, 'start': start}
                found.append(child)
                pending.append(child)
    return found



def _spawn_child_tree(records: list[dict]) -> list[dict]:
    """Include already existing redirector descendants before deciding custody."""
    children = list(records)
    for child in records:
        if _spawn_record_status(child) != 'live':
            continue
        for descendant in _spawn_descendants(child):
            if descendant not in children:
                children.append(descendant)
    return children



class _SpawnTermination:
    """Retain uncertainty after stopping a parent until every descendant is settled."""

    def __init__(self, home: Path, remember_children):
        self.home = home
        self.remember_children = remember_children
        self.stopped_parent = False

    def windows(self, record):
        pid, expected = record['pid'], record['start']
        with processes.pinned_windows_process(pid) as (kernel, handle, start):
            if start != expected or kernel.WaitForSingleObject(handle, 0) == 0:
                return True
            # Windows refuses to terminate a process that is already exiting,
            # as a venv interpreter is once its stopped redirector took it
            # down. Only a confirmed exit counts as stopped.
            if not kernel.TerminateProcess(handle, 1) and kernel.WaitForSingleObject(handle, 5000) != 0:
                return False
            self.stopped_parent = True
            if kernel.WaitForSingleObject(handle, 5000) != 0:
                raise OSError('daemon child termination was not confirmed')
            # Stop the parent before the final snapshot: a venv redirector
            # can create its interpreter between an earlier snapshot and
            # termination. This handle pins the terminated parent's PID
            # while its descendants are identified and settled.
            children = _spawn_descendants(record, stopped_root=True)
            if self.remember_children is not None:
                self.remember_children(children)
            return all([
                _stop_spawn_process(child, remember_children=self.remember_children, home=self.home)
                for child in children
            ])


def _stop_spawn_pidfd(pid, expected):
    """Signal only the incarnation pinned by a Linux process descriptor."""
    import signal

    fd = os.pidfd_open(pid)
    try:
        pinned_start = processes.process_start_token(pid)
        if pinned_start is None:
            return False
        if pinned_start != expected:
            return True
        signal.pidfd_send_signal(fd, signal.SIGKILL)
        import select

        return bool(select.select([fd], [], [], 5)[0])
    finally:
        os.close(fd)


def _stop_spawn_process(record: dict, owned=None, remember_children=None, *, home: Path) -> bool:
    """Stop an owned incarnation while the caller holds publication authority."""
    import subprocess

    pid, expected = record['pid'], record['start']
    termination = _SpawnTermination(home, remember_children)
    try:
        if owned is not None and getattr(owned, 'pid', None) == pid:
            if owned.poll() is not None:
                return True
        observed = processes.process_start_token(pid)
        if observed == '' or (expected and observed and observed != expected):
            return True
        # The publication lock is held through the complete tree walk. A late
        # descendant may already have published before that lock was acquired.
        if _spawn_children_protection(home, [record]) is not False:
            return False
        if os.name == 'nt' and expected and observed == expected:
            return termination.windows(record)
        if os.name != 'nt' and isinstance(owned, subprocess.Popen) and owned.pid == pid:
            owned.kill()
            owned.wait(timeout=5)
            return True
        if expected and observed == expected and hasattr(os, 'pidfd_open'):
            return _stop_spawn_pidfd(pid, expected)
        if expected and observed == expected and sys.platform == 'darwin':
            import signal

            # Nothing pins a process on macOS: its start is read again right before the signal.
            return processes.signal_unpinned(pid, expected, signal.SIGKILL, timeout=5)
        # No safe signal primitive for a process we do not own. Retain its
        # identity in the pending record rather than signal a reusable PID.
        return False
    except ProcessLookupError:
        return True
    except (OSError, subprocess.TimeoutExpired):
        if termination.stopped_parent:
            raise
        return False



def _spawn_record_status(record) -> str:
    if not isinstance(record, dict) or type(record.get('pid')) is not int or not 0 < record['pid'] <= processes.PID_MAX:
        return 'unknown'
    expected = record.get('start')
    if expected is not None and not isinstance(expected, str):
        return 'unknown'
    observed = processes.process_start_token(record['pid'])
    if observed == '' or (expected and observed and expected != observed):
        return 'gone'
    return 'live' if expected and observed == expected else 'unknown'



def _spawn_children_protection(home: Path, children: list[dict]) -> bool | None:
    """Protect the pidfile's daemon; None means its ownership is unreadable.

    Compare recorded child incarnations with the OS before treating a PID as
    this attempt's child. Unobservable identity cannot authorize stopping a
    process claimed by the pidfile. Stale-daemon recovery owns that decision.
    """
    try:
        raw = identity.pidfile_path(home).read_text(encoding='utf-8')
    except FileNotFoundError:
        return False
    except (OSError, UnicodeError):
        return None
    record = protocol.parse_pidfile_document(raw)
    if record is None or record['kind'] != 'current' or record['pid'] is None:
        return None
    for child in children:
        if child['pid'] != record['pid']:
            continue
        status = _spawn_record_status(child)
        if status == 'gone':
            continue
        if status != 'live':
            return None
        published = record['fields'].get('process_start_token')
        if not processes.valid_process_start_token(published):
            return None
        # The OS token is stable across clock steps. Missing or malformed
        # tokens retain custody, including records from retained runtimes.
        return published == child['start']
    return False



PIDFILE_WRITE_RETRY_DELAYS = (0.0, 0.02, 0.05, 0.1, 0.2, 0.4)



@contextlib.contextmanager
def pidfile_publication_lock(path: Path):
    """Serialize publication and settlement through the same held OS lock."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_name(f'.{path.name}.publish.lock').open('a+') as stream:
        for delay in PIDFILE_WRITE_RETRY_DELAYS:
            if delay:
                time.sleep(delay)
            try:
                if os.name == 'nt':
                    import msvcrt

                    stream.seek(0xFFFFFFFE)
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as exc:
                if exc.errno not in {errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK, errno.EDEADLK}:
                    raise
        else:
            raise OSError(f'timed out waiting to publish daemon pidfile: {path}')
        yield
