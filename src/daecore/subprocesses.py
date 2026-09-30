"""Platform controls and bounded diagnostics for child processes."""
from __future__ import annotations

import os
import re
import stat
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

FAILURE_LOGS_KEPT = 5
_MAX_FAILURE_LOGS = 4096
_FAILURE_CENSUS_SECONDS = 2.0
_FAILURE_LOG = re.compile(r'failure-([0-9]{20})(?:-[a-z0-9_]{8})?\.log\Z')


@contextmanager
def _failure_log_guard(directory: Path):
    """Serialize only publication and retention, after the transcript is copied."""
    from daecore.observability.rotate import serialized_path

    lock = directory / '.failure.lock'
    for path in (directory, lock):
        try:
            info = path.lstat()
        except FileNotFoundError:
            if path == lock:
                continue
            raise
        if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
            raise OSError('failure-log storage was replaced or linked')
        if path == lock and (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1):
            raise OSError('failure-log lock was replaced')
    with serialized_path(directory / 'failure', timeout_seconds=2.0):
        yield


def _failure_logs(directory: Path) -> tuple[list[tuple[int, Path]], bool]:
    logs = []
    complete = True
    deadline = time.monotonic() + _FAILURE_CENSUS_SECONDS
    with os.scandir(directory) as children:
        for child in children:
            if len(logs) >= _MAX_FAILURE_LOGS or time.monotonic() >= deadline:
                complete = False
                break
            match = _FAILURE_LOG.fullmatch(child.name)
            if match is None:
                continue
            try:
                # Windows DirEntry.stat omits link counts; use the full query
                # before treating a file as a completed, independently owned log.
                info = (directory / child.name).lstat()
            except FileNotFoundError:
                continue
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or getattr(info, 'st_file_attributes', 0) & 0x400:
                continue
            logs.append((int(match[1]), directory / child.name))
    return sorted(logs, reverse=True), complete


def _remove_failure_logs(logs):
    from daecore.work import WorkResult

    results = []
    deadline = time.monotonic() + _FAILURE_CENSUS_SECONDS
    for _sequence, path in logs:
        if time.monotonic() >= deadline:
            results.append(WorkResult(path.parent, 'deferred', 'diagnostic cleanup budget exhausted'))
            break
        try:
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or getattr(info, 'st_file_attributes', 0) & 0x400:
                results.append(WorkResult(path, 'changed', 'diagnostic file was replaced'))
                continue
            path.unlink()
            results.append(WorkResult(path, 'removed', 'five newer command diagnostics are retained', info.st_size))
        except FileNotFoundError:
            results.append(WorkResult(path, 'absent', 'diagnostic was already removed'))
        except OSError as exc:
            results.append(WorkResult(path, 'failed', str(exc)))
    return tuple(results)


def collect_failure_logs(home: Path):
    """Retry completed diagnostic retention without another failing command."""
    from daecore.work import WorkResult

    directory = Path(home) / 'update-errors'
    try:
        if not os.path.lexists(directory):
            return ()
        with _failure_log_guard(directory):
            logs, complete = _failure_logs(directory)
            # Five known newer files suffice to release an older diagnostic,
            # even when the bounded census has not reached every child yet.
            results = _remove_failure_logs(logs[FAILURE_LOGS_KEPT:])
            if not complete:
                results = (*results, WorkResult(directory, 'deferred', 'diagnostic inventory is incomplete'))
            return results
    except TimeoutError:
        return (WorkResult(directory, 'deferred', 'a command is publishing diagnostic output'),)
    except OSError as exc:
        return (WorkResult(directory, 'failed', str(exc)),)


def failure_output(transcript) -> str:
    """Keep complete failed-command output on disk and return a bounded tail.

    Each failure gets its own path so a later setup error cannot overwrite a
    compiler log. Empty output produces no log. Diagnostic failures never hide
    the command's error; callers still own its exit/timeout handling.
    """
    import shutil

    from daecore import paths
    from daecore.work import WorkArea, sync_parent

    length = transcript.seek(0, os.SEEK_END)
    if not length:
        return ''
    transcript.seek(max(0, length - 4000))
    tail = transcript.read().decode('utf-8', errors='replace').replace('\r\n', '\n').strip()
    try:
        task_home = paths.home()
        directory = task_home / 'update-errors'
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        transcript.seek(0)
        with WorkArea.for_publication(task_home, directory / 'failure.log').atomic_file() as staged:
            shutil.copyfileobj(transcript, staged.handle)
            staged.handle.flush()
            os.fsync(staged.handle.fileno())
            with _failure_log_guard(directory):
                logs, complete = _failure_logs(directory)
                if not complete:
                    raise OSError('diagnostic inventory is incomplete; automatic maintenance will retry cleanup')
                sequence = max(time.time_ns(), logs[0][0] + 1 if logs else 0)
                log = directory / f'failure-{sequence:020d}.log'
                with staged.publication():
                    staged.path.rename(log)
                    sync_parent(log)
                # Ordering is monotonic even with an equal or backwards clock.
                # A competing writer never exposes an incomplete final log.
                cleanup = _remove_failure_logs(logs[FAILURE_LOGS_KEPT - 1:])
        location = f'Full output: {log}'
        if any(result.status in {'failed', 'deferred'} for result in cleanup):
            location += '\nOlder diagnostic cleanup is pending; automatic maintenance will retry.'
    except Exception as exc:  # noqa: BLE001 untriaged - Diagnostic paths cannot replace the subprocess failure.
        location = f'Full output could not be saved: {exc}'
    return '\n'.join(part for part in (tail, location) if part)


def no_window_kwargs() -> dict[str, int]:
    """Prevent a background child from allocating a Windows console window."""
    if sys.platform == "win32":
        return {"creationflags": subprocess.CREATE_NO_WINDOW}
    return {}


__all__ = ["collect_failure_logs", "failure_output", "no_window_kwargs"]
