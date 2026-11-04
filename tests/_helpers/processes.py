"""Process helpers for tests that spawn Python interpreters."""
from __future__ import annotations

import functools
import os
import re
import subprocess
import sys
from pathlib import Path

import psutil
import pytest


def correct_wall_clock(root: Path, monkeypatch, *pids: int) -> None:
    """Show psutil the boot time a Linux clock correction leaves behind.

    The kernel reports boot time as the wall clock minus uptime, so moving the
    clock moves it. Nothing else in a process's record changes.
    """
    proc = root / 'proc'
    for pid in pids:
        (proc / str(pid)).mkdir(parents=True)
        (proc / str(pid) / 'stat').write_bytes(Path(f'/proc/{pid}/stat').read_bytes())
    moved = re.sub(rb'^btime (\d+)$', lambda found: b'btime %d' % (int(found[1]) + 5),
                   Path('/proc/stat').read_bytes(), flags=re.MULTILINE)
    (proc / 'stat').write_bytes(moved)
    monkeypatch.setattr(psutil, 'PROCFS_PATH', str(proc))


@functools.cache
def _breakaway_permitted() -> bool:
    if os.name != 'nt':
        return True
    try:
        subprocess.run(
            [getattr(sys, '_base_executable', sys.executable), '-I', '-c', 'pass'],
            creationflags=subprocess.CREATE_NO_WINDOW | subprocess.CREATE_BREAKAWAY_FROM_JOB,
            check=True, timeout=60,
        )
    except OSError:
        return False
    return True


def require_breakaway() -> None:
    """Skip a test that forces Daecore's direct daemon start where it cannot happen.

    Daecore starts the daemon directly only outside a Windows job or inside one
    that permits breakaway; a job that forbids breakaway, like a hosted CI
    runner's, sends every start through the in-job broker instead.
    """
    if not _breakaway_permitted():
        pytest.skip("this process's job forbids breakaway, so Daecore would start through its broker")


def kill_process_tree(process: subprocess.Popen, *, timeout: float = 10.0) -> None:
    """Kill ``process`` and wait for every captured descendant to exit.

    A Windows virtual-environment launcher can exit before its real interpreter.
    Capture descendants first so the test cannot race locks held by that child.
    """
    try:
        descendants = psutil.Process(process.pid).children(recursive=True)
    except psutil.Error:
        # Already gone, or not inspectable. Nothing to chase; the kill and
        # wait below still run so the caller's contract is unchanged.
        descendants = []
    try:
        process.kill()
        process.wait(timeout=timeout)
    finally:
        for child in descendants:
            try:
                child.kill()
            except psutil.Error:
                pass
        if descendants:
            _gone, alive = psutil.wait_procs(descendants, timeout=timeout)
            if alive:
                raise subprocess.TimeoutExpired(
                    [child.pid for child in alive],
                    timeout,
                )
