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

# A test's child that runs Daecore work is a process entry: it installs the daemon side's operation hooks
# first, as every Daecore process does when it starts.
PROCESS_START = 'from daecore.daemon import operation_hooks\noperation_hooks.install()\n'


def correct_wall_clock(root: Path, monkeypatch, *pids: int) -> None:
    """Show psutil the boot time a Linux clock correction leaves behind.

    The kernel reports boot time as the wall clock minus uptime, so moving the
    clock moves it. Nothing else in a process's record changes. Some psutil
    releases keep boot time once read, and there this would test nothing, so
    it stops unless psutil's own answer moved.
    """
    proc = root / 'proc'
    for pid in pids:
        (proc / str(pid)).mkdir(parents=True)
        for name in ('stat', 'statm'):
            (proc / str(pid) / name).write_bytes(Path(f'/proc/{pid}/{name}').read_bytes())
    moved = re.sub(rb'^btime (\d+)$', lambda found: b'btime %d' % (int(found[1]) + 5),
                   Path('/proc/stat').read_bytes(), flags=re.MULTILINE)
    (proc / 'stat').write_bytes(moved)
    started = {pid: psutil.Process(pid).create_time() for pid in pids}
    monkeypatch.setattr(psutil, 'PROCFS_PATH', str(proc))
    assert all(psutil.Process(pid).create_time() != started[pid] for pid in pids), 'psutil did not see the correction'


def publish_service(**changes) -> None:
    """Publish this test process as the installation's running service."""
    from daecore.daemon.pidfile import running_record, write_pidfile
    from daecore.paths import home
    from daecore.relay_support.processes import process_start_token
    from tests._helpers.daemon_tls import fixture_certificate

    record = running_record(pid=os.getpid(), host='127.0.0.1', port=7424, started_at=1., version='0.1.0',
                            runtime_fingerprint='test-runtime', python_executable=sys.executable, config=None,
                            attach_token='test-attachment', tls_certificate=fixture_certificate(),
                            process_start_token=process_start_token(os.getpid()))
    record.update(changes)
    write_pidfile(home() / 'daemon.pid', record)


def hidden_console() -> dict:
    """Start a Windows child in a console of its own that never reaches the screen.

    Windows hands every new console to the default terminal, which opens a window on
    the user's desktop even when the child names another desktop. A console started
    hidden is not handed over, so it stays invisible while still being a real console.
    """
    startup = subprocess.STARTUPINFO()
    startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startup.wShowWindow = subprocess.SW_HIDE
    return {'creationflags': subprocess.CREATE_NEW_CONSOLE, 'startupinfo': startup}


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


def assert_stopped(process: subprocess.Popen) -> None:
    """Check a child that Daecore stopped by its recorded identity, not as its parent.

    macOS says that a killed process is gone shortly before its parent can collect it.
    """
    if sys.platform == 'darwin':
        process.wait(timeout=5)
    assert process.poll() is not None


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
