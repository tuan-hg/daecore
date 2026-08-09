"""Process cleanup for tests that spawn Python interpreters."""
from __future__ import annotations

import subprocess

import psutil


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
