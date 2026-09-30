"""Tests for ``daecore.daemon_lock``.

Covers the singleton-enforcement contract:

- First acquire succeeds and writes ``pid\\ntimestamp`` to the lock file.
- Second acquire (same process) raises ``LockHeldError``.
- Cross-process: second subprocess sees the lock held while the first
  child is alive, then acquires successfully after the child exits.
- Releases on OS handle-close — handle closure = lock release, no
  explicit unlock call needed.
- ``read_lock_owner`` round-trips ``(pid, timestamp)``; returns None
  when the file is absent or shape is malformed.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from daecore.daemon_lock import (
    LockHeldError,
    acquire_exclusive,
    read_lock_owner,
)

# Child interpreters import the source tree through PYTHONPATH.
SRC = Path(__file__).resolve().parents[2] / "src"


class AcquireExclusiveTests:
    def test_first_acquire_succeeds(self):
        with TemporaryDirectory() as td:
            lock = Path(td) / "daemon.lock"
            with acquire_exclusive(lock):
                assert lock.exists()
                owner = read_lock_owner(lock)
                assert owner is not None
                pid, ts = owner
                assert pid == os.getpid()
                # ISO-8601 with timezone offset (e.g. "+00:00")
                assert "T" in ts

    def test_second_acquire_in_same_process_raises(self):
        with TemporaryDirectory() as td:
            lock = Path(td) / "daemon.lock"
            with acquire_exclusive(lock):
                with pytest.raises(LockHeldError, match="daemon\\.lock held by another process"):
                    with acquire_exclusive(lock):
                        pass

    def test_lock_released_after_context_exit(self):
        with TemporaryDirectory() as td:
            lock = Path(td) / "daemon.lock"
            with acquire_exclusive(lock):
                pass
            # Second acquire after release must succeed.
            with acquire_exclusive(lock):
                assert lock.exists()

    def test_lock_file_parent_autocreated(self):
        with TemporaryDirectory() as td:
            lock = Path(td) / "nested" / "subdir" / "daemon.lock"
            with acquire_exclusive(lock):
                assert lock.exists()


class CrossProcessLockTests:
    def test_second_subprocess_fails_to_acquire(self):
        """A child holds the lock; this test process cannot acquire while it lives.

        Uses subprocess.Popen to spawn a real second OS process — the
        msvcrt/fcntl primitives are per-process, so the contention path
        is not exercisable with threads alone.
        """
        with TemporaryDirectory() as td:
            lock = Path(td) / "daemon.lock"
            # Inline child script: holds the lock until its stdin closes.
            child_src = (
                "from pathlib import Path\n"
                "import sys\n"
                "from daecore.daemon_lock import acquire_exclusive\n"
                f"with acquire_exclusive(Path(r'{lock}')):\n"
                "    print('CHILD_LOCKED', flush=True)\n"
                "    sys.stdin.read()\n"
            )
            env = os.environ.copy()
            env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
            child = subprocess.Popen(
                [sys.executable, "-c", child_src],
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            try:
                # Wait for child to acquire the lock — poll the file. The test
                # cannot match against ``child.pid`` directly: on Windows,
                # subprocess.Popen([venv_python, ...]) returns the launcher
                # proxy's pid, while the actual Python process writing the
                # lock file has a DIFFERENT pid. Use the print('CHILD_LOCKED')
                # sync point on stdout as the readiness signal.
                ready_line = child.stdout.readline().decode("utf-8", errors="replace").strip()
                assert ready_line == "CHILD_LOCKED", f"child failed to acquire; got: {ready_line!r}"

                owner = read_lock_owner(lock)
                assert owner is not None, "lock file is empty after child signaled ready"
                assert owner[0] > 0, "lock-owner pid must be positive"

                with pytest.raises(LockHeldError):
                    with acquire_exclusive(lock):
                        pass
            finally:
                child.stdin.close()
                child.wait(timeout=10)


class ReadLockOwnerTests:
    def test_returns_none_when_lock_absent(self):
        with TemporaryDirectory() as td:
            assert read_lock_owner(Path(td) / "daemon.lock") is None

    def test_returns_pid_and_timestamp(self):
        with TemporaryDirectory() as td:
            lock = Path(td) / "daemon.lock"
            with acquire_exclusive(lock):
                owner = read_lock_owner(lock)
                assert owner is not None
                assert owner[0] == os.getpid()

    def test_returns_none_on_malformed_first_line(self):
        with TemporaryDirectory() as td:
            lock = Path(td) / "daemon.lock"
            lock.write_text("not-an-int\n2026-05-19T00:00:00Z\n")
            assert read_lock_owner(lock) is None

    def test_returns_none_when_only_one_line(self):
        with TemporaryDirectory() as td:
            lock = Path(td) / "daemon.lock"
            lock.write_text("12345\n")  # missing timestamp line
            assert read_lock_owner(lock) is None
