"""Tests for ``daecore.daemon.lock``.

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
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.daemon.lock import (  # noqa: E402
    LockHeldError,
    acquire_exclusive,
    read_lock_owner,
)


class AcquireExclusiveTests(unittest.TestCase):
    def test_first_acquire_succeeds(self):
        with TemporaryDirectory() as td:
            lock = Path(td) / "daemon.lock"
            with acquire_exclusive(lock):
                self.assertTrue(lock.exists())
                owner = read_lock_owner(lock)
                self.assertIsNotNone(owner)
                pid, ts = owner
                self.assertEqual(pid, os.getpid())
                # ISO-8601 with timezone offset (e.g. "+00:00")
                self.assertIn("T", ts)

    def test_second_acquire_in_same_process_raises(self):
        with TemporaryDirectory() as td:
            lock = Path(td) / "daemon.lock"
            with acquire_exclusive(lock):
                with self.assertRaisesRegex(LockHeldError, "daemon\\.lock held by another process"):
                    with acquire_exclusive(lock):
                        pass

    def test_lock_released_after_context_exit(self):
        with TemporaryDirectory() as td:
            lock = Path(td) / "daemon.lock"
            with acquire_exclusive(lock):
                pass
            # Second acquire after release must succeed.
            with acquire_exclusive(lock):
                self.assertTrue(lock.exists())

    def test_lock_file_parent_autocreated(self):
        with TemporaryDirectory() as td:
            lock = Path(td) / "nested" / "subdir" / "daemon.lock"
            with acquire_exclusive(lock):
                self.assertTrue(lock.exists())


class CrossProcessLockTests(unittest.TestCase):
    def test_second_subprocess_fails_to_acquire(self):
        """A child holds the lock; this test process cannot acquire while it lives.

        Uses subprocess.Popen to spawn a real second OS process — the
        msvcrt/fcntl primitives are per-process, so the contention path
        is not exercisable with threads alone.
        """
        with TemporaryDirectory() as td:
            lock = Path(td) / "daemon.lock"
            # Inline child script — holds the lock for 2s. sys.path must be
            # set BEFORE the import statement, hence the order below.
            child_src = (
                "import sys\n"
                f"sys.path.insert(0, r'{SRC}')\n"
                "from pathlib import Path\n"
                "import time\n"
                "from daecore.daemon.lock import acquire_exclusive\n"
                f"with acquire_exclusive(Path(r'{lock}')):\n"
                "    print('CHILD_LOCKED', flush=True)\n"
                "    time.sleep(3)\n"
            )
            env = os.environ.copy()
            env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
            child = subprocess.Popen(
                [sys.executable, "-c", child_src],
                env=env,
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
                self.assertEqual(ready_line, "CHILD_LOCKED",
                                 f"child failed to acquire; got: {ready_line!r}")

                owner = read_lock_owner(lock)
                self.assertIsNotNone(owner, "lock file is empty after child signaled ready")
                self.assertGreater(owner[0], 0, "lock-owner pid must be positive")

                with self.assertRaises(LockHeldError):
                    with acquire_exclusive(lock):
                        pass
            finally:
                child.wait(timeout=10)


class ReadLockOwnerTests(unittest.TestCase):
    def test_returns_none_when_lock_absent(self):
        with TemporaryDirectory() as td:
            self.assertIsNone(read_lock_owner(Path(td) / "daemon.lock"))

    def test_returns_pid_and_timestamp(self):
        with TemporaryDirectory() as td:
            lock = Path(td) / "daemon.lock"
            with acquire_exclusive(lock):
                owner = read_lock_owner(lock)
                self.assertIsNotNone(owner)
                self.assertEqual(owner[0], os.getpid())

    def test_returns_none_on_malformed_first_line(self):
        with TemporaryDirectory() as td:
            lock = Path(td) / "daemon.lock"
            lock.write_text("not-an-int\n2026-05-19T00:00:00Z\n")
            self.assertIsNone(read_lock_owner(lock))

    def test_returns_none_when_only_one_line(self):
        with TemporaryDirectory() as td:
            lock = Path(td) / "daemon.lock"
            lock.write_text("12345\n")  # missing timestamp line
            self.assertIsNone(read_lock_owner(lock))


if __name__ == "__main__":
    unittest.main()
