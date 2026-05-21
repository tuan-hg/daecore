"""Regression tests for Finding #1 — read_lock_owner returns stale content.

Before the fix, ``read_lock_owner`` only checked ``lock_path.exists()`` and
read the file body. After clean ``acquire_exclusive`` exit the lock file remains
on disk with the prior PID+timestamp; ``read_lock_owner`` returned stale
``(pid, ts)`` instead of None, causing ``runtime.health()`` to misreport state.

Fix: ``read_lock_owner`` now performs a non-blocking OS lock probe. If no
process holds the lock (file is stale) it returns None. Only if the probe
confirms the lock is held does it return file content.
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
    acquire_exclusive,
    read_lock_owner,
)


class ReadLockOwnerStaleTests(unittest.TestCase):

    def test_read_lock_owner_returns_none_after_clean_release(self):
        """After acquire_exclusive context exits, read_lock_owner must return None.

        The bug: lock file persists on disk with the prior pid+timestamp.
        Old read_lock_owner read the file body and returned stale (pid, ts).
        """
        with TemporaryDirectory() as td:
            lock = Path(td) / "daemon.lock"
            with acquire_exclusive(lock):
                # Confirm it's readable while held
                owner = read_lock_owner(lock)
                self.assertIsNotNone(owner, "must report owner while lock is held")
            # After context exit lock is released; file still exists on disk
            self.assertTrue(lock.exists(), "lock file must persist on disk after release")
            owner_after = read_lock_owner(lock)
            self.assertIsNone(
                owner_after,
                f"read_lock_owner must return None after clean release; got {owner_after!r}"
            )

    def test_probe_does_not_block_subsequent_acquire(self):
        """Calling read_lock_owner when no lock is held must not prevent
        the next acquire_exclusive from succeeding.

        The probe must release the test lock before returning so the next
        acquire is not blocked.
        """
        with TemporaryDirectory() as td:
            lock = Path(td) / "daemon.lock"
            # Pre-seed the lock file so read_lock_owner has something to probe
            lock.write_text("99999\n2026-01-01T00:00:00+00:00\n")

            # Multiple probe calls must not leave a dangling lock
            for _ in range(3):
                result = read_lock_owner(lock)
                self.assertIsNone(result, "stale file with no OS lock must return None")

            # acquire must succeed after repeated probes
            with acquire_exclusive(lock):
                pass  # must not raise LockHeldError

    def test_read_lock_owner_returns_owner_while_held_cross_process(self):
        """read_lock_owner must return (pid, ts) while another process holds the lock.

        Uses a subprocess because fcntl/msvcrt lock primitives are per-PROCESS.
        A second thread in the same process would see the lock as free on POSIX
        (fcntl advisory locks are per open-file-description, and the parent
        already holds one). A subprocess gives a genuinely different OS handle.
        """
        with TemporaryDirectory() as td:
            lock = Path(td) / "daemon.lock"

            # Child script: acquire the lock, signal readiness, then wait.
            child_src = (
                "import sys\n"
                f"sys.path.insert(0, r'{SRC}')\n"
                "from pathlib import Path\n"
                "from daecore.daemon.lock import acquire_exclusive\n"
                f"with acquire_exclusive(Path(r'{lock}')):\n"
                "    print('CHILD_LOCKED', flush=True)\n"
                "    sys.stdin.readline()\n"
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
                ready = child.stdout.readline().decode("utf-8", errors="replace").strip()
                self.assertEqual(
                    ready, "CHILD_LOCKED",
                    f"child failed to signal readiness; got: {ready!r}"
                )

                owner = read_lock_owner(lock)
                self.assertIsNotNone(
                    owner,
                    "read_lock_owner must return (pid, ts) while lock is held by child"
                )
                pid, ts = owner
                self.assertGreater(pid, 0, "pid must be a positive integer")
                self.assertIn("T", ts, "timestamp must be ISO-8601 with T separator")
            finally:
                if child.poll() is None:
                    try:
                        assert child.stdin is not None
                        child.stdin.write(b"\n")
                        child.stdin.flush()
                        child.stdin.close()
                        child.wait(timeout=10)
                    except (BrokenPipeError, subprocess.TimeoutExpired):
                        child.terminate()
                        child.wait(timeout=10)


if __name__ == "__main__":
    unittest.main()
