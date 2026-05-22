"""Regression tests for Finding #2 — _read_pointer misses broken symlinks.

Before the fix, ``_read_pointer`` called ``link.exists()`` first.
``Path.exists()`` follows symlinks; a broken symlink (target deleted) returns
False, so the function returned None. Doctor saw "no pointer" and skipped
repair instead of classifying the install as BROKEN.

Fix: check ``is_symlink()`` before ``exists()`` so a broken symlink returns
the (possibly-nonexistent) target path, allowing the caller to classify BROKEN.
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.daemon.runtime import _read_pointer  # noqa: E402


class ReadPointerBrokenSymlinkTests(unittest.TestCase):

    @unittest.skipUnless(sys.platform != "win32", "symlink creation requires privilege on Windows")
    def test_read_pointer_broken_symlink_returns_target(self):
        """A symlink whose target has been deleted must return the (dead) target path.

        The bug: ``Path.exists()`` follows symlinks → returns False for a broken
        symlink → function returns None → doctor misclassifies as "no pointer".

        After fix: ``is_symlink()`` is checked first and returns True; the dead
        target is returned via ``os.readlink`` so the caller can detect BROKEN.
        """
        with TemporaryDirectory() as td:
            runtime_dir = Path(td) / "runtime"
            runtime_dir.mkdir()
            target = runtime_dir / "daecore-1.0.0"
            link = runtime_dir / "current"

            # Create then delete the target — simulates an uninstalled version
            target.mkdir()
            os.symlink(str(target), str(link))
            target.rmdir()

            # Precondition: the symlink is broken
            self.assertTrue(link.is_symlink(), "link must be a symlink")
            self.assertFalse(link.exists(), "broken symlink target does not exist")

            result = _read_pointer(link)
            self.assertIsNotNone(
                result,
                "broken symlink must return the (dead) target path, not None"
            )
            self.assertEqual(result, Path(str(target)))

    @unittest.skipUnless(sys.platform != "win32", "symlink creation requires privilege on Windows")
    def test_read_pointer_valid_symlink_returns_target(self):
        """Happy path: a valid symlink pointing to an existing dir returns the target."""
        with TemporaryDirectory() as td:
            runtime_dir = Path(td) / "runtime"
            runtime_dir.mkdir()
            target = runtime_dir / "daecore-1.0.0"
            target.mkdir()
            link = runtime_dir / "current"
            os.symlink(str(target), str(link))

            result = _read_pointer(link)
            self.assertIsNotNone(result)
            self.assertEqual(result, Path(str(target)))

    def test_read_pointer_text_marker_falls_through(self):
        """Windows text-marker case: a regular file containing a path is returned."""
        with TemporaryDirectory() as td:
            runtime_dir = Path(td) / "runtime"
            runtime_dir.mkdir()
            target_path = Path(td) / "runtime" / "daecore-1.0.0"
            target_path.mkdir()
            marker = runtime_dir / "current"
            marker.write_text(str(target_path) + "\n")

            result = _read_pointer(marker)
            self.assertIsNotNone(result)
            self.assertEqual(result, target_path)

    def test_read_pointer_missing_link_returns_none(self):
        """Neither symlink nor text marker exists → returns None."""
        with TemporaryDirectory() as td:
            link = Path(td) / "runtime" / "current"
            result = _read_pointer(link)
            self.assertIsNone(result)


class HealthBrokenPointerTests(unittest.TestCase):
    """Verify health() classifies BROKEN when _read_pointer returns a path
    whose target does not exist.

    This exercises the integration between the fixed _read_pointer and the
    health() state machine. Before the fix, a broken symlink made _read_pointer
    return None → health() reported DOWN (no pointer), not BROKEN.
    """

    @unittest.skipUnless(sys.platform != "win32", "symlink creation requires privilege on Windows")
    def test_health_reports_broken_for_broken_symlink_pointer(self):
        """health() must return BROKEN when the runtime/current symlink is broken."""
        from unittest.mock import patch

        from daecore.daemon import runtime
        from daecore.daemon.runtime import RuntimeState

        with TemporaryDirectory() as td:
            home = Path(td)
            runtime_dir = home / "runtime"
            runtime_dir.mkdir()
            target = runtime_dir / "daecore-1.0.0"
            target.mkdir()
            link = runtime_dir / "current"
            os.symlink(str(target), str(link))
            target.rmdir()  # break the symlink

            with patch.dict(os.environ, {"DAECORE_HOME": str(home)}, clear=False):
                h = runtime.health()
            self.assertEqual(
                h.state, RuntimeState.BROKEN,
                f"expected BROKEN for broken symlink pointer, got {h.state}"
            )


if __name__ == "__main__":
    unittest.main()
