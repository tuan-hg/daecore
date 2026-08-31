"""Tests for the ``runtime-current`` repair probe and action.

Both adapters consume ``daecore.daemon.runtime`` primitives: the probe via
``runtime.health()`` and the action via ``runtime.find_repair_target`` plus
``runtime.flip_to``.
"""
from __future__ import annotations

import os
import sys
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.assurance.repair.actions.runtime import (  # noqa: E402
    _remediate_repair_runtime_current,
)
from daecore.assurance.repair.probes.runtime import _check_runtime_current  # noqa: E402


class _Sandbox:
    """Sandbox DAECORE_HOME to a temp dir for the duration of with-block."""

    def __init__(self):
        self._td = None
        self._patch = None

    def __enter__(self):
        self._td = TemporaryDirectory()
        path = Path(self._td.name).resolve()
        self._patch = mock.patch.dict(
            os.environ, {"DAECORE_HOME": str(path)}, clear=False
        )
        self._patch.start()
        return path

    def __exit__(self, *_):
        self._patch.stop()
        self._td.cleanup()


def _make_target(home_dir: Path, name: str = "daecore-1.0.0") -> Path:
    target = home_dir / "runtime" / name
    py_dir = target / ("Scripts" if sys.platform == "win32" else "bin")
    py_dir.mkdir(parents=True)
    py = py_dir / ("python.exe" if sys.platform == "win32" else "python")
    py.write_text("")
    site = (
        target / "Lib" / "site-packages"
        if sys.platform == "win32"
        else target / "lib" / "python3.12" / "site-packages"
    )
    package = site / "daecore"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    dist = site / "daecore-1.0.0.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Name: daecore\nVersion: 1.0.0\n")
    (dist / "RECORD").write_text("daecore/__init__.py,,\n")
    return target


class RuntimeCurrentCheckTests(unittest.TestCase):
    def test_ok_when_no_pointer_exists(self):
        with _Sandbox():
            _finding_1 = _check_runtime_current()
            name, status, msg = _finding_1.name, _finding_1.status, _finding_1.message
            self.assertEqual(name, 'runtime-current')
            self.assertEqual(status, 'OK')
            self.assertIn('managed runtime not configured', msg)

    def test_ok_when_pointer_targets_existing_dir(self):
        with _Sandbox() as home_dir:
            target = _make_target(home_dir)
            (home_dir / "runtime" / "current").write_text(str(target) + "\n")
            _finding_2 = _check_runtime_current()
            _name, status, msg = _finding_2.name, _finding_2.status, _finding_2.message
            self.assertEqual(status, 'OK')
            self.assertIn(str(target), msg)

    def test_fail_when_pointer_targets_missing_dir(self):
        with _Sandbox() as home_dir:
            (home_dir / "runtime").mkdir()
            (home_dir / "runtime" / "current").write_text(
                str(home_dir / "runtime" / "ghost") + "\n"
            )
            _finding_3 = _check_runtime_current()
            _name, status, msg = _finding_3.name, _finding_3.status, _finding_3.message
            self.assertEqual(status, 'FAIL')
            self.assertIn('target missing', msg)

    def test_fail_message_notes_repair_target_when_available(self):
        with _Sandbox() as home_dir:
            (home_dir / "runtime").mkdir()
            (home_dir / "runtime" / "current").write_text(
                str(home_dir / "runtime" / "ghost") + "\n"
            )
            _make_target(home_dir, "daecore-1.0.0")
            _finding_4 = _check_runtime_current()
            _name, status, msg = _finding_4.name, _finding_4.status, _finding_4.message
            self.assertEqual(status, 'FAIL')
            self.assertIn('repair target available', msg)

    def test_fail_when_pointer_target_has_no_installed_distribution(self):
        with _Sandbox() as home_dir:
            target = home_dir / "runtime" / "daecore-incomplete"
            py_dir = target / ("Scripts" if sys.platform == "win32" else "bin")
            py_dir.mkdir(parents=True)
            (py_dir / ("python.exe" if sys.platform == "win32" else "python")).write_text("")
            (home_dir / "runtime" / "current").write_text(str(target) + "\n")

            finding = _check_runtime_current()

            self.assertEqual(finding.status, "FAIL")
            self.assertIn("runtime incomplete", finding.message)


class RemediateRepairRuntimeCurrentTests(unittest.TestCase):
    def test_repoints_pointer_to_newest_valid_target(self):
        with _Sandbox() as home_dir:
            _make_target(home_dir, "daecore-1.0.0")
            time.sleep(0.05)
            t2 = _make_target(home_dir, "daecore-1.1.0")
            outcome = _remediate_repair_runtime_current()
            self.assertEqual(outcome.status, 'fixed')
            self.assertIn(t2.name, outcome.detail)
            # Verify the pointer was actually written.
            from daecore.daemon import runtime
            self.assertEqual(runtime.current_target(), t2)

    def test_returns_skipped_when_no_repair_target(self):
        with _Sandbox():
            outcome = _remediate_repair_runtime_current()
            self.assertEqual(outcome.status, 'skipped')
            self.assertIn('daecore update', outcome.detail)

    def test_does_not_promote_a_runtime_with_only_a_package_marker(self):
        with _Sandbox() as home_dir:
            target = home_dir / "runtime" / "daecore-corrupt"
            py_dir = target / ("Scripts" if sys.platform == "win32" else "bin")
            py_dir.mkdir(parents=True)
            (py_dir / ("python.exe" if sys.platform == "win32" else "python")).write_text("")
            site = (
                target / "Lib" / "site-packages"
                if sys.platform == "win32"
                else target / "lib" / "python3.12" / "site-packages"
            )
            package = site / "daecore"
            package.mkdir(parents=True)
            (package / "__init__.py").write_text("")
            outcome = _remediate_repair_runtime_current()

            self.assertEqual(outcome.status, 'skipped')
            from daecore.daemon import runtime
            self.assertIsNone(runtime.current_target())

if __name__ == "__main__":
    unittest.main()


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _ambient_operation_authority():
    """Run direct action tests under the one registered repair operation."""
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import REPAIR_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope

    with operation_scope(
        REPAIR_OPERATION_TYPES["runtime.current-pointer.repair"],
        initiator=Initiator.INTERNAL,
    ):
        yield
