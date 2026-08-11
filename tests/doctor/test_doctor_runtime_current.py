"""Tests for the ``runtime-current`` doctor check + remediation.

Pre-decomposition state: the check lives in ``daecore.cli`` and the
remediation lives in ``daecore.doctor.remediation``. Both consume
``daecore.daemon.runtime`` primitives — the check via ``runtime.health()``,
the remediation via ``runtime.find_repair_target`` + ``runtime.flip_to``.
"""
from __future__ import annotations

import os
import sys
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.doctor.checks import (  # noqa: E402
    _check_runtime_current as _doctor_check_runtime_current,  # noqa: E402
)
from daecore.doctor.remediation import (  # noqa: E402
    REMEDIATION_REGISTRY,
    RemediationContext,
    SafetyTier,
    _remediate_repair_runtime_current,
)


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
    return target


class RuntimeCurrentCheckTests(unittest.TestCase):
    def test_ok_when_no_pointer_exists(self):
        with _Sandbox():
            _finding_1 = _doctor_check_runtime_current()
            name, status, msg = _finding_1.name, _finding_1.status, _finding_1.message
            self.assertEqual(name, 'runtime-current')
            self.assertEqual(status, 'OK')
            self.assertIn('managed runtime not configured', msg)

    def test_ok_when_pointer_targets_existing_dir(self):
        with _Sandbox() as home_dir:
            target = _make_target(home_dir)
            (home_dir / "runtime" / "current").write_text(str(target) + "\n")
            _finding_2 = _doctor_check_runtime_current()
            _name, status, msg = _finding_2.name, _finding_2.status, _finding_2.message
            self.assertEqual(status, 'OK')
            self.assertIn(str(target), msg)

    def test_fail_when_pointer_targets_missing_dir(self):
        with _Sandbox() as home_dir:
            (home_dir / "runtime").mkdir()
            (home_dir / "runtime" / "current").write_text(
                str(home_dir / "runtime" / "ghost") + "\n"
            )
            _finding_3 = _doctor_check_runtime_current()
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
            _finding_4 = _doctor_check_runtime_current()
            _name, status, msg = _finding_4.name, _finding_4.status, _finding_4.message
            self.assertEqual(status, 'FAIL')
            self.assertIn('repair target available', msg)


class RemediateRepairRuntimeCurrentTests(unittest.TestCase):
    def test_registered_as_auto_tier(self):
        entry = REMEDIATION_REGISTRY['runtime-current']
        self.assertEqual(entry.tier, SafetyTier.AUTO)
        self.assertIs(entry.fn, _remediate_repair_runtime_current)

    def test_repoints_pointer_to_newest_valid_target(self):
        with _Sandbox() as home_dir:
            _make_target(home_dir, "daecore-1.0.0")
            time.sleep(0.05)
            t2 = _make_target(home_dir, "daecore-1.1.0")
            ctx = RemediationContext(project_root=home_dir, yes=True, dry_run=False)
            outcome = _remediate_repair_runtime_current(ctx)
            self.assertEqual(outcome.status, 'fixed')
            self.assertIn(str(t2), outcome.detail)
            # Verify the pointer was actually written.
            from daecore.daemon import runtime
            self.assertEqual(runtime.current_target(), t2)

    def test_returns_skipped_when_no_repair_target(self):
        with _Sandbox() as home_dir:
            ctx = RemediationContext(project_root=home_dir, yes=True, dry_run=False)
            outcome = _remediate_repair_runtime_current(ctx)
            self.assertEqual(outcome.status, 'skipped')
            self.assertIn('reinstall required', outcome.detail)

    def test_dry_run_does_not_flip(self):
        with _Sandbox() as home_dir:
            _make_target(home_dir, "daecore-1.0.0")
            ctx = RemediationContext(project_root=home_dir, yes=True, dry_run=True)
            outcome = _remediate_repair_runtime_current(ctx)
            self.assertEqual(outcome.status, 'fixed')
            self.assertIn('dry-run', outcome.detail)
            # Pointer NOT written on dry-run.
            from daecore.daemon import runtime
            self.assertIsNone(runtime.current_target())


if __name__ == "__main__":
    unittest.main()


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _ambient_operation_authority(doctor_fix_authority):
    """Run every test in this module under the registered doctor-fix
    capability; direct check/remediation calls reach guarded writers that
    refuse without an admitted operation."""
    yield
