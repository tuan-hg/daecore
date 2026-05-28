"""cmd_doctor three-state rendering tests.

Auto-enables when meta.enc exists (Archon is operational) or when the
operator passes --three-state. Falls back to the flat output for
legacy/pre-Archon homes so install-time scripts still see the expected
shape.
"""
from __future__ import annotations

import argparse
import io
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


class _StubConfig:
    def __init__(self, home: Path) -> None:
        self.memory_root = home / 'memory'


class DoctorThreeStateTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-ecs-test-'))
        self.addCleanup(self._cleanup)
        (self._tmp / 'memory').mkdir(parents=True, exist_ok=True)

    def _cleanup(self) -> None:
        shutil.rmtree(self._tmp, ignore_errors=True)

    def _make_args(self, *, three_state: bool = False) -> argparse.Namespace:
        return argparse.Namespace(
            json=False,
            fix=False,
            yes=False,
            dry_run=False,
            project_root=str(self._tmp),
            three_state=three_state,
        )

    def _stub_checks(self):
        from daecore.doctor.signals import DoctorFinding
        return ([
            DoctorFinding(name='setup', status='OK', message=''),
            DoctorFinding(name='page_checksum_mismatch', status='FAIL', message='breach'),
            DoctorFinding(name='F-unknown', status='FAIL', message='unknown failure'),
        ], {})

    def test_flat_output_when_no_meta_enc_and_no_three_state_flag(self) -> None:
        from daecore.cli import daemon_commands as dc
        buf = io.StringIO()
        with patch.object(sys, 'stdout', buf), \
             patch.object(dc, '_load_config', return_value=_StubConfig(self._tmp)), \
             patch('daecore.doctor.checks.run_all_checks', return_value=self._stub_checks()):
            dc.cmd_doctor(self._make_args())
        out = buf.getvalue()
        # Flat rendering signature: "daecore doctor" header + per-row [STATUS] lines.
        self.assertIn('daecore doctor', out)
        # No three-state section headers.
        self.assertNotIn('BREACH SIGNAL', out)
        self.assertNotIn('ESCALATION', out)

    def test_three_state_when_three_state_flag_set(self) -> None:
        from daecore.cli import daemon_commands as dc
        buf = io.StringIO()
        with patch.object(sys, 'stdout', buf), \
             patch.object(dc, '_load_config', return_value=_StubConfig(self._tmp)), \
             patch('daecore.doctor.checks.run_all_checks', return_value=self._stub_checks()):
            dc.cmd_doctor(self._make_args(three_state=True))
        out = buf.getvalue()
        # Three-state rendering MUST surface the breach + escalation sections.
        self.assertIn('BREACH SIGNAL', out)
        self.assertIn('page_checksum_mismatch', out)
        self.assertIn('ESCALATION', out)
        # No flat-render preamble.
        self.assertNotIn('daecore doctor', out)

    def test_three_state_auto_enabled_when_meta_enc_exists(self) -> None:
        from daecore.cli import daemon_commands as dc
        # Create meta.enc so the autodetect path fires.
        (self._tmp / 'meta.enc').write_bytes(b'placeholder')
        buf = io.StringIO()
        with patch.object(sys, 'stdout', buf), \
             patch.object(dc, '_load_config', return_value=_StubConfig(self._tmp)), \
             patch('daecore.doctor.checks.run_all_checks', return_value=self._stub_checks()):
            dc.cmd_doctor(self._make_args(three_state=False))
        out = buf.getvalue()
        self.assertIn('BREACH SIGNAL', out)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
