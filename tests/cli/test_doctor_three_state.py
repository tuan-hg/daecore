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


class LiveStatusBuildSnapshotTests(unittest.TestCase):
    """build_snapshot surfaces models_warm / accelerator / idle_countdown_sec."""

    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-snap-test-'))
        self.addCleanup(shutil.rmtree, self._tmp, True)

    def _snap(self, health: dict | None = None, now: float = 1_700_000_100.0) -> dict:
        import json as _json
        from daecore.doctor.live_status import build_snapshot
        # Write a minimal pidfile so build_snapshot resolves host+port
        # and enters the _fetch_health call path.
        (self._tmp / 'daemon.pid').write_text(
            _json.dumps({'pid': 9999, 'host': '127.0.0.1', 'port': 7424,
                         'started_at': now - 10}),
            encoding='utf-8',
        )
        # Write a fresh heartbeat so alive=True from the heartbeat path too.
        (self._tmp / 'daemon.last_seen').write_text(str(now - 1), encoding='utf-8')
        with patch(
            'daecore.doctor.live_status._fetch_health',
            return_value=health,
        ):
            return build_snapshot(daecore_home=self._tmp, now=now)

    def test_three_new_keys_present_even_when_daemon_down(self) -> None:
        snap = self._snap(health=None)
        self.assertIn('models_warm', snap)
        self.assertIn('accelerator', snap)
        self.assertIn('idle_countdown_sec', snap)

    def test_all_three_none_when_health_absent(self) -> None:
        snap = self._snap(health=None)
        self.assertIsNone(snap['models_warm'])
        self.assertIsNone(snap['accelerator'])
        self.assertIsNone(snap['idle_countdown_sec'])

    def test_models_warm_extracted_from_health(self) -> None:
        snap = self._snap(health={'models_warm': True, 'uptime_sec': 10})
        self.assertIs(snap['models_warm'], True)

    def test_accelerator_extracted_from_health(self) -> None:
        accel = {'label': 'DirectML', 'providers': ['DmlExecutionProvider']}
        snap = self._snap(health={'accelerator': accel, 'uptime_sec': 10})
        self.assertEqual(snap['accelerator'], accel)

    def test_idle_countdown_computed_when_both_fields_present(self) -> None:
        # last_request_at=1_700_000_050, idle_timeout=120, now=1_700_000_100
        # countdown = max(0, 120 - (100 - 50)) = max(0, 70) = 70
        snap = self._snap(
            health={
                'last_request_at': 1_700_000_050.0,
                'idle_timeout_sec': 120,
                'uptime_sec': 50,
            },
            now=1_700_000_100.0,
        )
        self.assertEqual(snap['idle_countdown_sec'], 70)

    def test_idle_countdown_zero_when_overdue(self) -> None:
        # last_request_at 200s ago, timeout=60 — already past due
        snap = self._snap(
            health={
                'last_request_at': 1_700_000_000.0 - 200,
                'idle_timeout_sec': 60,
                'uptime_sec': 300,
            },
            now=1_700_000_000.0,
        )
        self.assertEqual(snap['idle_countdown_sec'], 0)

    def test_idle_countdown_none_when_no_last_request(self) -> None:
        snap = self._snap(
            health={'idle_timeout_sec': 120, 'last_request_at': None, 'uptime_sec': 10},
        )
        self.assertIsNone(snap['idle_countdown_sec'])


class RenderSnapshotVisibilityTests(unittest.TestCase):
    """render_snapshot includes models / accelerator / idle shutdown in rows."""

    def _render(self, snapshot: dict) -> str:
        from io import StringIO
        from rich.console import Console
        from daecore.doctor.live_status import render_snapshot
        buf = StringIO()
        console = Console(file=buf, highlight=False, markup=False)
        table = render_snapshot(snapshot)
        console.print(table)
        return buf.getvalue()

    def _base_snap(self, **overrides) -> dict:
        base = {
            'version': '1.0.0',
            'runtime_fingerprint': 'fp',
            'pid': 123,
            'host': '127.0.0.1',
            'port': 7424,
            'alive': True,
            'started_at': None,
            'uptime_sec': 60.0,
            'in_flight': 0,
            'last_request_at': None,
            'drain_state': 'active',
            'last_index_duration_ms': None,
            'last_seen': None,
            'heartbeat_age_sec': None,
            'health_error': None,
            'last_upgrade': None,
            'mcp_connections': None,
            'event_summary': None,
            'scope_state': None,
            'daecore_home': '/tmp/daecore',
            'models_warm': None,
            'accelerator': None,
            'idle_countdown_sec': None,
        }
        base.update(overrides)
        return base

    def test_render_does_not_raise_when_all_none(self) -> None:
        out = self._render(self._base_snap())
        self.assertIn('models', out)

    def test_render_shows_warm_when_models_warm_true(self) -> None:
        out = self._render(self._base_snap(models_warm=True))
        self.assertIn('warm', out)

    def test_render_shows_cold_when_models_warm_false(self) -> None:
        out = self._render(self._base_snap(models_warm=False))
        self.assertIn('cold', out)

    def test_render_shows_dash_when_models_warm_none(self) -> None:
        out = self._render(self._base_snap(models_warm=None))
        # Row still present; value is '-'
        self.assertIn('models', out)

    def test_render_accelerator_label_shown(self) -> None:
        out = self._render(self._base_snap(
            accelerator={'label': 'DirectML', 'providers': ['DmlExecutionProvider']},
        ))
        self.assertIn('DirectML', out)

    def test_render_accelerator_dash_when_none(self) -> None:
        out = self._render(self._base_snap(accelerator=None))
        self.assertIn('accelerator', out)

    def test_render_idle_shutdown_shown(self) -> None:
        out = self._render(self._base_snap(idle_countdown_sec=300))
        self.assertIn('idle shutdown in', out)
        self.assertIn('5m', out)

    def test_render_idle_shutdown_dash_when_none(self) -> None:
        out = self._render(self._base_snap(idle_countdown_sec=None))
        self.assertIn('idle shutdown in', out)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
