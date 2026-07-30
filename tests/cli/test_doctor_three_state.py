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
             patch.object(dc, '_doctor_global_config', return_value=_StubConfig(self._tmp)), \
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
             patch.object(dc, '_doctor_global_config', return_value=_StubConfig(self._tmp)), \
             patch('daecore.doctor.checks.run_all_checks', return_value=self._stub_checks()):
            dc.cmd_doctor(self._make_args(three_state=True))
        out = buf.getvalue()
        # Three-state rendering MUST surface the breach + escalation sections.
        self.assertIn('BREACH SIGNAL', out)
        self.assertIn('page_checksum_mismatch', out)
        self.assertIn('ESCALATION', out)
        # The specialist view uses the shared command header/checklist grammar.
        self.assertIn('daecore doctor', out)

    def test_three_state_uses_shared_checklist_and_timed_terminal_verdict(self) -> None:
        from daecore.cli import daemon_commands as dc

        checks, _meta = self._stub_checks()
        buf = io.StringIO()
        with patch.object(sys, 'stdout', buf), \
             patch.object(dc, '_doctor_global_config', return_value=_StubConfig(self._tmp)), \
             patch('daecore.doctor.checks.run_all_checks', return_value=(checks, {})):
            dc.cmd_doctor(self._make_args(three_state=True))

        rendered = buf.getvalue()
        self.assertIn('daecore doctor', rendered)
        self.assertIn('BREACH SIGNAL', rendered)
        self.assertIn('page_checksum_mismatch', rendered)
        self.assertIn('fix: daecore archon acknowledge', rendered)
        self.assertIn('ESCALATION', rendered)
        self.assertIn('fix: daecore update', rendered)
        self.assertIn('HEALTHY checks', rendered)
        self.assertIn('doctor found action-required findings', rendered)
        self.assertIn('0.0s', rendered)

    def test_three_state_auto_enabled_when_meta_enc_exists(self) -> None:
        from daecore.cli import daemon_commands as dc
        # Create meta.enc so the autodetect path fires.
        (self._tmp / 'meta.enc').write_bytes(b'placeholder')
        buf = io.StringIO()
        with patch.object(sys, 'stdout', buf), \
             patch.object(dc, '_doctor_global_config', return_value=_StubConfig(self._tmp)), \
             patch('daecore.doctor.checks.run_all_checks', return_value=self._stub_checks()):
            dc.cmd_doctor(self._make_args(three_state=False))
        out = buf.getvalue()
        self.assertIn('BREACH SIGNAL', out)


class DoctorActivationExitTests(unittest.TestCase):
    """cmd_doctor must exit non-zero on ACTIVATION across all render paths."""

    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-act-test-'))
        self.addCleanup(shutil.rmtree, self._tmp, True)
        (self._tmp / 'memory').mkdir(parents=True, exist_ok=True)

    def _args(self, *, json_mode: bool = False, three_state: bool = False) -> argparse.Namespace:
        return argparse.Namespace(
            json=json_mode, fix=False, yes=False, dry_run=False,
            project_root=str(self._tmp), three_state=three_state,
        )

    def _activation_checks(self):
        from daecore.doctor.signals import DoctorFinding
        return ([
            DoctorFinding(name='setup', status='OK', message=''),
            DoctorFinding(name='classifier', status='ACTIVATION',
                          message='not staged; run warm'),
        ], {})

    def _all_ok_checks(self):
        from daecore.doctor.signals import DoctorFinding
        return ([
            DoctorFinding(name='setup', status='OK', message=''),
            DoctorFinding(name='classifier', status='OK', message='staged'),
        ], {})

    def _run(self, checks, *, json_mode=False, three_state=False, meta_enc=False):
        from daecore.cli import daemon_commands as dc
        if meta_enc:
            (self._tmp / 'meta.enc').write_bytes(b'placeholder')
        buf = io.StringIO()
        with patch.object(sys, 'stdout', buf), \
             patch.object(dc, '_doctor_global_config', return_value=_StubConfig(self._tmp)), \
             patch('daecore.doctor.checks.run_all_checks', return_value=checks):
            rc = dc.cmd_doctor(self._args(json_mode=json_mode, three_state=three_state))
        return rc, buf.getvalue()

    def test_json_path_exits_1_on_activation(self) -> None:
        rc, out = self._run(self._activation_checks(), json_mode=True)
        self.assertEqual(rc, 1)
        self.assertIn('ACTIVATION', out)

    def test_three_state_path_exits_1_on_activation(self) -> None:
        rc, out = self._run(self._activation_checks(), meta_enc=True)
        self.assertEqual(rc, 1)
        # ACTIVATION band renders at the top.
        self.assertIn('ACTIVATION', out)

    def test_flat_path_exits_1_on_activation(self) -> None:
        rc, _out = self._run(self._activation_checks())
        self.assertEqual(rc, 1)

    def test_healthy_install_renders_short_all_active_line(self) -> None:
        # A clean install (meta.enc present -> three-state) with only OK
        # findings renders the short healthy-silent line, not a wall, exit 0.
        rc, out = self._run(self._all_ok_checks(), meta_enc=True)
        self.assertEqual(rc, 0)
        self.assertIn('HEALTHY', out)
        self.assertNotIn('ACTIVATION', out)
        self.assertNotIn('BREACH', out)


class DoctorReconcilerReadbackExitTests(unittest.TestCase):
    """reconciler-readback exit codes must agree across all three render paths.

    Regression guard for the WARN-over-fires bug: an advisory reconciler-readback
    WARN (DRIFT_DETECTED / malformed snapshot) must NOT fail the doctor run in the
    three-state path (it was routing to upstream_patch_required -> exit 1, while
    JSON/flat exit 0). A loud BREACH_SIGNAL / REPAIR_BLOCKED_EXTERNAL emits
    ACTIVATION and must exit 1 everywhere.
    """

    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-readback-test-'))
        self.addCleanup(shutil.rmtree, self._tmp, True)
        (self._tmp / 'memory').mkdir(parents=True, exist_ok=True)

    def _args(self, *, json_mode: bool = False, three_state: bool = False) -> argparse.Namespace:
        return argparse.Namespace(
            json=json_mode, fix=False, yes=False, dry_run=False,
            project_root=str(self._tmp), three_state=three_state,
        )

    def _run(self, finding, *, json_mode=False, three_state=False, meta_enc=False):
        from daecore.cli import daemon_commands as dc
        from daecore.doctor.signals import DoctorFinding
        if meta_enc:
            (self._tmp / 'meta.enc').write_bytes(b'placeholder')
        checks = ([
            DoctorFinding(name='setup', status='OK', message=''),
            finding,
        ], {})
        buf = io.StringIO()
        with patch.object(sys, 'stdout', buf), \
             patch.object(dc, '_doctor_global_config', return_value=_StubConfig(self._tmp)), \
             patch('daecore.doctor.checks.run_all_checks', return_value=checks):
            rc = dc.cmd_doctor(self._args(json_mode=json_mode, three_state=three_state))
        return rc, buf.getvalue()

    def _drift_warn(self):
        from daecore.doctor.signals import DoctorFinding
        return DoctorFinding(
            name='reconciler-readback', status='WARN',
            message='reconciler DRIFT_DETECTED: SomeReconciler',
        )

    def _malformed_warn(self):
        from daecore.doctor.signals import DoctorFinding
        return DoctorFinding(
            name='reconciler-readback', status='WARN',
            message='reconciler_state.json present but unreadable',
        )

    def _loud_activation(self):
        from daecore.doctor.signals import DoctorFinding
        return DoctorFinding(
            name='reconciler-readback', status='ACTIVATION',
            message='reconciler needs operator action: ChainIntegrityReconciler',
        )

    def test_three_state_drift_warn_exits_0(self) -> None:
        # meta.enc present -> three-state path (doctor's primary live surface).
        rc, _out = self._run(self._drift_warn(), meta_enc=True)
        self.assertEqual(rc, 0)

    def test_three_state_malformed_warn_exits_0(self) -> None:
        rc, _out = self._run(self._malformed_warn(), meta_enc=True)
        self.assertEqual(rc, 0)

    def test_three_state_loud_activation_exits_1(self) -> None:
        rc, out = self._run(self._loud_activation(), meta_enc=True)
        self.assertEqual(rc, 1)
        self.assertIn('ACTIVATION', out)

    def test_json_drift_warn_exits_0(self) -> None:
        rc, _out = self._run(self._drift_warn(), json_mode=True)
        self.assertEqual(rc, 0)

    def test_flat_drift_warn_exits_0(self) -> None:
        rc, _out = self._run(self._drift_warn())
        self.assertEqual(rc, 0)

    def test_flat_and_json_paths_exit_0_on_drift(self) -> None:
        # The defect was the three render paths disagreeing on the same input.
        # This covers flat + json (both share self._tmp, no meta.enc); the
        # three-state path is asserted by test_three_state_drift_warn_exits_0
        # with its own meta.enc, so all three agree on rc 0 for a DRIFT WARN.
        flat, _ = self._run(self._drift_warn())
        js, _ = self._run(self._drift_warn(), json_mode=True)
        self.assertEqual((flat, js), (0, 0))


class DoctorDiscoveryCascadeNoticeExitTests(unittest.TestCase):
    """discovery-cascade-notice's INFO status must not fail the doctor run in
    ANY render path (flat, json, three-state) -- it is an advisory,
    self-silencing config notice, never a blocking condition.

    Same regression SHAPE this file already guards for reconciler-readback's
    WARN (see DoctorReconcilerReadbackExitTests): an unclassified WARN falls
    into upstream_patch_required in three-state mode, which DOES exit 1 even
    though the flat/json paths exit 0 for the same finding. This check
    deliberately emits status='INFO' rather than 'WARN' so it routes to
    internal_handling via partition_findings' own `if f.status == 'INFO'`
    branch (doctor/three_state.py) -- no name-registration in
    _INTERNAL_HANDLING_SIGNALS is needed, unlike reconciler-readback's WARN
    case, which required exactly that special-case to close the same gap.
    """

    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-cascade-notice-test-'))
        self.addCleanup(shutil.rmtree, self._tmp, True)
        (self._tmp / 'memory').mkdir(parents=True, exist_ok=True)

    def _args(self, *, json_mode: bool = False, three_state: bool = False) -> argparse.Namespace:
        return argparse.Namespace(
            json=json_mode, fix=False, yes=False, dry_run=False,
            project_root=str(self._tmp), three_state=three_state,
        )

    def _notice_finding(self):
        from daecore.doctor.signals import DoctorFinding
        return DoctorFinding(
            name='discovery-cascade-notice', status='INFO',
            message='Discovery cascade is on by default and has indexed 3 '
                     'files beyond your declared [[sources]] (non-declared '
                     "source(s): scratch). If you scoped [[sources]] "
                     'deliberately: set `[discovery] cascade = false` to '
                     'index only declared sources, add paths to '
                     '`.daecoreignore`, or set `[discovery] cascade = true` '
                     'to accept and silence this notice.',
        )

    def _run(self, finding, *, json_mode=False, three_state=False, meta_enc=False):
        from daecore.cli import daemon_commands as dc
        from daecore.doctor.signals import DoctorFinding
        if meta_enc:
            (self._tmp / 'meta.enc').write_bytes(b'placeholder')
        checks = ([
            DoctorFinding(name='setup', status='OK', message=''),
            finding,
        ], {})
        buf = io.StringIO()
        with patch.object(sys, 'stdout', buf), \
             patch.object(dc, '_doctor_global_config', return_value=_StubConfig(self._tmp)), \
             patch('daecore.doctor.checks.run_all_checks', return_value=checks):
            rc = dc.cmd_doctor(self._args(json_mode=json_mode, three_state=three_state))
        return rc, buf.getvalue()

    def test_three_state_notice_exits_0(self) -> None:
        # meta.enc present -> three-state path (doctor's primary live surface,
        # and the ONLY path where an unclassified WARN would have exited 1).
        rc, out = self._run(self._notice_finding(), meta_enc=True)
        self.assertEqual(rc, 0)
        self.assertIn('discovery-cascade-notice', out)

    def test_json_notice_exits_0(self) -> None:
        rc, _out = self._run(self._notice_finding(), json_mode=True)
        self.assertEqual(rc, 0)

    def test_flat_notice_exits_0(self) -> None:
        rc, _out = self._run(self._notice_finding())
        self.assertEqual(rc, 0)

    def test_all_three_paths_agree_on_exit_0(self) -> None:
        three_state, _ = self._run(self._notice_finding(), meta_enc=True)
        flat, _ = self._run(self._notice_finding())
        js, _ = self._run(self._notice_finding(), json_mode=True)
        self.assertEqual((three_state, flat, js), (0, 0, 0))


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
    """render_snapshot includes recall path / accelerator / idle shutdown rows.

    ``models_warm`` answers "can this daemon serve a recall?", which is why the
    row it drives is labelled ``recall path`` and reads ready/cold rather than
    warm/cold: the flag is true with the searcher up and says nothing about
    which models are resident. Actual per-model warmth is a SEPARATE row
    (``model residency``) fed by a separate snapshot key, covered in
    tests/doctor/test_live_status_residency.py — assert it there, not here.
    """

    def _render(self, snapshot: dict) -> str:
        from io import StringIO

        from rich.console import Console

        from daecore.doctor.live_status import render_snapshot
        buf = StringIO()
        # Explicit width: Rich reads COLUMNS from the environment, and a narrow
        # console ellipsizes Value cells ('127.0.0.1:74…'), which would break
        # the row assertions below on some terminals and not others.
        console = Console(file=buf, highlight=False, markup=False, width=200)
        table = render_snapshot(snapshot)
        console.print(table)
        return buf.getvalue()

    def _row_value(self, out: str, label: str) -> str:
        """Return the Value-column cell for the row whose Field cell equals
        ``label``, by splitting on the box-drawing column separator ('|').
        Anchors an assertion to one specific row instead of a bare
        ``assertIn`` that could match the placeholder on an unrelated row.
        """
        for line in out.splitlines():
            cells = [cell.strip() for cell in line.split('│')]
            if len(cells) >= 3 and cells[1] == label:
                return cells[2]
        raise AssertionError(f'no rendered row found for label {label!r} in:\n{out}')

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
            'last_update': None,
            'mcp_connections': None,
            'event_summary': None,
            'daecore_home': '/tmp/daecore',
            'models_warm': None,
            'accelerator': None,
            'idle_countdown_sec': None,
        }
        base.update(overrides)
        return base

    def test_render_does_not_raise_when_all_none(self) -> None:
        # A snapshot of nothing but Nones still renders, and the recall-path
        # row is present rather than dropped for want of a value.
        out = self._render(self._base_snap())
        self.assertIn('recall path', out)

    def test_render_shows_ready_when_models_warm_true(self) -> None:
        # Anchored to the row: a bare assertIn would also match 'ready'
        # anywhere else the table happens to say it.
        out = self._render(self._base_snap(models_warm=True))
        self.assertEqual(self._row_value(out, 'recall path'), 'ready')

    def test_render_shows_cold_when_models_warm_false(self) -> None:
        # Anchored for a second reason: the model-residency row renders
        # '0/3 (all cold)' when every model is cold, so a bare assertIn('cold')
        # passes even with the recall-path row missing entirely.
        out = self._render(self._base_snap(models_warm=False))
        self.assertEqual(self._row_value(out, 'recall path'), 'cold')

    def test_render_shows_dash_when_models_warm_none(self) -> None:
        # Kills: render_snapshot's inline recall-path expression
        # (`'ready' if _mw else ('cold' if _mw is not None else '-')`)
        # regressing to blank, 'N/A', or a leaked 'ready'/'cold' for the
        # None case — unknown readiness must not read as an answer. Pins the
        # exact placeholder ('-') the code emits, anchored to the row so it
        # can't pass on some other row's dash.
        out = self._render(self._base_snap(models_warm=None))
        self.assertEqual(self._row_value(out, 'recall path'), '-')

    def test_render_accelerator_label_shown(self) -> None:
        out = self._render(self._base_snap(
            accelerator={'label': 'DirectML', 'providers': ['DmlExecutionProvider']},
        ))
        self.assertIn('DirectML', out)

    def test_render_accelerator_dash_when_none(self) -> None:
        # Kills: _fmt_accelerator(None) regressing away from its
        # documented '-' return for a non-dict accelerator value (e.g.
        # blank or 'N/A'). Anchored to the 'accelerator' row.
        out = self._render(self._base_snap(accelerator=None))
        self.assertEqual(self._row_value(out, 'accelerator'), '-')

    def test_render_idle_shutdown_shown(self) -> None:
        out = self._render(self._base_snap(idle_countdown_sec=300))
        self.assertIn('idle shutdown in', out)
        self.assertIn('5m', out)

    def test_render_idle_shutdown_dash_when_none(self) -> None:
        # Kills: _fmt_duration(None) regressing away from its documented
        # em-dash ('—') return when idle_countdown_sec is None (e.g.
        # blank or 'N/A'). Note this placeholder is the em dash, not the
        # ASCII hyphen used by the models/accelerator rows above -- pin
        # the exact character. Anchored to the 'idle shutdown in' row.
        out = self._render(self._base_snap(idle_countdown_sec=None))
        self.assertEqual(self._row_value(out, 'idle shutdown in'), '—')


class DoctorProblemsFirstTests(unittest.TestCase):
    """The flat (non-Archon) default is problems-first; --all shows every check.

    Only the non-three-state path changed: with no meta.enc and no
    --three-state, the default lists only findings that need attention and
    closes with a dim tally, while --all renders the full checklist. A clean
    run collapses to a single bold verdict.
    """

    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-pf-test-'))
        self.addCleanup(shutil.rmtree, self._tmp, True)
        (self._tmp / 'memory').mkdir(parents=True, exist_ok=True)

    def _args(self, *, show_all: bool = False) -> argparse.Namespace:
        return argparse.Namespace(
            json=False, fix=False, yes=False, dry_run=False,
            project_root=str(self._tmp), three_state=False, all=show_all,
        )

    def _run(self, checks, *, show_all: bool = False):
        from daecore.cli import daemon_commands as dc
        buf = io.StringIO()
        with patch.object(sys, 'stdout', buf), \
             patch.object(dc, '_doctor_global_config', return_value=_StubConfig(self._tmp)), \
             patch('daecore.doctor.checks.run_all_checks', return_value=(checks, {})):
            rc = dc.cmd_doctor(self._args(show_all=show_all))
        return rc, buf.getvalue()

    def _mixed_checks(self):
        from daecore.doctor.signals import DoctorFinding
        return [
            DoctorFinding(name='python', status='OK', message='ok'),
            DoctorFinding(name='index', status='OK', message='ok'),
            DoctorFinding(name='gpu', status='WARN', message='CPU-only ONNX'),
            DoctorFinding(name='schema', status='FAIL', message='schema drift'),
        ]

    def test_default_hides_ok_rows_shows_problems(self) -> None:
        rc, out = self._run(self._mixed_checks())
        self.assertEqual(rc, 1)  # a FAIL is present
        self.assertIn('schema', out)
        self.assertIn('gpu', out)
        # OK rows are silent in the default problems-first view.
        self.assertNotIn('index', out)

    def test_default_tally_and_pointers(self) -> None:
        _rc, out = self._run(self._mixed_checks())
        self.assertIn('2 of 4 checks passed', out)
        self.assertIn('1 warning', out)
        self.assertIn('1 issue', out)
        self.assertIn('doctor --fix', out)
        self.assertIn('doctor --all', out)

    def test_all_shows_every_row_and_no_all_pointer(self) -> None:
        rc, out = self._run(self._mixed_checks(), show_all=True)
        self.assertEqual(rc, 1)
        for name in ('python', 'index', 'gpu', 'schema'):
            self.assertIn(name, out)
        # No `--all` pointer when the full checklist is already showing.
        self.assertNotIn('doctor --all', out)

    def test_all_clean_renders_single_bold_verdict(self) -> None:
        from daecore.doctor.signals import DoctorFinding
        rc, out = self._run([
            DoctorFinding(name='python', status='OK', message='ok'),
            DoctorFinding(name='index', status='OK', message='ok'),
        ])
        self.assertEqual(rc, 0)
        self.assertIn('all 2 checks passed', out)
        self.assertNotIn('doctor --fix', out)

    def test_info_only_exits_0_without_collective_fix(self) -> None:
        from daecore.doctor.signals import DoctorFinding
        rc, out = self._run([
            DoctorFinding(name='python', status='OK', message='ok'),
            DoctorFinding(name='update-available', status='INFO',
                          message='daecore 1.3.0 is available; run `daecore update`'),
        ])
        self.assertEqual(rc, 0)
        self.assertIn('update-available', out)
        self.assertIn('1 of 1 checks passed', out)
        # INFO carries its own remediation; no collective doctor --fix pointer.
        self.assertNotIn('doctor --fix', out)

    def test_warn_only_exits_0_and_renders_tally(self) -> None:
        # WARN is a caution, not a failure: it surfaces a row and the fix hint
        # but keeps the exit code at 0 (byte-for-byte the old flat rule).
        from daecore.doctor.signals import DoctorFinding
        rc, out = self._run([
            DoctorFinding(name='python', status='OK', message='ok'),
            DoctorFinding(name='gpu', status='WARN', message='CPU-only ONNX'),
        ])
        self.assertEqual(rc, 0)
        self.assertIn('gpu', out)
        self.assertIn('1 warning', out)
        self.assertIn('doctor --fix', out)

    def test_activation_only_exits_1_and_renders_problem(self) -> None:
        # ACTIVATION (applicable-but-inactive) is loud: it counts as a problem
        # and fails the run, matching the JSON and three-state paths.
        from daecore.doctor.signals import DoctorFinding
        rc, out = self._run([
            DoctorFinding(name='setup', status='OK', message='ok'),
            DoctorFinding(name='classifier', status='ACTIVATION',
                          message='not staged; run warm'),
        ])
        self.assertEqual(rc, 1)
        self.assertIn('classifier', out)
        self.assertIn('1 issue', out)
        self.assertIn('doctor --fix', out)

    def test_skip_stays_out_of_the_tally_denominator(self) -> None:
        # A SKIP is not-applicable, not a check that passed or failed — it must
        # not inflate the denominator, so the tally reconciles.
        from daecore.doctor.signals import DoctorFinding
        rc, out = self._run([
            DoctorFinding(name='python', status='OK', message='ok'),
            DoctorFinding(name='index', status='OK', message='ok'),
            DoctorFinding(name='gpu', status='WARN', message='CPU-only ONNX'),
            DoctorFinding(name='encryption', status='SKIP', message='store not encrypted'),
        ])
        self.assertEqual(rc, 0)
        # 2 OK + 1 WARN = 3 applicable checks; the SKIP is excluded.
        self.assertIn('2 of 3 checks passed', out)
        self.assertIn('1 warning', out)
        # The not-applicable SKIP is silent in the problems-first view.
        self.assertNotIn('encryption', out)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
