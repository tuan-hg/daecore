"""Tests for the ``daecore reports inspect reconcilers`` CLI surface.

Operator visibility into live reconciler state via the snapshot file
written by the daemon reconciler loop. The functions under test:

  * ``_cmd_inspect_reconcilers`` — reads the snapshot, renders JSON or
    markdown, fails honestly when missing.
  * ``_load_reconciler_snapshot`` — returns dict when present, None
    when missing, None on parse error.
  * ``_render_reconciler_markdown`` — table rendering.
  * ``_resolve_inspect_home`` — precedence of --home / config / env / default.
  * ``cmd_inspect`` dispatch — ``inspect_target == 'reconcilers'`` must
    route to the reconciler handler.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _sample_snapshot() -> dict:
    return {
        'snapshot_at': '2026-05-27T01:00:00Z',
        'reconcilers': {
            'DoctorSignalReconciler': {
                'state': 'IN_SYNC',
                'catalog_categories': ['*'],
                'cadence': 'periodic',
                'evaluated_at': '2026-05-27T00:59:50Z',
                'correlation_id': 'corr-1',
                'detail': '0 doctor finding(s) tracked; no anomalies',
                'drift_evidence': None,
            },
            'ChainIntegrityReconciler': {
                'state': 'BREACH_SIGNAL',
                'catalog_categories': ['archon_bus'],
                'cadence': 'periodic',
                'evaluated_at': '2026-05-27T00:59:55Z',
                'correlation_id': 'corr-2',
                'detail': 'chain break detected',
                'drift_evidence': {'stream': 'archon_global'},
            },
        },
    }


class LoadReconcilerSnapshotTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-load-snapshot-test-'))
        self._archon = self._tmp / '.archon'
        self._archon.mkdir(parents=True, exist_ok=True)
        self._snapshot = self._archon / 'reconciler_state.json'

    def tearDown(self) -> None:
        import shutil
        shutil.rmtree(self._tmp, ignore_errors=True)

    def test_returns_none_when_missing(self) -> None:
        from daecore.cli.inspect_commands import _load_reconciler_snapshot
        self.assertIsNone(_load_reconciler_snapshot(self._tmp))

    def test_returns_dict_when_present(self) -> None:
        from daecore.cli.inspect_commands import _load_reconciler_snapshot
        self._snapshot.write_text(
            json.dumps(_sample_snapshot()), encoding='utf-8',
        )
        snapshot = _load_reconciler_snapshot(self._tmp)
        self.assertIsNotNone(snapshot)
        self.assertIn('reconcilers', snapshot)
        self.assertEqual(len(snapshot['reconcilers']), 2)

    def test_returns_none_on_malformed_json(self) -> None:
        from daecore.cli.inspect_commands import _load_reconciler_snapshot
        self._snapshot.write_text('not valid json {{{', encoding='utf-8')
        self.assertIsNone(_load_reconciler_snapshot(self._tmp))

    def test_returns_none_on_unreadable_file(self) -> None:
        """If the file can't be read (e.g., permissions), loader fails honestly."""
        from daecore.cli.inspect_commands import _load_reconciler_snapshot
        # Simulate read failure by passing a path that doesn't exist
        # under a non-existent .archon dir.
        bogus = self._tmp / 'does-not-exist'
        self.assertIsNone(_load_reconciler_snapshot(bogus))


class CmdInspectReconcilersTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-inspect-test-'))
        self._archon = self._tmp / '.archon'
        self._archon.mkdir(parents=True, exist_ok=True)
        self._snapshot = self._archon / 'reconciler_state.json'

    def tearDown(self) -> None:
        import shutil
        shutil.rmtree(self._tmp, ignore_errors=True)

    def _args(self, *, fmt: str = 'json') -> argparse.Namespace:
        return argparse.Namespace(
            inspect_target='reconcilers',
            memory_id=None,
            home=str(self._tmp),
            format=fmt,
        )

    def test_emits_json_when_snapshot_present(self) -> None:
        from daecore.cli.inspect_commands import cmd_inspect
        self._snapshot.write_text(
            json.dumps(_sample_snapshot()), encoding='utf-8',
        )
        buf = io.StringIO()
        with patch.object(sys, 'stdout', buf):
            rc = cmd_inspect(self._args(fmt='json'))
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertIn('reconcilers', out)
        self.assertIn('DoctorSignalReconciler', out['reconcilers'])

    def test_emits_markdown_when_snapshot_present(self) -> None:
        from daecore.cli.inspect_commands import cmd_inspect
        self._snapshot.write_text(
            json.dumps(_sample_snapshot()), encoding='utf-8',
        )
        buf = io.StringIO()
        with patch.object(sys, 'stdout', buf):
            rc = cmd_inspect(self._args(fmt='markdown'))
        self.assertEqual(rc, 0)
        text = buf.getvalue()
        self.assertIn('# Reconciler state', text)
        self.assertIn('DoctorSignalReconciler', text)
        self.assertIn('ChainIntegrityReconciler', text)
        # Both reconciler states present in the table.
        self.assertIn('IN_SYNC', text)
        self.assertIn('BREACH_SIGNAL', text)

    def test_fails_honestly_with_json_when_snapshot_missing(self) -> None:
        from daecore.cli.inspect_commands import cmd_inspect
        # No snapshot written.
        buf = io.StringIO()
        with patch.object(sys, 'stdout', buf):
            rc = cmd_inspect(self._args(fmt='json'))
        self.assertEqual(rc, 1, 'missing snapshot must surface as failure')
        out = json.loads(buf.getvalue())
        self.assertFalse(out['ok'])
        self.assertIn('no reconciler snapshot', out['error'])

    def test_fails_honestly_with_markdown_when_snapshot_missing(self) -> None:
        from daecore.cli.inspect_commands import cmd_inspect
        buf_out = io.StringIO()
        buf_err = io.StringIO()
        with (
            patch.object(sys, 'stdout', buf_out),
            patch.object(sys, 'stderr', buf_err),
        ):
            rc = cmd_inspect(self._args(fmt='markdown'))
        self.assertEqual(rc, 1)
        self.assertEqual(buf_out.getvalue(), '')
        error = buf_err.getvalue()
        self.assertIn('no reconciler snapshot', error)
        self.assertIn('fix: daecore restart', error)
        self.assertNotIn('ERROR:', error)

    def test_malformed_snapshot_is_command_precondition_with_restart_fix(self) -> None:
        from daecore.cli.inspect_commands import cmd_inspect
        self._snapshot.write_text('not valid json {{{', encoding='utf-8')
        buf_out = io.StringIO()
        buf_err = io.StringIO()
        with (
            patch.object(sys, 'stdout', buf_out),
            patch.object(sys, 'stderr', buf_err),
        ):
            rc = cmd_inspect(self._args(fmt='markdown'))
        self.assertEqual(rc, 1)
        self.assertEqual(buf_out.getvalue(), '')
        error = buf_err.getvalue()
        self.assertIn('no reconciler snapshot', error)
        self.assertIn('unreadable', error)
        self.assertIn('fix: daecore restart', error)
        self.assertNotIn('ERROR:', error)

    def test_markdown_renders_PENDING_state_for_unevaluated_reconcilers(self) -> None:
        from daecore.cli.inspect_commands import cmd_inspect
        snapshot = {
            'snapshot_at': '2026-05-27T01:00:00Z',
            'reconcilers': {
                'NewReconciler': {
                    'state': 'PENDING',
                    'catalog_categories': [],
                    'cadence': 'periodic',
                    'evaluated_at': None,
                    'correlation_id': None,
                    'detail': 'no evaluation yet',
                    'drift_evidence': None,
                },
            },
        }
        self._snapshot.write_text(json.dumps(snapshot), encoding='utf-8')
        buf = io.StringIO()
        with patch.object(sys, 'stdout', buf):
            rc = cmd_inspect(self._args(fmt='markdown'))
        self.assertEqual(rc, 0)
        text = buf.getvalue()
        self.assertIn('PENDING', text)
        # ``evaluated_at: None`` must render as the em-dash placeholder.
        self.assertIn('—', text)


class CmdInspectDispatchTests(unittest.TestCase):
    """Ensure ``cmd_inspect`` routes ``inspect_target='reconcilers'`` correctly."""

    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-inspect-dispatch-test-'))
        self._archon = self._tmp / '.archon'
        self._archon.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        import shutil
        shutil.rmtree(self._tmp, ignore_errors=True)

    def test_reconcilers_target_routes_to_reconciler_handler(self) -> None:
        """``inspect_target == 'reconcilers'`` must NOT fall through to the
        memory-record inspector — that would try to look up a record with
        id 'reconcilers' and confuse the operator."""
        from daecore.cli.inspect_commands import cmd_inspect
        # Snapshot present so the handler returns rc=0, not rc=1.
        (self._archon / 'reconciler_state.json').write_text(
            json.dumps(_sample_snapshot()), encoding='utf-8',
        )
        args = argparse.Namespace(
            inspect_target='reconcilers',
            memory_id=None,
            home=str(self._tmp),
            format='json',
        )
        buf = io.StringIO()
        with patch.object(sys, 'stdout', buf):
            rc = cmd_inspect(args)
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        # If dispatch had fallen through to memory inspection, the output would show
        # a record-shaped payload (with 'record', 'events', 'edges').
        # The reconciler handler emits the snapshot shape (with 'reconcilers').
        self.assertIn('reconcilers', out)
        self.assertNotIn('record', out)


if __name__ == '__main__':
    unittest.main()
