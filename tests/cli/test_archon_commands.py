"""Archon CLI verb tests."""
from __future__ import annotations

import argparse
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


class _Verdict:
    def __init__(self, key: bytes) -> None:
        self.key = key
        self.backend = type('B', (), {'value': 'os_keychain'})()
        self.warning = None


class ArchonLogCommandTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-ecs-test-'))
        self.addCleanup(self._cleanup)
        self._master = b'\xb1' * 32

    def _cleanup(self) -> None:
        shutil.rmtree(self._tmp, ignore_errors=True)

    def test_existing_home_master_key_resolution_is_get_only(self) -> None:
        from daecore.cli import archon_commands

        (self._tmp / 'meta.enc').write_bytes(b'encrypted')
        with patch(
            'daecore.security.sqlcipher_keystore.resolve_key',
            return_value=_Verdict(self._master),
        ) as resolve:
            assert archon_commands._resolve_master_key(self._tmp) == self._master

        resolve.assert_called_once_with(
            encryption_required=True,
            create=False,
            existing_store=True,
        )

    def test_fresh_home_master_key_resolution_is_get_only(self) -> None:
        from daecore.cli import archon_commands

        with patch(
            'daecore.security.sqlcipher_keystore.resolve_key',
            return_value=_Verdict(self._master),
        ) as resolve:
            assert archon_commands._resolve_master_key(self._tmp) == self._master

        resolve.assert_called_once_with(
            encryption_required=True,
            create=False,
            existing_store=False,
        )

    def _seed(self, n: int = 3) -> None:
        from daecore.archon.decisions import (
            ArchonAction,
            DecisionLog,
            make_decision,
        )
        from daecore.storage.meta_store import open_meta_store
        meta = open_meta_store(self._tmp, self._master)
        log = DecisionLog(meta)
        for i in range(n):
            log.record(make_decision(
                action=ArchonAction.REPAIR_LAYER,
                rationale=f'r-{i}',
            ))
        meta.close()

    def test_archon_log_lists_decisions(self) -> None:
        from daecore.cli.archon_commands import cmd_archon_log
        self._seed(3)
        args = argparse.Namespace(
            home=str(self._tmp), kind=None, since=None, limit=None, format='json',
        )
        buf = io.StringIO()
        with patch.object(sys, 'stdout', buf), patch(
            'daecore.security.sqlcipher_keystore.resolve_key',
            return_value=_Verdict(self._master),
        ):
            rc = cmd_archon_log(args)
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertTrue(out['ok'])
        self.assertEqual(out['row_count'], 3)


class BreachAcknowledgeCommandTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-ecs-test-'))
        self.addCleanup(self._cleanup)

    def _cleanup(self) -> None:
        shutil.rmtree(self._tmp, ignore_errors=True)

    def _seed_breach(self) -> None:
        """Plant an active breach via BreachWatcher."""
        from daecore.archon.breach import BreachWatcher
        watcher = BreachWatcher(self._tmp)
        watcher.check_page_checksum(conn=None, verifier=lambda _c: False)

    def _seed_meta(self) -> None:
        """Materialize meta.enc so the CLI can write the durable audit."""
        from daecore.storage.meta_store import open_meta_store
        meta = open_meta_store(self._tmp, b'\xa3' * 32)
        # Force connection open so meta.enc exists on disk.
        meta.read_archon_global()
        meta.close()

    def _ack_args(self, **overrides):
        from daecore.cli.archon_commands import BREACH_ACKNOWLEDGE_SENTENCE

        ns = argparse.Namespace(
            home=str(self._tmp),
            reason='operator verified false-positive after restore',
            acknowledge_breach=True,
            non_interactive=True,
            confirm_sentence=BREACH_ACKNOWLEDGE_SENTENCE,
            format='json',
        )
        for k, v in overrides.items():
            setattr(ns, k, v)
        return ns

    def test_acknowledge_with_full_gates_clears_breach(self) -> None:
        from daecore.archon.breach import BreachWatcher
        from daecore.cli.archon_commands import cmd_breach_acknowledge
        self._seed_breach()
        self._seed_meta()
        self.assertTrue(BreachWatcher(self._tmp).current_state().active)
        buf = io.StringIO()
        with patch.object(sys, 'stdout', buf), patch(
            'daecore.security.sqlcipher_keystore.resolve_key',
            return_value=_Verdict(b'\xa3' * 32),
        ):
            rc = cmd_breach_acknowledge(self._ack_args())
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertTrue(out['ok'])
        # Breach cleared.
        self.assertFalse(BreachWatcher(self._tmp).current_state().active)

    def test_acknowledge_without_flag_refused(self) -> None:
        from daecore.cli.archon_commands import cmd_breach_acknowledge
        self._seed_breach()
        args = self._ack_args(acknowledge_breach=False)
        buf_out = io.StringIO()
        buf_err = io.StringIO()
        with patch.object(sys, 'stdout', buf_out), patch.object(sys, 'stderr', buf_err):
            rc = cmd_breach_acknowledge(args)
        self.assertEqual(rc, 2)

    def test_acknowledge_with_empty_reason_refused(self) -> None:
        from daecore.cli.archon_commands import cmd_breach_acknowledge
        self._seed_breach()
        args = self._ack_args(reason='   ')
        buf_out = io.StringIO()
        buf_err = io.StringIO()
        with patch.object(sys, 'stdout', buf_out), patch.object(sys, 'stderr', buf_err):
            rc = cmd_breach_acknowledge(args)
        self.assertEqual(rc, 2)

    def test_acknowledge_refused_when_meta_enc_absent(self) -> None:
        """Without meta.enc the durable audit trail cannot be written,
        so the CLI MUST refuse to clear the sentinel — otherwise the
        breach disappears from the audit log entirely.
        """
        from daecore.archon.breach import BreachWatcher
        from daecore.cli.archon_commands import cmd_breach_acknowledge
        self._seed_breach()
        # No meta.enc under self._tmp — only the breach sentinel.
        self.assertFalse((self._tmp / 'meta.enc').exists())
        args = self._ack_args()
        buf_out = io.StringIO()
        buf_err = io.StringIO()
        with patch.object(sys, 'stdout', buf_out), patch.object(sys, 'stderr', buf_err):
            rc = cmd_breach_acknowledge(args)
        self.assertEqual(rc, 2)
        # Sentinel must STILL be active — refusal preserved the breach.
        self.assertTrue(BreachWatcher(self._tmp).current_state().active)

    def test_acknowledge_with_wrong_sentence_refused(self) -> None:
        from daecore.cli.archon_commands import cmd_breach_acknowledge
        self._seed_breach()
        args = self._ack_args(confirm_sentence='oops not the sentence')
        buf_out = io.StringIO()
        buf_err = io.StringIO()
        with patch.object(sys, 'stdout', buf_out), patch.object(sys, 'stderr', buf_err):
            rc = cmd_breach_acknowledge(args)
        self.assertEqual(rc, 2)


class FeedbackListCommandTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-ecs-test-'))
        self.addCleanup(self._cleanup)
        self._master = b'\xb2' * 32

    def _cleanup(self) -> None:
        shutil.rmtree(self._tmp, ignore_errors=True)

    def _seed_feedback(self, *, project_id: str | None) -> None:
        from daecore.archon.bus import ArchonBus
        from daecore.archon.decisions import DecisionLog
        from daecore.archon.feedback import FeedbackIntake, FeedbackKind
        from daecore.cli.daemon_commands import derive_project_key
        from daecore.memory.sqlcipher_backend import SqlcipherBackend
        from daecore.storage.meta_store import open_meta_store

        meta = open_meta_store(self._tmp, self._master)
        backends: list = []

        def factory(pid: str):
            pdir = self._tmp / 'projects' / pid
            pdir.mkdir(parents=True, exist_ok=True)
            b = SqlcipherBackend(pdir, derive_project_key(self._master, pid))
            backends.append(b)
            return b

        try:
            log = DecisionLog(meta, project_backend_factory=factory)
            bus = ArchonBus()
            intake = FeedbackIntake(bus, decision_log=log)
            intake.submit(
                kind=FeedbackKind.GENERAL,
                source='operator',
                content=f'fb for {project_id or "global"}',
                project_id=project_id,
            )
        finally:
            for b in backends:
                try:
                    b.close()
                except Exception:
                    pass
            meta.close()

    def test_list_default_returns_global_only(self) -> None:
        """Default `feedback list` shows ONLY global feedback rows."""
        from daecore.cli.archon_commands import cmd_feedback_list
        self._seed_feedback(project_id=None)
        self._seed_feedback(project_id='proj-a')
        args = argparse.Namespace(
            home=str(self._tmp), limit=50,
            project_id=None, all_projects=False,
            format='json',
        )
        buf = io.StringIO()
        with patch.object(sys, 'stdout', buf), patch(
            'daecore.security.sqlcipher_keystore.resolve_key',
            return_value=_Verdict(self._master),
        ):
            rc = cmd_feedback_list(args)
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertEqual(len(out['global']), 1)
        # No project entries listed without an explicit flag.
        self.assertEqual(out['projects'], {})

    def test_list_with_project_id_returns_per_project_rows(self) -> None:
        from daecore.cli.archon_commands import cmd_feedback_list
        self._seed_feedback(project_id='proj-a')
        args = argparse.Namespace(
            home=str(self._tmp), limit=50,
            project_id='proj-a', all_projects=False,
            format='json',
        )
        buf = io.StringIO()
        with patch.object(sys, 'stdout', buf), patch(
            'daecore.security.sqlcipher_keystore.resolve_key',
            return_value=_Verdict(self._master),
        ):
            rc = cmd_feedback_list(args)
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertIn('proj-a', out['projects'])
        self.assertEqual(len(out['projects']['proj-a']), 1)

    def test_list_with_all_projects_enumerates_every_store(self) -> None:
        from daecore.cli.archon_commands import cmd_feedback_list
        self._seed_feedback(project_id='proj-a')
        self._seed_feedback(project_id='proj-b')
        args = argparse.Namespace(
            home=str(self._tmp), limit=50,
            project_id=None, all_projects=True,
            format='json',
        )
        buf = io.StringIO()
        with patch.object(sys, 'stdout', buf), patch(
            'daecore.security.sqlcipher_keystore.resolve_key',
            return_value=_Verdict(self._master),
        ):
            rc = cmd_feedback_list(args)
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertIn('proj-a', out['projects'])
        self.assertIn('proj-b', out['projects'])


class BreachStatusCommandTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-ecs-test-'))
        self.addCleanup(self._cleanup)

    def _cleanup(self) -> None:
        shutil.rmtree(self._tmp, ignore_errors=True)

    def test_status_returns_healthy_when_no_breach(self) -> None:
        from daecore.cli.archon_commands import cmd_breach_status
        args = argparse.Namespace(home=str(self._tmp), format='json')
        buf = io.StringIO()
        with patch.object(sys, 'stdout', buf):
            rc = cmd_breach_status(args)
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertTrue(out['ok'])
        self.assertFalse(out['active'])

    def test_status_returns_active_when_breach_set(self) -> None:
        from daecore.archon.breach import BreachWatcher
        from daecore.cli.archon_commands import cmd_breach_status
        BreachWatcher(self._tmp).check_page_checksum(conn=None, verifier=lambda _c: False)
        args = argparse.Namespace(home=str(self._tmp), format='json')
        buf = io.StringIO()
        with patch.object(sys, 'stdout', buf):
            rc = cmd_breach_status(args)
        self.assertEqual(rc, 1)
        out = json.loads(buf.getvalue())
        self.assertFalse(out['ok'])
        self.assertTrue(out['active'])


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
