"""Feedback intake tests."""
from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _at(hour: int = 12, minute: int = 0, second: int = 0):
    return datetime(2026, 5, 27, hour, minute, second, tzinfo=UTC)


class FeedbackIntakeTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-ecs-test-'))
        self.addCleanup(self._cleanup)
        self._master = b'\xf1' * 32

    def _cleanup(self) -> None:
        shutil.rmtree(self._tmp, ignore_errors=True)

    def _build_intake(self, *, decision_log_enabled: bool = True, clock=None):
        from daecore.archon.bus import ArchonBus
        from daecore.archon.decisions import DecisionLog
        from daecore.archon.feedback import FeedbackIntake
        from daecore.storage.meta_store import open_meta_store
        bus = ArchonBus()
        if decision_log_enabled:
            meta = open_meta_store(self._tmp, self._master)
            log = DecisionLog(meta)
        else:
            meta = None
            log = None
        intake = FeedbackIntake(bus, decision_log=log, clock=clock)
        return intake, bus, log, meta

    def test_submit_routes_contradiction_to_contradiction_detector(self) -> None:
        from daecore.archon.bus import LayerId
        from daecore.archon.feedback import FeedbackKind
        intake, bus, _log, meta = self._build_intake()
        try:
            captured = []
            bus.subscribe(captured.append)
            intake.submit(
                kind=FeedbackKind.CONTRADICTION,
                source='operator',
                content='record X contradicts Y',
            )
            bus.drain()
            self.assertEqual(len(captured), 1)
            self.assertEqual(captured[0].layer, LayerId.CONTRADICTION_DETECTOR)
            self.assertEqual(captured[0].payload['kind'], 'contradiction')
        finally:
            meta.close()

    def test_submit_routes_meta_learner_class_kinds(self) -> None:
        from daecore.archon.bus import LayerId
        from daecore.archon.feedback import FeedbackKind
        intake, bus, _log, meta = self._build_intake()
        try:
            captured = []
            bus.subscribe(captured.append)
            for kind in (FeedbackKind.HIGH_CONFIDENCE, FeedbackKind.LOW_CONFIDENCE, FeedbackKind.GUESSING):
                intake.submit(kind=kind, source='agent', content=f'feedback {kind}')
            bus.drain()
            self.assertEqual(len(captured), 3)
            for evt in captured:
                self.assertEqual(evt.layer, LayerId.META_LEARNER)
        finally:
            meta.close()

    def test_submit_persists_decision_to_meta_store(self) -> None:
        from daecore.archon.feedback import FeedbackKind
        intake, _bus, _log, meta = self._build_intake()
        try:
            intake.submit(
                kind=FeedbackKind.GENERAL,
                source='operator',
                content='general note',
            )
            rows = meta.read_archon_global()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['kind'], 'accept_feedback')
            self.assertIn('feedback_content', rows[0]['payload'])
        finally:
            meta.close()

    def test_rate_limit_blocks_eleventh_in_window(self) -> None:
        from daecore.archon.feedback import (
            FeedbackKind,
            FeedbackRateLimitExceeded,
        )
        intake, _bus, _log, meta = self._build_intake(decision_log_enabled=False)
        for i in range(10):
            intake.submit(kind=FeedbackKind.GENERAL, source='same-source', content=f'fb-{i}')
        with self.assertRaises(FeedbackRateLimitExceeded):
            intake.submit(kind=FeedbackKind.GENERAL, source='same-source', content='fb-11')

    def test_rate_limit_window_advances(self) -> None:
        """After the window, more submissions allowed."""
        from daecore.archon.feedback import FeedbackKind
        cur = [_at()]
        def clock():
            return cur[0]
        intake, _bus, _log, meta = self._build_intake(decision_log_enabled=False, clock=clock)
        for i in range(10):
            intake.submit(kind=FeedbackKind.GENERAL, source='clock-test', content=f'fb-{i}')
        # 6 minutes later — outside the 5-minute window.
        cur[0] = _at() + timedelta(minutes=6)
        # Should NOT raise.
        intake.submit(kind=FeedbackKind.GENERAL, source='clock-test', content='fb-late')

    def test_invalid_kind_string_raises(self) -> None:
        intake, _bus, _log, meta = self._build_intake(decision_log_enabled=False)
        with self.assertRaises(ValueError):
            intake.submit(kind='not-a-kind', source='operator', content='x')

    def test_empty_content_rejected(self) -> None:
        from daecore.archon.feedback import FeedbackKind
        intake, _bus, _log, meta = self._build_intake(decision_log_enabled=False)
        with self.assertRaises(ValueError):
            intake.submit(kind=FeedbackKind.GENERAL, source='o', content='   ')

    def test_audit_write_failure_surfaces_to_caller(self) -> None:
        """If the audit log write fails (e.g., no factory for a project_id),
        intake.submit() MUST raise — not silently log + return success.
        """
        from daecore.archon.bus import ArchonBus
        from daecore.archon.decisions import DecisionLog
        from daecore.archon.feedback import FeedbackIntake, FeedbackKind
        from daecore.storage.meta_store import open_meta_store
        meta = open_meta_store(self._tmp, self._master)
        # Build DecisionLog WITHOUT a project_backend_factory.
        log = DecisionLog(meta, project_backend_factory=None)
        bus = ArchonBus()
        intake = FeedbackIntake(bus, decision_log=log)
        try:
            with self.assertRaises(RuntimeError) as ctx:
                intake.submit(
                    kind=FeedbackKind.GENERAL,
                    source='operator',
                    content='note for proj-a',
                    project_id='proj-a',
                )
            self.assertIn('no project_backend_factory', str(ctx.exception))
        finally:
            meta.close()

    def test_recent_returns_last_n(self) -> None:
        from daecore.archon.feedback import FeedbackKind
        intake, _bus, _log, meta = self._build_intake(decision_log_enabled=False)
        for i in range(5):
            intake.submit(kind=FeedbackKind.GENERAL, source=f's-{i}', content=f'fb-{i}')
        recent = intake.recent(limit=3)
        self.assertEqual(len(recent), 3)
        # Last 3 are the most-recent submissions.
        self.assertEqual(recent[-1].content, 'fb-4')


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
