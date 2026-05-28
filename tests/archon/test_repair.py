"""RepairOrchestrator + heartbeat-staleness probe tests."""
from __future__ import annotations

import shutil
import sys
import tempfile
import time
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _at(year: int = 2026, month: int = 5, day: int = 27, hour: int = 12, minute: int = 0, second: int = 0):
    return datetime(year, month, day, hour, minute, second, tzinfo=UTC)


class RepairOrchestratorTests(unittest.TestCase):
    # ------------------------------------------------------------------
    # Crash recording + exponential backoff
    # ------------------------------------------------------------------

    def test_first_crash_schedules_initial_backoff(self) -> None:
        from daecore.archon.bus import LayerId
        from daecore.archon.repair import (
            DEFAULT_BACKOFF_INITIAL_SECONDS,
            RepairOrchestrator,
        )
        orch = RepairOrchestrator()
        now = _at()
        state = orch.record_crash(LayerId.CONV_SPECIALIST, message='crash 1', now=now)
        self.assertEqual(state.crash_count, 1)
        self.assertEqual(state.current_backoff_seconds, DEFAULT_BACKOFF_INITIAL_SECONDS)
        self.assertEqual(state.next_retry_at, now + timedelta(seconds=DEFAULT_BACKOFF_INITIAL_SECONDS))
        self.assertTrue(state.repair_in_progress)

    def test_consecutive_crashes_double_backoff(self) -> None:
        from daecore.archon.bus import LayerId
        from daecore.archon.repair import (
            DEFAULT_BACKOFF_FACTOR,
            DEFAULT_BACKOFF_INITIAL_SECONDS,
            RepairOrchestrator,
        )
        orch = RepairOrchestrator()
        now = _at()
        orch.record_crash(LayerId.SCANNER, message='c1', now=now)
        state = orch.record_crash(LayerId.SCANNER, message='c2', now=now + timedelta(seconds=2))
        self.assertEqual(
            state.current_backoff_seconds,
            DEFAULT_BACKOFF_INITIAL_SECONDS * DEFAULT_BACKOFF_FACTOR,
        )
        state2 = orch.record_crash(LayerId.SCANNER, message='c3', now=now + timedelta(seconds=4))
        self.assertEqual(
            state2.current_backoff_seconds,
            DEFAULT_BACKOFF_INITIAL_SECONDS * (DEFAULT_BACKOFF_FACTOR ** 2),
        )

    def test_backoff_capped_at_max(self) -> None:
        from daecore.archon.bus import LayerId
        from daecore.archon.repair import RepairOrchestrator
        orch = RepairOrchestrator(
            backoff_initial_seconds=1.0,
            backoff_max_seconds=8.0,
            backoff_factor=2.0,
        )
        now = _at()
        for i in range(10):
            orch.record_crash(LayerId.SCANNER, message=f'c{i}', now=now + timedelta(seconds=i))
        state = orch.states()[LayerId.SCANNER]
        self.assertEqual(state.current_backoff_seconds, 8.0)

    def test_successful_repair_resets_state(self) -> None:
        from daecore.archon.bus import LayerId
        from daecore.archon.repair import (
            DEFAULT_BACKOFF_INITIAL_SECONDS,
            RepairOrchestrator,
        )
        orch = RepairOrchestrator()
        now = _at()
        orch.record_crash(LayerId.SCANNER, message='c1', now=now)
        ok = orch.attempt_repair(
            LayerId.SCANNER,
            repair_fn=lambda: True,
            now=now + timedelta(seconds=2),
        )
        self.assertTrue(ok)
        state = orch.states()[LayerId.SCANNER]
        self.assertEqual(state.crash_count, 0)
        self.assertFalse(state.repair_in_progress)
        self.assertFalse(state.archon_blocked)
        self.assertEqual(state.current_backoff_seconds, DEFAULT_BACKOFF_INITIAL_SECONDS)
        self.assertEqual(state.success_count, 1)

    def test_failed_repair_extends_backoff(self) -> None:
        from daecore.archon.bus import LayerId
        from daecore.archon.repair import RepairOrchestrator
        orch = RepairOrchestrator(
            backoff_initial_seconds=1.0,
            backoff_max_seconds=64.0,
            backoff_factor=2.0,
        )
        now = _at()
        orch.record_crash(LayerId.CONV_SPECIALIST, message='c1', now=now)
        orch.attempt_repair(
            LayerId.CONV_SPECIALIST,
            repair_fn=lambda: False,
            now=now + timedelta(seconds=2),
        )
        state = orch.states()[LayerId.CONV_SPECIALIST]
        self.assertEqual(state.current_backoff_seconds, 2.0)
        self.assertTrue(state.repair_in_progress)

    def test_repair_fn_exception_is_caught(self) -> None:
        from daecore.archon.bus import LayerId
        from daecore.archon.repair import RepairOrchestrator
        orch = RepairOrchestrator()
        now = _at()
        orch.record_crash(LayerId.SCANNER, message='c1', now=now)
        # MUST NOT raise.
        ok = orch.attempt_repair(
            LayerId.SCANNER,
            repair_fn=lambda: (_ for _ in ()).throw(RuntimeError('boom')),
            now=now + timedelta(seconds=2),
        )
        self.assertFalse(ok)
        state = orch.states()[LayerId.SCANNER]
        self.assertIn('RuntimeError', state.last_failure_message or '')

    # ------------------------------------------------------------------
    # Archon-blocked classification
    # ------------------------------------------------------------------

    def test_archon_blocked_after_threshold_elapses(self) -> None:
        from daecore.archon.bus import LayerId
        from daecore.archon.repair import RepairOrchestrator
        orch = RepairOrchestrator(
            archon_blocked_threshold_hours=1.0,  # 1h threshold for test
            backoff_initial_seconds=1.0,
            backoff_max_seconds=10.0,
            backoff_factor=2.0,
        )
        now = _at()
        orch.record_crash(LayerId.SCANNER, message='c1', now=now)
        # 30 min later → not blocked.
        orch.record_crash(LayerId.SCANNER, message='c2', now=now + timedelta(minutes=30))
        self.assertFalse(orch.states()[LayerId.SCANNER].archon_blocked)
        # 2 hours later → blocked.
        orch.record_crash(LayerId.SCANNER, message='c3', now=now + timedelta(hours=2))
        self.assertTrue(orch.states()[LayerId.SCANNER].archon_blocked)
        self.assertIn(LayerId.SCANNER, orch.archon_blocked())

    def test_archon_blocked_clears_on_successful_repair(self) -> None:
        from daecore.archon.bus import LayerId
        from daecore.archon.repair import RepairOrchestrator
        orch = RepairOrchestrator(archon_blocked_threshold_hours=1.0)
        now = _at()
        orch.record_crash(LayerId.SCANNER, message='c1', now=now)
        orch.record_crash(LayerId.SCANNER, message='c2', now=now + timedelta(hours=2))
        self.assertTrue(orch.states()[LayerId.SCANNER].archon_blocked)
        orch.attempt_repair(
            LayerId.SCANNER,
            repair_fn=lambda: True,
            now=now + timedelta(hours=2, seconds=10),
        )
        self.assertFalse(orch.states()[LayerId.SCANNER].archon_blocked)

    # ------------------------------------------------------------------
    # Silence-threshold detection
    # ------------------------------------------------------------------

    def test_silence_detection_per_layer_threshold(self) -> None:
        from daecore.archon.bus import EventType, LayerId, Severity, event
        from daecore.archon.repair import RepairOrchestrator
        orch = RepairOrchestrator()
        baseline = _at()
        # Conv specialist threshold = 300s. Last event at baseline.
        orch.record_event(event(
            layer=LayerId.CONV_SPECIALIST,
            event_type=EventType.HEALTH,
            severity=Severity.INFO,
            timestamp=baseline,
        ))
        # 400s later → silent.
        stalled = orch.detect_stalled_layers(now=baseline + timedelta(seconds=400))
        self.assertEqual(len(stalled), 1)
        self.assertEqual(stalled[0][0], LayerId.CONV_SPECIALIST)
        self.assertGreater(stalled[0][1], 300.0)
        # 200s later → not silent.
        stalled2 = orch.detect_stalled_layers(now=baseline + timedelta(seconds=200))
        self.assertEqual(stalled2, [])

    def test_silence_baseline_absent_means_not_silent(self) -> None:
        from daecore.archon.repair import RepairOrchestrator
        orch = RepairOrchestrator()
        self.assertEqual(orch.detect_stalled_layers(), [])

    def test_record_event_critical_severity_treated_as_crash(self) -> None:
        from daecore.archon.bus import EventType, LayerId, Severity, event
        from daecore.archon.repair import RepairOrchestrator
        orch = RepairOrchestrator()
        orch.record_event(event(
            layer=LayerId.CONV_SPECIALIST,
            event_type=EventType.HEALTH,  # not LAYER_CRASH
            severity=Severity.CRITICAL,
            payload={'detail': 'critical health'},
            timestamp=_at(),
        ))
        state = orch.states()[LayerId.CONV_SPECIALIST]
        self.assertEqual(state.crash_count, 1)
        self.assertTrue(state.repair_in_progress)

    def test_in_progress_listing(self) -> None:
        from daecore.archon.bus import LayerId
        from daecore.archon.repair import RepairOrchestrator
        orch = RepairOrchestrator()
        orch.record_crash(LayerId.SCANNER, message='c1')
        orch.record_crash(LayerId.DRAINER, message='c1')
        self.assertEqual(set(orch.in_progress()), {LayerId.SCANNER, LayerId.DRAINER})


class HeartbeatStalenessTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-ecs-test-'))
        self.addCleanup(self._cleanup)

    def _cleanup(self) -> None:
        shutil.rmtree(self._tmp, ignore_errors=True)

    def test_missing_heartbeat_returns_not_stale_with_none_age(self) -> None:
        from daecore.archon.repair import is_daemon_stale
        absent = self._tmp / 'daemon.last_seen'
        stale, age = is_daemon_stale(absent, threshold_seconds=60.0)
        self.assertFalse(stale)
        self.assertIsNone(age)

    def test_fresh_heartbeat_is_not_stale(self) -> None:
        from daecore.archon.repair import is_daemon_stale
        hb = self._tmp / 'daemon.last_seen'
        now = time.time()
        hb.write_text(str(now), encoding='utf-8')
        stale, age = is_daemon_stale(hb, threshold_seconds=60.0, now=now)
        self.assertFalse(stale)
        self.assertEqual(age, 0.0)

    def test_old_heartbeat_is_stale(self) -> None:
        from daecore.archon.repair import is_daemon_stale
        hb = self._tmp / 'daemon.last_seen'
        now = time.time()
        hb.write_text(str(now - 600.0), encoding='utf-8')  # 10 min ago
        stale, age = is_daemon_stale(hb, threshold_seconds=300.0, now=now)
        self.assertTrue(stale)
        self.assertGreaterEqual(age, 600.0)

    def test_unreadable_heartbeat_treated_as_no_baseline(self) -> None:
        from daecore.archon.repair import is_daemon_stale
        hb = self._tmp / 'daemon.last_seen'
        hb.write_text('this is not a float', encoding='utf-8')
        stale, age = is_daemon_stale(hb, threshold_seconds=60.0)
        self.assertFalse(stale)
        self.assertIsNone(age)

    def test_revival_gap_returns_age_when_present(self) -> None:
        from daecore.archon.repair import revival_gap_seconds
        hb = self._tmp / 'daemon.last_seen'
        now = time.time()
        hb.write_text(str(now - 120.0), encoding='utf-8')
        age = revival_gap_seconds(hb, now=now)
        self.assertIsNotNone(age)
        self.assertGreaterEqual(age, 120.0)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
