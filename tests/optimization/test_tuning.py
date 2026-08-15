"""Autogenous Performance Tuning (APT) tests."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


class BoundedTuningAnalyzerTests(unittest.TestCase):
    def test_proposes_six_remediation_categories(self) -> None:
        from daecore.optimization.tuning import BoundedTuningAnalyzer, PerfRegression
        for regression in PerfRegression:
            # One analyzer per regression: this test asserts playbook
            # coverage, and a shared analyzer would hit the cross-category
            # cascade cap that ``propose`` now enforces.
            analyzer = BoundedTuningAnalyzer()
            adj = analyzer.propose(regression)
            self.assertEqual(adj.regression, regression)
            self.assertIsNotNone(adj.target_axis)
            self.assertGreater(adj.observation_window_seconds, 0)

    def test_proposal_is_recorded_before_admission(self) -> None:
        from daecore.optimization.tuning import BoundedTuningAnalyzer, PerfRegression

        recorded = []

        class Recorder:
            def record_proposal(self, adjustment, *, observed_metric) -> None:
                recorded.append((adjustment, observed_metric))

        analyzer = BoundedTuningAnalyzer(recorder=Recorder())
        adjustment = analyzer.propose(
            PerfRegression.LATENCY_P95_DRIFT,
            observed_metric={"p95_ms": 125},
        )

        self.assertEqual(recorded, [(adjustment, {"p95_ms": 125})])
        self.assertEqual(analyzer.history(), [adjustment])

    def test_recording_failure_does_not_admit_proposal(self) -> None:
        from daecore.optimization.tuning import BoundedTuningAnalyzer, PerfRegression

        class BrokenRecorder:
            def record_proposal(self, adjustment, *, observed_metric) -> None:
                raise OSError("ledger unavailable")

        analyzer = BoundedTuningAnalyzer(recorder=BrokenRecorder())
        with self.assertRaisesRegex(OSError, "ledger unavailable"):
            analyzer.propose(PerfRegression.LATENCY_P95_DRIFT)
        self.assertEqual(analyzer.history(), [])

    def test_hard_invariant_blocks_class_floor_adjustment(self) -> None:
        from daecore.optimization.tuning import (
            BoundedAdjustment,
            BoundedTuningAnalyzer,
            HardInvariantViolation,
            PerfRegression,
        )
        from daecore.time_utils import utc_now
        analyzer = BoundedTuningAnalyzer()
        # Synthesize a malicious adjustment directly and pass through validator.
        bad_adj = BoundedAdjustment(
            adjustment_id='BA-bad',
            regression=PerfRegression.LATENCY_P95_DRIFT,
            target_axis='class_floor',
            delta_pct=-10.0,
            rationale='lower class floor',
            timestamp=utc_now(),
            observation_window_seconds=3600.0,
        )
        with self.assertRaises(HardInvariantViolation):
            analyzer._validate_invariants(bad_adj)

    def test_hard_invariant_blocks_delta_above_30_pct(self) -> None:
        from daecore.optimization.tuning import (
            BoundedAdjustment,
            BoundedTuningAnalyzer,
            HardInvariantViolation,
            PerfRegression,
        )
        from daecore.time_utils import utc_now
        analyzer = BoundedTuningAnalyzer()
        bad_adj = BoundedAdjustment(
            adjustment_id='BA-bad',
            regression=PerfRegression.LATENCY_P95_DRIFT,
            target_axis='cfgt_fence',
            delta_pct=-50.0,
            rationale='over-aggressive tightening',
            timestamp=utc_now(),
            observation_window_seconds=3600.0,
        )
        with self.assertRaises(HardInvariantViolation):
            analyzer._validate_invariants(bad_adj)

    def test_cross_category_cap_enforced_at_proposal_time(self) -> None:
        from daecore.optimization.tuning import (
            BoundedTuningAnalyzer,
            HardInvariantViolation,
            PerfRegression,
        )
        analyzer = BoundedTuningAnalyzer()
        analyzer.propose(PerfRegression.LATENCY_P95_DRIFT)
        analyzer.propose(PerfRegression.RFDP_SIGNAL_DROP)
        # Two distinct → still within cap of 2.
        analyzer.assert_cross_category_cap(max_per_cycle=2)
        # Third distinct category is refused by ``propose`` itself, so a
        # caller that never invokes the end-of-cycle assertion still cannot
        # cascade past the cap.
        with self.assertRaises(HardInvariantViolation):
            analyzer.propose(PerfRegression.STORAGE_GROWTH_DRIFT)
        # A refused proposal consumes no cycle budget.
        self.assertEqual(len(analyzer.history()), 2)
        analyzer.assert_cross_category_cap(max_per_cycle=2)

    def test_end_of_cycle_assertion_supports_a_tighter_cap(self) -> None:
        from daecore.optimization.tuning import (
            BoundedTuningAnalyzer,
            HardInvariantViolation,
            PerfRegression,
        )
        analyzer = BoundedTuningAnalyzer()
        analyzer.propose(PerfRegression.LATENCY_P95_DRIFT)
        analyzer.propose(PerfRegression.RFDP_SIGNAL_DROP)
        with self.assertRaises(HardInvariantViolation):
            analyzer.assert_cross_category_cap(max_per_cycle=1)


class CfgtPotentialAccountTests(unittest.TestCase):
    def test_credit_debit_balance(self) -> None:
        from daecore.optimization.tuning import CfgtPotentialAccount
        acc = CfgtPotentialAccount(project_id='proj-a')
        acc.credit_tight_grounded()
        acc.credit_tight_grounded()
        acc.debit_fallback_broader()
        self.assertEqual(acc.balance, 0.0)  # +1+1-2 = 0
        acc.debit_tight_corrected()
        self.assertEqual(acc.balance, -1.0)

    def test_deficit_detected_below_threshold(self) -> None:
        from daecore.optimization.tuning import CfgtPotentialAccount
        acc = CfgtPotentialAccount(project_id='proj-a')
        for _ in range(3):
            acc.debit_fallback_broader()  # -6 total
        self.assertTrue(acc.deficit_detected(threshold=-5.0))

    def test_surplus_detected_above_ceiling(self) -> None:
        from daecore.optimization.tuning import CfgtPotentialAccount
        acc = CfgtPotentialAccount(project_id='proj-a')
        for _ in range(15):
            acc.credit_tight_grounded()
        self.assertTrue(acc.surplus_detected(ceiling=10.0))


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
