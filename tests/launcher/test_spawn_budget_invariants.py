"""Property + unit tests for SpawnBudget arithmetic.

Defect class: budget / clamp arithmetic. `remaining()`, `elapsed()`, and
`cap_timeout()` must stay non-negative, and `exceeded` must agree with
`remaining() <= 0`. The monotonic clock is pinned via patch so the invariants
are exact rather than racing real wall time.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.launcher.spawn_budget import (  # noqa: E402
    SpawnBudget,
    budget_exceeded_message,
)

_PROFILE = settings(max_examples=40, deadline=2000)
_CLOCK = 'daecore.launcher.spawn_budget.time.monotonic'
_NONNEG = st.floats(min_value=0.0, max_value=1e6, allow_nan=False, allow_infinity=False)
_ANY = st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False)


@pytest.mark.property
class SpawnBudgetArithmeticTests(unittest.TestCase):
    """Invariants over arbitrary total budget, elapsed time, and request."""

    @_PROFILE
    @given(total=_NONNEG, elapsed=_NONNEG)
    def test_remaining_and_exceeded_agree(self, total: float, elapsed: float) -> None:
        # started_at=0.0 bypasses the default_factory clock read; pinning
        # monotonic to `elapsed` makes elapsed() == monotonic() - 0.0 exact.
        budget = SpawnBudget(total_seconds=total, started_at=0.0)
        with patch(_CLOCK, return_value=elapsed):
            remaining = budget.remaining()
            self.assertEqual(remaining, max(0.0, total - elapsed))
            self.assertGreaterEqual(remaining, 0.0)
            self.assertEqual(budget.elapsed(), elapsed)
            self.assertEqual(budget.exceeded, remaining <= 0.0)

    @_PROFILE
    @given(total=_NONNEG, elapsed=_NONNEG, requested=_ANY)
    def test_cap_timeout_is_clamped(self, total: float, elapsed: float, requested: float) -> None:
        budget = SpawnBudget(total_seconds=total, started_at=0.0)
        with patch(_CLOCK, return_value=elapsed):
            cap = budget.cap_timeout(requested)
            remaining = budget.remaining()
            self.assertEqual(cap, max(0.0, min(float(requested), remaining)))
            self.assertGreaterEqual(cap, 0.0)
            self.assertLessEqual(cap, remaining)
            if requested >= 0.0:
                self.assertLessEqual(cap, requested)


class SpawnBudgetUnitTests(unittest.TestCase):
    def test_zero_total_is_immediately_exceeded(self) -> None:
        budget = SpawnBudget(total_seconds=0.0, started_at=0.0)
        with patch(_CLOCK, return_value=0.0):
            self.assertTrue(budget.exceeded)
            self.assertEqual(budget.remaining(), 0.0)
            self.assertEqual(budget.cap_timeout(5.0), 0.0)

    def test_fresh_budget_has_full_remaining(self) -> None:
        budget = SpawnBudget(total_seconds=30.0, started_at=0.0)
        with patch(_CLOCK, return_value=0.0):
            self.assertFalse(budget.exceeded)
            self.assertEqual(budget.remaining(), 30.0)
            self.assertEqual(budget.cap_timeout(5.0), 5.0)
            self.assertEqual(budget.cap_timeout(100.0), 30.0)

    def test_exceeded_message_carries_sentinel_and_endpoint(self) -> None:
        msg = budget_exceeded_message('127.0.0.1', 8765)
        self.assertIn('LAUNCHER_SPAWN_BUDGET_EXCEEDED', msg)
        self.assertIn('127.0.0.1:8765', msg)

    def test_tracks_remaining_time_against_the_clock(self) -> None:
        now = iter([10.0, 12.5, 40.5])
        with patch(_CLOCK, side_effect=lambda: next(now)):
            budget = SpawnBudget(total_seconds=30.0)
            self.assertEqual(budget.remaining(), 27.5)
            self.assertTrue(budget.exceeded)

    def test_caps_a_per_attempt_timeout_to_the_remaining_budget(self) -> None:
        now = iter([100.0, 107.0])
        with patch(_CLOCK, side_effect=lambda: next(now)):
            budget = SpawnBudget(total_seconds=10.0)
            self.assertEqual(budget.cap_timeout(30.0), 3.0)


if __name__ == '__main__':
    unittest.main()
