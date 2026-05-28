"""Property + unit tests for the MCP sliding-window rate limiter.

The defect class is a cap-bypass: a burst straddling a window boundary, a
denied call wrongly consuming a slot, or cross-key bleed could let a
client exceed its quota. The injectable ``now`` makes the bucket
invariant testable deterministically, so a property test over arbitrary
arrival schedules is the primary tier; the unit tests pin the boundary
cases the property doesn't make obvious.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.mcp.rate_limit import WINDOW_SEC, RateLimiter  # noqa: E402

_PROFILE = settings(max_examples=60, deadline=2000)


class RateLimiterUnitTests(unittest.TestCase):
    def test_constructor_rejects_sub_one_cap(self) -> None:
        with self.assertRaises(ValueError):
            RateLimiter(calls_per_minute=0)

    def test_under_cap_allows_and_counts(self) -> None:
        limiter = RateLimiter(calls_per_minute=3)
        d = limiter.check('c', 'tool', now=0.0)
        self.assertTrue(d.allowed)
        self.assertEqual(d.current_count, 1)

    def test_at_cap_denies_with_retry_hint(self) -> None:
        limiter = RateLimiter(calls_per_minute=2)
        limiter.check('c', 'tool', now=0.0)
        limiter.check('c', 'tool', now=0.0)
        denied = limiter.check('c', 'tool', now=0.0)
        self.assertFalse(denied.allowed)
        self.assertGreater(denied.retry_after_ms, 0)

    def test_denied_call_does_not_consume_a_slot(self) -> None:
        limiter = RateLimiter(calls_per_minute=1)
        self.assertTrue(limiter.check('c', 'tool', now=0.0).allowed)
        self.assertFalse(limiter.check('c', 'tool', now=1.0).allowed)
        # The denial did not append; once the first call ages out the next
        # call is allowed again rather than being doubly-penalised.
        self.assertTrue(limiter.check('c', 'tool', now=WINDOW_SEC + 0.1).allowed)

    def test_sliding_window_releases_oldest(self) -> None:
        limiter = RateLimiter(calls_per_minute=2)
        limiter.check('c', 'tool', now=0.0)
        limiter.check('c', 'tool', now=10.0)
        self.assertFalse(limiter.check('c', 'tool', now=30.0).allowed)
        # Past 60s the t=0 entry ages out, freeing one slot.
        self.assertTrue(limiter.check('c', 'tool', now=60.1).allowed)

    def test_keys_are_independent(self) -> None:
        limiter = RateLimiter(calls_per_minute=1)
        self.assertTrue(limiter.check('c', 'tool_a', now=0.0).allowed)
        # Different tool name → separate bucket → not capped by tool_a.
        self.assertTrue(limiter.check('c', 'tool_b', now=0.0).allowed)
        self.assertTrue(limiter.check('other', 'tool_a', now=0.0).allowed)

    def test_over_cap_rate_zero_without_traffic(self) -> None:
        self.assertEqual(RateLimiter(calls_per_minute=5).over_cap_rate(now=0.0), 0.0)

    def test_over_cap_rate_reflects_denied_fraction(self) -> None:
        # Doctor warns when this ratio exceeds 5%; pin the actual fraction,
        # not just the zero-traffic short-circuit. cap=1: one allowed call
        # (1 in-window) + one denied call (1 over-cap event) = 2 total → 0.5.
        limiter = RateLimiter(calls_per_minute=1)
        limiter.check('c', 'tool', now=0.0)
        limiter.check('c', 'tool', now=0.0)
        self.assertEqual(limiter.over_cap_rate(now=0.0), 0.5)


@pytest.mark.property
class RateLimiterPropertyTests(unittest.TestCase):
    @_PROFILE
    @given(
        deltas=st.lists(
            st.floats(min_value=0.0, max_value=120.0, allow_nan=False, allow_infinity=False),
            min_size=1,
            max_size=40,
        ),
        cap=st.integers(min_value=1, max_value=8),
    )
    def test_no_window_ever_exceeds_cap(self, deltas: list[float], cap: int) -> None:
        limiter = RateLimiter(calls_per_minute=cap)
        now = 0.0
        allowed: list[float] = []
        for delta in deltas:
            now += delta
            if limiter.check('c', 'tool', now=now).allowed:
                allowed.append(now)
        # The bucket holds exactly the allowed timestamps in the trailing
        # window; no such window may exceed the cap.
        for t in allowed:
            in_window = [s for s in allowed if t - WINDOW_SEC < s <= t]
            self.assertLessEqual(
                len(in_window), cap,
                f'window ending at {t} held {len(in_window)} allowed calls > cap {cap}',
            )

    @_PROFILE
    @given(
        deltas=st.lists(
            st.floats(min_value=0.0, max_value=5.0, allow_nan=False, allow_infinity=False),
            min_size=1,
            max_size=30,
        ),
        cap=st.integers(min_value=1, max_value=5),
    )
    def test_denials_carry_bounded_retry_hint(self, deltas: list[float], cap: int) -> None:
        limiter = RateLimiter(calls_per_minute=cap)
        now = 0.0
        for delta in deltas:
            now += delta
            decision = limiter.check('c', 'tool', now=now)
            if not decision.allowed:
                # Retry hint is strictly positive and never exceeds the window.
                self.assertGreater(decision.retry_after_ms, 0)
                self.assertLessEqual(decision.retry_after_ms, int(WINDOW_SEC * 1000) + 1)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
