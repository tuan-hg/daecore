"""Per-client MCP rate limiter tests.

Covers the five spec cases:
  - cap enforced
  - below-cap pass-through
  - over-cap returns error
  - per-client counters reset on minute boundary
  - over-cap rate accessor surfaces the doctor signal
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.mcp.rate_limit import (
    DEFAULT_CALLS_PER_MINUTE,
    RateLimitDecision,
    RateLimiter,
    WINDOW_SEC,
)


class CapEnforcementTests:
    def test_under_cap_passes_through(self):
        limiter = RateLimiter(calls_per_minute=3)
        for i in range(3):
            d = limiter.check('client-a', 'recall_lessons', now=i * 0.1)
            assert d.allowed is True
            assert d.retry_after_ms == 0

    def test_at_cap_blocks_next_call(self):
        limiter = RateLimiter(calls_per_minute=3)
        for i in range(3):
            assert limiter.check('client-a', 'recall_lessons', now=i * 0.1).allowed is True
        d = limiter.check('client-a', 'recall_lessons', now=0.4)
        assert d.allowed is False
        assert d.retry_after_ms > 0

    def test_default_cap_constant(self):
        assert DEFAULT_CALLS_PER_MINUTE == 60


class WindowResetTests:
    def test_calls_age_out_of_sliding_window(self):
        limiter = RateLimiter(calls_per_minute=2)
        assert limiter.check('client-a', 'recall_lessons', now=0.0).allowed is True
        assert limiter.check('client-a', 'recall_lessons', now=10.0).allowed is True
        assert limiter.check('client-a', 'recall_lessons', now=20.0).allowed is False
        # First call (t=0) ages out at t > 60.
        assert limiter.check('client-a', 'recall_lessons', now=70.0).allowed is True

    def test_retry_after_matches_oldest_entry(self):
        limiter = RateLimiter(calls_per_minute=1)
        limiter.check('client-a', 'recall_lessons', now=0.0)
        d = limiter.check('client-a', 'recall_lessons', now=10.0)
        assert d.allowed is False
        assert 49_000 <= d.retry_after_ms <= 51_000


class PerClientIsolationTests:
    def test_distinct_clients_have_independent_buckets(self):
        limiter = RateLimiter(calls_per_minute=2)
        assert limiter.check('alice', 'recall_lessons', now=0.0).allowed is True
        assert limiter.check('alice', 'recall_lessons', now=0.1).allowed is True
        assert limiter.check('alice', 'recall_lessons', now=0.2).allowed is False
        assert limiter.check('bob', 'recall_lessons', now=0.2).allowed is True

    def test_distinct_tools_have_independent_buckets(self):
        limiter = RateLimiter(calls_per_minute=1)
        assert limiter.check('alice', 'recall_lessons', now=0.0).allowed is True
        assert limiter.check('alice', 'recall_decisions', now=0.0).allowed is True
        assert limiter.check('alice', 'recall_lessons', now=0.1).allowed is False


class OverCapRateTests:
    def test_over_cap_rate_zero_when_no_calls(self):
        limiter = RateLimiter(calls_per_minute=2)
        assert limiter.over_cap_rate(now=0.0) == 0.0

    def test_over_cap_rate_rises_with_denied_calls(self):
        limiter = RateLimiter(calls_per_minute=2)
        for i in range(5):
            limiter.check('client-a', 'recall_lessons', now=i * 0.1)
        rate = limiter.over_cap_rate(now=0.5)
        assert rate == pytest.approx(0.6, abs=0.01)

    def test_over_cap_rate_below_threshold_for_normal_load(self):
        limiter = RateLimiter(calls_per_minute=200)
        for i in range(100):
            limiter.check('client-a', 'recall_lessons', now=i * 0.01)
        assert limiter.over_cap_rate(now=1.0) < 0.05
