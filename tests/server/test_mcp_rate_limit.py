"""Per-client MCP rate limiter, and the guard that applies it.

The limiter is a sliding window keyed by (client, tool): cap enforced,
below-cap pass-through, minute-boundary reset, stale-bucket eviction, and the
over-cap rate the doctor signal reads. `ServerWrapperTests` covers the other
half — the common tool guard is the one place that consults the limiter, so
every registered public tool is capped by construction and no tool body
carries an enforcement call of its own.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.server.lifecycle import get_context

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.mcp.rate_limit import (  # noqa: E402
    DEFAULT_CALLS_PER_MINUTE,
    EVICTION_THRESHOLD,
    RateLimiter,
)
from daecore.server import rate_limit as server_rate_limit  # noqa: E402


class CapEnforcementTests:
    def test_under_cap_passes_through(self):
        limiter = RateLimiter(calls_per_minute=3)
        for i in range(3):
            d = limiter.check('client-a', 'recall_risks', now=i * 0.1)
            assert d.allowed is True
            assert d.retry_after_ms == 0

    def test_at_cap_blocks_next_call(self):
        limiter = RateLimiter(calls_per_minute=3)
        for i in range(3):
            assert limiter.check('client-a', 'recall_risks', now=i * 0.1).allowed is True
        d = limiter.check('client-a', 'recall_risks', now=0.4)
        assert d.allowed is False
        assert d.retry_after_ms > 0

    def test_default_cap_constant(self):
        assert DEFAULT_CALLS_PER_MINUTE == 60


class WindowResetTests:
    def test_calls_age_out_of_sliding_window(self):
        limiter = RateLimiter(calls_per_minute=2)
        assert limiter.check('client-a', 'recall_risks', now=0.0).allowed is True
        assert limiter.check('client-a', 'recall_risks', now=10.0).allowed is True
        assert limiter.check('client-a', 'recall_risks', now=20.0).allowed is False
        # First call (t=0) ages out at t > 60.
        assert limiter.check('client-a', 'recall_risks', now=70.0).allowed is True

    def test_retry_after_matches_oldest_entry(self):
        limiter = RateLimiter(calls_per_minute=1)
        limiter.check('client-a', 'recall_risks', now=0.0)
        d = limiter.check('client-a', 'recall_risks', now=10.0)
        assert d.allowed is False
        assert 49_000 <= d.retry_after_ms <= 51_000


class PerClientIsolationTests:
    def test_distinct_clients_have_independent_buckets(self):
        limiter = RateLimiter(calls_per_minute=2)
        assert limiter.check('alice', 'recall_risks', now=0.0).allowed is True
        assert limiter.check('alice', 'recall_risks', now=0.1).allowed is True
        assert limiter.check('alice', 'recall_risks', now=0.2).allowed is False
        assert limiter.check('bob', 'recall_risks', now=0.2).allowed is True

    def test_distinct_tools_have_independent_buckets(self):
        limiter = RateLimiter(calls_per_minute=1)
        assert limiter.check('alice', 'recall_risks', now=0.0).allowed is True
        assert limiter.check('alice', 'recall_decisions', now=0.0).allowed is True
        assert limiter.check('alice', 'recall_risks', now=0.1).allowed is False


class OverCapRateTests:
    def test_over_cap_rate_zero_when_no_calls(self):
        limiter = RateLimiter(calls_per_minute=2)
        assert limiter.over_cap_rate(now=0.0) == 0.0

    def test_over_cap_rate_rises_with_denied_calls(self):
        limiter = RateLimiter(calls_per_minute=2)
        for i in range(5):
            limiter.check('client-a', 'recall_risks', now=i * 0.1)
        rate = limiter.over_cap_rate(now=0.5)
        assert rate == pytest.approx(0.6, abs=0.01)

    def test_over_cap_rate_below_threshold_for_normal_load(self):
        limiter = RateLimiter(calls_per_minute=200)
        for i in range(100):
            limiter.check('client-a', 'recall_risks', now=i * 0.01)
        assert limiter.over_cap_rate(now=1.0) < 0.05


class ServerWrapperTests:
    """The common tool guard owns the cap; no tool body carries enforcement."""

    def test_mcp_v2_client_info_gets_its_own_bucket(self):
        info = SimpleNamespace(client_info=SimpleNamespace(name='Codex CLI'))
        session = SimpleNamespace(client_params=info, _connection=SimpleNamespace(
            protocol_version='2025-06-18', state={'daecore_episode': 'session-1'},
        ))
        ctx = SimpleNamespace(session=session)

        assert server_rate_limit._client_id(ctx) == 'codex-cli:session-1'

    def test_the_guard_admits_the_first_call_then_refuses_and_logs(self, monkeypatch, tmp_path):
        from daecore.server.tool_runtime import run_mcp_tool
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        monkeypatch.setenv('DAECORE_MCP_RATE_LIMIT_PER_MIN', '1')
        assert run_mcp_tool('health', None, lambda: 'ok') == 'ok'

        with pytest.raises(server_rate_limit.MCPError) as exc_info:
            run_mcp_tool('health', None, lambda: 'ok')

        err = exc_info.value
        assert err.code == server_rate_limit.RATE_LIMIT_ERROR_CODE
        assert err.data['tool'] == 'health'
        assert err.data['retry_after_ms'] > 0
        events = (tmp_path / 'mcp_events.jsonl').read_text(encoding='utf-8')
        assert 'rate_limited' in events

        from daecore.server.lifecycle import close_serving

        close_serving()
        assert run_mcp_tool('health', None, lambda: 'new serving lifetime') == 'new serving lifetime'

    def test_wrapper_uses_config_limit_when_env_absent(self, monkeypatch):
        monkeypatch.delenv('DAECORE_MCP_RATE_LIMIT_PER_MIN', raising=False)
        cfg = SimpleNamespace(mcp=SimpleNamespace(rate_limit_per_min=2))

        get_context().tool_limits.check('recall', None, config=cfg)
        get_context().tool_limits.check('recall', None, config=cfg)
        with pytest.raises(server_rate_limit.MCPError):
            get_context().tool_limits.check('recall', None, config=cfg)


class BucketLifecycleTests:
    """Stable client keys revisit one bucket; stale keys are swept."""

    def test_same_stable_client_revisits_one_bucket_and_caps(self):
        limiter = RateLimiter(calls_per_minute=3)
        for i in range(3):
            assert limiter.check(
                'claude-code:ep-1', 'recall_decisions', now=100.0 + i,
            ).allowed
        decision = limiter.check('claude-code:ep-1', 'recall_decisions', now=103.0)
        assert not decision.allowed
        assert decision.retry_after_ms > 0
        assert len(limiter._buckets) == 1

    def test_stale_buckets_evicted_beyond_threshold(self):
        limiter = RateLimiter(calls_per_minute=60)
        for i in range(EVICTION_THRESHOLD + 88):
            limiter.check(f'runtime:ep-{i}', 'recall_decisions', now=1000.0)
        assert len(limiter._buckets) == EVICTION_THRESHOLD + 88
        # Past the window, the next check sweeps every aged-out key.
        limiter.check('runtime:fresh', 'recall_decisions', now=1120.0)
        assert len(limiter._buckets) == 1
        assert ('runtime:fresh', 'recall_decisions') in limiter._buckets

    def test_eviction_keeps_live_buckets(self):
        limiter = RateLimiter(calls_per_minute=60)
        limiter.check('runtime:live', 'recall_decisions', now=1100.0)
        for i in range(EVICTION_THRESHOLD + 88):
            limiter.check(f'runtime:ep-{i}', 'recall_decisions', now=1000.0)
        limiter.check('runtime:fresh', 'recall_decisions', now=1120.0)
        assert ('runtime:live', 'recall_decisions') in limiter._buckets
