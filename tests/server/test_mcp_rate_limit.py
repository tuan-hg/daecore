"""Per-client MCP rate limiter, and the guard that applies it.

The limiter is a sliding window keyed by (client, tool): cap enforced,
below-cap pass-through, minute-boundary reset and stale-bucket eviction.
`ServerWrapperTests` covers the other
half — the common tool guard is the one place that consults the limiter, so
every registered public tool is capped by construction and no tool body
carries an enforcement call of its own.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from daecore.server import rate_limit as server_rate_limit
from daecore.server.lifecycle import get_context
from daecore.server.rate_limit import (
    DEFAULT_CALLS_PER_MINUTE,
    EVICTION_THRESHOLD,
    WINDOW_SEC,
    RateLimiter,
)


class CapEnforcementTests:
    def test_constructor_rejects_sub_one_cap(self):
        with pytest.raises(ValueError):
            RateLimiter(calls_per_minute=0)

    def test_under_cap_passes_through(self):
        limiter = RateLimiter(calls_per_minute=3)
        for i in range(3):
            d = limiter.check('client-a', 'recall_risks', now=i * 0.1)
            assert d.allowed is True
            assert d.retry_after_ms == 0
            assert d.current_count == i + 1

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
    def test_denied_call_does_not_consume_a_slot(self):
        limiter = RateLimiter(calls_per_minute=1)
        assert limiter.check('c', 'tool', now=0.0).allowed
        assert not limiter.check('c', 'tool', now=1.0).allowed
        assert limiter.check('c', 'tool', now=WINDOW_SEC + 0.1).allowed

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


@pytest.mark.property
class RateLimiterPropertyTests:
    @settings(max_examples=60, deadline=2000)
    @given(
        deltas=st.lists(
            st.floats(min_value=0.0, max_value=120.0, allow_nan=False, allow_infinity=False),
            min_size=1, max_size=40,
        ),
        cap=st.integers(min_value=1, max_value=8),
    )
    def test_no_window_ever_exceeds_cap(self, deltas, cap):
        limiter = RateLimiter(calls_per_minute=cap)
        now = 0.0
        allowed = []
        for delta in deltas:
            now += delta
            if limiter.check('c', 'tool', now=now).allowed:
                allowed.append(now)
        # Check every accepted timestamp, including bursts across a boundary.
        for end in allowed:
            assert len([value for value in allowed if end - WINDOW_SEC < value <= end]) <= cap

    @settings(max_examples=60, deadline=2000)
    @given(
        deltas=st.lists(
            st.floats(min_value=0.0, max_value=5.0, allow_nan=False, allow_infinity=False),
            min_size=1, max_size=30,
        ),
        cap=st.integers(min_value=1, max_value=5),
    )
    def test_denials_carry_bounded_retry_hint(self, deltas, cap):
        limiter = RateLimiter(calls_per_minute=cap)
        now = 0.0
        for delta in deltas:
            now += delta
            decision = limiter.check('c', 'tool', now=now)
            if not decision.allowed:
                assert 0 < decision.retry_after_ms <= int(WINDOW_SEC * 1000) + 1


class ServerWrapperTests:
    """The common tool guard owns the cap; no tool body carries enforcement."""

    def test_mcp_v2_client_info_gets_its_own_bucket(self, monkeypatch):
        monkeypatch.setenv('DAECORE_MCP_RATE_LIMIT_PER_MIN', '1')
        info = SimpleNamespace(client_info=SimpleNamespace(name='Codex CLI'))
        session = SimpleNamespace(client_params=info, _connection=SimpleNamespace(
            protocol_version='2025-06-18', state={'daecore_episode': 'session-1'},
        ))
        limiter = server_rate_limit.MCPRateLimiter()

        limiter.check('recall', SimpleNamespace(session=session))
        with pytest.raises(server_rate_limit.MCPError) as refused:
            limiter.check('recall', SimpleNamespace(session=session))
        assert refused.value.data['client_id'] == 'codex-cli:session-1'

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
