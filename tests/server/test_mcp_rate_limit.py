"""Per-client MCP rate limiter, and the guard that applies it.

The limiter is a sliding window keyed by (client, tool): cap enforced,
below-cap pass-through, minute-boundary reset and stale-bucket eviction.
`ServerWrapperTests` covers the other
half — the common tool guard is the one place that consults the limiter, so
every registered public tool consults one policy and no tool body carries an
enforcement call of its own. Recall and writes are capped; exact reads are not.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from mcp.shared.exceptions import MCPError

from daecore.server import rate_limit as server_rate_limit
from daecore.server.rate_limit import (
    CALLS_PER_MINUTE,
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
        assert CALLS_PER_MINUTE == 180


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
    @settings(max_examples=60)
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

    @settings(max_examples=60)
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

    @pytest.mark.parametrize(('tool', 'limited'), [
        ('recall', True), ('remember', True), ('correct_memory', True),
        ('annotate_memory', True), ('revert_correction', True),
        ('update_citations', True), ('inspect', False), ('browse', False),
        ('fetch_stats', False), ('explore_link', False), ('recent_context', False), ('health', False),
    ])
    def test_only_recall_and_memory_changes_have_a_per_minute_cap(self, monkeypatch, tool, limited):
        monkeypatch.setattr(server_rate_limit, 'CALLS_PER_MINUTE', 1)
        limiter = server_rate_limit.MCPRateLimiter()
        limiter.check(tool, None)
        if limited:
            with pytest.raises(MCPError) as refused:
                limiter.check(tool, None)
            assert refused.value.data['tool'] == tool
        else:
            for _ in range(200):
                limiter.check(tool, None)

    def test_an_inspection_burst_passes_through_the_real_guard(self, monkeypatch, tmp_path):
        from daecore.server.lifecycle import close_serving
        from daecore.server.tool_calls.runtime import run_mcp_tool

        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        monkeypatch.setattr(server_rate_limit, 'CALLS_PER_MINUTE', 1)
        close_serving()
        try:
            for _ in range(3):
                assert run_mcp_tool('inspect', None, lambda: 'inspected') == 'inspected'
            path = tmp_path / 'mcp_events.jsonl'
            assert not path.exists() or 'rate_limited' not in path.read_text(encoding='utf-8')
        finally:
            close_serving()

    def test_mcp_v2_client_info_gets_its_own_bucket(self, monkeypatch):
        monkeypatch.setattr(server_rate_limit, 'CALLS_PER_MINUTE', 1)
        info = SimpleNamespace(client_info=SimpleNamespace(name='Codex CLI'))
        session = SimpleNamespace(client_params=info, _connection=SimpleNamespace(
            protocol_version='2025-06-18', state={'daecore_episode': 'session-1'},
        ))
        limiter = server_rate_limit.MCPRateLimiter()

        limiter.check('recall', SimpleNamespace(session=session))
        with pytest.raises(MCPError) as refused:
            limiter.check('recall', SimpleNamespace(session=session))
        assert refused.value.data['client_id'] == 'codex-cli:session-1'

    def test_the_guard_admits_the_first_call_then_refuses_and_logs(self, monkeypatch, tmp_path):
        from daecore.server.lifecycle import close_serving
        from daecore.server.tool_calls.runtime import run_mcp_tool

        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        monkeypatch.setattr(server_rate_limit, 'CALLS_PER_MINUTE', 1)
        close_serving()
        assert run_mcp_tool('recall', None, lambda: 'ok') == 'ok'

        with pytest.raises(MCPError) as exc_info:
            run_mcp_tool('recall', None, lambda: 'ok')

        err = exc_info.value
        assert err.code == server_rate_limit.RATE_LIMIT_ERROR_CODE
        assert (err.data['code'], err.data['retryable'], err.data['tool']) == ('rate_limited', True, 'recall')
        assert err.data['retry_after_ms'] > 0
        events = (tmp_path / 'mcp_events.jsonl').read_text(encoding='utf-8')
        assert 'rate_limited' in events

        close_serving()
        assert run_mcp_tool('recall', None, lambda: 'new serving lifetime') == 'new serving lifetime'

    def test_the_rate_limit_refuses_before_a_frozen_view_admits_the_call(self, monkeypatch, tmp_path):
        """The rate policy is the first gate: a capped call never reaches a frozen view's admission."""
        from daecore import read_posture
        from daecore.server.lifecycle import close_serving, get_context
        from daecore.server.tool_calls.runtime import run_mcp_tool

        admitted = []
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        monkeypatch.setattr(server_rate_limit, 'CALLS_PER_MINUTE', 1)
        close_serving()
        try:
            assert run_mcp_tool('recall', None, lambda: 'ok') == 'ok'
            # A frozen view serves in place of the live context, with the same rate limiter.
            view = SimpleNamespace(admit=admitted.append, tool_limits=get_context().tool_limits)
            monkeypatch.setattr(read_posture, 'current', lambda: view)
            with pytest.raises(MCPError) as refused:
                run_mcp_tool('recall', None, lambda: pytest.fail('a capped call ran'))
            assert refused.value.code == server_rate_limit.RATE_LIMIT_ERROR_CODE
            assert admitted == []
        finally:
            close_serving()

    def test_the_guard_enforces_the_fixed_cap(self):
        limits = server_rate_limit.MCPRateLimiter()

        for _ in range(CALLS_PER_MINUTE):
            limits.check('recall', None)
        with pytest.raises(MCPError) as refused:
            limits.check('recall', None)
        assert refused.value.data['limit_per_min'] == 180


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
