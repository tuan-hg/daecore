"""SessionState / SessionStateRegistry.

The in-memory firing state the gate reads and the engine commits: content-hash
dedup, the per-session token budget, and the generic adoption-nudge cooldown.
The mutation methods are tested here so the engine's commit path is not dark
code. Inference is the sole firing model — there is no per-rule cooldown.
"""
from __future__ import annotations

from datetime import timedelta

from daecore.memory.schema import utc_now
from daecore.salience.stats import SessionState, SessionStateRegistry


class SessionStateTests:
    def test_mark_shown_and_was_shown(self) -> None:
        s = SessionState()
        assert not s.was_shown('h1')
        s.mark_shown('h1')
        assert s.was_shown('h1')

    def test_consume_tokens_tracks_total_and_zone(self) -> None:
        s = SessionState()
        s.consume_tokens(100, zone='ledger')
        s.consume_tokens(50, zone='ledger')
        s.consume_tokens(25)  # no zone
        assert s.tokens_used == 175
        assert s.tokens_by_zone['ledger'] == 150

    def test_consume_tokens_ignores_nonpositive(self) -> None:
        s = SessionState()
        s.consume_tokens(0)
        s.consume_tokens(-10)
        assert s.tokens_used == 0

    def test_remaining_budget_floors_at_zero(self) -> None:
        s = SessionState()
        s.consume_tokens(2000)
        assert s.remaining_budget(1500) == 0
        s2 = SessionState()
        s2.consume_tokens(400)
        assert s2.remaining_budget(1500) == 1100

    def test_seconds_since_nudge_infinite_when_never(self) -> None:
        assert SessionState().seconds_since_nudge() == float('inf')

    def test_seconds_since_nudge_measures_elapsed(self) -> None:
        s = SessionState()
        now = utc_now()
        s.record_nudge(when=now - timedelta(seconds=30))
        assert 29.0 <= s.seconds_since_nudge(now=now) <= 31.0

    def test_reset_clears_window(self) -> None:
        s = SessionState()
        s.mark_shown('h1')
        s.consume_tokens(100, zone='z')
        s.record_nudge()
        s.reset()
        assert not s.was_shown('h1')
        assert s.tokens_used == 0
        assert s.tokens_by_zone == {}
        assert s.seconds_since_nudge() == float('inf')

    def test_reset_restarts_budget_accrual(self) -> None:
        # The drip-release ceiling (see gate._available_budget) reads evals_seen
        # and last_fire_eval off the session; a PreCompact reset must restart
        # the accrual, not just the dedup/token/nudge state.
        s = SessionState()
        s.evals_seen = 50
        s.last_fire_eval = 40
        s.reset()
        assert s.evals_seen == 0
        assert s.last_fire_eval == -1_000_000_000


class SessionStateRegistryTests:
    def test_get_or_create_returns_stable_instance(self) -> None:
        reg = SessionStateRegistry()
        a = reg.get_or_create('sess-1')
        a.mark_shown('h1')
        again = reg.get_or_create('sess-1')
        assert again is a
        assert again.was_shown('h1')

    def test_distinct_sessions_isolated(self) -> None:
        reg = SessionStateRegistry()
        reg.get_or_create('s1').mark_shown('h1')
        assert not reg.get_or_create('s2').was_shown('h1')

    def test_none_session_collapses_to_default_bucket(self) -> None:
        reg = SessionStateRegistry()
        reg.get_or_create(None).mark_shown('h1')
        assert reg.get_or_create(None).was_shown('h1')
        assert len(reg) == 1

    def test_reset_clears_named_session(self) -> None:
        reg = SessionStateRegistry()
        reg.get_or_create('s1').mark_shown('h1')
        reg.reset('s1')
        assert not reg.get_or_create('s1').was_shown('h1')
