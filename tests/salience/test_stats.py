"""SessionState / SessionStateRegistry / RuleFireStats.

The in-memory firing state the gate reads and the engine commits, plus the
exempt-append lifetime-stats port. The mutation methods are tested here so the
engine's commit path is not dark code until the engine wires it.
"""
from __future__ import annotations

from datetime import timedelta

from daecore.memory.schema import utc_now
from daecore.salience.stats import RuleFireStats, SessionState, SessionStateRegistry


class SessionStateTests:
    def test_record_fire_increments_and_stamps(self) -> None:
        s = SessionState()
        assert s.fire_count('r1') == 0
        s.record_fire('r1')
        s.record_fire('r1')
        assert s.fire_count('r1') == 2
        assert 'r1' in s.last_fired_at

    def test_seconds_since_fire_infinite_when_never(self) -> None:
        assert SessionState().seconds_since_fire('never') == float('inf')

    def test_seconds_since_fire_measures_elapsed(self) -> None:
        s = SessionState()
        now = utc_now()
        s.record_fire('r1', when=now - timedelta(seconds=30))
        assert 29.0 <= s.seconds_since_fire('r1', now=now) <= 31.0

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

    def test_reset_clears_window(self) -> None:
        s = SessionState()
        s.record_fire('r1')
        s.mark_shown('h1')
        s.consume_tokens(100, zone='z')
        s.reset()
        assert s.fire_count('r1') == 0
        assert not s.was_shown('h1')
        assert s.tokens_used == 0
        assert s.tokens_by_zone == {}
        assert s.seconds_since_fire('r1') == float('inf')


class SessionStateRegistryTests:
    def test_get_or_create_returns_stable_instance(self) -> None:
        reg = SessionStateRegistry()
        a = reg.get_or_create('sess-1')
        a.record_fire('r1')
        again = reg.get_or_create('sess-1')
        assert again is a
        assert again.fire_count('r1') == 1

    def test_distinct_sessions_isolated(self) -> None:
        reg = SessionStateRegistry()
        reg.get_or_create('s1').record_fire('r1')
        assert reg.get_or_create('s2').fire_count('r1') == 0

    def test_none_session_collapses_to_default_bucket(self) -> None:
        reg = SessionStateRegistry()
        reg.get_or_create(None).record_fire('r1')
        assert reg.get_or_create(None).fire_count('r1') == 1
        assert len(reg) == 1

    def test_reset_clears_named_session(self) -> None:
        reg = SessionStateRegistry()
        reg.get_or_create('s1').record_fire('r1')
        reg.reset('s1')
        assert reg.get_or_create('s1').fire_count('r1') == 0

    def test_drop_removes_session(self) -> None:
        reg = SessionStateRegistry()
        reg.get_or_create('s1')
        reg.drop('s1')
        assert len(reg) == 0


class _FakeStatsBackend:
    """Minimal stand-in for the encrypted backend's exempt-append channel."""

    def __init__(self) -> None:
        self.rows: dict[str, dict] = {}
        self.increments: list[tuple[str, str]] = []

    def increment_rule_fire_stats(self, rule_id, project_id) -> None:
        self.increments.append((rule_id, project_id))
        row = self.rows.setdefault(
            rule_id,
            {'rule_id': rule_id, 'project_id': project_id, 'fire_count_lifetime': 0},
        )
        row['fire_count_lifetime'] += 1

    def read_rule_stats(self, rule_id):
        return self.rows.get(rule_id)

    def read_all_rule_stats(self):
        return list(self.rows.values())

    def delete_rule_stats(self, rule_ids):
        return sum(1 for rid in rule_ids if self.rows.pop(rid, None) is not None)


class RuleFireStatsTests:
    def test_record_fire_delegates_to_backend(self) -> None:
        be = _FakeStatsBackend()
        stats = RuleFireStats(be)
        assert stats.record_fire('r1', 'proj') is True
        assert be.increments == [('r1', 'proj')]
        assert stats.lifetime('r1')['fire_count_lifetime'] == 1

    def test_record_fire_coerces_none_project(self) -> None:
        be = _FakeStatsBackend()
        RuleFireStats(be).record_fire('r1', None)
        assert be.increments == [('r1', '')]

    def test_all_and_forget(self) -> None:
        be = _FakeStatsBackend()
        stats = RuleFireStats(be)
        stats.record_fire('r1', 'p')
        stats.record_fire('r2', 'p')
        assert len(stats.all()) == 2
        assert stats.forget(['r1']) == 1
        assert stats.lifetime('r1') is None

    def test_no_op_on_backend_without_channel(self) -> None:
        """A plaintext store lacking the exempt channel must not crash a fire —
        lifetime telemetry is non-load-bearing side data."""

        class _Bare:
            pass

        stats = RuleFireStats(_Bare())
        assert stats.record_fire('r1', 'p') is False
        assert stats.lifetime('r1') is None
        assert stats.all() == []
        assert stats.forget(['r1']) == 0

    def test_record_fire_swallows_backend_error(self) -> None:
        """A raising backend must NOT abort (or partially commit) a fire — lifetime
        stats are non-load-bearing; record_fire reports not-recorded, not raises."""

        class _Raising:
            def increment_rule_fire_stats(self, rule_id, project_id):
                raise RuntimeError('stats write failed')

        assert RuleFireStats(_Raising()).record_fire('r1', 'p') is False
