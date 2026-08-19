"""Coordinate-bias scorer for the proactive Salience surface.

Pure re-scorer over MemoryRecords + a QueryContext. Covers each coordinate
extractor in isolation, the null-axis rule, the empty-context neutrality guard
(reactive recall is unaffected), the conservative bounded bias effect, and
the [retrieval.spatial_bias] config plumbing.
"""
from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from daecore.config.schema import SpatialBiasConfig
from daecore.memory.schema import MemoryRecord, TierMode
from daecore.retrieval.coordinate_bias import (
    QueryContext,
    apply_coordinate_bias,
    causal_proximity,
    code_anchor_overlap,
    temporal_validity_decay,
    zone_match,
)


def _anchor(path: str, symbol: str) -> dict:
    return {'file_path_pattern': path, 'symbol_name': symbol, 'ast_node_hash': None}


def _rec(rid, *, zone='unanchored', code_anchors=None, valid_at=None,
         invalid_at=None, linked_memory_ids=None, evidence=None) -> MemoryRecord:
    return MemoryRecord(
        id=rid,
        content=f'content {rid}',
        # Tier is derived from the mode plus the clock, never stored directly.
        tier_mode=TierMode.AUTO,
        zone=zone,
        code_anchors=list(code_anchors or []),
        valid_at=valid_at,
        invalid_at=invalid_at,
        linked_memory_ids=list(linked_memory_ids or []),
        evidence=dict(evidence or {}),
    )


# --- zone_match -------------------------------------------------------------

def test_zone_match_equal_concrete_zones():
    ctx = QueryContext(zone='payments')
    assert zone_match(ctx, _rec('a', zone='payments')) == 1.0


def test_zone_match_mismatch():
    ctx = QueryContext(zone='payments')
    assert zone_match(ctx, _rec('a', zone='auth')) == 0.0


def test_zone_match_unanchored_is_null():
    ctx = QueryContext(zone='payments')
    assert zone_match(ctx, _rec('a', zone='unanchored')) == 0.0
    assert zone_match(QueryContext(zone=None), _rec('a', zone='payments')) == 0.0
    assert zone_match(QueryContext(zone='unanchored'), _rec('a', zone='unanchored')) == 0.0


# --- code_anchor_overlap ----------------------------------------------------

def test_code_anchor_overlap_jaccard():
    ctx = QueryContext(code_anchors=(_anchor('pay.py', 'charge'), _anchor('pay.py', 'refund')))
    rec = _rec('a', code_anchors=[_anchor('pay.py', 'charge')])
    # intersection 1, union 2 -> 0.5
    assert code_anchor_overlap(ctx, rec) == 0.5


def test_code_anchor_overlap_disjoint_and_empty():
    ctx = QueryContext(code_anchors=(_anchor('pay.py', 'charge'),))
    assert code_anchor_overlap(ctx, _rec('a', code_anchors=[_anchor('auth.py', 'login')])) == 0.0
    assert code_anchor_overlap(ctx, _rec('a')) == 0.0  # record has no anchors
    assert code_anchor_overlap(QueryContext(), _rec('a', code_anchors=[_anchor('pay.py', 'charge')])) == 0.0


def test_code_anchor_overlap_ignores_ast_hash():
    # Same pattern+symbol, different ast hash -> still a match (hash drifts).
    ctx = QueryContext(code_anchors=({'file_path_pattern': 'p.py', 'symbol_name': 's', 'ast_node_hash': 'AAA'},))
    rec = _rec('a', code_anchors=[{'file_path_pattern': 'p.py', 'symbol_name': 's', 'ast_node_hash': 'BBB'}])
    assert code_anchor_overlap(ctx, rec) == 1.0


# --- temporal_validity_decay ------------------------------------------------

def test_temporal_within_window_is_one():
    now = datetime.now(UTC)
    rec = _rec('a', valid_at=now - timedelta(days=1), invalid_at=now + timedelta(days=1))
    assert temporal_validity_decay(QueryContext(now=now), rec) == 1.0


def test_temporal_open_ended_validity():
    now = datetime.now(UTC)
    rec = _rec('a', valid_at=now - timedelta(days=10), invalid_at=None)
    assert temporal_validity_decay(QueryContext(now=now), rec) == 1.0


@pytest.mark.parametrize('days_past, expected', [
    (0, 1.0),      # boundary: at invalid_at exactly, no decay yet
    (30, 0.5),     # one half-life
    (60, 0.25),    # two half-lives
    (90, 0.125),   # three half-lives
])
def test_temporal_decay_is_exact_half_life_after_invalid(days_past, expected):
    # Pins _decay's exact curve: a wrong _TEMPORAL_HALFLIFE_DAYS constant, a
    # dropped half-life base, or a mutated operator all shift these values.
    # Regression for the exp(-d/30)=0.368 vs true-half-life 0.5 fix.
    now = datetime.now(UTC)
    rec = _rec('a', valid_at=now - timedelta(days=days_past + 100),
               invalid_at=now - timedelta(days=days_past))
    score = temporal_validity_decay(QueryContext(now=now), rec)
    assert score == pytest.approx(expected)


def test_temporal_decay_at_fractional_half_life():
    # Half a half-life (15 days) past invalid_at -> sqrt(0.5) ~ 0.70711. Pins the
    # smooth exponent: a `days // _TEMPORAL_HALFLIFE_DAYS` floor-division mutant
    # would step to _decay(0)=1.0 instead of the true 0.707.
    now = datetime.now(UTC)
    rec = _rec('a', valid_at=now - timedelta(days=200), invalid_at=now - timedelta(days=15))
    score = temporal_validity_decay(QueryContext(now=now), rec)
    assert score == pytest.approx(0.70710678, abs=1e-6)


def test_temporal_decays_before_valid_at():
    # The now < valid_at branch (record not yet valid) — one half-life early
    # scores exactly 0.5. Exercises _decay((valid_at - now) / 86400).
    now = datetime.now(UTC)
    rec = _rec('a', valid_at=now + timedelta(days=30), invalid_at=now + timedelta(days=100))
    assert temporal_validity_decay(QueryContext(now=now), rec) == pytest.approx(0.5)


def test_temporal_before_window_scales_with_distance():
    # Two half-lives before validity -> 0.25 (pins the subtraction + /86400 in
    # the before-window branch, distinct from the after-invalid branch).
    now = datetime.now(UTC)
    rec = _rec('a', valid_at=now + timedelta(days=60), invalid_at=now + timedelta(days=100))
    assert temporal_validity_decay(QueryContext(now=now), rec) == pytest.approx(0.25)


def test_temporal_coerces_naive_now_to_utc():
    # A tz-naive now must be coerced to UTC (not raise): a record valid across
    # noon UTC scores 1.0 when queried with a naive noon clock.
    naive_now = datetime(2026, 1, 1, 12, 0, 0)  # no tzinfo
    rec = _rec('a', valid_at=datetime(2026, 1, 1, 11, tzinfo=UTC),
               invalid_at=datetime(2026, 1, 1, 13, tzinfo=UTC))
    assert temporal_validity_decay(QueryContext(now=naive_now), rec) == 1.0


def test_temporal_null_axis_and_defaulted_validity():
    now = datetime.now(UTC)
    # Context without a clock: the temporal axis contributes nothing.
    assert temporal_validity_decay(QueryContext(now=None), _rec('a', valid_at=now)) == 0.0
    # A record never given valid_at DEFAULTS it to created_at (the bi-temporal
    # axes are always populated), so a freshly-created current record sits
    # inside its validity window and takes the full decay weight.
    assert temporal_validity_decay(
        QueryContext(now=now), _rec('a', valid_at=None)
    ) == pytest.approx(1.0, abs=1e-6)


# --- causal_proximity -------------------------------------------------------

def test_causal_proximity_via_linked_ids():
    ctx = QueryContext(causal_anchor_ids=('m1', 'm2'))
    rec = _rec('a', linked_memory_ids=['m1', 'mX'])
    assert causal_proximity(ctx, rec) == 0.5  # 1 of 2 anchors referenced


def test_causal_proximity_via_evidence_strings():
    ctx = QueryContext(causal_anchor_ids=('m1',))
    rec = _rec('a', evidence={'derived_from': 'm1', 'note': 42})
    assert causal_proximity(ctx, rec) == 1.0


def test_causal_proximity_null_axis():
    assert causal_proximity(QueryContext(), _rec('a', linked_memory_ids=['m1'])) == 0.0
    assert causal_proximity(QueryContext(causal_anchor_ids=('m1',)), _rec('a')) == 0.0


# --- apply_coordinate_bias --------------------------------------------------

def test_empty_context_preserves_base_order():
    """Neutrality guard: with no query context every coordinate term is 0, so
    the output order matches the base-score order (canonical recall unaffected)."""
    scored = [(_rec('low'), 0.1), (_rec('high'), 0.9), (_rec('mid'), 0.5)]
    out = apply_coordinate_bias(scored, QueryContext())
    assert [r.id for r, _ in out] == ['high', 'mid', 'low']


def test_strong_coordinates_promote_a_near_top_candidate():
    """A high-but-not-top base candidate that strongly matches the situation
    (zone + anchor) outranks the top base candidate that matches nothing."""
    ctx = QueryContext(zone='payments', code_anchors=(_anchor('pay.py', 'charge'),))
    top = _rec('top', zone='unanchored')                                   # base 1.0, no coords
    mid = _rec('mid', zone='payments', code_anchors=[_anchor('pay.py', 'charge')])  # base 0.8 + coords
    low = _rec('low', zone='unanchored')                                   # base 0.0
    out = apply_coordinate_bias([(top, 1.0), (mid, 0.8), (low, 0.0)], ctx)
    assert out[0][0].id == 'mid'   # mid: 0.8 + 0.2 + 0.2 = 1.2 > top 1.0
    assert out[1][0].id == 'top'


def test_bias_is_bounded_low_relevance_does_not_dominate():
    """Conservative coefficients: a poor-base record with perfect coordinates
    must not leapfrog a strong-base record (base relevance still dominates)."""
    ctx = QueryContext(zone='payments', code_anchors=(_anchor('pay.py', 'charge'),))
    top = _rec('top', zone='unanchored')                                   # base 1.0, no coords
    low = _rec('low', zone='payments', code_anchors=[_anchor('pay.py', 'charge')])  # base 0.0 + coords
    out = apply_coordinate_bias([(top, 1.0), (low, 0.0)], ctx)
    assert out[0][0].id == 'top'   # 1.0 > 0.0 + 0.4


def test_edge_cases_empty_and_single():
    assert apply_coordinate_bias([], QueryContext()) == []
    rec = _rec('only', zone='payments')
    out = apply_coordinate_bias([(rec, 0.42)], QueryContext(zone='payments'))
    # Single candidate -> span 0 -> base_norm exactly 1.0; zone match adds gamma.
    # Pins the span==0 base_norm constant (a 1.0->other mutant shifts the score).
    assert len(out) == 1 and out[0][0].id == 'only'
    assert out[0][1] == pytest.approx(1.2)   # base_norm 1.0 + gamma(0.2)*zone(1.0)


# --- config -----------------------------------------------------------------

def test_spatial_bias_defaults_match_canon():
    c = SpatialBiasConfig()
    assert (c.alpha, c.beta, c.gamma, c.delta, c.epsilon, c.zeta) == (1.0, 0.5, 0.2, 0.2, 0.1, 0.1)


def test_parse_spatial_bias_override_and_fallback():
    from daecore.config.loader import _parse_spatial_bias
    assert _parse_spatial_bias({}) == SpatialBiasConfig()
    c = _parse_spatial_bias({'gamma': 0.5})
    assert c.gamma == 0.5 and c.delta == 0.2  # overridden key + defaulted key


def test_apply_fuses_all_four_terms_with_normalization():
    # All four bias terms non-zero + a real base spread, so the exact final
    # score pins BOTH min-max normalization ((base-lo)/span) AND each
    # gamma/delta/epsilon/zeta * term. A mutated operator on any of those lines
    # shifts the asserted score off 1.1 (defaults: 0.2/0.2/0.1/0.1).
    now = datetime.now(UTC)
    anchor = _anchor('pay.py', 'charge')
    ctx = QueryContext(zone='payments', code_anchors=(anchor,), now=now,
                       causal_anchor_ids=('m1',))
    mid = _rec('mid', zone='payments', code_anchors=[anchor],
               valid_at=now - timedelta(days=1), invalid_at=now + timedelta(days=1),
               linked_memory_ids=['m1'])
    out = apply_coordinate_bias([(_rec('lo'), 0.2), (mid, 0.4), (_rec('hi'), 0.6)], ctx)
    scores = {r.id: s for r, s in out}
    # base_norm(mid) = (0.4-0.2)/(0.6-0.2) = 0.5 ; bias = 0.2+0.2+0.1+0.1 = 0.6.
    # valid_at defaults to created_at, so EVERY freshly-created current record
    # also earns the epsilon (0.1) temporal term — including 'hi' and 'lo'.
    assert scores['mid'] == pytest.approx(1.1)
    assert scores['hi'] == pytest.approx(1.1, abs=1e-6)   # base_norm 1.0 + epsilon
    assert scores['lo'] == pytest.approx(0.1, abs=1e-6)   # base_norm 0.0 + epsilon
