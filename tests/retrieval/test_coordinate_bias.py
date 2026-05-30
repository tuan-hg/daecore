"""OCI coordinate-bias scorer — the retrieval-half of Ontological Coordinate Indexing.

Pure re-scorer over MemoryRecords + a QueryContext. Covers each coordinate
extractor in isolation, the null-axis rule, the empty-context neutrality guard
(canonical recall must be unaffected), the conservative bounded bias effect, and
the [retrieval.spatial_bias] config plumbing.
"""
from __future__ import annotations

from datetime import UTC, datetime, timedelta

from daecore.config.schema import SpatialBiasConfig
from daecore.memory.schema import MemoryRecord, MemoryTier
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
        tier=next(iter(MemoryTier)),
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


def test_temporal_decays_after_invalid_at():
    now = datetime.now(UTC)
    rec = _rec('a', valid_at=now - timedelta(days=60), invalid_at=now - timedelta(days=30))
    score = temporal_validity_decay(QueryContext(now=now), rec)
    assert 0.0 < score < 1.0  # one half-life past invalid -> ~0.5


def test_temporal_null_axis():
    now = datetime.now(UTC)
    assert temporal_validity_decay(QueryContext(now=None), _rec('a', valid_at=now)) == 0.0
    assert temporal_validity_decay(QueryContext(now=now), _rec('a', valid_at=None)) == 0.0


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
    assert len(out) == 1 and out[0][0].id == 'only'  # single candidate, span 0


# --- config -----------------------------------------------------------------

def test_spatial_bias_defaults_match_canon():
    c = SpatialBiasConfig()
    assert (c.alpha, c.beta, c.gamma, c.delta, c.epsilon, c.zeta) == (1.0, 0.5, 0.2, 0.2, 0.1, 0.1)


def test_parse_spatial_bias_override_and_fallback():
    from daecore.config.loader import _parse_spatial_bias
    assert _parse_spatial_bias({}) == SpatialBiasConfig()
    c = _parse_spatial_bias({'gamma': 0.5})
    assert c.gamma == 0.5 and c.delta == 0.2  # overridden key + defaulted key
