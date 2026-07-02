"""Coordinate-conditioned ranking — contract tests.

The three guarantees under test, in order of importance: membership
monotonicity (always a permutation), the null-axis rule (no coordinates →
incoming order untouched), and the provenance ladder (higher authority never
below lower at equal everything-else, structurally enforced by sign
constraints over ascending encodings).
"""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from daecore.retrieval.oci_ranker import (
    OPERATION_COEFFICIENTS,
    Coefficients,
    OciRankConfig,
    QueryContext,
    extract_features,
    rank,
)

NOW = datetime(2026, 6, 12, tzinfo=timezone.utc)


def _row(rowid, **coords):
    base = {
        'id': f'chunk-{rowid}',
        'content': f'content {rowid}',
        'authority': None,
        'lifecycle_state': None,
        'facet_posteriors': None,
        'corpus_date': None,
        'zone': None,
    }
    base.update(coords)
    return base


def _ids(rows):
    return [r['id'] for r in rows]


class TestNullAxisRule:
    def test_pool_without_coordinates_keeps_incoming_order(self):
        rows = [_row(i) for i in range(6)]
        config = OciRankConfig(mode='on')
        ordered, layers = rank(rows, config=config, context=QueryContext(), now=NOW)
        assert _ids(ordered) == _ids(rows)
        assert len(layers) == 6

    def test_axis_missing_on_query_side_is_null(self):
        # Row HAS a zone, but the query context doesn't — zone axis must
        # contribute nothing rather than penalize or reward.
        features = extract_features(
            _row(0, zone='api'), position=0, pool_size=2,
            context=QueryContext(zone=None), now=NOW,
        )
        assert features['zone_overlap'] is None

    def test_unknown_authority_label_is_null_not_floor(self):
        features = extract_features(
            _row(0, authority='experimental-new-label'), position=0,
            pool_size=2, context=QueryContext(), now=NOW,
        )
        assert features['authority'] is None


class TestMembershipMonotonicity:
    def test_rank_returns_a_permutation(self):
        rows = [
            _row(0, authority='generated'),
            _row(1, authority='canonical'),
            _row(2),
            _row(3, lifecycle_state='active'),
        ]
        config = OciRankConfig(mode='on')
        ordered, _ = rank(rows, config=config, context=QueryContext(), now=NOW)
        assert sorted(_ids(ordered)) == sorted(_ids(rows))
        assert len(ordered) == len(rows)

    def test_empty_pool(self):
        ordered, layers = rank([], config=OciRankConfig(mode='on'),
                               context=QueryContext(), now=NOW)
        assert ordered == []
        assert layers is None


class TestProvenanceLadder:
    @pytest.mark.parametrize('lower,higher', [
        ('generated', 'imported'),
        ('generated_memory', 'imported'),
        ('imported', 'local'),
        ('local', 'canonical'),
        ('generated', 'canonical'),
    ])
    def test_higher_authority_never_below_lower_at_equal_else(self, lower, higher):
        # Equal everything-else: the fused anchor is silenced so authority is
        # the ONLY differing axis, and the lower-authority row enters at the
        # better incoming position. The ladder must still lift higher above
        # lower — the structural guarantee, not an anchor artifact.
        rows = [_row(0, authority=lower), _row(1, authority=higher)]
        config = OciRankConfig(mode='on', default=Coefficients(fused=0.0))
        ordered, _ = rank(rows, config=config, context=QueryContext(), now=NOW)
        assert _ids(ordered).index('chunk-1') < _ids(ordered).index('chunk-0')

    def test_unstamped_corpus_row_outranks_stamped_memory_rows(self):
        # Indexes built before write-time stamping carry NULL authority on
        # every corpus row while memory rows are explicitly stamped at
        # projection. Unstamped corpus is canonical by the epistemic bridge
        # contract — it must not lose the ladder to imported/generated rows.
        rows = [
            _row(0, authority='imported', memory_class='imported'),
            _row(1, authority='generated', memory_class='written'),
            _row(2),  # unstamped corpus: authority None, memory_class None
        ]
        config = OciRankConfig(mode='on', default=Coefficients(fused=0.0))
        ordered, layers = rank(rows, config=config, context=QueryContext(), now=NOW)
        assert _ids(ordered)[0] == 'chunk-2'
        assert layers[0]['features']['authority'] == 1.0

    def test_unstamped_memory_row_keeps_the_null_axis(self):
        # The canonical normalization is corpus-only; a memory-class row
        # missing its stamp stays neutral rather than inheriting trust.
        features = extract_features(
            _row(0, memory_class='written'), position=0, pool_size=2,
            context=QueryContext(), now=NOW,
        )
        assert features['authority'] is None

    def test_negative_coefficient_rejected(self):
        with pytest.raises(ValueError, match='non-negative'):
            Coefficients(authority=-0.1)


class TestModes:
    def test_off_passes_through_without_computing(self):
        rows = [_row(0, authority='generated'), _row(1, authority='canonical')]
        ordered, layers = rank(rows, config=OciRankConfig(mode='off'),
                               context=QueryContext(), now=NOW)
        assert _ids(ordered) == _ids(rows)
        assert layers is None

    def test_shadow_computes_layers_without_reordering(self):
        # Coordinates strongly favor row 1; shadow must report that in the
        # layers while leaving the order untouched.
        rows = [_row(0, authority='generated'), _row(1, authority='canonical')]
        ordered, layers = rank(rows, config=OciRankConfig(mode='shadow'),
                               context=QueryContext(), now=NOW)
        assert _ids(ordered) == _ids(rows)
        assert layers is not None
        assert layers[1]['features']['authority'] == 1.0

    def test_bad_mode_rejected(self):
        with pytest.raises(ValueError, match='mode'):
            OciRankConfig(mode='aggressive')


class TestFeatures:
    def test_facet_affinity_lifts_matching_posterior(self):
        rows = [
            _row(0, facet_posteriors={'decision': 0.05}),
            _row(1, facet_posteriors={'decision': 0.95}),
        ]
        # Anchor silenced: the posterior difference alone must flip the pair.
        config = OciRankConfig(mode='on', default=Coefficients(fused=0.0))
        context = QueryContext(tool='recall_decisions')
        ordered, layers = rank(rows, config=config, context=context, now=NOW)
        assert _ids(ordered) == ['chunk-1', 'chunk-0']
        # Layers align to the RETURNED order.
        assert layers[0]['features']['facet_match'] == 0.95
        assert layers[1]['features']['facet_match'] == 0.05

    def test_explicit_facet_overrides_tool_affinity(self):
        # Facet-routed callers know the content-type axis directly; it wins
        # over (or substitutes for) the tool-name map.
        features = extract_features(
            _row(0, facet_posteriors={'constraint': 0.8}), position=0, pool_size=2,
            context=QueryContext(tool=None, facet='constraint'), now=NOW,
        )
        assert features['facet_match'] == 0.8

    def test_json_string_posteriors_decoded_at_seam(self):
        # The corpus retrieval seam (_fetch_rows) hands the ranker rows straight
        # from SQLite, where facet_posteriors is a raw JSON string — not a dict.
        # The axis must decode and fire; without this the facet-conditioned
        # ranking is inert on every live recall, which the dict-only fixtures
        # above silently hid.
        features = extract_features(
            _row(0, facet_posteriors='{"constraint": 0.8, "decision": 0.1}'),
            position=0, pool_size=2,
            context=QueryContext(facet='constraint'), now=NOW,
        )
        assert features['facet_match'] == 0.8

    def test_malformed_string_posteriors_null_the_axis(self):
        # Robustness guard (NOT proof the fix works — a raw string nulls the axis
        # both before and after the fix). It pins the try/except so a future
        # naive decode that drops the guard would raise on garbage-on-disk and
        # regress loudly here.
        features = extract_features(
            _row(0, facet_posteriors='not json'),
            position=0, pool_size=2,
            context=QueryContext(facet='constraint'), now=NOW,
        )
        assert features['facet_match'] is None

    def test_non_finite_string_posterior_nulls_the_axis(self):
        # json.loads accepts Infinity/NaN; a non-finite stored posterior must NOT
        # become a clamped max boost — it nulls the axis. Mutation-resistant:
        # without the isfinite guard these clamp to 1.0 and this fails.
        for raw in ('{"constraint": Infinity}', '{"constraint": NaN}'):
            features = extract_features(
                _row(0, facet_posteriors=raw), position=0, pool_size=2,
                context=QueryContext(facet='constraint'), now=NOW,
            )
            assert features['facet_match'] is None, raw

    def test_string_posteriors_reorder_through_rank_default_config(self):
        # Integration of the seam fix at the rank() level — the function
        # _build_results calls on the live recall path. A strong-posterior TAIL
        # row carrying a raw JSON-STRING facet_posteriors must climb under the
        # default facet_match=0.15; the facet_match=0.0 counterfactual must not
        # reorder. Pins the default-ON ranking behaviour, not just extraction —
        # fails if the str-decode is reverted (null axis → no climb) or if the
        # coefficient is zeroed.
        rows = [
            _row(0, facet_posteriors='{"constraint": 0.0}'),
            _row(1, facet_posteriors='{"constraint": 0.0}'),
            _row(2, facet_posteriors='{"constraint": 0.0}'),
            _row(3, facet_posteriors='{"constraint": 0.99}'),  # tail, strong match
        ]
        on, _ = rank(rows, config=OciRankConfig(mode='on'),
                     context=QueryContext(facet='constraint'), now=NOW)
        off, _ = rank(rows, config=OciRankConfig(mode='on'),
                      context=QueryContext(), now=NOW)
        assert on.index(rows[3]) < off.index(rows[3])
        zero = OciRankConfig(mode='on', default=Coefficients(facet_match=0.0))
        on_zero, _ = rank(rows, config=zero,
                          context=QueryContext(facet='constraint'), now=NOW)
        assert [id(r) for r in on_zero] == [id(r) for r in off]

    def test_layers_align_to_returned_order(self):
        rows = [_row(0, authority='generated'), _row(1, authority='canonical')]
        config = OciRankConfig(mode='on', default=Coefficients(fused=0.0))
        ordered, layers = rank(rows, config=config, context=QueryContext(), now=NOW)
        assert _ids(ordered) == ['chunk-1', 'chunk-0']
        assert layers[0]['features']['authority'] == 1.0
        assert layers[1]['features']['authority'] == 0.0

    def test_tool_without_affinity_nulls_the_facet_axis(self):
        features = extract_features(
            _row(0, facet_posteriors={'decision': 0.9}), position=0,
            pool_size=2, context=QueryContext(tool='brief'), now=NOW,
        )
        assert features['facet_match'] is None

    def test_recency_decays_with_age(self):
        recent = extract_features(
            _row(0, corpus_date='2026-06-01'), position=0, pool_size=2,
            context=QueryContext(), now=NOW,
        )
        old = extract_features(
            _row(1, corpus_date='2024-06-01'), position=0, pool_size=2,
            context=QueryContext(), now=NOW,
        )
        assert recent['recency'] > old['recency']
        assert 0.0 < old['recency'] < recent['recency'] <= 1.0

    def test_unparseable_date_is_null(self):
        features = extract_features(
            _row(0, corpus_date='not-a-date'), position=0, pool_size=2,
            context=QueryContext(), now=NOW,
        )
        assert features['recency'] is None

    def test_fused_anchor_is_convex_reciprocal_rank(self):
        # Head gaps must exceed any possible coordinate sum so coordinates
        # only reorder the tail; the rank 1-2 gap (0.5) is the guarantee.
        anchors = [
            extract_features(_row(i), position=i, pool_size=20,
                             context=QueryContext(), now=NOW)['fused']
            for i in range(4)
        ]
        assert anchors[0] == 1.0
        assert anchors[0] - anchors[1] == 0.5
        # Strictly decreasing, with shrinking gaps (convex head-heaviness).
        gaps = [anchors[i] - anchors[i + 1] for i in range(3)]
        assert all(g > 0 for g in gaps)
        assert gaps[0] > gaps[1] > gaps[2]
        # The maximum entry coordinate sum can never flip ranks 1-2.
        coeffs = Coefficients()
        max_coordinate_sum = (
            coeffs.facet_match + coeffs.authority + coeffs.validation
            + coeffs.lifecycle + coeffs.recency + coeffs.zone_overlap
        )
        assert gaps[0] > max_coordinate_sum


class TestStabilityAndOverrides:
    def test_equal_scores_keep_incoming_order(self):
        rows = [_row(i, authority='local') for i in range(4)]
        # Kill the fused anchor so every row scores identically.
        config = OciRankConfig(mode='on', default=Coefficients(fused=0.0))
        ordered, _ = rank(rows, config=config, context=QueryContext(), now=NOW)
        assert _ids(ordered) == _ids(rows)

    def test_per_tool_coefficients_override_default(self):
        config = OciRankConfig(
            mode='on',
            per_tool={'recall_constraints': Coefficients(authority=0.9)},
        )
        assert config.coefficients_for('recall_constraints').authority == 0.9
        assert config.coefficients_for('recall_mechanism').authority == Coefficients().authority
        assert config.coefficients_for(None).authority == Coefficients().authority


class TestOperationCoefficients:
    """Per-operation facet-weight (lambda) overrides for the recall-op tools.

    The scoping guarantee: OPERATION_COEFFICIENTS reaches the
    ranker ONLY through the path-local config the operation path builds, never
    the global default the reflex source-profile path uses. `recall_decisions`
    is the collision witness — it names both an operation tool AND a reflex
    source (recall_<source>), so it must resolve to the op weight under the op
    config and to the default under the empty (global/reflex) config."""

    def test_all_weights_are_small_soft_nudges(self):
        # Every op weight is a small soft nudge (<= 0.10), never large enough to
        # dominate the fused anchor — the interim-classifier safety bound.
        for tool, coeffs in OPERATION_COEFFICIENTS.items():
            assert 0.0 < coeffs.facet_match <= 0.10, tool

    def test_hand_authored_starting_weights(self):
        got = {t: c.facet_match for t, c in OPERATION_COEFFICIENTS.items()}
        assert got == {
            'recall_mechanism': 0.05,
            'recall_procedure': 0.05,
            'recall_constraints': 0.10,
            'recall_decisions': 0.05,
            'recall_risks': 0.10,
        }

    def test_procedure_shares_mechanism_weight(self):
        # procedure split off the old `design` facet alongside mechanism; it
        # inherits mechanism's weight until separately measured.
        assert (
            OPERATION_COEFFICIENTS['recall_procedure'].facet_match
            == OPERATION_COEFFICIENTS['recall_mechanism'].facet_match
        )

    def test_shared_tool_name_is_scoped_by_config_not_name(self):
        # The name collision: `recall_decisions` is both an operation tool and a
        # reflex source name. Under the op config it gets the op weight; under
        # the empty global config (the reflex path) it falls to the default —
        # so the two regimes cannot cross-contaminate through a shared name.
        op = OciRankConfig(mode='on', per_tool=OPERATION_COEFFICIENTS)
        reflex = OciRankConfig(mode='on')  # empty per_tool == global/reflex path
        assert op.coefficients_for('recall_decisions').facet_match == 0.05
        assert (
            reflex.coefficients_for('recall_decisions').facet_match
            == Coefficients().facet_match
        )
        assert Coefficients().facet_match == 0.15  # the default the reflex path keeps

    def test_operation_weights_preserve_head_stability(self):
        # The head-stability guarantee (coordinate sum < the rank 1-2 anchor gap
        # of 0.5) must hold for EVERY operation profile, not just the module
        # default — a per-op facet_match must not let a coordinate-strong tail
        # row flip the visible head.
        anchors = [
            extract_features(_row(i), position=i, pool_size=20,
                             context=QueryContext(), now=NOW)['fused']
            for i in range(2)
        ]
        head_gap = anchors[0] - anchors[1]  # 0.5
        for tool, coeffs in OPERATION_COEFFICIENTS.items():
            coordinate_sum = (
                coeffs.facet_match + coeffs.authority + coeffs.validation
                + coeffs.lifecycle + coeffs.recency + coeffs.zone_overlap
            )
            assert coordinate_sum < head_gap, tool
