"""Counterfactual coordinate-ranking report — analyzer contract tests."""
from __future__ import annotations

from daecore.observability.oci_report import (
    _fused_position,
    analyze_entries,
    join_engagement,
    render_engagement,
    render_report,
)


def _chunk(position, score, authority=None, facet=None):
    return {
        'chunk_id': f'c-{position}',
        'source': 'decisions',
        'score_layers': {
            'oci': {
                'features': {
                    'fused': 1.0 / (1.0 + position),
                    'authority': authority,
                    'facet_match': facet,
                },
                'score': score,
            },
        },
    }


def _entry(chunks, tool='recall_decisions'):
    return {'tool': tool, 'chunks': chunks}


class TestFusedPositionInversion:
    def test_round_trips_the_reciprocal_anchor(self):
        for pos in (0, 1, 4, 19, 39):
            assert _fused_position(1.0 / (1.0 + pos)) == pos

    def test_garbage_is_none(self):
        assert _fused_position(None) is None
        assert _fused_position(0.0) is None
        assert _fused_position(-1.0) is None


class TestAnalyzeEntries:
    def test_identity_ordering_counts_as_unrefined(self):
        # OCI scores strictly follow fused order — nothing changed.
        entry = _entry([_chunk(0, 1.0), _chunk(1, 0.5), _chunk(2, 0.33)])
        stats = analyze_entries([entry])
        assert stats['with_layers'] == 1
        assert stats['reordered'] == 0
        assert stats['ladder_corrections'] == 0

    def test_ladder_correction_detected(self):
        # The canonical row (pool position 2) outscores the generated row at
        # position 1: a provenance-driven swap the fused order had inverted.
        entry = _entry([
            _chunk(0, 1.00, authority=0.0),
            _chunk(2, 0.45, authority=1.0),   # canonical, lifted
            _chunk(1, 0.40, authority=0.0),   # generated, demoted
        ])
        stats = analyze_entries([entry])
        assert stats['reordered'] == 1
        assert stats['ladder_corrections'] == 1

    def test_window_entry_detected(self):
        # A row whose pool position (5) lies beyond the logged result count
        # (3) was promoted from the tail of the fused pool. Deliberately an
        # approximation: threshold filtering can shrink the logged list, so
        # this is tail-of-pool promotion, not a proven cut crossing.
        entry = _entry([_chunk(0, 1.0), _chunk(1, 0.6), _chunk(5, 0.55)])
        stats = analyze_entries([entry])
        assert stats['window_entries'] == 1

    def test_entries_without_layers_count_toward_coverage_only(self):
        bare = {'tool': 'recall_constraints', 'chunks': [{'chunk_id': 'x', 'score_layers': {'final': 0.4}}]}
        stats = analyze_entries([bare, _entry([_chunk(0, 1.0), _chunk(1, 0.5)])])
        assert stats['total_queries'] == 2
        assert stats['with_layers'] == 1

    def test_per_tool_breakdown(self):
        entries = [
            _entry([_chunk(0, 1.0), _chunk(1, 0.5)], tool='recall_constraints'),
            _entry([_chunk(1, 0.9), _chunk(0, 0.2)], tool='recall_mechanism'),
        ]
        stats = analyze_entries(entries)
        assert stats['per_tool']['recall_constraints']['reordered'] == 0
        assert stats['per_tool']['recall_mechanism']['reordered'] == 1

    def test_computed_only_rows_are_not_analyzed_as_delivered_results(self):
        delivered = _chunk(0, 1.0)
        dropped = _chunk(1, 0.9)
        dropped['shown'] = 'computed_only'

        stats = analyze_entries([_entry([delivered, dropped])])

        assert stats['total_queries'] == 1
        assert stats['with_layers'] == 0


class TestEngagementJoin:
    CONTENT = {
        'c-0': 'circuit breaker thresholds for the stripe payment provider integration',
        'c-1': 'ledger posting rules use decimal arithmetic for monetary amounts always',
        'c-2': 'webhook signature verification uses a shared hmac sha256 utility helper',
    }

    def _entries(self, followup_query, session='s1'):
        recall = {
            'ts': '2026-06-12T10:00:00+00:00',
            'tool': 'recall_constraints',
            'agent_session': session,
            'query': 'how do we verify webhooks?',
            'chunks': [_chunk(0, 1.0), _chunk(1, 0.6), _chunk(2, 0.58)],
        }
        # Re-key synthetic chunk ids onto the content map (positions 0,1,2).
        for i, c in enumerate(recall['chunks']):
            c['chunk_id'] = f'c-{i}'
        followup = {
            'ts': '2026-06-12T10:05:00+00:00',
            'tool': 'recall_constraints',
            'agent_session': session,
            'query': followup_query,
            'chunks': [],
        }
        return [recall, followup]

    def test_distinctive_followup_marks_engagement(self):
        # The follow-up reuses a 5-word phrase found in exactly one result
        # (c-2, which OCI ranked above its fused position 2).
        entries = self._entries(
            'tell me more about the shared hmac sha256 utility helper',
        )
        engagement = join_engagement(entries, lambda ids: self.CONTENT)
        assert engagement['engaged_results'] == 1
        assert engagement['queries_with_engagement'] == 1
        # c-2: fused rank 2 (position 2); OCI order by (-score, position) =
        # [c-0 (1.0), c-1 (0.6), c-2 (0.58)] — rank 2 as well here.
        assert engagement['mean_fused_rank'] == 2.0
        assert engagement['mean_oci_rank'] == 2.0

    def test_phrase_matching_multiple_results_is_not_distinctive(self):
        content = dict(self.CONTENT)
        content['c-0'] = content['c-2']  # the phrase now matches two results
        entries = self._entries(
            'tell me more about the shared hmac sha256 utility helper',
        )
        engagement = join_engagement(entries, lambda ids: content)
        assert engagement['engaged_results'] == 0

    def test_other_session_followup_does_not_count(self):
        entries = self._entries(
            'tell me more about the shared hmac sha256 utility helper',
        )
        entries[1]['agent_session'] = 'other-session'
        engagement = join_engagement(entries, lambda ids: self.CONTENT)
        assert engagement['engaged_results'] == 0

    def test_sessionless_followup_does_not_count_for_session_recall(self):
        # Strict policy: when the recall carries a session id, a follow-up
        # WITHOUT one must not manufacture engagement (multi-agent hosts).
        entries = self._entries(
            'tell me more about the shared hmac sha256 utility helper',
        )
        entries[1]['agent_session'] = None
        engagement = join_engagement(entries, lambda ids: self.CONTENT)
        assert engagement['engaged_results'] == 0

    def test_sessionless_recall_falls_back_to_the_time_window(self):
        # When the RECALL has no session id, any in-window follow-up counts.
        entries = self._entries(
            'tell me more about the shared hmac sha256 utility helper',
        )
        entries[0]['agent_session'] = None
        entries[1]['agent_session'] = 'whoever'
        engagement = join_engagement(entries, lambda ids: self.CONTENT)
        assert engagement['engaged_results'] == 1

    def test_missing_timestamps_are_counted_not_silently_lost(self):
        entries = self._entries(
            'tell me more about the shared hmac sha256 utility helper',
        )
        entries[0].pop('ts')
        engagement = join_engagement(entries, lambda ids: self.CONTENT)
        assert engagement['entries_missing_ts'] == 1
        assert engagement['engaged_results'] == 0

    def test_computed_only_result_cannot_manufacture_engagement(self):
        entries = self._entries(
            'tell me more about the shared hmac sha256 utility helper',
        )
        entries[0]['chunks'][2]['shown'] = 'computed_only'

        engagement = join_engagement(entries, lambda ids: self.CONTENT)

        assert engagement['engaged_results'] == 0

    def test_render_guard_when_rank_data_unavailable(self):
        out = '\n'.join(render_engagement({
            'queries_with_engagement': 1, 'engaged_results': 2,
            'mean_fused_rank': None, 'mean_oci_rank': None,
        }))
        assert 'rank data unavailable' in out

    def test_render_engagement_reports_rank_comparison(self):
        engagement = {
            'queries_with_engagement': 3,
            'engaged_results': 5,
            'mean_fused_rank': 6.0,
            'mean_oci_rank': 3.0,
        }
        out = '\n'.join(render_engagement(engagement))
        assert '5 engaged results across 3 queries' in out
        assert '7.0 (text-match) vs 4.0 (coordinate)' in out
        assert '3.0 positions higher' in out

    def test_render_engagement_empty(self):
        out = '\n'.join(render_engagement({
            'queries_with_engagement': 0, 'engaged_results': 0,
            'mean_fused_rank': None, 'mean_oci_rank': None,
        }))
        assert 'none detected' in out


class TestRender:
    def test_no_layers_message(self):
        out = render_report(analyze_entries([]), window_label='last 7d')
        assert 'none carrying ranking layers' in out

    def test_report_carries_the_headline_numbers(self):
        entry = _entry([
            _chunk(0, 1.00, authority=0.0, facet=0.9),
            _chunk(2, 0.45, authority=1.0),
            _chunk(1, 0.40, authority=0.0),
        ])
        out = render_report(analyze_entries([entry]), window_label='last 7d')
        assert 'queries analyzed     1 of 1' in out
        assert 'ladder corrections   1 provenance-inversion' in out
        assert 'tail of the fused pool' in out
        assert 'recall_decisions' in out
