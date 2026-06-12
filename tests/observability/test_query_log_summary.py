"""Query-log chunk summaries — score_layers carries the ranking breakdown."""
from __future__ import annotations

from daecore.observability.query_log import _chunk_summary


def _result(**extra):
    base = {
        'chunk_id': 'c-1',
        'source': 'decisions',
        'source_path': 'docs/a.md',
        'section_path': None,
        'score': 0.42,
    }
    base.update(extra)
    return base


class TestChunkSummaryOciLayer:
    def test_oci_layer_folds_into_score_layers(self):
        layer = {'features': {'fused': 1.0, 'authority': 0.5}, 'score': 1.05}
        out = _chunk_summary(_result(oci=layer))
        assert out['score_layers']['final'] == 0.42
        assert out['score_layers']['oci'] == layer

    def test_oci_layer_present_even_without_final_score(self):
        # Keyword-only hits carry no dense score; the training features must
        # still land in the log.
        layer = {'features': {'fused': 0.5}, 'score': 0.5}
        out = _chunk_summary(_result(score=None, oci=layer))
        assert 'final' not in out.get('score_layers', {})
        assert out['score_layers']['oci'] == layer

    def test_no_oci_key_means_no_oci_layer(self):
        out = _chunk_summary(_result())
        assert out['score_layers'] == {'final': 0.42}
