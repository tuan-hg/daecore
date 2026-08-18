"""Query-log chunk summaries — score_layers carries only the final score."""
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


class TestChunkSummaryScoreLayers:
    def test_final_score_is_the_only_layer(self):
        out = _chunk_summary(_result())
        assert out['score_layers'] == {'final': 0.42}

    def test_no_score_means_no_score_layers_key(self):
        # Keyword-only hits carry no dense score; the summary omits the block
        # instead of logging an empty one.
        out = _chunk_summary(_result(score=None))
        assert 'score_layers' not in out

    def test_stray_coordinate_layer_input_is_dropped(self):
        # Coordinate re-ranking is retired; a result dict still carrying an
        # 'oci' payload (stale producer, replayed log) must not resurrect the
        # layer in fresh log rows.
        out = _chunk_summary(_result(oci={'features': {'fused': 1.0}, 'score': 1.05}))
        assert out['score_layers'] == {'final': 0.42}
        assert 'oci' not in out
