"""Query-log chunk summaries — score_layers carries only the final score."""
from __future__ import annotations

import pytest

from daecore.observability import query_log
from daecore.observability.telemetry_seal import configure_telemetry_key
from tests._helpers.query_log import channel_status


@pytest.fixture
def _chunk_summary(tmp_path, monkeypatch):
    """Log one recall through the public writer and return its stored chunk summary."""
    configure_telemetry_key(b'k' * 32)
    monkeypatch.setenv('DAECORE_QUERY_LOG', '1')
    monkeypatch.setenv('DAECORE_QUERY_LOG_PATH', str(tmp_path / 'queries.jsonl'))

    def summarize(result):
        assert query_log.append_recall(
            tool='recall_memory', query='q', results=[result], duration_ms=1,
            channel_status=channel_status(corpus=1),
        )
        entries, _total = query_log.read_entries()
        return entries[0]['chunks'][0]

    return summarize


def _result(**extra):
    base = {
        'chunk_id': 'c-1',
        'source': 'decisions',
        'source_path': 'docs/a.md',
        'section_path': None,
        'score': 0.42,
        'shown': 'delivered',
    }
    base.update(extra)
    return base


class TestChunkSummaryScoreLayers:
    def test_final_score_is_the_only_layer(self, _chunk_summary):
        out = _chunk_summary(_result())
        assert out['score_layers'] == {'final': 0.42}

    def test_no_score_means_no_score_layers_key(self, _chunk_summary):
        # Keyword-only hits carry no dense score; the summary omits the block
        # instead of logging an empty one.
        out = _chunk_summary(_result(score=None))
        assert 'score_layers' not in out

    def test_stray_coordinate_layer_input_is_dropped(self, _chunk_summary):
        # Coordinate re-ranking is retired; a result dict still carrying an
        # 'oci' payload (stale producer, replayed log) must not resurrect the
        # layer in fresh log rows.
        out = _chunk_summary(_result(oci={'features': {'fused': 1.0}, 'score': 1.05}))
        assert out['score_layers'] == {'final': 0.42}
        assert 'oci' not in out
