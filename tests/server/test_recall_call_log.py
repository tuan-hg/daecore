"""Recall's call-log row says how its search went, without any content."""
from __future__ import annotations

from daecore.server.lifecycle import get_context as serving_context
from daecore.server.reads import execution as read_execution
from daecore.server.tool_calls.audit import call_audit
from tests._helpers.evidence_ids import corp_ref
from tests._helpers.recall_packet import with_recording_date
from tests.server.test_recall_embedder_degradation import _break_embedder
from tests.server.test_recall_embedder_degradation import recall_boundary as recall_boundary


def _facts(tool, *args, **kwargs) -> dict:
    """The facts one recall adds to its call-log row."""
    with call_audit('recall', {}) as audit:
        tool(*args, ctx=None, **kwargs)
    return audit.facts


def _ranked(monkeypatch, scores: list[float], *, stages: dict | None = None,
            text: str = 'Source passage {rank}.') -> None:
    """Serve one source passage per reranker score, under a calibration that maps a higher score to a higher
    probability; ``text`` writes each passage from its position."""
    from daecore.retrieval.prefix_selection import Calibration, CalibrationBinding
    from daecore.server.reads.recall import RecallCorpusResults

    binding = CalibrationBinding('a' * 64, 'b' * 64, 'c' * 64)
    calibration = Calibration(binding=binding, data_sha256='d' * 64, coefficients=(1., 0.))
    rows = [with_recording_date({
        'id': corp_ref(str(rank)), 'chunk_id': corp_ref(str(rank)), 'title': 'Rollback runbook',
        'source_path': 'docs/runbook.md', 'text': text.format(rank=rank), 'score': score,
        'rerank_score': score, 'fused_rank': rank + 1, 'origin': 'declared', 'corpus_state': 'live',
    }) for rank, score in enumerate(scores)]
    results = RecallCorpusResults(rows, calibration_binding=binding, stages=stages)
    monkeypatch.setattr(read_execution, 'search_channels', lambda *_a, **_kw: (results, None, {}))
    monkeypatch.setattr('daecore.retrieval.prefix_selection.registered_calibration', lambda _binding: calibration)
    monkeypatch.setattr(serving_context(), 'embed', lambda query: [(query, [.1])])


def test_a_fault_in_either_channel_marks_the_row_degraded(recall_boundary, monkeypatch):  # noqa: F811 - imported fixture
    tool, _seen = recall_boundary
    monkeypatch.setattr(serving_context(), 'embed', lambda query: [(query, [.1])])
    healthy = _facts(tool, 'deployment rollback', id_prefix=['corp_'])
    assert (healthy['degraded'], healthy['degradation_reason']) == (False, None)

    # Source passages alone: the memory channel is never asked, so its state says nothing here.
    _break_embedder(monkeypatch)
    reduced = _facts(tool, 'deployment rollback', id_prefix=['corp_'])
    assert (reduced['degraded'], reduced['degradation_reason']) == (True, 'corpus_embedder_unavailable')


def test_the_row_carries_the_selection_its_counts_and_the_stage_times(recall_boundary, monkeypatch):  # noqa: F811
    tool, _seen = recall_boundary
    # Twenty-three passages clear the bar and two fall below it; a reply holds twenty.
    _ranked(monkeypatch, [2.] * 23 + [0.] * 2,
            stages={'lexical_ms': 3.14159, 'rerank_ms': 12., 'reranked': 25, 'query_forms': 2})
    facts = _facts(tool, 'deployment rollback', id_prefix=['corp_'])
    assert (facts['selection'], facts['records_read'], facts['qualified'], facts['left_out']) == ('confident', 20, 20, 3)
    # Durations only: a count that a stage measured is not a time.
    assert facts['stages'] == {'lexical_ms': 3.1, 'rerank_ms': 12.}
    assert facts['query_forms'] == 2
    assert facts['degraded'] is False, 'a full reply is whole coverage'

    # Below the extension floor, the minimum still applies.
    _ranked(monkeypatch, [-.1] * 5)
    facts = _facts(tool, 'deployment rollback', id_prefix=['corp_'])
    assert (facts['selection'], facts['records_read'], facts['qualified']) == ('low_confidence_best_available', 3, 0)
    assert 'left_out' not in facts and facts['stages'] == {}
    assert 'query_forms' not in facts

    _ranked(monkeypatch, [0.] * 9)
    extended = _facts(tool, 'deployment rollback', id_prefix=['corp_'])
    assert (extended['selection'], extended['records_read'], extended['qualified']) == (
        'low_confidence_best_available', 5, 0)
    assert 'left_out' not in extended
