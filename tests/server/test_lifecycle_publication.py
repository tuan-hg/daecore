"""Automatic rebuild outcomes remain visible in the durable event log."""
from __future__ import annotations

import json

import pytest

from daecore.inference.residency import ResidencyMode
from daecore.observability import query_log
from daecore.observability.semconv import validate_event_record
from daecore.retrieval import rebuild, resource_posture
from daecore.server.lifecycle import ServingContext
from tests._helpers.serving_index import config_for_index
from tests.server.test_lifecycle_residency import decision


@pytest.mark.parametrize(('result', 'errors'), [
    ({'chunk_count': 41}, []),
    ({'chunk_count': 41, 'publication_incomplete': 'sources kept changing'},
     ['publication incomplete: sources kept changing']),
    ({'chunk_count': 41, 'memory_projection_degraded': True,
      'memory_projection_error_type': 'OperationalError',
      'publication_incomplete': 'sources kept changing'},
     ['memory projection degraded: OperationalError',
      'publication incomplete: sources kept changing']),
])
def test_publication_outcomes_are_recorded_without_undoing_the_swap(tmp_path, monkeypatch, result, errors):
    monkeypatch.setattr(resource_posture, 'decide_daemon_build_residency', lambda _c: decision(ResidencyMode.SEQUENTIAL))
    monkeypatch.setattr(rebuild, 'rebuild_while_leased', lambda *_a, **_kw: result)
    with ServingContext(config_for_index(tmp_path / 'index.db')) as serving:
        assert serving.index_rebuilds.rebuild() is True
    log = query_log.reindex_log_path()
    records = [json.loads(line) for line in log.read_text(encoding='utf-8').splitlines()] if log.exists() else []
    assert [row['error'] for row in records] == errors
    for row in records:
        assert validate_event_record('reindex_events', row, file=log.name) == []
        assert row['kind'] == 'error'
        assert row['source_path'] == '<automatic-index-build>'
        assert row['chunk_count'] == 41
        assert (row['inserted'], row['deleted'], row['unchanged']) == (0, 0, 0)


@pytest.mark.parametrize('degraded', [False, True])
def test_reader_retirement_keeps_the_serving_reranker_observable(tmp_path, monkeypatch, degraded):
    from daecore.inference.failures import AcceleratorError
    from tests._helpers.reranking import RerankerSession, serving_reranker
    from tests._helpers.serving_index import create_index

    index = tmp_path / 'index.db'
    create_index(index)
    monkeypatch.setenv('DAECORE_RERANK_MODE', 'replace')
    monkeypatch.delenv('DAECORE_AUTO_REFRESH_ON_STALE', raising=False)
    monkeypatch.setattr(resource_posture, 'decide_daemon_build_residency',
                        lambda _c: decision(ResidencyMode.SEQUENTIAL))
    monkeypatch.setattr(rebuild, 'rebuild_while_leased', lambda *_a, **_kw: {'chunk_count': 0})
    session = RerankerSession()
    serving_reranker(monkeypatch, session)
    with ServingContext(config_for_index(index)) as serving:
        lifetime = serving.searcher(allow_build=False).reranker
        lifetime.prepare()
        assert lifetime.succeeded(session)
        if degraded:
            lifetime.failed(session, AcceleratorError('gpu_memory_insufficient'))
        degradation = lifetime.degradation
        assert serving.index_rebuilds.rebuild()
        assert not serving.snapshot().searcher_resident
        assert serving.snapshot().reranker_resident is (not degraded)
        assert serving.rerank_degradation() is degradation
        assert serving.searcher(allow_build=False).reranker is lifetime
    assert not serving.snapshot().reranker_resident
    assert serving.rerank_degradation() is None
