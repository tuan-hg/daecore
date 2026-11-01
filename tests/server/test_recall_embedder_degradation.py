"""Recall degrades to BM25 when the embedder cannot load.

An unloadable embedder is a fact about the DENSE lane, not about the corpus.
Raising took a whole recall down over one unavailable component, while the
memory channel had long since degraded-and-reported for an unopenable store.
The drift lane does not cover this: it classifies schema/embedder MISMATCH on
an existing index, never a missing model.

The answer must also be honest — a lexical-only result that looks like a full
one is worse than an error, so the degradation is named in the body and in the
channel-status telemetry, and it is never cached.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

import daecore.server.reads.service as server_search_service
from daecore.server.lifecycle import get_context as serving_context
from daecore.server.scoping import CorpusWorkspaceSelection
from daecore.server.tools import recall as recall_tools
from tests._helpers.evidence_ids import corp_ref
from tests._helpers.model_queue import busy_model_queue
from tests._helpers.recall_packet import with_recording_date
from tests._helpers.search_membership import memory_store_stub
from tests._server_test_helpers import text_of as _text


def _corpus_item() -> dict:
    return with_recording_date({
        "id": corp_ref("embedder-degradation"),
        "chunk_id": corp_ref("embedder-degradation"),
        "title": "Rollback runbook",
        "source_path": "docs/runbook.md",
        "text": "Roll the deployment back before the index rebuild.",
        "score": 0.4,
        "origin": "declared",
        "corpus_state": "live",
    })


def _empty_memory() -> dict:
    return {
        "items": [],
        "ranking_pipeline": "memory_hybrid",
        "score_kind": "hybrid_fused",
        "degraded": False,
        "degradation_reason": None,
        "dropped": [],
        "filtered_total": 0,
        "filtered_reasons": {},
    }


@pytest.fixture
def recall_boundary(monkeypatch):
    from tests._server_test_helpers import _BASIC_TOML, configured_server

    configured_server(_BASIC_TOML)
    """The recall tool with every seam stubbed except the embed call."""
    seen: dict = {"embeddings": [], "channel_status": None}

    monkeypatch.setattr(
        server_search_service, 'resolve_workspace_selection',
        lambda *_a, **_kw: CorpusWorkspaceSelection.pinned('test'),
    )
    monkeypatch.setattr(serving_context(), 'memory_store', lambda **_kwargs: memory_store_stub())
    monkeypatch.setattr(
        "daecore.observability.event_log.append_mcp_event",
        lambda *_a, **_kw: None,
    )
    monkeypatch.setattr(
        "daecore.retrieval.context_composer.prepare_memory_context",
        lambda *_a, **_kw: _empty_memory(),
    )

    def _append_recall(**kwargs):
        seen["channel_status"] = kwargs.get("channel_status")
    monkeypatch.setattr(
        "daecore.observability.query_log.append_recall", _append_recall,
    )

    def _channels(_query, embedding, **_kwargs):
        seen["embeddings"].append(embedding)
        return [_corpus_item()], None, {}
    monkeypatch.setattr(server_search_service, 'search_channels', _channels)

    return (lambda *args, **kwargs: _text(recall_tools.recall(*args, **kwargs))), seen


def _break_embedder(monkeypatch):
    def _raise(_query):
        raise RuntimeError('embedder bundle is missing or incomplete')
    monkeypatch.setattr(serving_context(), 'embed', _raise)


def test_embedder_failure_still_returns_corpus_results(
    recall_boundary, monkeypatch,
):
    tool, seen = recall_boundary
    _break_embedder(monkeypatch)

    body = tool("deployment rollback", ctx=None)

    assert "Rollback runbook" in body or "Roll the deployment back" in body, (
        "BM25 results must still be delivered"
    )
    # The retrieval call ran with NO embedding — the lexical lane only.
    assert seen["embeddings"] == [[('deployment rollback', None)]]


def test_degradation_is_named_in_the_body(recall_boundary, monkeypatch):
    tool, _seen = recall_boundary
    _break_embedder(monkeypatch)

    body = tool("deployment rollback", ctx=None)

    assert "corpus_embedder_unavailable" in body
    assert "lexical relevance only" in body


def test_degradation_reaches_channel_status_telemetry(
    recall_boundary, monkeypatch,
):
    tool, seen = recall_boundary
    _break_embedder(monkeypatch)

    tool("deployment rollback", ctx=None)

    corpus = seen["channel_status"]["corpus"]
    assert corpus["degraded"] is True
    assert corpus["degradation_reason"] == "corpus_embedder_unavailable"


def test_a_degraded_recall_is_not_cached(recall_boundary, monkeypatch):
    """Caching a lexical-only body would outlive the outage.

    Recall reads the mutable memory store and so bypasses the result cache
    outright: every call reaches retrieval, so neither a healthy answer
    during the outage nor the degraded one after recovery is replayed.
    """
    tool, seen = recall_boundary
    healthy = [('deployment rollback', [0.1])]
    monkeypatch.setattr(serving_context(), 'embed', lambda _q: healthy)
    assert "corpus_embedder_unavailable" not in tool("deployment rollback", ctx=None)

    _break_embedder(monkeypatch)
    assert "corpus_embedder_unavailable" in tool("deployment rollback", ctx=None)

    monkeypatch.setattr(serving_context(), 'embed', lambda _q: healthy)
    assert "corpus_embedder_unavailable" not in tool("deployment rollback", ctx=None)
    assert seen["embeddings"] == [healthy, [('deployment rollback', None)], healthy]


def test_healthy_embedder_is_unchanged(recall_boundary, monkeypatch):
    tool, seen = recall_boundary
    monkeypatch.setattr(serving_context(), 'embed', lambda _q: [(_q, [0.1])])

    body = tool("deployment rollback", ctx=None)

    assert "corpus_embedder_unavailable" not in body
    assert seen["embeddings"] == [[('deployment rollback', [0.1])]]
    assert seen["channel_status"]["corpus"]["degraded"] is False


def test_a_busy_model_queue_delays_the_query_embedding_instead_of_dropping_it(recall_boundary, monkeypatch):
    """Dense retrieval is the regular path, so a busy queue delays it instead of dropping it.

    Another model holds the shared queue past the request's two-second
    allowance; the query embedding waits for its turn rather than leaving the
    recall to lexical relevance alone.
    """
    from daecore.inference.execution import (
        AVAILABILITY_WAIT_SECONDS,
        MODEL_SCHEDULER,
        request_budget,
    )

    tool, seen = recall_boundary
    remaining = []

    with busy_model_queue(MODEL_SCHEDULER, release_after_queued=AVAILABILITY_WAIT_SECONDS + .5) as release:
        def embed(query):
            # Stands in for the embedder's native batch: a real turn on the shared queue.
            with MODEL_SCHEDULER.hold(provider='CPUExecutionProvider'):
                assert release.is_set()
            remaining.append(request_budget().wait_remaining)
            return [(query, [0.1])]

        monkeypatch.setattr(serving_context(), 'embed', embed)
        body = tool("deployment rollback", ctx=None)

    assert "corpus_embedder_unavailable" not in body
    assert seen["embeddings"] == [[('deployment rollback', [0.1])]]
    # The wait spent the allowance; reranking after it waits its own turn under the same cutoff.
    assert remaining == [0.]


@pytest.mark.parametrize('reranker', ['failed', 'calibrated'])
def test_keyword_matching_alone_returns_only_three_results(recall_boundary, monkeypatch, reranker):
    """Without the query embedder, keyword matching alone found the candidates.

    That weakest pool returns the three-item fallback, unconfirmed even when a
    calibrated reranker ordered it. With the embedder, a failed reranker keeps
    the deeper unconfirmed list and a calibrated one its confident selection.
    """
    from daecore.retrieval.prefix_selection import Calibration, CalibrationBinding
    from daecore.server.reads.recall import RecallCorpusResults

    tool, _seen = recall_boundary
    reranked = reranker == 'calibrated'
    binding = CalibrationBinding('a' * 64, 'b' * 64, 'c' * 64)
    calibration = Calibration(binding=binding, data_sha256='d' * 64, coefficients=(20., -10.))
    results = RecallCorpusResults(
        [{**_corpus_item(), 'id': corp_ref(f'keyword-{i}'), 'chunk_id': corp_ref(f'keyword-{i}'),
          'title': f'Rollback step {i}', 'source_path': f'docs/rollback-{i}.md',
          'text': f'Rollback step {i}: roll the deployment back before the index rebuild.',
          **({'fused_rank': i + 1, 'rerank_score': 2. - i / 10} if reranked else {})}
         for i in range(6)],
        calibration_binding=binding if reranked else None,
        rerank_degradation=None if reranked else SimpleNamespace(
            code='rerank-failed', message='reranking failed; fused order served'),
    )
    monkeypatch.setenv('DAECORE_RERANK_MODE', 'replace')
    # The profile registers a reranker, so its failure is a fault, not the designed absence.
    monkeypatch.setattr(server_search_service, 'rerank_configured', lambda: True)
    monkeypatch.setattr('daecore.retrieval.prefix_selection.registered_calibration',
                        lambda actual: calibration if actual == binding else None)
    monkeypatch.setattr(server_search_service, 'search_channels', lambda _query, _embedding, **_kwargs: (results, None, {}))
    monkeypatch.setattr(serving_context(), 'embed', lambda query: [(query, [0.1])])
    hybrid = json.loads(tool("deployment rollback", ctx=None))
    assert len(hybrid['items']) == 6
    assert hybrid.get('relevance') == (None if reranked else 'unconfirmed')

    _break_embedder(monkeypatch)
    keyword = json.loads(tool("deployment rollback", ctx=None))
    assert [item['id'] for item in keyword['items']] == [item['id'] for item in hybrid['items'][:3]]
    assert keyword['relevance'] == 'unconfirmed'


def test_partial_query_batch_failure_is_an_embedder_fault_and_keeps_lexical_recall(recall_boundary, monkeypatch):
    from daecore.server import model_residency

    tool, seen = recall_boundary
    query = 'Why did deployment fail? How should rollback work?'
    calls = []

    class Model:
        def embed(self, texts, *, input_role):
            calls.append((list(texts), input_role))
            yield [0.1]
            raise RuntimeError('provider failed after the first query row')

    from daecore.inference.model import registry

    monkeypatch.setattr(registry, 'register_embed_model', lambda *_a, **_kw: None)
    monkeypatch.setattr(model_residency, 'make_embedder', lambda **_kw: Model())
    monkeypatch.setattr(model_residency, 'query_path_providers', lambda: ['CPUExecutionProvider'])
    body = tool(query, ctx=None)
    assert calls == [([query, 'Why did deployment fail', 'How should rollback work'], 'query')]
    assert seen['embeddings'] == [[(query, None)]]
    assert 'corpus_embedder_unavailable' in body
    assert 'corpus_index_unavailable' not in body
    assert 'Rollback runbook' in body or 'Roll the deployment back' in body
    assert seen['channel_status']['corpus']['degradation_reason'] == 'corpus_embedder_unavailable'


def test_model_staging_in_progress_reraises_instead_of_degrading(
    recall_boundary, monkeypatch,
):
    """Staging is not an outage: the bundle is downloading and will answer.

    The tool runtime maps exactly this exception to the structured retryable
    refusal (retry_after_sec); swallowing it into a silently weaker lexical
    answer here would deny the caller the strictly better 'retry shortly'.
    """
    from daecore.inference.model.registry import ModelStagingInProgress

    tool, _seen = recall_boundary

    def _staging(_query):
        raise ModelStagingInProgress("embedder bundle is staging")
    monkeypatch.setattr(serving_context(), 'embed', _staging)

    from mcp.shared.exceptions import MCPError

    with pytest.raises(MCPError) as caught:
        tool('deployment rollback', ctx=None)
    assert caught.value.data['models_staging'] is True
    assert caught.value.data['retryable'] is True


def test_embedder_outage_also_marks_the_memory_channel_degraded(
    recall_boundary, monkeypatch,
):
    """The outage hit BOTH channels; memory was ranked by BM25 alone.

    prepare_memory_context saw only prefetched hits and cannot know the
    dense lane was missing, so a healthy-looking memory_hybrid status here
    would stop the caller from retrying after the embedder recovers.
    """
    tool, seen = recall_boundary
    _break_embedder(monkeypatch)

    tool("deployment rollback", ctx=None)

    memory = seen["channel_status"]["memory"]
    assert memory["degraded"] is True
    assert memory["degradation_reason"] == "memory_embedder_unavailable"
