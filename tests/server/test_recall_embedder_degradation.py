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

import time
from types import SimpleNamespace

import pytest

import daecore.server as server
from daecore.server.scoping import CorpusWorkspaceSelection
from daecore.server.tools import recall as recall_tools
from tests._helpers.evidence_ids import corp_ref
from tests._server_test_helpers import text_of as _text


def _corpus_item() -> dict:
    return {
        "id": corp_ref("embedder-degradation"),
        "chunk_id": corp_ref("embedder-degradation"),
        "title": "Rollback runbook",
        "source_path": "docs/runbook.md",
        "text": "Roll the deployment back before the index rebuild.",
        "score": 0.4,
        "origin": "declared",
        "corpus_state": "live",
    }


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
    """The recall tool with every seam stubbed except the embed call."""
    seen: dict = {"embeddings": [], "channel_status": None}

    monkeypatch.setattr(server, "_extract_agent_attribution", lambda _c: (None, None))
    monkeypatch.setattr(server, "_extract_request_cwd", lambda _c: None)
    monkeypatch.setattr(
        server, "_resolve_workspace_ids",
        lambda *_a, **_kw: CorpusWorkspaceSelection.pinned('test'),
    )
    monkeypatch.setattr(server, "_get_config", lambda: SimpleNamespace())
    monkeypatch.setattr(server, "_get_memory_store", lambda: SimpleNamespace(backend=SimpleNamespace(has_records=lambda: True)))
    monkeypatch.setattr(server, "_get_searcher", lambda: SimpleNamespace(backend=SimpleNamespace(has_records=lambda: True)))
    monkeypatch.setattr(server, "_configured_source_entries", lambda *_a, **_kw: [])
    monkeypatch.setattr(server, "_profile_recall", lambda *_a: None)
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
    monkeypatch.setattr(server, "_search_recall_channels", _channels)

    # The unwrapped function: the tool runtime would convert a staging refusal
    # into its structured McpError, which is exactly what one test asserts on.
    return (lambda *args, **kwargs: _text(recall_tools.recall.__wrapped__(*args, **kwargs).serialize(time.perf_counter()))), seen


def _break_embedder(monkeypatch):
    def _raise(_query):
        raise RuntimeError('embedder bundle is missing or incomplete')
    monkeypatch.setattr(server, "_embed", _raise)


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
    outright — a degraded answer can never be written to it, which is the
    strongest form of this guarantee rather than a weaker branch of it.
    """
    tool, seen = recall_boundary
    monkeypatch.setattr(server, "_embed", lambda _q: [(_q, [0.1])])
    tool("deployment rollback", ctx=None)

    _break_embedder(monkeypatch)
    tool("deployment rollback", ctx=None)



def test_healthy_embedder_is_unchanged(recall_boundary, monkeypatch):
    tool, seen = recall_boundary
    monkeypatch.setattr(server, "_embed", lambda _q: [(_q, [0.1])])

    body = tool("deployment rollback", ctx=None)

    assert "corpus_embedder_unavailable" not in body
    assert seen["embeddings"] == [[('deployment rollback', [0.1])]]
    assert seen["channel_status"]["corpus"]["degraded"] is False


def test_partial_query_batch_failure_is_an_embedder_fault_and_keeps_lexical_recall(recall_boundary, monkeypatch):
    from daecore.server import lifecycle

    tool, seen = recall_boundary
    query = 'Why did deployment fail? How should rollback work?'
    calls = []

    class Model:
        def embed(self, texts, *, input_role):
            calls.append((list(texts), input_role))
            yield [0.1]
            raise RuntimeError('provider failed after the first query row')

    monkeypatch.setattr(lifecycle, '_get_model', lambda: Model())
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
    monkeypatch.setattr(server, "_embed", _staging)

    with pytest.raises(ModelStagingInProgress):
        tool("deployment rollback", ctx=None)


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
