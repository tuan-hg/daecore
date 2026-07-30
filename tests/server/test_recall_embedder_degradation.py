"""Corpus recall degrades to BM25 when the embedder cannot load.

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

from types import SimpleNamespace

import pytest

import daecore.server as server
from daecore.server.scoping import CorpusWorkspaceSelection
from daecore.server.tools import recall as recall_tools


def _corpus_item() -> dict:
    return {
        "id": "chunk-1",
        "chunk_id": "chunk-1",
        "title": "Rollback runbook",
        "source_path": "docs/runbook.md",
        "text": "Roll the deployment back before the index rebuild.",
        "score": 0.4,
        "origin": "declared",
        "standing": "canonical",
        "corpus_state": "live",
    }


@pytest.fixture
def recall_boundary(monkeypatch):
    """A facet recall tool with every seam stubbed except the embed call."""
    seen: dict = {"embeddings": [], "cache_puts": 0, "channel_status": None}

    monkeypatch.setattr(server, "_check_mcp_rate_limit", lambda *_a: None)
    monkeypatch.setattr(server, "_extract_agent_attribution", lambda _c: (None, None))
    monkeypatch.setattr(server, "_extract_request_cwd", lambda _c: None)
    monkeypatch.setattr(
        server, "_resolve_scoping",
        lambda *_a, **_kw: (CorpusWorkspaceSelection.merged(), None, None),
    )
    monkeypatch.setattr(server, "_get_config", lambda: SimpleNamespace())
    monkeypatch.setattr(server, "_get_memory_store", lambda: object())
    monkeypatch.setattr(server, "_get_searcher", lambda: object())
    monkeypatch.setattr(server, "_cache_lookup", lambda _key: (None, None))
    monkeypatch.setattr(server, "_profile_recall", lambda *_a: None)
    monkeypatch.setattr(server, "_format_retrieval_summary", lambda **_kw: "summary")
    monkeypatch.setattr(server, "_format_retrieval_metrics", lambda **_kw: {})
    monkeypatch.setattr(
        server, "_wrap_with_banner", lambda _t, body, *_a, **_kw: body,
    )
    monkeypatch.setattr(
        "daecore.observability.event_log.append_mcp_event",
        lambda *_a, **_kw: None,
    )

    def _cache_put(*_args, **_kwargs):
        seen["cache_puts"] += 1
        return False
    monkeypatch.setattr(server, "_cache_put", _cache_put)

    def _append_recall(**kwargs):
        seen["channel_status"] = kwargs.get("channel_status")
    monkeypatch.setattr(
        "daecore.observability.query_log.append_recall", _append_recall,
    )

    def _channels(_query, embedding, **_kwargs):
        seen["embeddings"].append(embedding)
        return [_corpus_item()], None, {}
    monkeypatch.setattr(server, "_search_recall_channels", _channels)

    def _corpus_only(_query, embedding, **_kwargs):
        seen["embeddings"].append(embedding)
        return [_corpus_item()]
    monkeypatch.setattr(server, "_search_corpus_by_facets", _corpus_only)

    tool = recall_tools._make_facet_recall_tool("recall_risks", ["trap"])
    return tool.__wrapped__, seen


def _break_embedder(monkeypatch):
    def _raise(_query):
        raise RuntimeError('embedder bundle is missing or incomplete')
    monkeypatch.setattr(server, "_embed", _raise)


def test_embedder_failure_still_returns_corpus_results(
    recall_boundary, monkeypatch,
):
    tool, seen = recall_boundary
    _break_embedder(monkeypatch)

    body = tool("deployment rollback", threshold=0.0, ctx=None)

    assert "Rollback runbook" in body, "BM25 results must still be delivered"
    # The retrieval call ran with NO embedding — the lexical lane only.
    assert seen["embeddings"] == [None]


def test_degradation_is_named_in_the_body(recall_boundary, monkeypatch):
    tool, _seen = recall_boundary
    _break_embedder(monkeypatch)

    body = tool("deployment rollback", threshold=0.0, ctx=None)

    assert "corpus_channel_degraded: corpus_embedder_unavailable" in body
    assert "BM25" in body


def test_degradation_reaches_channel_status_telemetry(
    recall_boundary, monkeypatch,
):
    tool, seen = recall_boundary
    _break_embedder(monkeypatch)

    tool("deployment rollback", threshold=0.0, ctx=None)

    corpus = seen["channel_status"]["corpus"]
    assert corpus["degraded"] is True
    assert corpus["degradation_reason"] == "corpus_embedder_unavailable"


def test_degraded_answer_is_not_cached(recall_boundary, monkeypatch):
    tool, seen = recall_boundary
    # include_memory=False is the corpus-only branch — the one the result
    # cache serves at all (a federated recall reads the mutable store and
    # bypasses the cache regardless).
    monkeypatch.setattr(server, "_embed", lambda _q: [0.1])
    tool("deployment rollback", threshold=0.0, include_memory=False, ctx=None)
    assert seen["cache_puts"] == 1, "sanity: this branch does cache"

    _break_embedder(monkeypatch)
    tool("deployment rollback", threshold=0.0, include_memory=False, ctx=None)

    # Caching a lexical-only body would outlive the outage and keep serving a
    # degraded answer as if it were complete.
    assert seen["cache_puts"] == 1


def test_healthy_embedder_is_unchanged(recall_boundary, monkeypatch):
    tool, seen = recall_boundary
    monkeypatch.setattr(server, "_embed", lambda _q: [0.1])

    body = tool("deployment rollback", threshold=0.0, ctx=None)

    assert "corpus_channel_degraded" not in body
    assert seen["embeddings"] == [[0.1]]
    assert seen["channel_status"]["corpus"]["degraded"] is False


def test_workspace_unresolved_still_outranks_the_lexical_reason(
    recall_boundary, monkeypatch,
):
    """One reason per channel: no corpus at all is the more actionable fact."""
    tool, seen = recall_boundary
    _break_embedder(monkeypatch)
    monkeypatch.setattr(
        server, "_resolve_scoping",
        lambda *_a, **_kw: (CorpusWorkspaceSelection.unresolved(), None, None),
    )

    tool("deployment rollback", threshold=0.0, ctx=None)

    corpus = seen["channel_status"]["corpus"]
    assert corpus["degradation_reason"] == "corpus_workspace_unresolved"


def test_active_cross_workspace_scope_is_disclosed_in_the_degraded_note(
    recall_boundary, monkeypatch,
):
    """Under the global posture the foreign floor has nothing to measure
    when no dense scores exist, so cross-workspace rows are admitted
    ungated — the note must say so, not leave the caller assuming the
    dense-relevance floor ran."""
    tool, _seen = recall_boundary
    _break_embedder(monkeypatch)
    monkeypatch.setattr(
        server, "_resolve_scoping",
        lambda *_a, **_kw: (CorpusWorkspaceSelection.merged(), ("ws-a",), 0.45),
    )

    body = tool("deployment rollback", threshold=0.0, ctx=None)

    assert "corpus_channel_degraded" in body
    assert "Cross-workspace rows were admitted WITHOUT their" in body


def test_model_staging_in_progress_reraises_instead_of_degrading(
    recall_boundary, monkeypatch,
):
    """Staging is not an outage: the bundle is downloading and will answer.

    The tool runtime maps exactly this exception to the structured retryable
    refusal (retry_after_sec); swallowing it into a silently weaker lexical
    answer here would deny the caller the strictly better 'retry shortly'.
    """
    from daecore.inference.model_registry import ModelStagingInProgress

    tool, _seen = recall_boundary

    def _staging(_query):
        raise ModelStagingInProgress("embedder bundle is staging")
    monkeypatch.setattr(server, "_embed", _staging)

    with pytest.raises(ModelStagingInProgress):
        tool("deployment rollback", threshold=0.0, ctx=None)


def test_embedder_outage_also_marks_the_memory_channel_degraded(
    recall_boundary, monkeypatch,
):
    """The outage hit BOTH channels; memory was ranked by BM25 alone.

    retrieve_memory_context saw only prefetched hits and cannot know the
    dense lane was missing, so a healthy-looking memory_hybrid status here
    would stop the caller from retrying after the embedder recovers.
    """
    tool, seen = recall_boundary
    _break_embedder(monkeypatch)
    monkeypatch.setattr(
        "daecore.retrieval.context_composer.retrieve_memory_context",
        lambda *_a, **_kw: {
            "items": [],
            "ranking_pipeline": "memory_hybrid",
            "score_kind": "hybrid_fused",
            "degraded": False,
            "degradation_reason": None,
            "dropped": [],
        },
    )

    tool("deployment rollback", threshold=0.0, ctx=None)

    memory = seen["channel_status"]["memory"]
    assert memory["degraded"] is True
    assert memory["degradation_reason"] == "memory_embedder_unavailable"
