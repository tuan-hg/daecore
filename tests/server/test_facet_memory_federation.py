"""Facet recall federates a separate relevance-ranked memory channel."""
from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

import daecore.server as server
from daecore.memory import Attention, MemoryStore, MemoryTier
from daecore.server.scoping import CorpusWorkspaceSelection
from daecore.server.tools import recall as recall_tools


def _corpus_item() -> dict:
    return {
        "id": "chunk-1",
        "title": "Corpus failure",
        "source_path": "docs/failure.md",
        "text": "The deployment failed because the index was stale.",
        "score": 0.8,
        "origin": "declared",
        "standing": "canonical",
        "corpus_state": "live",
    }


def _memory_item(*, memory_id: str, content_type: str) -> dict:
    return {
        "memory_id": memory_id,
        "tier": "long",
        "attention": "established",
        "text": f"Relevant {content_type} memory.",
        "score": 0.95,
        "score_kind": "hybrid",
        "durability_score": 0.8,
        "origin": "authored",
        "standing": "provisional",
        "content_types": [content_type],
    }


@pytest.fixture
def recall_boundary(monkeypatch):
    monkeypatch.setattr(server, "_check_mcp_rate_limit", lambda *_args: None)
    monkeypatch.setattr(server, "_extract_agent_attribution", lambda _ctx: (None, None))
    monkeypatch.setattr(server, "_extract_request_cwd", lambda _ctx: None)
    monkeypatch.setattr(
        server,
        "_resolve_scoping",
        lambda *_args, **_kwargs: (CorpusWorkspaceSelection.merged(), None, None),
    )
    monkeypatch.setattr(server, "_get_config", lambda: SimpleNamespace())
    monkeypatch.setattr(server, "_get_memory_store", lambda: object())
    monkeypatch.setattr(server, "_get_searcher", lambda: object())
    monkeypatch.setattr(server, "_cache_lookup", lambda _key: (None, None))
    monkeypatch.setattr(server, "_cache_put", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(server, "_profile_recall", lambda *_args: None)
    monkeypatch.setattr(server, "_embed", lambda _query: [0.1])
    monkeypatch.setattr(
        server,
        "_search_corpus_by_facets",
        lambda *_args, **_kwargs: [_corpus_item()],
    )
    monkeypatch.setattr(
        server,
        "_format_retrieval_summary",
        lambda **_kwargs: "summary",
    )
    monkeypatch.setattr(
        server,
        "_format_retrieval_metrics",
        lambda **_kwargs: {},
    )
    monkeypatch.setattr(
        server,
        "_wrap_with_banner",
        lambda _tool, body, *_args, **_kwargs: body,
    )
    monkeypatch.setattr(
        "daecore.observability.query_log.append_recall",
        lambda **_kwargs: None,
    )
    monkeypatch.setattr(
        "daecore.observability.event_log.append_mcp_event",
        lambda *_args, **_kwargs: None,
    )
    tool = recall_tools._make_facet_recall_tool(
        "recall_risks",
        ["trap"],
        reconstitute=True,
    )
    return tool.__wrapped__


def test_memory_channel_is_relevance_ranked_not_facet_filtered(
    recall_boundary, monkeypatch,
) -> None:
    memory = {
        "items": [
            _memory_item(memory_id="mem_observation", content_type="observation"),
            _memory_item(memory_id="mem_trap", content_type="trap"),
        ]
    }
    monkeypatch.setattr(
        "daecore.retrieval.context_composer.retrieve_memory_context",
        lambda *_args, **_kwargs: memory,
    )

    body = recall_boundary("deployment failure", threshold=0.0, ctx=None)

    assert "memory:mem_observation" in body
    assert "memory:mem_trap" in body
    assert body.index("docs/failure.md") < body.index("memory:mem_observation")


def test_include_memory_false_skips_store_federation(recall_boundary, monkeypatch) -> None:
    def _unexpected(*_args, **_kwargs):
        raise AssertionError("memory retrieval must be skipped")

    monkeypatch.setattr(
        "daecore.retrieval.context_composer.retrieve_memory_context",
        _unexpected,
    )

    body = recall_boundary(
        "deployment failure",
        threshold=0.0,
        include_memory=False,
        ctx=None,
    )

    assert "docs/failure.md" in body
    assert "Generated Memory" not in body


def test_memory_failure_degrades_to_corpus_only(recall_boundary, monkeypatch) -> None:
    def _fail(*_args, **_kwargs):
        raise OSError("store unavailable")

    monkeypatch.setattr(
        "daecore.retrieval.context_composer.retrieve_memory_context",
        _fail,
    )

    body = recall_boundary("deployment failure", threshold=0.0, ctx=None)

    assert "docs/failure.md" in body
    assert "Generated Memory" not in body
    assert "ERROR:" not in body


def test_include_superseded_reaches_memory_retrieval_without_workspace_filters(
    recall_boundary, monkeypatch,
) -> None:
    calls = []

    def _retrieve(*_args, **kwargs):
        calls.append(kwargs)
        return {"items": [_memory_item(memory_id="mem_trap", content_type="trap")]}

    monkeypatch.setattr(
        "daecore.retrieval.context_composer.retrieve_memory_context",
        _retrieve,
    )

    recall_boundary(
        "deployment failure",
        threshold=0.0,
        include_superseded=True,
        workspaces="all",
        ctx=None,
    )

    assert calls[0]["include_superseded"] is True
    assert "workspace_filter" not in calls[0]
    assert "local_workspace_ids" not in calls[0]
    assert "foreign_floor" not in calls[0]


def test_candidate_visibility_defaults_on_and_explicit_filter_is_forwarded(
    recall_boundary,
    monkeypatch,
) -> None:
    calls = []

    def _retrieve(*_args, **kwargs):
        calls.append(kwargs)
        return {"items": []}

    monkeypatch.setattr(
        "daecore.retrieval.context_composer.retrieve_memory_context",
        _retrieve,
    )

    recall_boundary("deployment failure", threshold=0.0, ctx=None)
    recall_boundary(
        "deployment failure",
        threshold=0.0,
        include_candidates=False,
        ctx=None,
    )

    assert calls[0]["include_candidates"] is True
    assert calls[1]["include_candidates"] is False


@pytest.mark.usefixtures("canonical_store_authority")
def test_memory_items_keep_current_content_types_as_labels(tmp_path) -> None:
    from daecore.retrieval.context_composer import retrieve_memory_context

    now = datetime(2026, 6, 18, tzinfo=UTC)
    store = MemoryStore(tmp_path, encryption_key=b"F" * 32)
    try:
        store.remember(
            "Always validate trap handling before deployment.",
            tier=MemoryTier.LONG,
            attention=Attention.ESTABLISHED,
            now=now,
            content_types=["trap"],
            facet_posteriors={
                "trap": 0.95,
                "decision": 0.02,
                "constraint": 0.02,
                "mechanism": 0.01,
                "procedure": 0.01,
            },
            classifier_version="test-classifier",
            tau_version="test-tau",
        )

        context = retrieve_memory_context(
            store,
            "trap handling",
            now=now,
            limit=5,
        )

        assert context["items"][0]["content_types"] == ["trap"]
    finally:
        store.close()
