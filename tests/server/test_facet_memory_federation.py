"""Facet recall federates a separate relevance-ranked memory channel."""
from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

import daecore.server as server
from daecore.memory import Attention, MemoryTier
from daecore.memory.store import MemoryStore
from daecore.retrieval.searcher import SearchResults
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
    # Corpus-only recall (include_memory=False) keeps the single-channel path;
    # a federated recall ranks both channels in one fused pass. Both seams are
    # stubbed so each test exercises the path its arguments select.
    monkeypatch.setattr(
        server,
        "_search_corpus_by_facets",
        lambda *_args, **_kwargs: [_corpus_item()],
    )
    monkeypatch.setattr(
        server,
        "_search_recall_channels",
        lambda *_args, **_kwargs: ([_corpus_item()], [], {}),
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
    assert "memory_channel_degraded: memory_context_unavailable" in body
    assert "ERROR:" not in body


def test_unavailable_store_is_visible_while_corpus_survives(
    recall_boundary, monkeypatch,
) -> None:
    monkeypatch.setattr(
        server,
        "_get_memory_store",
        lambda: (_ for _ in ()).throw(PermissionError("store lock denied")),
    )
    logged: dict = {}
    monkeypatch.setattr(
        "daecore.observability.query_log.append_recall",
        lambda **kwargs: logged.update(kwargs),
    )

    body = recall_boundary("deployment failure", threshold=0.0, ctx=None)

    assert "docs/failure.md" in body
    assert "memory_channel_degraded: memory_store_unavailable" in body
    assert "store lock denied" not in body
    assert logged["channel_status"]["memory"] == {
        "attempted": True,
        "delivered_rows": 0,
        "computed_only_rows": 0,
        "degraded": True,
        "degradation_reason": "memory_store_unavailable",
    }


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


def test_absent_memory_projection_is_handed_through_as_absence(
    recall_boundary, monkeypatch,
) -> None:
    """An unavailable memory channel must not read as "nothing relevant".

    `_search_recall_channels` returns None when the index carries no projected
    memory rows. The recall tool has to pass that through unchanged so the
    composer can fall back to the store's lexical scorer, rather than flatten
    it into an empty list and report a healthy hybrid result.
    """
    monkeypatch.setattr(
        server,
        "_search_recall_channels",
        lambda *_args, **_kwargs: ([_corpus_item()], None, {}),
    )
    seen: dict = {}

    def _capture(*_args, **kwargs):
        seen.update(kwargs)
        return {
            "items": [],
            "degraded": True,
            "degradation_reason": "no_memory_index_rows",
        }

    monkeypatch.setattr(
        "daecore.retrieval.context_composer.retrieve_memory_context", _capture,
    )

    body = recall_boundary("deployment failure", threshold=0.0, ctx=None)

    assert seen["prefetched"] is True
    assert seen["prefetched_hits"] is None
    assert "memory_channel_degraded: no_memory_index_rows" in body


def test_scored_memory_hits_are_handed_through_as_presence(
    recall_boundary, monkeypatch,
) -> None:
    """The ordinary path still says "the channel ran"."""
    monkeypatch.setattr(
        server,
        "_search_recall_channels",
        lambda *_args, **_kwargs: ([_corpus_item()], [], {}),
    )
    seen: dict = {}

    def _capture(*_args, **kwargs):
        seen.update(kwargs)
        return {"items": []}

    monkeypatch.setattr(
        "daecore.retrieval.context_composer.retrieve_memory_context", _capture,
    )

    recall_boundary("deployment failure", threshold=0.0, ctx=None)

    assert seen["prefetched"] is True
    assert seen["prefetched_hits"] == []


def test_fused_expansion_metadata_reaches_query_log(
    recall_boundary, monkeypatch,
) -> None:
    metadata = {
        "triggered": True,
        "triggers": ["low_confidence"],
        "original_max_results": 5,
        "expanded_max_results": 8,
    }
    corpus = SearchResults([_corpus_item()], expansion_metadata=metadata)
    monkeypatch.setattr(
        server,
        "_search_recall_channels",
        lambda *_args, **_kwargs: (corpus, [], {}),
    )
    monkeypatch.setattr(
        "daecore.retrieval.context_composer.retrieve_memory_context",
        lambda *_args, **_kwargs: {"items": []},
    )
    logged: dict = {}
    monkeypatch.setattr(
        "daecore.observability.query_log.append_recall",
        lambda **kwargs: logged.update(kwargs),
    )

    recall_boundary("deployment failure", threshold=0.0, max_results=5, ctx=None)

    assert logged["expansion"] == metadata


def test_federated_query_log_records_memory_delivery_and_drop_dispositions(
    recall_boundary, monkeypatch,
) -> None:
    corpus = [{**_corpus_item(), "chunk_id": "corpus", "fused_rank": 0}]
    memory_kept = _memory_item(memory_id="mem-kept", content_type="trap")
    memory_cut = _memory_item(memory_id="mem-cut", content_type="trap")
    monkeypatch.setattr(
        server,
        "_search_recall_channels",
        lambda *_args, **_kwargs: (
            corpus,
            [],
            {
                "mem-kept": {"fused_rank": 1},
                "mem-cut": {"fused_rank": 2},
            },
        ),
    )
    monkeypatch.setattr(
        "daecore.retrieval.context_composer.retrieve_memory_context",
        lambda *_args, **_kwargs: {
            "items": [memory_kept, memory_cut],
            "ranking_pipeline": "memory_hybrid",
            "degradation_reason": None,
            "dropped": [
                {"memory_id": "mem-filtered", "drop_reason": "candidate_filtered"},
            ],
        },
    )
    logged: dict = {}
    monkeypatch.setattr(
        "daecore.observability.query_log.append_recall",
        lambda **kwargs: logged.update(kwargs),
    )

    recall_boundary("deployment failure", threshold=0.0, max_results=2, ctx=None)

    memory_rows = {
        row["memory_id"]: row
        for row in logged["results"]
        if row.get("memory_id")
    }
    assert memory_rows["mem-kept"]["shown"] == "delivered"
    assert memory_rows["mem-kept"]["rank"] == 1
    assert memory_rows["mem-cut"]["shown"] == "computed_only"
    assert memory_rows["mem-cut"]["drop_reason"] == "shared_budget"
    assert memory_rows["mem-filtered"]["shown"] == "computed_only"
    assert memory_rows["mem-filtered"]["drop_reason"] == "candidate_filtered"
    corpus_rows = {
        row.get("chunk_id") or row.get("id"): row
        for row in logged["results"]
        if not row.get("memory_id")
    }
    assert corpus_rows["corpus"]["shown"] == "delivered"
    assert logged["channel_status"]["corpus"] == {
        "attempted": True,
        "delivered_rows": 1,
        "computed_only_rows": 0,
        "degraded": False,
    }


def test_federated_query_log_records_corpus_shared_budget_cuts(
    recall_boundary, monkeypatch,
) -> None:
    kept = {**_corpus_item(), "chunk_id": "corpus-kept", "fused_rank": 0}
    cut = {**_corpus_item(), "chunk_id": "corpus-cut", "fused_rank": 2}
    memory = _memory_item(memory_id="mem-kept", content_type="trap")
    monkeypatch.setattr(
        server,
        "_search_recall_channels",
        lambda *_args, **_kwargs: (
            [kept, cut],
            [],
            {"mem-kept": {"fused_rank": 1}},
        ),
    )
    monkeypatch.setattr(
        "daecore.retrieval.context_composer.retrieve_memory_context",
        lambda *_args, **_kwargs: {"items": [memory]},
    )
    logged: dict = {}
    monkeypatch.setattr(
        "daecore.observability.query_log.append_recall",
        lambda **kwargs: logged.update(kwargs),
    )

    recall_boundary("deployment failure", threshold=0.0, max_results=2, ctx=None)

    corpus_rows = {
        row.get("chunk_id") or row.get("id"): row
        for row in logged["results"]
        if not row.get("memory_id")
    }
    assert corpus_rows["corpus-kept"]["shown"] == "delivered"
    assert corpus_rows["corpus-cut"]["shown"] == "computed_only"
    assert corpus_rows["corpus-cut"]["drop_reason"] == "shared_budget"
    assert logged["channel_status"]["corpus"]["computed_only_rows"] == 1


def test_fused_cut_restamps_delivered_section_ranks(
    recall_boundary, monkeypatch,
) -> None:
    """Ranks describe delivered order, not the pre-cut over-fetch pool."""
    corpus = [
        {
            **_corpus_item(),
            "chunk_id": "c-best",
            "fused_rank": 0,
            "evidence": {"rank": 7},
        },
        {
            **_corpus_item(),
            "chunk_id": "c-later",
            "fused_rank": 3,
            "evidence": {"rank": 11},
        },
    ]
    memory = _memory_item(memory_id="mem-best", content_type="trap")
    memory["rank"] = 9
    monkeypatch.setattr(
        server,
        "_search_recall_channels",
        lambda *_args, **_kwargs: (
            corpus,
            [],
            {"mem-best": {"fused_rank": 1}},
        ),
    )
    monkeypatch.setattr(
        "daecore.retrieval.context_composer.retrieve_memory_context",
        lambda *_args, **_kwargs: {"items": [memory]},
    )
    rendered: dict[str, list[dict]] = {}

    def _capture_corpus(_label, rows):
        rendered["corpus"] = rows
        return ["corpus"]

    def _capture_memory(_label, rows):
        rendered["memory"] = rows
        return ["memory"]

    monkeypatch.setattr(
        "daecore.server.formatting.format_simple_results", _capture_corpus,
    )
    monkeypatch.setattr(
        "daecore.server.formatting.format_memory_results", _capture_memory,
    )

    recall_boundary(
        "deployment failure",
        threshold=0.0,
        max_results=2,
        ctx=None,
    )

    assert [row["evidence"]["rank"] for row in rendered["corpus"]] == [1]
    assert [row["rank"] for row in rendered["memory"]] == [1]
