"""Recall federates source projections and owned memory in ONE ranked pass."""
from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest

import daecore.server.reads.service as server_search_service
from daecore.memory.search import MemorySearchHit
from daecore.memory.store import MemoryStore
from daecore.retrieval.prefix_selection import UNCONFIRMED_RESULTS
from daecore.server.lifecycle import get_context as serving_context
from daecore.server.scoping import CorpusWorkspaceSelection
from daecore.server.tools import recall as recall_tools
from tests._helpers.evidence_ids import corp_ref, mem_ref
from tests._helpers.memory_revisions import ABSENT_REVISION
from tests._helpers.memory_store import store_config
from tests._helpers.read_facts import observed_facts
from tests._helpers.recall_packet import with_recording_date
from tests._server_test_helpers import text_of as _text


def _corpus_item() -> dict:
    return with_recording_date({
        "id": corp_ref("federation"),
        "chunk_id": corp_ref("federation"),
        "title": "Corpus failure",
        "source_path": "docs/failure.md",
        "text": "The deployment failed because the index was stale.",
        "score": 0.8,
        "origin": "declared",
        "corpus_state": "live",
    })


def _memory_item(*, memory_id: str, content_type: str) -> dict:
    return with_recording_date({
        "memory_id": memory_id,
        "memory_revision": ABSENT_REVISION,
        "tier": "long",
        "attention": "active",
        # Distinct per id: byte-identical bodies collapse as exact duplicates,
        # which is a different disposition from being cut by the budget.
        "text": f"Relevant {content_type} memory from {memory_id}.",
        "score": 0.95,
        "score_kind": "hybrid",
        "origin": "authored",
        "content_types": [content_type],
    })


@pytest.fixture
def recall_boundary(monkeypatch, canonical_store_authority):
    from tests._server_test_helpers import _BASIC_TOML, configured_server

    configured_server(_BASIC_TOML)
    monkeypatch.setattr(
        server_search_service,
        'resolve_workspace_selection',
        lambda *_args, **_kwargs: CorpusWorkspaceSelection.pinned('test'),
    )
    # Content admission now checks real cancellation authority before any
    # channel runs. Keep that boundary real while controlling ranked inputs.
    serving_context().memory_store().remember('Retained memory exists before the mocked ranking.')
    monkeypatch.setattr(serving_context(), 'embed', lambda _query: [(_query, [0.1])])
    monkeypatch.setattr(
        server_search_service,
        'search_channels',
        lambda *_args, **_kwargs: ([_corpus_item()], [], {}),
    )
    monkeypatch.setattr(
        "daecore.observability.query_log.append_recall",
        lambda **_kwargs: None,
    )
    monkeypatch.setattr(
        "daecore.observability.event_log.append_mcp_event",
        lambda *_args, **_kwargs: None,
    )
    return (lambda *args, **kwargs: _text(recall_tools.recall(*args, **kwargs)))


def test_memory_channel_is_relevance_ranked_not_facet_filtered(
    recall_boundary, monkeypatch,
) -> None:
    """Facets describe what a passage does; they never gate membership."""
    memory = {
        "items": [
            _memory_item(memory_id=mem_ref("observation"), content_type="observation"),
            _memory_item(memory_id=mem_ref("trap"), content_type="trap"),
        ]
    }
    monkeypatch.setattr(
        "daecore.retrieval.context_composer.prepare_memory_context",
        lambda *_args, **_kwargs: memory,
    )

    body = recall_boundary("deployment failure", ctx=None)

    assert mem_ref("observation") in body
    assert mem_ref("trap") in body


def test_the_packet_is_flat_with_no_channel_grouping(
    recall_boundary, monkeypatch,
) -> None:
    """Both channels share one order, so a disagreement stays inspectable.

    The retired composer rendered a corpus section and a memory section; a
    reader could not tell which item actually ranked higher, and a memory
    record that outranked the source was filed below it anyway.
    """
    monkeypatch.setattr(
        "daecore.retrieval.context_composer.prepare_memory_context",
        lambda *_args, **_kwargs: {
            "items": [_memory_item(memory_id=mem_ref("trap"), content_type="trap")],
        },
    )

    body = recall_boundary("deployment failure", ctx=None)

    assert json.loads(body)['items']
    assert [item['rank'] for item in json.loads(body)['items']] == list(range(1, len(json.loads(body)['items']) + 1))
    assert "Generated Memory" not in body


def test_memory_failure_degrades_to_corpus_only(recall_boundary, monkeypatch) -> None:
    def _fail(*_args, **_kwargs):
        raise OSError("store unavailable")

    monkeypatch.setattr(
        "daecore.retrieval.context_composer.prepare_memory_context",
        _fail,
    )

    body = recall_boundary("deployment failure", ctx=None)

    assert "docs/failure.md" in body
    assert any(n['code'] == 'memory_channel_degraded' and n.get('reason') == 'memory_context_unavailable' for n in json.loads(body)['notices'])
    assert "ERROR:" not in body


def test_unavailable_store_is_visible_while_corpus_survives(
    recall_boundary, monkeypatch,
) -> None:
    read_store = serving_context().memory_store

    def unavailable_after_admission(*, prepare=True):
        if prepare:
            raise PermissionError('store lock denied')
        return read_store(prepare=False)

    monkeypatch.setattr(serving_context(), 'memory_store', unavailable_after_admission)
    logged: dict = {}
    monkeypatch.setattr(
        "daecore.observability.query_log.append_recall",
        lambda **kwargs: logged.update(kwargs),
    )

    body = recall_boundary("deployment failure", ctx=None)

    assert "docs/failure.md" in body
    assert any(n['code'] == 'memory_channel_degraded' and n.get('reason') == 'memory_store_unavailable' for n in json.loads(body)['notices'])
    assert "store lock denied" not in body
    assert logged["channel_status"]["memory"]["degraded"] is True
    assert logged["channel_status"]["memory"]["degradation_reason"] == (
        "memory_store_unavailable"
    )


def test_memory_retrieval_receives_no_workspace_filters(
    recall_boundary, monkeypatch,
) -> None:
    """Owned memory is installation-global; workspace_id is provenance only."""
    calls = []

    def _retrieve(*_args, **kwargs):
        calls.append(kwargs)
        return {"items": [_memory_item(memory_id=mem_ref("trap"), content_type="trap")]}

    monkeypatch.setattr(
        "daecore.retrieval.context_composer.prepare_memory_context",
        _retrieve,
    )

    recall_boundary("deployment failure", ctx=None)

    assert "workspace_filter" not in calls[0]
    assert "local_workspace_ids" not in calls[0]
    assert "foreign_floor" not in calls[0]


def test_dormant_memory_is_never_filtered_out_of_a_recall(
    recall_boundary, monkeypatch,
) -> None:
    """There is no dormancy toggle: dormant owned memory is always eligible.

    The retired surface let a caller ask for an established-only view, which
    made "outside the working set" behave like "not searchable".
    """
    calls = []

    def _retrieve(*_args, **kwargs):
        calls.append(kwargs)
        return {"items": []}

    monkeypatch.setattr(
        "daecore.retrieval.context_composer.prepare_memory_context",
        _retrieve,
    )

    recall_boundary("deployment failure", ctx=None)

    assert calls[0].get("include_dormant", True) is True


@pytest.mark.usefixtures("canonical_store_authority")
def test_memory_items_carry_the_input_their_label_belongs_to(tmp_path) -> None:
    from daecore.classifier_inputs import input_digest, memory_input
    from daecore.retrieval.context_composer import prepare_memory_context

    now = datetime(2026, 6, 18, tzinfo=UTC)
    store = MemoryStore(store_config(tmp_path), encryption_key=b"F" * 32)
    try:
        record = store.remember("Always validate trap handling before deployment.", now=now).record

        context = prepare_memory_context(
            hits=[MemorySearchHit(record=record, score=1., reasons=['hybrid=1'],
                memory_revision=store.observe(record.id).memory_revision, read_facts=observed_facts(store, record.id),
            )],
        )

        (item,) = context["items"]
        # A label attaches later, by this digest of the exact stored text.
        assert item["classifier_input_digest"] == input_digest(memory_input(record.content))
        assert "content_types" not in item
    finally:
        store.close()


def test_absent_memory_projection_is_handed_through_as_absence(
    recall_boundary, monkeypatch,
) -> None:
    """An unavailable memory channel must not read as "nothing relevant".

    `search_channels` returns None when the index carries no projected
    memory rows. The recall tool has to pass that through unchanged so the
    presentation can report missing coverage, rather than flatten
    it into an empty list and report a healthy hybrid result.
    """
    monkeypatch.setattr(
        server_search_service,
        'search_channels',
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
        "daecore.retrieval.context_composer.prepare_memory_context", _capture,
    )

    body = recall_boundary("deployment failure", ctx=None)

    assert seen["hits"] is None
    assert any(n['code'] == 'memory_channel_degraded' and n.get('reason') == 'no_memory_index_rows' for n in json.loads(body)['notices'])


def test_scored_memory_hits_are_handed_through_as_presence(
    recall_boundary, monkeypatch,
) -> None:
    """The ordinary path still says "the channel ran"."""
    monkeypatch.setattr(
        server_search_service,
        'search_channels',
        lambda *_args, **_kwargs: ([_corpus_item()], [], {}),
    )
    seen: dict = {}

    def _capture(*_args, **kwargs):
        seen.update(kwargs)
        return {"items": []}

    monkeypatch.setattr(
        "daecore.retrieval.context_composer.prepare_memory_context", _capture,
    )

    recall_boundary("deployment failure", ctx=None)

    assert seen["hits"] == []


def test_query_log_records_memory_delivery_and_drop_dispositions(
    recall_boundary, monkeypatch,
) -> None:
    corpus = [{
        **_corpus_item(),
        "chunk_id": corp_ref("corpus"),
        "fused_rank": 0,
    }]
    memory_kept = _memory_item(memory_id=mem_ref("kept"), content_type="trap")
    memory_cut = _memory_item(memory_id=mem_ref("cut"), content_type="trap")
    # Enough between them that the passage, `kept` and these fill the unconfirmed cap.
    middle = [_memory_item(memory_id=mem_ref(f'middle-{i}'), content_type='trap')
              for i in range(UNCONFIRMED_RESULTS - 2)]
    monkeypatch.setattr(
        server_search_service,
        'search_channels',
        lambda *_args, **_kwargs: (
            corpus,
            [],
            {
                mem_ref("kept"): {"fused_rank": 1},
                mem_ref("cut"): {"fused_rank": UNCONFIRMED_RESULTS},
                **{item['memory_id']: {'fused_rank': i + 2} for i, item in enumerate(middle)},
            },
        ),
    )
    monkeypatch.setattr(
        "daecore.retrieval.context_composer.prepare_memory_context",
        lambda *_args, **_kwargs: {
            "items": [memory_kept, *middle, memory_cut],
            "ranking_pipeline": "memory_hybrid",
            "degradation_reason": None,
            "dropped": [
                {
                    "memory_id": mem_ref("filtered"),
                    "drop_reason": "candidate_filtered",
                },
            ],
        },
    )
    logged: dict = {}
    monkeypatch.setattr(
        "daecore.observability.query_log.append_recall",
        lambda **kwargs: logged.update(kwargs),
    )

    recall_boundary("deployment failure", ctx=None)

    rows = {
        row.get("memory_id") or row.get("chunk_id"): row
        for row in logged["results"]
    }
    assert rows[mem_ref("kept")]["shown"] == "delivered"
    assert rows[mem_ref("cut")]["shown"] == "computed_only"
    assert rows[mem_ref("filtered")]["shown"] == "computed_only"
    assert rows[mem_ref("filtered")]["drop_reason"] == "candidate_filtered"
    assert rows[corp_ref("corpus")]["shown"] == "delivered"


def test_delivered_ranks_describe_the_delivered_order(
    recall_boundary, monkeypatch,
) -> None:
    """Ranks describe delivered order, not the pre-cut over-fetch pool.

    An agent that acts on a rank is acting on what it can see. Leaking the
    over-fetch pool's position would also mint lifecycle credit for a rank the
    caller never received.
    """
    corpus = [
        {**_corpus_item(), "chunk_id": corp_ref("best"), "fused_rank": 0},
        {**_corpus_item(), "chunk_id": corp_ref("later"), "fused_rank": 3},
    ]
    memory = _memory_item(memory_id=mem_ref("best"), content_type="trap")
    monkeypatch.setattr(
        server_search_service,
        'search_channels',
        lambda *_args, **_kwargs: (
            corpus,
            [],
            {mem_ref("best"): {"fused_rank": 1}},
        ),
    )
    monkeypatch.setattr(
        "daecore.retrieval.context_composer.prepare_memory_context",
        lambda *_args, **_kwargs: {"items": [memory]},
    )
    logged: dict = {}
    monkeypatch.setattr(
        "daecore.observability.query_log.append_recall",
        lambda **kwargs: logged.update(kwargs),
    )

    recall_boundary("deployment failure", ctx=None)

    delivered = [
        row for row in logged["results"] if row.get("shown") == "delivered"
    ]
    assert [row["rank"] for row in delivered] == list(
        range(1, len(delivered) + 1)
    )
