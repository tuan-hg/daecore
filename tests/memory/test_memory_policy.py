"""Current generated-memory origin, attention, tier, and scope policy."""
from __future__ import annotations

import types

import pytest

from daecore.memory import MemoryEventType, MemoryTier, search_memory
from daecore.memory.coordinates import Attention, Origin
from daecore.memory.schema import TIER_DEFAULT_HALF_LIFE_HOURS, tier_for_content_types
from daecore.memory.store import MemoryStore


def _stamped(store: MemoryStore, content: str, content_types: list[str], **kwargs):
    posteriors = {
        facet: (0.95 if facet in content_types else 0.01)
        for facet in ("trap", "decision", "constraint", "mechanism", "procedure")
    }
    return store.remember(
        content,
        content_types=content_types,
        facet_posteriors=posteriors,
        classifier_version="test-classifier",
        tau_version="test-thresholds",
        **kwargs,
    )


@pytest.mark.parametrize(
    ("producer_kind", "producer_id", "origin", "subtype"),
    [
        ("agent_write", "Codex CLI", Origin.AUTHORED, "codex-cli"),
        ("native_import", "Claude Code", Origin.IMPORTED, "claude-code"),
        ("coactivation", "ignored", Origin.DERIVED, "coactivation"),
    ],
)
def test_remember_stamps_trusted_entry_channel(
    tmp_path,
    producer_kind: str,
    producer_id: str,
    origin: Origin,
    subtype: str,
) -> None:
    store = MemoryStore(tmp_path)
    record = store.remember(
        f"origin policy for {producer_kind}",
        producer_kind=producer_kind,
        producer_id=producer_id,
    )
    assert (record.origin, record.origin_subtype) == (origin, subtype)


def test_unknown_producer_kind_fails_closed(tmp_path) -> None:
    with pytest.raises(ValueError, match="producer kind"):
        MemoryStore(tmp_path).remember("unknown origin", producer_kind="other")


def test_exact_duplicate_preserves_first_origin_and_audits_later_producer(tmp_path) -> None:
    store = MemoryStore(tmp_path)
    first = store.remember(
        "One durable fact.",
        producer_kind="agent_write",
        producer_id="codex",
    )
    duplicate = store.remember(
        "One durable fact.",
        producer_kind="native_import",
        producer_id="claude",
    )
    assert duplicate.id == first.id
    assert duplicate.origin is Origin.AUTHORED
    assert duplicate.origin_subtype == "codex"
    assert duplicate.metadata["producer_history"][-1]["origin"] == "imported"


def test_delivery_records_query_but_never_establishes_candidate(tmp_path) -> None:
    store = MemoryStore(tmp_path)
    record = store.remember("A candidate fact.")
    for query in ("FIRST query", "second query"):
        record = store.activate(
            record.id,
            MemoryEventType.RECALLED,
            query=query,
        )
    assert record.attention is Attention.CANDIDATE
    assert record.distinct_recall_queries == ["first query", "second query"]
    assert store.get(record.id).distinct_recall_queries == record.distinct_recall_queries


def test_operator_validation_is_the_establishment_path(tmp_path) -> None:
    store = MemoryStore(tmp_path)
    record = store.remember("A verified durable fact.")
    with pytest.raises(ValueError, match="operator attribution"):
        store.activate(record.id, MemoryEventType.VALIDATED)
    established = store.activate(
        record.id,
        MemoryEventType.VALIDATED,
        operator_attributed=True,
    )
    assert established.attention is Attention.ESTABLISHED
    assert established.validated_use_count == 1


def test_query_history_is_bounded_fifo(tmp_path) -> None:
    store = MemoryStore(tmp_path)
    record = store.remember("Bounded query history.")
    for index in range(40):
        record = store.activate(
            record.id,
            MemoryEventType.RECALLED,
            query=f"query {index}",
        )
    assert len(record.distinct_recall_queries) == 32
    assert record.distinct_recall_queries[0] == "query 8"


@pytest.mark.parametrize(
    ("content_types", "expected"),
    [
        (["observation"], MemoryTier.SHORT),
        (["constraint"], MemoryTier.LONG),
        (["observation", "procedure"], MemoryTier.LONG),
        (["unknown"], MemoryTier.SHORT),
    ],
)
def test_tier_policy_is_single_sourced(
    content_types: list[str],
    expected: MemoryTier,
) -> None:
    assert tier_for_content_types(content_types) is expected


def test_stamped_multi_type_record_auto_routes_to_long_tier(tmp_path) -> None:
    record = _stamped(
        MemoryStore(tmp_path),
        "A constraint with a procedural implementation.",
        ["constraint", "procedure"],
    )
    assert record.content_types == ["constraint", "procedure"]
    assert record.tier is MemoryTier.LONG
    assert (
        TIER_DEFAULT_HALF_LIFE_HOURS[MemoryTier.SHORT]
        < record.base_half_life_hours
        <= TIER_DEFAULT_HALF_LIFE_HOURS[MemoryTier.LONG]
    )


def test_explicit_tier_is_respected(tmp_path) -> None:
    record = _stamped(
        MemoryStore(tmp_path),
        "Short-lived procedural note.",
        ["procedure"],
        tier=MemoryTier.SHORT,
    )
    assert record.tier is MemoryTier.SHORT


def test_store_location_uses_one_installation_global_default(tmp_path) -> None:
    config = types.SimpleNamespace(memory_root=tmp_path / "memory", repo_root=tmp_path / "repo")
    store = MemoryStore(config)
    assert store.memory_dir == tmp_path / "projects" / "default"


def test_memory_search_is_global_across_workspace_attribution(tmp_path) -> None:
    store = MemoryStore(tmp_path)
    first = store.remember("shared ledger constraint alpha", workspace_id="ws-a")
    second = store.remember("shared ledger constraint beta", workspace_id="ws-b")
    hits = search_memory(store, "shared ledger constraint")
    assert {hit.record.id for hit in hits} == {first.id, second.id}
