"""Current generated-memory origin, attention, tier, and scope policy."""
from __future__ import annotations

import types

import pytest

from daecore.memory import MemoryEventType, MemoryTier, search_memory
from daecore.memory.coordinates import Attention, Origin
from daecore.memory.lifecycle import LONG_DORMANCY, SHORT_DORMANCY, TierMode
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


def test_operator_validation_is_a_qualifying_assessment(tmp_path) -> None:
    store = MemoryStore(tmp_path)
    record = store.remember("A verified durable fact.")
    with pytest.raises(ValueError, match="operator attribution"):
        store.record_assessment(record.id, MemoryEventType.VALIDATED)
    validated = store.record_assessment(
        record.id,
        MemoryEventType.VALIDATED,
        operator_attributed=True,
    )
    assert validated.attention_state() is Attention.ACTIVE
    assert validated.dormancy_basis_event_type == MemoryEventType.VALIDATED.value


def test_delivered_query_history_is_receipt_backed_not_recall_counted(
    tmp_path,
) -> None:
    """Surfacing a record is not evidence about it.

    The retired model appended every recall to a per-record query list. Query
    history is now retained only for acknowledged deliveries, so a record with
    no settled delivery has no delivered-query history at all.
    """
    store = MemoryStore(tmp_path)
    record = store.remember("A fact that gets surfaced a lot.")

    assert store.delivered_queries_for(record.id) == []


@pytest.mark.parametrize(
    ("content_types",),
    [
        (["observation"],),
        (["constraint"],),
        (["observation", "procedure"],),
    ],
)
def test_unpinned_writes_take_auto_mode_regardless_of_facets(
    tmp_path,
    content_types: list[str],
) -> None:
    record = _stamped(
        MemoryStore(tmp_path),
        f"conservative derivation for {'-'.join(content_types)}",
        content_types,
    )
    assert record.tier_mode is TierMode.AUTO
    assert record.effective_tier() is MemoryTier.SHORT
    # The deadline derives from the tier alone; posteriors never scale it.
    assert record.dormant_at == record.created_at + SHORT_DORMANCY


def test_explicit_tier_is_a_revision_scoped_pin(tmp_path) -> None:
    record = _stamped(
        MemoryStore(tmp_path),
        "Evergreen operational runbook.",
        ["procedure"],
        tier=MemoryTier.LONG,
    )
    assert record.tier_mode is TierMode.PINNED_LONG
    assert record.effective_tier() is MemoryTier.LONG
    assert record.dormant_at == record.created_at + LONG_DORMANCY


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
