"""Current generated-memory origin, attention, tier, and scope policy."""
from __future__ import annotations

import types

import pytest

from daecore.memory.records.authorship import MemoryAuthor
from daecore.memory.records.coordinates import Origin
from daecore.memory.records.lifecycle import SHORT_DORMANCY, MemoryTier, TierMode
from daecore.memory.search import search_memory
from daecore.memory.store import MemoryStore
from tests._helpers.memory_store import store_config


def test_remember_stamps_the_authored_producer(tmp_path) -> None:
    store = MemoryStore(store_config(tmp_path))
    record = store.remember(
        "origin policy for ordinary memory",
        author=MemoryAuthor(producer_id="Codex CLI"),
    ).record
    assert (record.origin, record.origin_subtype) == (Origin.AUTHORED, "codex-cli")


def test_remember_has_no_origin_selection_switch(tmp_path) -> None:
    with pytest.raises(TypeError, match="producer_kind"):
        MemoryStore(store_config(tmp_path)).remember(
            "source-owned content cannot enter through remember",
            producer_kind="native_import",
        )


def test_exact_duplicate_preserves_first_origin_and_audits_later_producer(tmp_path) -> None:
    store = MemoryStore(store_config(tmp_path))
    first = store.remember(
        "One durable fact.",
        author=MemoryAuthor(producer_id="codex"),
    ).record
    duplicate = store.remember(
        "One durable fact.",
        author=MemoryAuthor(producer_id="claude"),
    ).record
    assert duplicate.id == first.id
    assert duplicate.origin is Origin.AUTHORED
    assert duplicate.origin_subtype == "codex"
    assert duplicate.metadata["producer_history"][-1]["origin"] == "authored"

def test_delivered_query_history_is_receipt_backed_not_recall_counted(
    tmp_path,
) -> None:
    """Surfacing a record is not evidence about it.

    The retired model appended every recall to a per-record query list. Query
    history is now retained only for acknowledged deliveries, so a record with
    no settled delivery has no delivered-query history at all.
    """
    store = MemoryStore(store_config(tmp_path))
    record = store.remember("A fact that gets surfaced a lot.").record

    assert store.database.query_occurrences_for_record(record.id) == []


def test_unpinned_writes_take_auto_mode(tmp_path) -> None:
    record = MemoryStore(store_config(tmp_path)).remember("conservative derivation").record
    assert record.tier_mode is TierMode.AUTO
    assert record.effective_tier() is MemoryTier.SHORT
    # The deadline derives from the tier alone; posteriors never scale it.
    assert record.dormant_at == record.created_at + SHORT_DORMANCY


def test_store_location_uses_one_installation_global_default(tmp_path) -> None:
    config = types.SimpleNamespace(memory_root=tmp_path / "memory", repo_root=tmp_path / "repo")
    store = MemoryStore(config)
    assert store.memory_dir == tmp_path / "projects" / "default"


def test_memory_search_is_global_across_workspace_attribution(tmp_path) -> None:
    store = MemoryStore(store_config(tmp_path))
    first = store.remember("shared ledger constraint alpha", author=MemoryAuthor(workspace_id="ws-a")).record
    second = store.remember("shared ledger constraint beta", author=MemoryAuthor(workspace_id="ws-b")).record
    hits = search_memory(store, "shared ledger constraint")
    assert {hit.record.id for hit in hits} == {first.id, second.id}
