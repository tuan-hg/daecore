from __future__ import annotations

import logging
from datetime import UTC, datetime

import pytest

from daecore.memory import (
    Attention,
    MemoryEventType,
    MemoryTier,
    memory_budget_report,
    memory_compaction_plan,
    search_memory,
    synthesize_coactivations,
)
from daecore.memory.store import MemoryStore

pytestmark = pytest.mark.usefixtures("canonical_store_authority")


@pytest.fixture
def store(tmp_path):
    value = MemoryStore(tmp_path)
    try:
        yield value
    finally:
        value.close()


def _used(store: MemoryStore, record_id: str, *, now: datetime, peers: list[str]) -> None:
    store.activate(
        record_id,
        MemoryEventType.USED,
        now=now,
        coactivated_ids=peers,
        operator_attributed=True,
    )


def test_search_ranks_by_overlap_alone_despite_lifecycle_evidence(store: MemoryStore) -> None:
    now = datetime(2026, 5, 7, tzinfo=UTC)
    relevant = store.remember("Run Daecore parity check eventually.", now=now)
    validated = store.remember(
        "Run sync_to_public.py --check after Daecore implementation changes.",
        now=now,
    )
    for _ in range(3):
        store.activate(
            validated.id,
            MemoryEventType.VALIDATED,
            now=now,
            operator_attributed=True,
        )

    hits = search_memory(store, "Daecore parity check", limit=2)
    assert hits[0].record.id == relevant.id
    assert validated.id in {hit.record.id for hit in hits}


def test_repeated_coactivation_creates_derived_candidate(store: MemoryStore) -> None:
    now = datetime(2026, 5, 7, tzinfo=UTC)
    records = [
        store.remember("Mirror implementation changes to the public repository.", now=now),
        store.remember("A git status snapshot is not a parity proof.", now=now),
        store.remember("Run the parity checker after implementation changes.", now=now),
    ]
    ids = [record.id for record in records]
    for _ in range(2):
        for record in records:
            _used(store, record.id, now=now, peers=[item for item in ids if item != record.id])

    synthesized = synthesize_coactivations(store, now=now, threshold=2, apply=True)

    assert len(synthesized) == 1
    assert synthesized[0].tier is MemoryTier.SHORT
    assert synthesized[0].tier_pinned is False
    assert synthesized[0].attention is Attention.CANDIDATE
    assert set(synthesized[0].linked_memory_ids) == set(ids)
    assert synthesized[0].origin.value == "derived"
    assert synthesized[0].origin_subtype == "coactivation"


def test_synthesis_skips_an_oversized_cluster_and_keeps_going(
    store: MemoryStore, caplog
) -> None:
    # An oversized cluster is skipped without aborting later candidates or
    # repeating the same failure on every scheduled pass.
    now = datetime(2026, 5, 7, tzinfo=UTC)
    big = [
        store.remember("alpha bulk " + ("a" * 110_000), now=now),
        store.remember("beta bulk " + ("b" * 110_000), now=now),
    ]
    small = [
        store.remember("Mirror implementation changes.", now=now),
        store.remember("A status snapshot is not a parity proof.", now=now),
    ]
    for pair in (big, small):
        ids = [record.id for record in pair]
        for _ in range(2):
            for record in pair:
                _used(
                    store, record.id, now=now,
                    peers=[item for item in ids if item != record.id],
                )

    with caplog.at_level(logging.WARNING, logger="daecore.memory.synthesis"):
        synthesized = synthesize_coactivations(store, now=now, threshold=2, apply=True)

    assert len(synthesized) == 1
    assert set(synthesized[0].linked_memory_ids) == {small[0].id, small[1].id}
    assert any('oversized' in message for message in caplog.messages)


def test_synthesis_excludes_noncurrent_memory(store: MemoryStore) -> None:
    now = datetime(2026, 5, 7, tzinfo=UTC)
    a = store.remember("Mirror implementation changes.", now=now)
    b = store.remember("A status snapshot is not a parity proof.", now=now)
    retired = store.remember("A status snapshot is always sufficient.", now=now)
    retired.invalid_at = now
    retired.superseded_at = now
    retired.superseded_by = b.id
    store.save_record(retired)
    for _ in range(2):
        _used(store, a.id, now=now, peers=[b.id, retired.id])
        _used(store, b.id, now=now, peers=[a.id, retired.id])

    synthesized = synthesize_coactivations(store, now=now, threshold=2, apply=True)

    assert len(synthesized) == 1
    assert set(synthesized[0].linked_memory_ids) == {a.id, b.id}
    assert retired.content not in synthesized[0].content


def test_coactivation_edges_persist_in_their_own_topology(tmp_path) -> None:
    now = datetime(2026, 5, 7, tzinfo=UTC)
    first = MemoryStore(tmp_path)
    a = first.remember("Mirror implementation changes.", now=now)
    b = first.remember("A status snapshot is not a parity proof.", now=now)
    c = first.remember("Run the parity checker.", now=now)
    for _ in range(2):
        _used(first, a.id, now=now, peers=[b.id, c.id])
    first.close()

    reopened = MemoryStore(tmp_path)
    try:
        edges = reopened.list_edges()
        synthesized = synthesize_coactivations(reopened, now=now, threshold=2, apply=True)
        assert len(edges) == 3
        assert all(edge.activation_count == 2 for edge in edges)
        assert len(synthesized) == 1
        assert set(synthesized[0].linked_memory_ids) == {a.id, b.id, c.id}
    finally:
        reopened.close()


def test_budget_and_compaction_report_dormancy_candidates(store: MemoryStore) -> None:
    now = datetime(2026, 5, 7, tzinfo=UTC)
    a = store.remember("Long-term parity mechanism.", tier=MemoryTier.LONG, now=now)
    b = store.remember("Long-term verification constraint.", tier=MemoryTier.LONG, now=now)
    for index in range(3):
        store.remember(f"Temporary working memory {index}.", tier=MemoryTier.SHORT, now=now)
    for _ in range(2):
        _used(store, a.id, now=now, peers=[b.id])

    report = memory_budget_report(
        store.list_records(include_inactive=True),
        store.list_edges(),
        working_caps={MemoryTier.SHORT: 2, MemoryTier.LONG: 10},
        now=now,
    )
    plan = memory_compaction_plan(
        store,
        working_caps={MemoryTier.SHORT: 2, MemoryTier.LONG: 10},
        now=now,
    )

    assert report["tiers"]["short"]["over_working_cap"] == 1
    assert report["total_bytes"] > 0
    assert len(report["dormancy_candidates"]) == 1
    assert plan["applied"] is False
    assert len(plan["synthesis_candidates"]) >= 1
    assert len(plan["dormancy_candidates"]) == 1


def test_tokenizer_strips_edge_punctuation_but_keeps_internal_separators() -> None:
    from daecore.memory.search import _tokens

    assert _tokens("Report.") == {"report"}
    assert _tokens("end- foo)") == {"end", "foo"}
    assert _tokens("file.py a/b/c some-flag") == {"file.py", "a/b/c", "some-flag"}


def test_search_matches_term_before_sentence_period(store: MemoryStore) -> None:
    now = datetime(2026, 5, 7, tzinfo=UTC)
    hit = store.remember("The scheduler uses cron.", now=now)
    store.remember("The scheduler uses systemd.", now=now)

    hits = search_memory(store, "cron", limit=5)

    assert hit.id in {item.record.id for item in hits}
