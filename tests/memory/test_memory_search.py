from __future__ import annotations

from datetime import UTC, datetime

import pytest

from daecore.memory.records.lifecycle import Attention, MemoryTier
from daecore.memory.search import score_memory, search_memory
from daecore.memory.store import MemoryStore
from tests._helpers.records import make_record, remember_long

pytestmark = pytest.mark.usefixtures("canonical_store_authority")


def test_an_empty_store_has_no_search_results(store: MemoryStore) -> None:
    assert search_memory(store, 'no saved memory') == []


def test_search_ranks_by_overlap_alone_despite_lifecycle_evidence(store: MemoryStore) -> None:
    now = datetime(2026, 5, 7, tzinfo=UTC)
    relevant = store.remember("Run Daecore parity check eventually.", now=now).record
    validated = remember_long(
        store,
        "Run sync_to_public.py --check after Daecore implementation changes.",
        now=now,
    )
    assert validated.effective_tier(now) is MemoryTier.LONG

    hits = search_memory(store, "Daecore parity check", limit=2)
    assert hits[0].record.id == relevant.id
    assert validated.id in {hit.record.id for hit in hits}
    assert all(hit.memory_revision == store.observe(hit.record.id).memory_revision for hit in hits)


def test_no_population_cap_makes_a_record_a_dormancy_candidate(
    store: MemoryStore,
) -> None:
    """Store size never forces a current record dormant."""
    now = datetime(2026, 5, 7, tzinfo=UTC)
    records = [
        store.remember(f"Temporary working memory {index}.", now=now).record
        for index in range(10)
    ]

    assert all(
        record.attention_state(now) is Attention.ACTIVE for record in records
    )
    assert len({record.dormant_at for record in records}) == 1


@pytest.mark.parametrize('content,query,score', [
    ('Report.', 'report', 1.0),
    ('end- foo)', 'end foo', 1.0),
    ('file.py a/b/c some-flag', 'file.py a/b/c some-flag', 1.0),
    ('file.py a/b/c some-flag', 'file py some flag', None),
])
@pytest.mark.parametrize('reverse', [False, True])
def test_overlap_normalizes_edges_but_keeps_identifiers(content, query, score, reverse) -> None:
    if reverse:
        content, query = query, content
    hit = score_memory(make_record(content), query)
    if score is None:
        assert hit is None
    else:
        assert hit is not None
        assert hit.score == score


@pytest.mark.parametrize('content,query,score', [
    # A query without a shared term never admits a record, whatever its script.
    ('The scheduler uses cron.', '数据库在哪里', None),
    ('The scheduler uses cron.', '???', None),
    # Words outside ASCII are terms too.
    ('Tuấn ăn phở mỗi sáng.', 'phở', 1.0),
    ('Le café ouvre tôt.', 'café tard', 0.5),
])
def test_terms_come_from_every_script_and_an_empty_query_matches_nothing(content, query, score) -> None:
    hit = score_memory(make_record(content), query)
    assert (hit.score if hit else None) == score


def test_search_matches_term_before_sentence_period(store: MemoryStore) -> None:
    now = datetime(2026, 5, 7, tzinfo=UTC)
    hit = store.remember("The scheduler uses cron.", now=now).record
    store.remember("The scheduler uses systemd.", now=now)

    hits = search_memory(store, "cron", limit=5)

    assert hit.id in {item.record.id for item in hits}
