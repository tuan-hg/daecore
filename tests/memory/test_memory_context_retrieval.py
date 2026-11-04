"""The memory presentation stage carries ranked input without retrieving again."""

from datetime import UTC, datetime, timedelta

import pytest

from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.search import MemorySearchHit, pending_context_hit
from daecore.memory.store import MemoryStore
from daecore.retrieval.context_composer import PENDING_SCAN, prepare_memory_context
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.memory_store import store_config
from tests._helpers.read_facts import observed_facts

_NOW = datetime(2026, 9, 8, tzinfo=UTC)


@pytest.fixture
def store(tmp_path, canonical_store_authority):
    store = MemoryStore(store_config(tmp_path), encryption_key=b'M' * 32)
    try:
        yield store
    finally:
        store.close()


def _hits(store, records):
    return [MemorySearchHit(record=record, score=score, reasons=[f'hybrid={score}'],
        memory_revision=store.observe(record.id).memory_revision, read_facts=observed_facts(store, record.id),
    )
            for record, score in records]


def test_ranked_order_and_all_candidates_survive_presentation(store):
    records = [store.remember(f'ranking fact {i}', now=_NOW).record for i in range(7)]
    incoming = [(records[i], score) for i, score in ((6, .1), (2, .9), (0, .4), (1, .8), (5, .2), (3, .7), (4, .3))]
    context = prepare_memory_context(hits=_hits(store, incoming), now=_NOW)
    assert [item['memory_id'] for item in context['items']] == [record.id for record, _ in incoming]
    assert [item['score'] for item in context['items']] == [score for _, score in incoming]
    assert [item['rank'] for item in context['items']] == list(range(1, 8))
    assert context['ranking_pipeline'] == 'memory_hybrid'
    assert context['degraded'] is False
    assert context['dropped'] == []


def test_retired_input_has_an_explicit_drop_but_dormant_input_remains(store):
    from daecore.memory.correction import supersede_record

    old = store.remember('old widget fact', now=_NOW - timedelta(days=2)).record
    current = store.remember('current widget fact', now=_NOW).record
    supersede_record(store, old.id, CorrectionRequest(
        reason='corrected', now=_NOW,
        expected_revisions=reviewed_revisions(store, old.id, winner=current, winner_created=True),
    ), replacement=Replacement(current, created=True),
    )
    dormant = store.remember('dormant widget fact', now=_NOW - timedelta(days=40)).record
    context = prepare_memory_context(
        hits=_hits(store, [(store.get(old.id), .9), (current, .5), (dormant, .3)]), now=_NOW,
    )
    assert [item['memory_id'] for item in context['items']] == [current.id, dormant.id]
    assert context['items'][1]['lifecycle']['attention'] == 'dormant'
    assert context['dropped'] == [{'memory_id': old.id, 'drop_reason': 'retired_revision'}]
    assert context['filtered_reasons'] == {'retired_revision': 1}


@pytest.mark.parametrize('hits', [None, []], ids=['unavailable', 'empty'])
def test_missing_or_empty_ranking_never_scans_the_store(store, monkeypatch, hits):
    # Only the latest pending write may surface. Existing memory cannot become
    # a new ranked result when no index supplied it.
    for i in range(12):
        newest = store.remember(f'anchor pending {i}', now=_NOW).record

    def refuse_scan(*args, **kwargs):
        raise AssertionError('presentation must not enumerate canonical records')

    monkeypatch.setattr(store, 'list_records', refuse_scan)
    pending = pending_context_hit(store, 'anchor', limit=PENDING_SCAN, admits=lambda _record: True, seen=set())
    context = prepare_memory_context(hits=hits, pending_hit=pending, now=_NOW)
    assert context['items'] == []
    assert [item['memory_id'] for item in context['pending']] == [newest.id]
    assert 'rank' not in context['pending'][0]
    assert context['pending'][0]['pending_projection']
    assert context['degraded'] is (hits is None)
    assert context['degradation_reason'] == ('no_memory_index_rows' if hits is None else None)


@pytest.mark.parametrize('ranked_count', [0, 3])
def test_pending_write_cannot_evict_or_duplicate_ranked_input(store, ranked_count):
    records = [store.remember(f'anchor ranked {i}', now=_NOW).record for i in range(ranked_count)]
    for i in range(3):
        pending = store.remember(f'anchor acknowledged {i}', now=_NOW).record
    candidate = pending_context_hit(store, 'anchor', limit=PENDING_SCAN, admits=lambda _record: True,
                                    seen={record.id for record in records})
    context = prepare_memory_context(hits=_hits(store, [(record, .8) for record in records]),
                                     pending_hit=candidate, now=_NOW)
    assert [item['memory_id'] for item in context['items']] == [record.id for record in records]
    assert [item['memory_id'] for item in context['pending']] == [pending.id]
    candidate = pending_context_hit(store, 'anchor', limit=PENDING_SCAN, admits=lambda _record: True, seen={pending.id})
    context = prepare_memory_context(hits=_hits(store, [(pending, .8)]), pending_hit=candidate, now=_NOW)
    assert [item['memory_id'] for item in context['items']] == [pending.id]
    assert context['pending'] == []


def test_presentation_is_read_only_and_earns_no_credit(store):
    record = store.remember('a read must not renew memory', now=_NOW).record
    before = store.read_identity_snapshot()
    context = prepare_memory_context(hits=_hits(store, [(record, .8)]), now=_NOW)
    assert [item['memory_id'] for item in context['items']] == [record.id]
    assert 'credited_deliveries' not in context['items'][0]['lifecycle']
    # The complete canonical identity, including events, proves no credit was
    # written. The expensive usage count belongs to explicit inspection.
    assert store.read_identity_snapshot() == before


@pytest.mark.parametrize('retired', [
    {'limit': 3}, {'include_dormant': False}, {'include_superseded': True},
    {'workspace_filter': frozenset({'a'})}, {'searcher': object()},
])
def test_presentation_cannot_select_a_second_retrieval_route(store, retired):
    with pytest.raises(TypeError):
        prepare_memory_context(hits=[], **retired)
