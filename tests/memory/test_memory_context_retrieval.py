"""The memory presentation stage carries ranked input without retrieving again."""

from datetime import UTC, datetime, timedelta

import pytest

from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.search import MemorySearchHit
from daecore.memory.store import MemoryStore
from daecore.retrieval.context_composer import prepare_memory_context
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
    context = prepare_memory_context(hits=_hits(store, incoming))
    assert [item['memory_id'] for item in context['items']] == [record.id for record, _ in incoming]
    assert [item['score'] for item in context['items']] == [score for _, score in incoming]
    assert [item['rank'] for item in context['items']] == list(range(1, 8))
    assert context['ranking_pipeline'] == 'memory_hybrid'
    assert context['degraded'] is False
    assert context['dropped'] == []


def test_retired_input_has_an_explicit_drop_but_long_saved_input_remains(store):
    from daecore.memory.correction import supersede_record

    old = store.remember('old widget fact', now=_NOW - timedelta(days=2)).record
    current = store.remember('current widget fact', now=_NOW).record
    supersede_record(store, old.id, CorrectionRequest(
        reason='corrected', now=_NOW,
        expected_revisions=reviewed_revisions(store, old.id, winner=current, winner_created=True),
    ), replacement=Replacement(current, created=True),
    )
    long_saved = store.remember('long-saved widget fact', now=_NOW - timedelta(days=40)).record
    context = prepare_memory_context(
        hits=_hits(store, [(store.get(old.id), .9), (current, .5), (long_saved, .3)]),
    )
    assert [item['memory_id'] for item in context['items']] == [current.id, long_saved.id]
    assert context['dropped'] == [{'memory_id': old.id, 'drop_reason': 'retired_revision'}]
    assert context['filtered_reasons'] == {'retired_revision': 1}


@pytest.mark.parametrize('hits', [None, []], ids=['unavailable', 'empty'])
def test_missing_or_empty_ranking_never_scans_the_store(store, monkeypatch, hits):
    # A save alone cannot supply a missing ranked result.
    for i in range(12):
        store.remember(f'anchor pending {i}', now=_NOW)

    def refuse_scan(*args, **kwargs):
        raise AssertionError('presentation must not enumerate canonical records')

    monkeypatch.setattr(store, 'list_records', refuse_scan)
    context = prepare_memory_context(hits=hits)
    assert context['items'] == [] and 'pending' not in context
    assert context['degraded'] is (hits is None)
    assert context['degradation_reason'] == ('no_memory_index_rows' if hits is None else None)


def test_a_newer_unindexed_record_never_displaces_a_ranked_hit(store):
    ranked = store.remember('A previously indexed anchor.', now=_NOW).record
    newer = store.remember('An unindexed anchor.', now=_NOW).record
    context = prepare_memory_context(hits=_hits(store, [(ranked, .8)]))
    assert [item['memory_id'] for item in context['items']] == [ranked.id]
    assert newer.id not in str(context) and 'pending' not in context


def test_presentation_is_read_only_and_records_no_return(store):
    record = store.remember('a read must not renew memory', now=_NOW).record
    before = store.read_identity_snapshot()
    context = prepare_memory_context(hits=_hits(store, [(record, .8)]))
    assert [item['memory_id'] for item in context['items']] == [record.id]
    # The complete canonical identity, including events, proves the read wrote nothing.
    assert store.read_identity_snapshot() == before


@pytest.mark.parametrize('retired', [
    {'limit': 3}, {'include_superseded': True},
    {'workspace_filter': frozenset({'a'})}, {'searcher': object()},
])
def test_presentation_cannot_select_a_second_retrieval_route(store, retired):
    with pytest.raises(TypeError):
        prepare_memory_context(hits=[], **retired)
