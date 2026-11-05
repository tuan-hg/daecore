"""Read cues bind reasons to decisions and page the whole retained component."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from daecore.memory.correction import merge_records, revert_correction, supersede_record
from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.read_facts import MemoryRead
from daecore.memory.records.authorship import MemoryAuthor
from tests._helpers.memory_revisions import reviewed_revisions

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
NOW = datetime(2026, 10, 23, tzinfo=UTC)


def _save(store, text):
    return store.remember(text, now=NOW).record


def _replace(store, target, winner, reason, *, day=1):
    winner = store.get(winner.id)
    return supersede_record(store, target.id, CorrectionRequest(
        reason=reason, now=NOW + timedelta(days=day),
        expected_revisions=reviewed_revisions(store, target.id, winner=winner),
    ), replacement=Replacement(winner))


def test_current_route_and_each_reason_are_independent(store):
    a, b, c = [_save(store, text) for text in ('Use port 3001.', 'Use port 3002.', 'Use port 3003.')]
    first = _replace(store, a, b, 'First decision.')
    second = _replace(store, b, c, 'Second decision.', day=2)
    with store.database.query_snapshot() as reader:
        read = MemoryRead(reader)
        facts = read.facts(reader.observe_record(a.id))
        assert facts['current'] is False
        assert facts['correction']['replaced_by'] == b.id
        assert facts['correction']['current_id'] == c.id
        assert facts['correction']['events'][0]['correction_id'] == first['correction_id']
        assert facts['correction']['events'][0]['reason'] == 'First decision.'
        lineage = read.lineage(reader.get_record(c.id))
        assert lineage['complete'] and lineage['relationships_total'] == 2
        assert [event['correction_id'] for event in lineage['events']] == [first['correction_id'], second['correction_id']]
        assert [event['reason'] for event in lineage['events']] == ['First decision.', 'Second decision.']


def test_a_summary_says_when_a_chain_goes_further_back(store):
    a, b, c = [_save(store, text) for text in ('Use port 3001.', 'Use port 3002.', 'Use port 3003.')]
    _replace(store, a, b, 'First decision.')
    _replace(store, b, c, 'Second decision.', day=2)
    with store.database.query_snapshot() as reader:
        read = MemoryRead(reader)
        newest = read.facts(reader.observe_record(c.id))['correction']
        # The summary shows the last step and says more lies behind it.
        assert [event['replaces'] for event in newest['events']] == [[b.id]]
        assert newest['older_history'] is True and 'complete' not in newest
        # A is the oldest, and B's summary already shows that step.
        assert 'older_history' not in read.facts(reader.observe_record(b.id))['correction']
        assert 'older_history' not in read.facts(reader.observe_record(a.id))['correction']


def test_an_undone_step_is_not_older_history(store):
    a, b, c = [_save(store, text) for text in ('Port one.', 'Port two.', 'Port three.')]
    undone = _replace(store, a, b, 'A mistaken decision.')
    revert_correction(store, undone['correction_id'], now=NOW + timedelta(days=2))
    _replace(store, b, c, 'The real decision.', day=3)
    with store.database.query_snapshot() as reader:
        assert 'older_history' not in MemoryRead(reader).facts(reader.observe_record(c.id))['correction']


def test_reused_winner_and_deliberate_return_keep_distinct_decisions(store):
    a, b, c = [_save(store, text) for text in ('First wording.', 'Chosen wording.', 'Third wording.')]
    first = _replace(store, a, b, 'Choose B.')
    _replace(store, c, b, 'C agrees with B.', day=2)
    last = _replace(store, b, a, 'Choose A again.', day=3)
    with store.database.query_snapshot() as reader:
        read = MemoryRead(reader)
        facts = read.facts(reader.observe_record(a.id))
        assert facts['current'] is True
        assert facts['correction']['resolution'] == 'current'
        assert facts['correction']['events'][0]['correction_id'] == last['correction_id']
        lineage = read.lineage(reader.get_record(a.id))
        assert lineage['complete'] and lineage['events_total'] == 3
        assert lineage['events'][0]['correction_id'] == first['correction_id']


def test_canceled_detour_does_not_look_like_an_effective_correction(store):
    a, b = [_save(store, text) for text in ('Original wording.', 'Accidentally chosen wording.')]
    operation = _replace(store, a, b, 'Mistaken decision.')
    revert_correction(store, operation['correction_id'], now=NOW + timedelta(days=2))
    with store.database.query_snapshot() as reader:
        read = MemoryRead(reader)
        assert 'correction' not in read.facts(reader.observe_record(a.id))
        assert 'correction' not in read.facts(reader.observe_record(b.id))
        assert read.lineage(reader.get_record(a.id))['relationships_total'] == 0


def test_wide_merge_relationships_are_exact_and_pageable_without_bodies(store):
    winner = _save(store, 'Combined conclusion.')
    targets = [_save(store, f'Prior conclusion {index}.') for index in range(41)]
    merged = merge_records(store, [record.id for record in targets], CorrectionRequest(
        reason='One shared decision.', now=NOW + timedelta(days=1),
        expected_revisions=reviewed_revisions(store, [r.id for r in targets], winner=winner),
    ), replacement=Replacement(winner))
    with store.database.query_snapshot() as reader:
        read = MemoryRead(reader)
        record = reader.get_record(winner.id)
        summary = read.summary(record)
        assert summary['relationships_total'] == 41 and summary['relationships_shown'] < 41
        first = read.lineage(record)
        second = read.lineage(record, after=first['after'])
        assert not first['complete'] and second['complete']
        assert first['events'][0]['correction_id'] == second['events'][0]['correction_id'] == merged['correction_id']
        assert set(first['events'][0]['replaces'] + second['events'][0]['replaces']) == {r.id for r in targets}
        assert 'Prior conclusion' not in str(first) + str(second)


def test_erased_intermediate_keeps_the_surviving_route_separate_from_the_old_decision(store):
    a, b, c = [_save(store, text) for text in ('First retained wording.', 'Removed middle wording.', 'Last retained wording.')]
    first = _replace(store, a, b, 'The first decision.')
    _replace(store, b, c, 'The second decision.', day=2)
    with store._locked():
        store.database.commit_erasure({b.id: b.incarnation_id})
    assert store.get(a.id).superseded_by == c.id
    with store.database.query_snapshot() as reader:
        read = MemoryRead(reader)
        lineage = read.lineage(reader.get_record(c.id))
        assert lineage['relationships_total'] == 1
        event = lineage['events'][0]
        assert event['correction_id'] == first['correction_id']
        assert event['reason'] == 'The first decision.'
        assert event['replacement_unavailable'] is True
        assert event['current_replacements'] == [{'id': a.id, 'replaced_by': c.id}]
        assert b.id not in str(lineage) and b.content not in str(lineage)


def test_legacy_link_survives_without_an_invented_correction_reason(store):
    from tests._helpers.records import make_created_event, make_record

    current = make_record('Current legacy wording.')
    prior = make_record('Old legacy wording.', successor=current)
    store.database.commit_record_events([prior, current], [make_created_event(record.id, at=record.created_at)
                                                        for record in (prior, current)])
    with store.database.query_snapshot() as reader:
        read = MemoryRead(reader)
        summary = read.facts(reader.observe_record(current.id))['correction']
        assert summary['events'] == [] and summary['events_total'] == 0
        assert summary['links_without_history'] == [{'id': prior.id, 'replaced_by': current.id}]
        lineage = read.lineage(reader.get_record(current.id))
        assert lineage['complete'] and lineage['relationships_total'] == 1
        assert lineage['links_without_history'] == summary['links_without_history']


def test_one_known_corroborating_origin_survives_an_unknown_first_origin(store):
    first = store.remember('A statement later saved in a known workspace.').record
    store.remember(first.content, author=MemoryAuthor(workspace_id='ws-later'))
    with store.database.query_snapshot() as reader:
        facts = MemoryRead(reader).facts(reader.observe_record(first.id))
        assert facts['workspace_id'] is None
        assert facts['origin_workspace_ids'] == ['ws-later']
