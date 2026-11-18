"""Read cues bind reasons to decisions and page the whole retained component."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from daecore.memory.correction import merge_records, revert_correction, supersede_record
from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.correction_state import review_retirement
from daecore.memory.read_facts import MemoryRead
from daecore.memory.records.authorship import MemoryAuthor
from daecore.memory.records.remember import ReadoptionIntent
from tests._helpers.correction_conversion import seed_converted_history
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


def test_a_back_and_forth_has_no_older_history(store):
    x, y = [_save(store, text) for text in ('Use port 3001.', 'Use port 3002.')]
    _replace(store, x, y, 'Move to the new port.')
    _replace(store, y, x, 'Go back.', day=2)
    with store.database.query_snapshot() as reader:
        read = MemoryRead(reader)
        # Each replaced the other, and both steps are already shown.
        assert 'older_history' not in read.facts(reader.observe_record(x.id))['correction']
        assert 'older_history' not in read.facts(reader.observe_record(y.id))['correction']


def test_a_back_and_forth_still_flags_what_lies_behind_it(store):
    w, x, y = [_save(store, text) for text in ('Port one.', 'Port two.', 'Port three.')]
    _replace(store, w, x, 'First decision.')
    _replace(store, x, y, 'Second decision.', day=2)
    _replace(store, y, x, 'Go back.', day=3)
    with store.database.query_snapshot() as reader:
        assert MemoryRead(reader).facts(reader.observe_record(y.id))['correction']['older_history'] is True


def test_a_readopted_memory_has_no_older_history(store):
    a, b = [_save(store, text) for text in ('Port one.', 'Port two.')]
    _replace(store, a, b, 'Replace it.')
    supersede_record(store, b.id, CorrectionRequest(
        reason='Neither applies.', now=NOW + timedelta(days=2), expected_revisions=reviewed_revisions(store, b.id)))
    review = review_retirement(store.database, a.id)
    store.remember(a.content, readopt=ReadoptionIntent(review.token, 'The first one applies again.'))
    with store.database.query_snapshot() as reader:
        read = MemoryRead(reader)
        assert 'older_history' not in read.facts(reader.observe_record(a.id))['correction']
        assert 'older_history' not in read.facts(reader.observe_record(b.id))['correction']


def test_a_fuller_summary_that_shows_the_older_step_drops_the_flag(store):
    older, rule, later = [_save(store, text) for text in ('Older wording.', 'The rule.', 'Later wording.')]
    _replace(store, older, rule, 'Adopt the rule.')
    _replace(store, rule, older, 'Go back.', day=2)
    _replace(store, older, later, 'Move on.', day=3)
    _replace(store, later, rule, 'Return to the rule.', day=4)
    for index in range(3):
        _replace(store, _save(store, f'A side note {index}.'), rule, 'Fold it in.', day=5 + index)
    with store.database.query_snapshot() as reader:
        facts = MemoryRead(reader).facts(reader.observe_record(rule.id))
        # The newest four steps stop short of the older wording; all six reach it.
        assert facts['correction']['older_history'] is True
        assert 'older_history' not in facts['details']['correction']


def _steps(store, read):
    """SQLite's work for one read, in units of 100 virtual machine steps."""
    steps = 0

    def progressed():
        nonlocal steps
        steps += 1
        return 0

    with store.database.query_snapshot() as reader:
        conn = reader._connection()
        conn.set_progress_handler(progressed, 100)
        try:
            read(reader)
        finally:
            conn.set_progress_handler(None, 0)
    return steps


def test_the_older_history_check_ignores_unrelated_memories(store):
    a, b = [_save(store, text) for text in ('The first rule.', 'The rule that replaced it.')]
    _replace(store, a, b, 'A decision.')
    alone = _steps(store, lambda reader: reader.replaced_memories(a.id))
    for index in range(300):
        _save(store, f'An unrelated note {index}.')
    assert _steps(store, lambda reader: reader.replaced_memories(a.id)) <= alone + 2


def test_reading_a_whole_history_ignores_unrelated_corrections(store):
    a, b, c = [_save(store, f'Version {index} of the rule.') for index in range(3)]
    _replace(store, a, b, 'First decision.')
    _replace(store, b, c, 'Second decision.', day=2)

    def read(reader):
        reader.correction_chain(c.id)
        reader.correction_relationships(c.id, limit=33, component=True)

    alone = _steps(store, read)
    for index in range(60):
        _replace(store, _save(store, f'An unrelated old note {index}.'), _save(store, f'An unrelated new note {index}.'),
                 'An unrelated decision.')
    assert _steps(store, read) <= alone + 2


def _long_chain(store, length):
    """A chain saved in one write, oldest first, so a test can afford hundreds of steps."""
    from tests._helpers.evidence_ids import corr_ref
    from tests._helpers.records import make_created_event, make_record, make_superseded_event

    records = [make_record(f'The last of {length} versions.', created_at=NOW, updated_at=NOW)]
    events = [make_created_event(records[0].id, at=NOW)]
    for step in range(length):
        identity, when = corr_ref(f'chain-{length}-{step}'), NOW + timedelta(days=1, minutes=-step)
        records.append(make_record(f'Version {step} of {length}.', created_at=NOW, updated_at=NOW, invalid_at=when,
                                   successor=records[-1], closed_by=identity))
        events += [make_created_event(records[-1].id, at=NOW),
                   make_superseded_event(records[-1].id, winner_id=records[-2].id, at=when, correction_id=identity,
                                         authored=False)]
    seed_converted_history(store, records, events)
    return records[::-1]


def test_reading_a_long_chain_grows_with_its_length_not_its_square(store):
    short, long = _long_chain(store, 100), _long_chain(store, 300)
    with store.database.query_snapshot() as reader:
        assert len(reader.correction_chain(long[0].id)) == 300
    # Three times the versions: the square would take nine times the work.
    work = _steps(store, lambda reader: reader.correction_chain(long[0].id))
    assert work <= _steps(store, lambda reader: reader.correction_chain(short[0].id)) * 4


def test_a_fuller_summary_flags_older_history_among_the_steps_it_adds(store):
    oldest, winner = _save(store, 'The oldest wording.'), _save(store, 'The merged wording.')
    targets = [_save(store, f'Merged view {index}.') for index in range(8)]
    # Merges list their newest participants first, so the first target falls outside the short summary.
    _replace(store, oldest, targets[0], 'An earlier decision.')
    merge_records(store, [record.id for record in targets], CorrectionRequest(
        reason='One shared decision.', now=NOW + timedelta(days=2),
        expected_revisions=reviewed_revisions(store, [record.id for record in targets], winner=winner),
    ), replacement=Replacement(winner))
    with store.database.query_snapshot() as reader:
        facts = MemoryRead(reader).facts(reader.observe_record(winner.id))
        assert 'older_history' not in facts['correction']
        assert facts['details']['correction']['relationships_shown'] == 8
        assert facts['details']['correction']['older_history'] is True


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
        # The direct replacement is a fact about this memory, independent
        # of where its participation falls in the merge's displayed page.
        for target in targets:
            own = read.facts(reader.observe_record(target.id))['correction']
            assert own['replaced_by'] == own['current_id'] == winner.id
        steps = 0

        def tick():
            nonlocal steps
            steps += 1

        conn = reader._connection()
        conn.set_progress_handler(tick, 1)
        try:
            assert read.lineage_members(winner.id) == 42
            first_count = steps
            assert first_count > 0
            assert all(read.lineage_members(target.id) == 42 for target in targets)
            assert steps == first_count  # The component is shared by every item on this page.
        finally:
            conn.set_progress_handler(None, 0)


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
    seed_converted_history(store, [prior, current], [make_created_event(record.id, at=record.created_at)
                                                        for record in (prior, current)])
    with store.database.query_snapshot() as reader:
        read = MemoryRead(reader)
        summary = read.facts(reader.observe_record(current.id))['correction']
        assert summary['events'] == [] and summary['events_total'] == 0
        assert summary['links_without_history'] == [{'id': prior.id, 'replaced_by': current.id}]
        lineage = read.lineage(reader.get_record(current.id))
        assert lineage['complete'] and lineage['relationships_total'] == 1
        assert lineage['links_without_history'] == summary['links_without_history']


def test_a_legacy_missing_winner_does_not_hide_its_surviving_route(store):
    from daecore.memory.correction import new_correction_id
    from daecore.memory.read_facts import replacement_link
    from tests._helpers.records import make_created_event, make_record, make_superseded_event

    current = make_record('The surviving legacy route.', created_at=NOW)
    prior = make_record('The retained legacy predecessor.', successor=current, created_at=NOW, invalid_at=NOW)
    missing = make_record('The unavailable original winner.')
    events = [make_created_event(record.id, at=NOW) for record in (prior, current)]
    events.append(make_superseded_event(prior.id, winner_id=missing.id, at=NOW,
                                       correction_id=new_correction_id(), authored=False))
    seed_converted_history(store, [prior, current], events)
    with store.database.query_snapshot() as reader:
        link = replacement_link(reader.replacement_relationship(prior.id))
        assert link == (prior.id, current.id, {'route': True})
        summary = MemoryRead(reader).summary(reader.get_record(prior.id))
        assert summary['replaced_by'] == summary['current_id'] == current.id


def test_a_chain_of_stored_links_reads_whole_from_either_end(store):
    from tests._helpers.records import make_created_event, make_record

    newest = make_record('Newest legacy wording.')
    middle = make_record('Middle legacy wording.', successor=newest)
    oldest = make_record('Oldest legacy wording.', successor=middle)
    records = [oldest, middle, newest]
    seed_converted_history(store, records, [make_created_event(record.id, at=record.created_at) for record in records])
    with store.database.query_snapshot() as reader:
        assert set(reader.correction_chain(oldest.id)) == {middle.id, newest.id}
        assert set(reader.correction_chain(newest.id)) == {oldest.id, middle.id}


def test_a_link_with_no_correction_still_counts_as_older_history(store):
    from tests._helpers.records import make_created_event, make_record

    middle = make_record('Middle legacy wording.', created_at=NOW, updated_at=NOW)
    oldest = make_record('Oldest legacy wording.', created_at=NOW, updated_at=NOW, successor=middle)
    seed_converted_history(store, [oldest, middle], [make_created_event(record.id, at=record.created_at)
                                                           for record in (oldest, middle)])
    newest = _save(store, 'Newest wording.')
    _replace(store, middle, newest, 'A later decision.')
    with store.database.query_snapshot() as reader:
        assert MemoryRead(reader).facts(reader.observe_record(newest.id))['correction']['older_history'] is True


def test_a_stored_link_its_correction_no_longer_matches_is_still_shown(store):
    a, b = [_save(store, text) for text in ('Port one.', 'Port two.')]
    _replace(store, a, b, 'A decision.')
    retired = store.get(a.id)
    from daecore.time_utils import format_time

    # Simulate a surviving record whose retirement fields were changed behind its decision.
    conn = store.database._connection()
    with conn:
        conn.execute('UPDATE records SET invalid_at=? WHERE id=?',
                     (format_time(retired.invalid_at + timedelta(seconds=1)), retired.id))
    with store.database.query_snapshot() as reader:
        lineage = MemoryRead(reader).lineage(reader.get_record(b.id))
        assert lineage['relationships_total'] == 2
        assert lineage['links_without_history'] == [{'id': a.id, 'replaced_by': b.id}]


def test_one_known_corroborating_origin_survives_an_unknown_first_origin(store):
    first = store.remember('A statement later saved in a known workspace.').record
    store.remember(first.content, author=MemoryAuthor(workspace_id='ws-later'))
    with store.database.query_snapshot() as reader:
        facts = MemoryRead(reader).facts(reader.observe_record(first.id))
        assert facts['workspace_id'] is None
        assert facts['origin_workspace_ids'] == ['ws-later']
