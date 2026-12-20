"""Real canonical transactions keep each published code name check whole, without edit effects."""
import os
import subprocess
import sys
import time
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from daecore.memory import name_state
from daecore.memory.annotation_writes import annotate_record
from daecore.memory.canonical import access_lock
from daecore.memory.canonical.errors import MemoryStoreLockTimeout
from daecore.memory.correction import revert_correction, supersede_record
from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.correction_state import review_retirement
from daecore.memory.name_state import ABSENCE_SECONDS, NameTarget, assertion_basis, target_key
from daecore.memory.records.remember import ReadoptionIntent
from daecore.memory.store import MemoryStore
from daecore.name_coverage import NameCoverage
from daecore.named_references import NamedReference
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.name_rounds import flags, name_view, publish_round
from tests._helpers.processes import kill_process_tree

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
NOW = datetime(2026, 10, 20, tzinfo=UTC)
START = NOW.timestamp()


def published(store):
    return store.database.name_published_round()


def rows(store, record_ids):
    """The published round's rows for these memories, by name key then project."""
    return store.database.name_round_rows(published(store), record_ids)


def stored_names(store):
    return [row[0] for row in store.database._connection().execute('SELECT value FROM name_targets ORDER BY value')]


def seed_flag(store, record_id, *, at=START):
    publish_round(store, at + 1, True)
    publish_round(store, at + 100, False)
    publish_round(store, at + 101 + ABSENCE_SECONDS, False)
    assert 'old.py' in flags(store, record_id)


def test_repeated_coverage_still_checks_each_row_and_rolls_back_a_bad_batch(store, monkeypatch):
    from dataclasses import replace

    from tests.memory.test_name_coverage import coverage

    record = store.remember('Inspect `first.py` and `second.py`.', now=NOW).record
    assert publish_round(store, START + 1, True).published
    previous, original = published(store), rows(store, (record.id,))
    scope = coverage()
    write = store.database.write_name_batch

    def conflict(round_id, before, removals, assertions):
        names = assertions[0][3]
        assert len(names) == 2
        first, second = (item[1]['workspace'] for item in names)
        assert first.history.coverage_hash == second.history.coverage_hash == scope.digest
        bad = replace(second.history, coverage=coverage('other/'))
        names[1][1]['workspace'] = replace(second, history=bad)
        return write(round_id, before, removals, assertions)

    with monkeypatch.context() as fault:
        fault.setattr(store.database, 'write_name_batch', conflict)
        with pytest.raises(ValueError, match='coverage does not match'):
            publish_round(store, START + 2, True, coverage=scope, coverage_hash=scope.digest)
    assert published(store) == previous and rows(store, (record.id,)) == original
    conn = store.database._connection()
    assert not conn.execute('SELECT 1 FROM name_coverage WHERE coverage_hash=?', (scope.digest,)).fetchone()
    statements = []
    conn.set_trace_callback(statements.append)
    try:
        assert publish_round(store, START + 3, True, coverage=scope, coverage_hash=scope.digest).published
    finally:
        conn.set_trace_callback(None)
    assert sum('INSERT OR IGNORE INTO name_coverage' in sql for sql in statements) == 1
    assert len(rows(store, (record.id,))) == 2


def test_recapturing_every_assertion_skips_copy_turns_but_an_older_version_survives(store, monkeypatch):
    record = store.remember('Use `first.py` and `second.py`.', now=NOW).record
    assert publish_round(store, START + 1, True).published
    original = store.database.name_round_names(published(store), [record.id])
    copy = store.database.copy_name_retained
    calls = []

    def counted(*args):
        calls.append(args[3])
        return copy(*args)

    monkeypatch.setattr(store.database, 'copy_name_retained', counted)
    assert publish_round(store, START + 2, True).published
    assert calls == []
    store.remember(record.content, now=NOW + timedelta(hours=1))
    assert publish_round(store, START + 7200, True).published
    assert calls and calls[0] == 0
    current = store.database.name_round_names(published(store), [record.id])
    assert original.keys() < current.keys()
    assert all(current[key] == value for key, value in original.items())


def test_checks_preserve_record_revisions_events_and_projection_work(store):
    record = store.remember('Use `old.py`.', now=NOW).record
    before = store.observe(record.id)
    events = store.list_events()
    pending = store.database.pending_projection()
    revisions = (store.database.record_revision(), store.database.query_revision())
    seed_flag(store, record.id)
    assert store.observe(record.id) == before
    assert store.list_events() == events and store.database.pending_projection() == pending
    assert (store.database.record_revision(), store.database.query_revision()) == revisions


@pytest.mark.parametrize(('text', 'value', 'kinds'), [
    ('Read ./config.toml and `config.toml`.', 'config.toml', {'filename', 'path'}),
    ('Read ./worker.run and `worker.run`.', 'worker.run', {'filename', 'identifier', 'path'}),
    ('Read ./worker and call `worker`.', 'worker', {'identifier', 'path'}),
    ('Read ./--cache and pass --cache.', '--cache', {'flag', 'path'}),
    ('Read `--config.toml` and pass --config.toml.', '--config.toml', {'filename', 'flag'}),
])
def test_one_spelling_retains_every_extracted_interpretation(store, text, value, kinds):
    record = store.remember(text, now=NOW).record
    captured = store.capture_name_targets()
    target, = [target for target in captured.targets if target.record_id == record.id]
    assert target.reference.value == value and target.reference.kinds == kinds
    publish_round(store, START + 1, True, capture=captured)
    names = store.database.name_round_names(published(store), [record.id])
    assert [stored for stored, _result in names[record.id, target.assertion_id]] == [target]
    publish_round(store, START + 100, False)
    publish_round(store, START + 101 + ABSENCE_SECONDS, False)
    assert flags(store, record.id) == (value,)


@pytest.mark.parametrize('kinds', ('', 'filename,filename', 'path,filename', 'unsupported', 'filename,unsupported'))
def test_stored_name_kinds_reject_empty_duplicate_unsorted_and_unknown_members(store, kinds):
    from daecore.storage.database import DB_ERRORS

    record = store.remember('Use `old.py`.', now=NOW).record
    publish_round(store, START + 1, True)
    with pytest.raises(DB_ERRORS, match='CHECK constraint'):
        with store.database._connection() as conn:
            conn.execute('UPDATE name_targets SET kinds=?', (kinds,))
    (target, _result), = next(iter(store.database.name_round_names(published(store), [record.id]).values()))
    assert target.reference.kinds == {'filename'}


def test_small_name_lookups_skip_unrelated_results_in_the_published_round(store):
    first = store.remember('Use `one.py` and `two.py`.', now=NOW).record
    second = store.remember('See `three.py`.', now=NOW).record
    unrelated = 1000
    store.remember(' '.join(f'`n{i}.py`' for i in range(unrelated)), now=NOW)
    assert publish_round(store, START + 1, True).published
    db = store.database
    round_id = published(store)
    conn = db._connection()
    count, = conn.execute('SELECT count(*) FROM name_results WHERE round_id=?', (round_id,)).fetchone()
    assert count == unrelated + 3
    expected = db.name_round_names(round_id, [first.id]) | db.name_round_names(round_id, [second.id])
    values = [target.reference.value for pairs in expected.values() for target, _ in pairs]
    assert sorted(values) == ['one.py', 'three.py', 'two.py']

    def progress():
        nonlocal steps
        steps += 100
        return 0

    # Even one instruction per unrelated name would exceed the budget.
    page = [second.id, first.id, second.id]
    for ids in (page, [*page, *(f'missing{i}' for i in range(18))]):
        steps = 0
        conn.set_progress_handler(progress, 100)
        try:
            found = db.name_round_names(round_id, ids)
        finally:
            conn.set_progress_handler(None, 0)
        assert list(found.items()) == sorted(expected.items())
        assert steps < unrelated

    # Exercise a broad read and its final small batch, with a duplicate across batches.
    ids = [first.id, *(f'missing{i}' for i in range(399)), second.id, first.id]
    assert db.name_round_names(round_id, ids) == expected


def test_notes_keep_the_flag_and_a_fresh_save_gets_a_new_assertion(store):
    record = store.remember('Use `old.py`.', now=NOW).record
    seed_flag(store, record.id)
    annotate_record(store, record.id, content='Additional context.', now=NOW + timedelta(days=1, seconds=200),
                    expected_revisions=reviewed_revisions(store, record.id))
    assert flags(store, record.id) == ('old.py',)
    store.remember(record.content, now=NOW + timedelta(days=1, seconds=300))
    assert not flags(store, record.id)


def test_lifecycle_initialization_keeps_the_original_name_assertion(store):
    from daecore.memory.records.contracts import MemoryEventType
    from daecore.memory.records.schema import MemoryEvent
    from tests._helpers.memory_state import append_historical_events

    record = store.remember('Use `old.py`.', now=NOW).record
    original = assertion_basis(record, store.subject_events_for_record(record.id),
                               store.database.undone_effects_for_record(record.id))
    event = MemoryEvent(record_id=record.id, event_type=MemoryEventType.REAFFIRMED,
                        created_at=NOW + timedelta(days=2),
                        reason='memory-core.v6: active at lifecycle cutover',
                        metadata={'migration_id': 'memory-core.v6'})
    append_historical_events(store, [event])
    assert assertion_basis(store.get(record.id), store.subject_events_for_record(record.id),
                           store.database.undone_effects_for_record(record.id)) == original
    seed_flag(store, record.id)
    assert event in store.subject_events_for_record(record.id)
    store.remember(record.content, now=NOW + timedelta(days=3))
    assert not flags(store, record.id)


def test_an_authored_save_with_migration_attribution_is_still_an_assertion(store):
    from daecore.memory.records.contracts import MemoryEventType
    from daecore.memory.records.schema import MemoryEvent
    from tests._helpers.memory_state import append_historical_events

    record = store.remember('Use `old.py`.', now=NOW).record
    seed_flag(store, record.id)
    at = NOW + timedelta(days=2)
    append_historical_events(store, [MemoryEvent(
        record_id=record.id, event_type=MemoryEventType.REAFFIRMED, created_at=at,
        reason='The author confirms this still applies.', metadata={'migration_id': 'memory-core.v6'},
    )])
    assert assertion_basis(store.get(record.id), store.subject_events_for_record(record.id),
                           store.database.undone_effects_for_record(record.id)).asserted_at == at.timestamp()
    assert not flags(store, record.id)


def test_a_memory_saved_again_after_the_capture_is_dropped_from_that_round(store):
    """A round never starts history under a text that changed since it captured it: it counts the memory as
    changed, writes nothing for it, and the next round checks the new text."""
    record = store.remember('Use `old.py`.', now=NOW).record
    capture = store.capture_name_targets()
    store.remember(record.content, now=NOW + timedelta(seconds=50))
    report = publish_round(store, START + 10, True, capture=capture)
    assert report.published and report.counts['workspace'] == {'eligible': 1, 'changed': 1}
    assert rows(store, (record.id,)) == {}


def test_a_round_built_on_a_replaced_result_does_not_publish(store):
    record = store.remember('Use `old.py`.', now=NOW).record
    seed_flag(store, record.id)
    stale = store.capture_name_targets()
    newer = publish_round(store, START + ABSENCE_SECONDS + 300, True)
    report = publish_round(store, START + ABSENCE_SECONDS + 290, False, capture=stale)
    assert not report.published and not (report.missing or report.unexpected)
    assert newer.published and not flags(store, record.id)


def test_correction_clears_visible_flags_and_undo_waits_for_a_fresh_check(store):
    record = store.remember('Use `old.py`.', now=NOW).record
    seed_flag(store, record.id)
    at = NOW + timedelta(days=1, seconds=200)
    correction = supersede_record(store, record.id, CorrectionRequest(
        reason='Retire the old path.', now=at, expected_revisions=reviewed_revisions(store, record.id),
    ))
    assert not flags(store, record.id)
    revert_correction(store, correction['correction_id'], now=at + timedelta(seconds=10))
    assert not flags(store, record.id)
    publish_round(store, at.timestamp() + 20, False)
    assert flags(store, record.id) == ('old.py',)


def test_explicit_readoption_starts_new_presence_history(store):
    record = store.remember('Use `old.py`.', now=NOW).record
    seed_flag(store, record.id)
    at = NOW + timedelta(days=1, seconds=200)
    supersede_record(store, record.id, CorrectionRequest(
        reason='Retire this advice.', now=at, expected_revisions=reviewed_revisions(store, record.id),
    ))
    review = review_retirement(store.database, record.id)
    store.remember(record.content, readopt=ReadoptionIntent(review.token, 'The advice applies again.'),
                   now=at + timedelta(seconds=10))
    publish_round(store, at.timestamp() + 2 * ABSENCE_SECONDS, False)
    assert not flags(store, record.id)
    seed_flag(store, record.id, at=at.timestamp() + 3 * ABSENCE_SECONDS)


@pytest.mark.parametrize('checked_between', (False, True), ids=('no-check-between', 'a-check-between'))
def test_undo_a_reused_winner_restores_its_flag_and_its_date_after_a_fresh_check(store, checked_between):
    """The earlier text comes back with its disappearance and date, through any check published while it was
    replaced; a check that could not check the project in the meantime is no evidence for it."""
    winner = store.remember('Use `old.py`.', now=NOW).record
    loser = store.remember('The previous advice.', now=NOW).record
    seed_flag(store, winner.id)
    [before] = name_view(store).missing(store.get(winner.id))
    at = NOW + timedelta(days=1, seconds=200)
    result = supersede_record(store, loser.id, CorrectionRequest(
        reason='Use the existing advice.', now=at,
        expected_revisions=reviewed_revisions(store, loser.id, winner=winner),
    ), replacement=Replacement(winner))
    assert not flags(store, winner.id)
    if checked_between:
        assert publish_round(store, at.timestamp() + 5, False).published
    revert_correction(store, result['correction_id'], now=at + timedelta(seconds=10))
    assert not flags(store, winner.id)
    assert publish_round(store, at.timestamp() + 15, False, unchecked={'workspace': 'scan_incomplete'}).published
    assert not flags(store, winner.id)
    publish_round(store, at.timestamp() + 20, False)
    [after] = name_view(store).missing(store.get(winner.id))
    assert (after.name, after.since, after.disappearance) == ('old.py', before.since, before.disappearance)


def test_an_undone_flag_waits_while_a_newly_enabled_project_awaits_its_first_check(store):
    """After an undo, a round that confirms the loss in one project but cannot check a newly enabled one keeps
    the earlier result, gathered before the undo: the restored text waits for a check that gathers all of its
    evidence, then gets its flag back with its date."""
    record = store.remember('Use `old.py`.', now=NOW).record
    seed_flag(store, record.id)
    [before] = name_view(store).missing(store.get(record.id))
    at = NOW + timedelta(days=1, seconds=200)
    correction = supersede_record(store, record.id, CorrectionRequest(
        reason='Retire the old path.', now=at, expected_revisions=reviewed_revisions(store, record.id),
    ))
    revert_correction(store, correction['correction_id'], now=at + timedelta(seconds=10))
    both = ('workspace', 'other')
    assert publish_round(store, at.timestamp() + 20, False, workspaces=both,
                         unchecked={'other': 'scan_incomplete'}).published
    assert not flags(store, record.id)
    assert name_view(store).assess(store.get(record.id), exhaustive=True).awaiting_check == 1
    publish_round(store, at.timestamp() + 30, False, workspaces=both)
    [after] = name_view(store).missing(store.get(record.id))
    assert (after.name, after.since, after.disappearance) == ('old.py', before.since, before.disappearance)


def test_inspect_lists_watched_files_only_from_a_check_of_the_current_text(store):
    """Inspect's watched files come from the published check's capture of the memory's current text: an undo
    that restores a text the check never captured lists none until a check captures it."""
    from daecore.memory.evidence_inspection import inspect_evidence

    winner = store.remember('Read `server/config.py`.', now=NOW).record
    loser = store.remember('The previous advice.', now=NOW).record
    publish_round(store, START + 1, True)
    assert inspect_evidence(winner.id, store=store)['watched_files'] == ['server/config.py']
    at = NOW + timedelta(minutes=1)
    correction = supersede_record(store, loser.id, CorrectionRequest(
        reason='Use the existing advice.', now=at,
        expected_revisions=reviewed_revisions(store, loser.id, winner=winner),
    ), replacement=Replacement(winner))
    # The reused winner's new text is captured; its earlier one keeps its names for an undo.
    publish_round(store, at.timestamp() + 5, True)
    revert_correction(store, correction['correction_id'], now=at + timedelta(seconds=10))
    assert inspect_evidence(winner.id, store=store)['watched_files'] == []
    # A check that captures the restored text but cannot check the project keeps its earlier result.
    publish_round(store, at.timestamp() + 15, True, unchecked={'workspace': 'scan_incomplete'})
    assert inspect_evidence(winner.id, store=store)['watched_files'] == []
    publish_round(store, at.timestamp() + 20, True)
    assert inspect_evidence(winner.id, store=store)['watched_files'] == ['server/config.py']


def test_inspect_lists_only_projects_with_a_missing_interval(store):
    """A project that saw a name go only while another still held it has no missing interval of its own: when it
    comes back unchecked under the flag, inspect lists the project that confirmed the loss and no other."""
    record = store.remember('Use `old.py`.', now=NOW).record
    both = ('workspace', 'other')
    publish_round(store, START + 1, True, workspaces=both)
    publish_round(store, START + 100, lambda _target, workspace: workspace == 'workspace', workspaces=both)
    publish_round(store, START + 200, False)
    publish_round(store, START + 201 + ABSENCE_SECONDS, False)
    publish_round(store, START + 300 + ABSENCE_SECONDS, False, workspaces=both, unchecked={'other': 'scan_incomplete'})
    assert flags(store, record.id) == ('old.py',)
    [name] = name_view(store, workspaces=both).details(store.get(record.id))['items']
    assert [workspace['workspace'] for workspace in name['workspaces']] == ['workspace']


def test_the_latest_release_is_the_one_written_last_whatever_its_time(store):
    from daecore.memory.records.contracts import MemoryEventType

    record = store.remember('Use `old.py`.', now=NOW).record
    at = NOW + timedelta(hours=1)
    for _ in range(2):
        correction = supersede_record(store, record.id, CorrectionRequest(
            reason='Retire the advice.', now=at, expected_revisions=reviewed_revisions(store, record.id)))
        revert_correction(store, correction['correction_id'], now=at)
    events = store.database.subject_events_for_record(record.id)
    reverts = [event.event_id for event in events if event.event_type is MemoryEventType.CORRECTION_REVERTED]
    basis = assertion_basis(store.get(record.id), events, store.database.undone_effects_for_record(record.id))
    assert len(reverts) == 2 and basis.release == reverts[-1]


def _erased_everywhere(store, record_id):
    connection = store.database._connection()
    for table in ('name_targets', 'name_reviews', 'name_round_assertions', 'name_round_dropped'):
        assert connection.execute(f'SELECT COUNT(*) FROM {table} WHERE record_id=?', (record_id,)).fetchone()[0] == 0


def test_erasure_deletes_every_round_of_a_memory_and_prevents_an_inflight_recreation(store):
    record = store.remember('Use `old.py`.', now=NOW).record
    seed_flag(store, record.id)
    capture = store.capture_name_targets()
    store.database.commit_erasure({record.id: record.incarnation_id})
    _erased_everywhere(store, record.id)
    assert rows(store, (record.id,)) == {}
    assert not publish_round(store, START + 2 * ABSENCE_SECONDS, True, capture=capture).published
    _erased_everywhere(store, record.id)
    new = store.remember(record.content, now=NOW + timedelta(days=3)).record
    assert new.incarnation_id != record.incarnation_id and not flags(store, new.id)


def _one_name_per_batch(monkeypatch):
    monkeypatch.setattr(name_state, 'ROUND_BATCH_ROWS', 1)
    monkeypatch.setattr(name_state, 'ROUND_BATCH_PAUSE_SECONDS', 0)


def _targets(*values, record='a'):
    return tuple(NameTarget(record, 'instance', 'assertion', 0.0, 'digest',
                            NamedReference(value, frozenset({'path'}))) for value in values)


def _batches(targets, cost=1):
    return list(name_state.round_batches((target.record_id, cost, target) for target in targets))


def test_batches_split_a_long_record_by_the_rows_it_writes(monkeypatch):
    monkeypatch.setattr(name_state, 'ROUND_BATCH_ROWS', 4)
    targets = _targets(*'pqrst')
    batches = _batches(targets, cost=2)
    assert [len(batch) for batch in batches] == [2, 2, 1]
    assert [target for batch in batches for target in batch] == list(targets)


def test_a_record_that_fits_a_batch_stays_whole(monkeypatch):
    monkeypatch.setattr(name_state, 'ROUND_BATCH_ROWS', 4)
    monkeypatch.setattr(name_state, 'ROUND_RECORD_ROWS', 0)
    targets = (*_targets(*'pqr', record='a'), *_targets(*'stu', record='b'))
    assert [len(batch) for batch in _batches(targets)] == [3, 3]


def test_each_record_costs_its_batch_the_reread_that_confirms_it():
    targets = [target for number in range(1000) for target in _targets('name.py', record=f'r{number}')]
    per_record = 1 + name_state.ROUND_RECORD_ROWS
    batches = _batches(targets)
    assert {len(batch) for batch in batches[:-1]} == {name_state.ROUND_BATCH_ROWS // per_record}


def test_every_name_counts_toward_its_batch(monkeypatch):
    monkeypatch.setattr(name_state, 'ROUND_BATCH_ROWS', 2)
    assert [len(batch) for batch in _batches(_targets(*'pqrst'))] == [2, 2, 1]


def test_the_real_limits_split_a_large_round_and_let_a_waiting_writer_in():
    targets = _targets(*(f'name{number}.py' for number in range(2500)))
    assert [len(batch) for batch in _batches(targets)] == [1024, 1024, 452]
    # A pause shorter than the writer's poll hands the store straight back to the job.
    assert name_state.ROUND_BATCH_PAUSE_SECONDS > access_lock._RETRY_INTERVAL_SECONDS


def test_a_long_assertion_can_start_writing_before_all_its_names_are_decided(monkeypatch):
    monkeypatch.setattr(name_state, 'ROUND_BATCH_ROWS', 4)
    requested = []

    def decisions():
        for i in range(50):
            requested.append(i)
            yield 'record', 1, i

    batches = name_state.round_batches(decisions())
    assert next(batches) == [0, 1, 2, 3]
    assert len(requested) < 50
    assert [i for batch in batches for i in batch] == list(range(4, 50))


def test_a_record_split_across_batches_publishes_whole(store, monkeypatch):
    _one_name_per_batch(monkeypatch)
    record = store.remember('Use `first.py`, `second.py` and `third.py`.', now=NOW).record
    publish_round(store, START + 1, True)
    assert publish_round(store, START + 2, True).published
    found = rows(store, (record.id,))
    assert len(found) == 3
    assert {row.history.scan_id for named in found.values() for row in named.values()} == {f'scan-workspace-{START + 2}'}


def test_predecessor_reads_and_staged_checks_page_even_one_assertion(store, monkeypatch):
    from daecore.memory.canonical.database import CanonicalDatabase

    record = store.remember('Check ' + ', '.join(f'`part_{i}.py`' for i in range(9)) + '.', now=NOW).record
    coverage = NameCoverage('root', 'recipe', True, (), (), (), ())
    assert publish_round(store, START + 1, True, coverage=coverage, coverage_hash=coverage.digest).published
    expected = {target_key(t) for t in store.capture_name_targets().targets}
    assert len(expected) == 9
    monkeypatch.setattr(name_state, 'ROUND_READ_NAMES', 2)
    reads, checks, scopes = [], [], []
    read, check = CanonicalDatabase.name_round_evidence, CanonicalDatabase.check_staged_names

    def read_page(reader, before, page, descriptions):
        assert len(page) <= 2
        reads.extend(map(target_key, page))
        prior, results = read(reader, before, page, descriptions)
        scopes.extend(row.history.coverage for named in prior.values() for row in named.values())
        return prior, results

    def check_page(reader, before, current, page, *args):
        assert len(page) <= 2
        checks.extend(map(target_key, page))
        return check(reader, before, current, page, *args)

    monkeypatch.setattr(CanonicalDatabase, 'name_round_evidence', read_page)
    monkeypatch.setattr(CanonicalDatabase, 'check_staged_names', check_page)
    assert publish_round(store, START + 2, False).published
    assert len(reads) == len(checks) == len(expected)
    assert set(reads) == set(checks) == set(rows(store, [record.id])) == expected
    assert len(scopes) == 9 and scopes[0] == coverage and all(s is scopes[0] for s in scopes)


def test_a_later_assertion_keeps_the_rows_of_the_earlier_one(store):
    record = store.remember('Use `old.py`.', now=NOW).record
    publish_round(store, START + 1, True)
    earlier = set(rows(store, (record.id,)))
    store.remember(record.content, now=NOW + timedelta(seconds=300))
    publish_round(store, START + 400, True)
    later = rows(store, (record.id,))
    assert earlier < set(later)
    assert {row.outcome for key in earlier for row in later[key].values()} == {'retained'}


def test_a_round_writes_without_extracting_names_again(store, monkeypatch):
    record = store.remember('Use `old.py`.', now=NOW).record
    capture = store.capture_name_targets()

    def refuse(_text):
        raise AssertionError('extraction ran while the round was writing')

    monkeypatch.setattr(name_state, 'extract_names', refuse)
    assert publish_round(store, START + 1, True, capture=capture).published
    assert rows(store, (record.id,))


def test_a_round_accounts_for_names_whose_memory_moved_on_while_it_ran(store, monkeypatch):
    """A round counts each name it set out to check by what it did with it, a memory saved again while it ran
    included; a name the rules no longer find is no longer among them."""
    from daecore.named_references import extract_names

    store.remember('Use `kept.py`.', now=NOW)
    store.remember('Use `dropped.py`.', now=NOW)
    publish_round(store, START + 1, True)
    monkeypatch.setattr(name_state, 'extract_names',
                        lambda text: tuple(item for item in extract_names(text) if item.value != 'dropped.py'))
    saved = store.remember('Use `saved.py`.', now=NOW + timedelta(seconds=10)).record
    capture = store.capture_name_targets()
    store.remember(saved.content, now=NOW + timedelta(seconds=300))
    report = publish_round(store, START + 400, True, capture=capture)
    assert report.published and (report.missing, report.unexpected) == (0, 0)
    assert report.counts == {'workspace': {'eligible': 2, 'concluded': 1, 'changed': 1}}


def test_a_name_the_rules_no_longer_find_leaves_with_its_history(store, monkeypatch):
    record = store.remember('Use `old.py`.', now=NOW).record
    publish_round(store, START + 1, True)
    monkeypatch.setattr(name_state, 'extract_names', lambda _text: ())
    assert publish_round(store, START + 2, True).published
    assert rows(store, (record.id,)) == {}
    assert stored_names(store) == []


def test_a_write_passes_between_the_batches_of_a_round(store, monkeypatch):
    _one_name_per_batch(monkeypatch)
    for number in range(3):
        store.remember(f'Use `old{number}.py`.', now=NOW)
    capture = store.capture_name_targets()
    saved = []

    def between():
        saved.append(store.remember(f'Saved during the round, {len(saved)}.', now=NOW).record)
        return False

    assert publish_round(store, START + 1, True, capture=capture, cancelled=between).published
    assert len(saved) >= 3


def test_erasure_between_batches_stops_the_round_and_leaves_nothing_of_that_memory(store, monkeypatch):
    _one_name_per_batch(monkeypatch)
    records = [store.remember(f'Use `{name}.py`.', now=NOW).record for name in ('first', 'second')]
    publish_round(store, START + 1, True)
    capture = store.capture_name_targets()
    before = published(store)
    writes = []
    write = store.database.write_name_batch

    def erase_after_the_first(*args, **kwargs):
        result = write(*args, **kwargs)
        if not writes:
            store.database.commit_erasure({records[1].id: records[1].incarnation_id})
        writes.append(result)
        return result

    monkeypatch.setattr(store.database, 'write_name_batch', erase_after_the_first)
    assert not publish_round(store, START + 2, False, capture=capture).published
    assert published(store) == before
    _erased_everywhere(store, records[1].id)


def test_an_acknowledgment_between_batches_lets_the_round_publish(store, monkeypatch):
    """An acknowledgment changes the review queue, never a round's names: a round staging across it publishes,
    and the acknowledged disappearance, which the round did not change, stays acknowledged."""
    from daecore.memory.name_state import NameReview, current_targets

    _one_name_per_batch(monkeypatch)
    record = store.remember('Use `old.py` and `other.py`.', now=NOW).record
    seed_flag(store, record.id)
    capture = store.capture_name_targets()
    write = store.database.write_name_batch
    reviewed = []

    def acknowledge_after_the_first(*args, **kwargs):
        result = write(*args, **kwargs)
        if not reviewed:
            reviewed.append(True)
            current = store.get(record.id)
            basis = assertion_basis(current, store.database.subject_events_for_record(record.id),
                                    store.database.undone_effects_for_record(record.id))
            [target] = [target for target in current_targets(current, basis) if target.reference.value == 'old.py']
            [name] = [name for name in name_view(store).missing(current) if name.name == 'old.py']
            store.database.change_name_reviews(
                record.id, memory_revision=store.observe(record.id).memory_revision, assertion_id=basis.identity,
                seen={target.key: name.disappearance},
                entries={target.key: NameReview(name.disappearance, 'A dated report.', START, None, None)})
        return result

    monkeypatch.setattr(store.database, 'write_name_batch', acknowledge_after_the_first)
    assert publish_round(store, START + 200 + ABSENCE_SECONDS, False, capture=capture).published
    assert reviewed and flags(store, record.id) == ('other.py',)


def test_a_memory_saved_again_between_its_batches_is_dropped_whole(store, monkeypatch):
    """An assertion split across batches whose memory is saved again in between leaves nothing staged: the round
    counts its names once, as changed, and the next round decides the new text."""
    _one_name_per_batch(monkeypatch)
    record = store.remember('Use `first.py` and `second.py`.', now=NOW).record
    capture = store.capture_name_targets()
    write = store.database.write_name_batch
    saved = []

    def save_again_after_the_first(*args, **kwargs):
        result = write(*args, **kwargs)
        if not saved:
            saved.append(store.remember(record.content, now=NOW + timedelta(hours=1)).disposition.value)
        return result

    monkeypatch.setattr(store.database, 'write_name_batch', save_again_after_the_first)
    report = publish_round(store, START + 7200, True, capture=capture)
    assert saved == ['reaffirmed'] and report.published, report
    assert report.counts == {'workspace': {'eligible': 2, 'changed': 2}}
    assert rows(store, (record.id,)) == {}


@pytest.mark.parametrize('defect', ['built', 'name', 'header'])
def test_the_seal_counts_from_the_capture_not_from_what_the_round_built(store, monkeypatch, defect):
    """A defect that leaves a captured name, or the record of its captured text, out of what the round built or
    wrote is caught at the seal, which counts from the capture; without that record readers would show the
    round's results for text it never held."""
    from dataclasses import replace

    class Hiding(tuple):
        """The capture's names, hiding the first while the round builds from them."""
        hidden = True

        def __iter__(self):
            return iter(tuple(super().__iter__())[self.hidden:])

    store.remember('Use `first.py` and `second.py`.', now=NOW)
    capture = store.capture_name_targets()
    assert len(capture.targets) == 2
    if defect == 'built':
        capture = replace(capture, targets=Hiding(capture.targets))
    write = store.database.write_name_batch
    calls = []

    def left_out(round_id, before, removals, assertions):
        calls.append(1)
        if defect == 'built':
            Hiding.hidden = False  # built: the seal sees every captured name
        elif len(calls) == 1:
            record_id, assertion_id, first, names = assertions[0]
            assertions = [(record_id, assertion_id, first, names[1:]) if defect == 'name'
                          else (record_id, assertion_id, False, names), *assertions[1:]]
        return write(round_id, before, removals, assertions)

    monkeypatch.setattr(store.database, 'write_name_batch', left_out)
    report = publish_round(store, START + 1, True, capture=capture)
    assert calls and not report.published and report.missing and published(store) is None


@pytest.mark.parametrize('plant, expected', [('missing', (1, 0)), ('unexpected', (0, 1)),
                                             ('swapped', (1, 1)), ('wrong name', (2, 2))])
def test_a_round_whose_staged_results_do_not_match_its_names_publishes_nothing(store, monkeypatch, plant, expected):
    """The seal reads back what the round staged and compares it with the names it set out to check, in both
    directions: a planted gap or extra identity refuses the publication, and readers keep the previous result."""
    from dataclasses import replace

    record = store.remember('Use `old.py` and `other.py`.', now=NOW).record
    seed_flag(store, record.id)
    before = published(store)
    monkeypatch.setattr(name_state, 'ROUND_READ_NAMES', 1)
    write = store.database.write_name_batch

    def planted(round_id, predecessor, removals, entries):
        for _record, _assertion, _first, names in entries:
            for index, (target, rows, result) in enumerate(names):
                if target.reference.value == 'old.py':
                    row = rows['workspace']
                    if plant == 'wrong name':
                        names[index] = (replace(target, reference=NamedReference('unlisted.py', target.reference.kinds)),
                                        rows, result)
                    if plant in ('missing', 'swapped'):
                        del rows['workspace']
                    if plant in ('unexpected', 'swapped'):
                        rows['extra'] = replace(row, history=replace(row.history, workspace_id='extra'))
        return write(round_id, predecessor, removals, entries)

    monkeypatch.setattr(store.database, 'write_name_batch', planted)
    report = publish_round(store, START + 200 + ABSENCE_SECONDS, True)
    assert not report.published
    assert (report.missing, report.unexpected) == expected
    assert published(store) == before and set(flags(store, record.id)) == {'old.py', 'other.py'}


def test_rewriting_a_body_that_held_no_names_lets_the_round_publish(store, monkeypatch):
    """An imported memory holds no names, so an import refresh that rewrites its text while a round runs removes
    nothing the round may have staged, and the round publishes."""
    from dataclasses import replace

    from daecore.memory.records.contracts import correction_revision_identity
    from daecore.memory.records.coordinates import Origin
    from tests._helpers.memory_state import set_exact_record_state
    from tests._helpers.records import make_record

    _one_name_per_batch(monkeypatch)
    for name in ('first', 'second'):
        store.remember(f'Use `{name}.py`.', now=NOW)
    imported = make_record('Use `imported.py`.', origin=Origin.IMPORTED, origin_subtype='codex',
                           metadata={'_daecore_source_id': 'src_' + '1' * 32})
    set_exact_record_state(store, [imported])
    publish_round(store, START + 1, True)
    capture = store.capture_name_targets()
    write = store.database.write_name_batch
    rewritten = []

    def refresh_the_import_after_the_first(*args, **kwargs):
        result = write(*args, **kwargs)
        if not rewritten:
            rewritten.append(True)
            refreshed = 'Use `refreshed.py`.'
            set_exact_record_state(store, [replace(imported, content=refreshed, correction_revision_identity=(
                correction_revision_identity(imported.id, refreshed)))])
        return result

    monkeypatch.setattr(store.database, 'write_name_batch', refresh_the_import_after_the_first)
    assert publish_round(store, START + 2, True, capture=capture).published
    assert rewritten and store.get(imported.id).content == 'Use `refreshed.py`.'


def test_an_erasure_after_the_last_batch_is_a_retry_not_a_miscount(store, monkeypatch):
    records = [store.remember(f'Use `{name}.py`.', now=NOW).record for name in ('first', 'second')]
    copy = store.database.copy_name_retained

    def erase_once_copied(*args, **kwargs):
        after = copy(*args, **kwargs)
        if after is None:
            store.database.commit_erasure({records[0].id: records[0].incarnation_id})
        return after

    monkeypatch.setattr(store.database, 'copy_name_retained', erase_once_copied)
    report = publish_round(store, START + 1, True)
    assert (report.published, report.missing, report.unexpected) == (False, 0, 0)


def test_cleanup_that_cannot_get_the_store_after_publishing_still_reports_the_round_published(store, monkeypatch):
    store.remember('Use `first.py`.', now=NOW)
    retire = store._retire_name_rounds
    calls = []

    def busy_after_publishing(cancelled):
        calls.append(cancelled)
        if len(calls) == 2:
            raise MemoryStoreLockTimeout('the store is busy')
        return retire(cancelled)

    monkeypatch.setattr(store, '_retire_name_rounds', busy_after_publishing)
    report = publish_round(store, START + 1, True)
    assert len(calls) == 2 and report.published and published(store) is not None


def test_cleanup_between_alias_pieces_cannot_take_a_map_still_being_written(store, monkeypatch):
    monkeypatch.setattr(name_state, 'ROUND_BATCH_ROWS', 2)
    monkeypatch.setattr(name_state, 'ROUND_BATCH_PAUSE_SECONDS', 0)
    store.remember('Read `src/a.py`.', now=NOW)
    listed = tuple((f'link/{index}.py', f'/workspace/src/{index}.py') for index in range(5))
    write = store.database.write_name_alias_pairs

    def clean_up_between_pieces(*args, **kwargs):
        result = write(*args, **kwargs)
        while store.database.retire_name_rounds(1000):
            pass
        return result

    monkeypatch.setattr(store.database, 'write_name_alias_pairs', clean_up_between_pieces)
    assert publish_round(store, START + 1, True, aliases={'workspace': listed}).published
    project = store.database.name_round_projects(published(store))['workspace']
    assert [tuple(pair) for pair in store.database.name_alias_pairs(project.alias_map)] == sorted(listed)


@pytest.mark.parametrize('defect', ['piece left out', 'piece altered', 'project left out',
                                    'project given another map'])
def test_a_round_whose_file_listing_was_not_written_as_built_publishes_nothing(store, monkeypatch, defect):
    """The seal reads back each project's row and checks every listing it names is whole: a listing piece or a
    project row the round left out, or a project tied to the wrong listing, refuses the publication."""
    monkeypatch.setattr(name_state, 'ROUND_BATCH_ROWS', 2)
    monkeypatch.setattr(name_state, 'ROUND_BATCH_PAUSE_SECONDS', 0)
    store.remember('Read `src/a.py`.', now=NOW)
    listed = tuple((f'link/{index}.py', f'/workspace/src/{index}.py') for index in range(5))
    pieces, projects = store.database.write_name_alias_pairs, store.database.write_name_projects
    written = []

    def last_piece_left_out(round_id, before, removals, alias_map, pairs):
        written.append(pairs)
        if len(written) == 3 and defect == 'piece left out':
            return True
        if len(written) == 2 and defect == 'piece altered':
            # As many files, one of them pointing at another file.
            (logical, _physical), *rest = pairs
            pairs = ((logical, '/workspace/src/elsewhere.py'), *rest)
        return pieces(round_id, before, removals, alias_map, pairs)

    def projects_changed(round_id, before, removals, stored):
        if defect == 'project left out':
            stored = stored[:-1]
        else:
            stored = [(*row[:-2], '0' * 64, row[-1]) for row in stored]  # a listing no check made
        return projects(round_id, before, removals, stored)

    if defect.startswith('piece'):
        monkeypatch.setattr(store.database, 'write_name_alias_pairs', last_piece_left_out)
    else:
        monkeypatch.setattr(store.database, 'write_name_projects', projects_changed)
    report = publish_round(store, START + 1, True, workspaces=('workspace', 'other'),
                           aliases={'workspace': listed})
    assert not report.published and published(store) is None
    # Each project row counts once each way; both rows were given another listing.
    assert (report.missing, report.unexpected) == {
        'piece left out': (1, 0), 'piece altered': (1, 0), 'project left out': (1, 0),
        'project given another map': (2, 2)}[defect]


def test_a_name_no_project_could_hold_keeps_its_result_for_an_undo(store):
    """A name set aside as outside every project has a result and no project rows; a later round keeps that
    result for the earlier text an undo can restore, as it keeps any other name's."""
    record = store.remember('Edit `~/.config/tool.toml`.', now=NOW).record

    def round_at(at):
        capture = store.capture_name_targets()
        aside = frozenset(target_key(target) for target in capture.targets)
        assert aside
        return publish_round(store, at, False, capture=capture, set_aside=aside)

    assert round_at(START + 1).published
    earlier = store.database.name_round_names(published(store), [record.id])
    assert not rows(store, (record.id,))
    store.remember(record.content, now=NOW + timedelta(hours=1))
    assert round_at(START + 7200).published
    assert set(earlier) < set(store.database.name_round_names(published(store), [record.id]))


@pytest.mark.parametrize('plant', ['result left out', 'row added'])
def test_a_round_keeps_exactly_the_predecessors_evidence_for_text_it_did_not_capture(store, monkeypatch, plant):
    """The seal compares, both ways, the rows and results a round keeps for earlier text with the predecessor's: a
    lost result or an extra row refuses the publication."""
    record = store.remember('Use `old.py`.', now=NOW).record
    publish_round(store, START + 1, True)
    store.remember(record.content, now=NOW + timedelta(hours=1))
    copy = store.database.copy_name_retained

    def tampered(round_id, before, removals, after, limit):
        found = copy(round_id, before, removals, after, limit)
        if found is None:  # the copy is finished
            with store.database._connection() as conn:
                if plant == 'result left out':
                    conn.execute('DELETE FROM name_results WHERE round_id=? AND target_id IN '
                                 '(SELECT target_id FROM name_results WHERE round_id=?)', (round_id, before))
                else:
                    cursor = conn.execute("SELECT * FROM name_rows WHERE round_id=? AND outcome='retained' LIMIT 1",
                                          (round_id,))
                    columns = [column[0] for column in cursor.description]
                    values = dict(zip(columns, cursor.fetchone(), strict=True), workspace_id='ghost')
                    conn.execute(f"INSERT INTO name_rows({','.join(columns)}) VALUES({','.join('?' for _ in columns)})",
                                 tuple(values[column] for column in columns))
        return found

    monkeypatch.setattr(store.database, 'copy_name_retained', tampered)
    report = publish_round(store, START + 7200, True)
    assert not report.published
    assert (report.missing, report.unexpected) == ((1, 0) if plant == 'result left out' else (0, 1))


@pytest.mark.parametrize('defect', ['missing', 'altered'])
def test_a_round_keeps_the_rows_of_a_project_it_could_not_check(store, monkeypatch, defect):
    """A project the round could not check keeps its rows exactly as the capture read them: a round that loses one
    publishes nothing."""
    from dataclasses import replace

    store.remember('Use `old.py`.', now=NOW)
    both = ('workspace', 'other')
    publish_round(store, START + 1, True, workspaces=both)
    write = store.database.write_name_batch

    def tampered(round_id, before, removals, assertions):
        for _record, _assertion, _first, names in assertions:
            for _target, rows, _result in names:
                row = rows.pop('other')
                if defect == 'altered':
                    rows['other'] = replace(row, history=replace(row.history, scan_id='different'))
        return write(round_id, before, removals, assertions)

    monkeypatch.setattr(store.database, 'write_name_batch', tampered)
    report = publish_round(store, START + 100, True, workspaces=both, unchecked={'other': 'scan_incomplete'})
    assert not report.published and (report.missing, report.unexpected) == (1, 0)


def test_a_round_retires_in_steps_no_larger_than_its_limit(store, monkeypatch):
    """Retiring a replaced round deletes at most the step's limit of rows from each of its tables at a time,
    its record of the texts it captured whole included."""
    for index in range(3):
        store.remember(f'Use `name{index}.py`.', now=NOW)
    publish_round(store, START + 1, True)
    replaced = published(store)
    monkeypatch.setattr(store, '_retire_name_rounds', lambda cancelled: None)
    publish_round(store, START + 2, True)
    connection = store.database._connection()
    tables = ('name_rows', 'name_results', 'name_round_assertions', 'name_round_dropped', 'name_round_projects')

    def left():
        return sum(connection.execute(f'SELECT COUNT(*) FROM {table} WHERE round_id=?', (replaced,)).fetchone()[0]
                   for table in tables)

    assert connection.execute('SELECT COUNT(*) FROM name_round_assertions WHERE round_id=?',
                              (replaced,)).fetchone()[0] == 3
    steps = []
    while left():
        count = left()
        assert store.database.retire_name_rounds(2)
        steps.append(count - left())
    assert steps and max(steps) <= 2
    assert connection.execute('SELECT COUNT(*) FROM name_rounds WHERE round_id=?', (replaced,)).fetchone()[0] == 1


def test_a_text_corrected_and_restored_between_its_batches_stays_dropped_and_keeps_its_history(store, monkeypatch):
    """A correction between a long text's batches drops it from the round, and an undo before its last batch
    restores the same text without letting that batch write: the round publishes nothing new for it, keeps the
    evidence from before, and the next check restores its flags with their dates."""
    winner = store.remember('Use `first.py`, `second.py` and `third.py`.', now=NOW).record
    loser = store.remember('The previous advice.', now=NOW).record
    publish_round(store, START + 1, True)
    publish_round(store, START + 100, False)
    publish_round(store, START + 101 + ABSENCE_SECONDS, False)
    before = name_view(store).missing(store.get(winner.id))
    assert len(before) == 3
    _one_name_per_batch(monkeypatch)
    at = NOW + timedelta(days=1, seconds=200)
    capture = store.capture_name_targets()
    write = store.database.write_name_batch
    batches, correction = [], []

    def counted(round_id, before_round, removals, assertions):
        batches.extend(1 for entry in assertions if entry[0] == winner.id)
        return write(round_id, before_round, removals, assertions)

    def between_steps():
        # Runs before each step takes the store: correct after the winner's first batch, undo after its second.
        if len(batches) == 1 and not correction:
            correction.append(supersede_record(store, loser.id, CorrectionRequest(
                reason='Use the existing advice.', now=at,
                expected_revisions=reviewed_revisions(store, loser.id, winner=winner),
            ), replacement=Replacement(winner)))
        elif len(batches) == 2 and len(correction) == 1:
            correction.append(revert_correction(store, correction[0]['correction_id'],
                                                now=at + timedelta(seconds=10)))
        return False

    monkeypatch.setattr(store.database, 'write_name_batch', counted)
    report = publish_round(store, at.timestamp() + 5, False, capture=capture, cancelled=between_steps)
    assert len(batches) == 3 and len(correction) == 2 and report.published, report
    assert report.counts == {'workspace': {'eligible': 3, 'changed': 3}}
    assert not flags(store, winner.id)
    assert {row.outcome for named in rows(store, (winner.id,)).values() for row in named.values()} == {'retained'}
    monkeypatch.setattr(store.database, 'write_name_batch', write)
    publish_round(store, at.timestamp() + 20, False)
    after = name_view(store).missing(store.get(winner.id))
    assert [(name.name, name.since, name.disappearance) for name in after] == [
        (name.name, name.since, name.disappearance) for name in before]


def test_a_result_staged_for_a_dropped_text_refuses_the_round(store, monkeypatch):
    """The seal accounts for a dropped text's results itself: one the predecessor did not hold refuses the
    publication, whatever the writer did."""
    _one_name_per_batch(monkeypatch)
    record = store.remember('Use `first.py` and `second.py`.', now=NOW).record
    capture = store.capture_name_targets()
    write = store.database.write_name_batch
    calls = []

    def drop_then_stray(round_id, before, removals, assertions):
        calls.append(1)
        result = write(round_id, before, removals, assertions)
        if len(calls) == 1:
            store.remember(record.content, now=NOW + timedelta(hours=1))
        elif len(calls) == 2:
            with store.database._connection() as conn:
                conn.execute("INSERT INTO name_results(round_id,target_id,state) SELECT ?,target_id,'awaiting' "
                             'FROM name_targets WHERE record_id=?', (round_id, record.id))
        return result

    monkeypatch.setattr(store.database, 'write_name_batch', drop_then_stray)
    report = publish_round(store, START + 7200, True, capture=capture)
    assert len(calls) == 2 and not report.published and report.unexpected, report
    assert published(store) is None


def test_a_round_published_between_batches_stops_the_one_running(store, monkeypatch):
    _one_name_per_batch(monkeypatch)
    records = [store.remember(f'Use `{name}.py`.', now=NOW).record for name in ('first', 'second')]
    publish_round(store, START + 1, True)
    capture = store.capture_name_targets()
    write = store.database.write_name_batch
    newer = []

    def then_a_newer_round(*args, **kwargs):
        result = write(*args, **kwargs)
        if not newer:
            newer.append(True)
            monkeypatch.setattr(store.database, 'write_name_batch', write)
            assert publish_round(store, START + 3, True).published
        return result

    monkeypatch.setattr(store.database, 'write_name_batch', then_a_newer_round)
    assert not publish_round(store, START + 2, False, capture=capture).published
    found = rows(store, [record.id for record in records])
    assert {(row.history.state, row.history.checked_start) for named in found.values() for row in named.values()} == {
        ('present', START + 3)}


def test_a_round_published_after_the_last_batch_keeps_the_one_running_from_publishing(store, monkeypatch):
    store.remember('Use `first.py`.', now=NOW)
    publish_round(store, START + 1, True)
    capture = store.capture_name_targets()
    seal = store.database.seal_name_round

    def then_a_newer_round(*args, **kwargs):
        monkeypatch.setattr(store.database, 'seal_name_round', seal)
        assert publish_round(store, START + 3, True).published
        return seal(*args, **kwargs)

    monkeypatch.setattr(store.database, 'seal_name_round', then_a_newer_round)
    assert not publish_round(store, START + 2, True, capture=capture).published


def test_a_name_blocked_through_24_published_checks_is_counted_until_a_check_concludes(store):
    """Each published round counts, per project, the names a file being written blocked through 24 published
    checks in a row: a round that cannot check the project keeps the count, one that concludes ends it, and a
    project leaving ends the run."""
    from dataclasses import replace

    from tests.memory.test_name_coverage import coverage

    store.remember('Call `old_function` from `old.py`.', now=NOW)
    plain = coverage()
    writing = replace(plain, excluded=(('src/tool.py', 'unstable'),))
    publish_round(store, START + 1, True, coverage=plain, coverage_hash=plain.digest)

    def blocked(offset, **options):
        return publish_round(store, START + offset, False, coverage=writing, coverage_hash=writing.digest, **options)

    reports = [blocked(10 * index) for index in range(1, name_state.UNSTABLE_LIMIT + 1)]
    # Only the identifier could be in the file being written; the file name was concluded missing each time.
    assert [report.stuck for report in reports[-2:]] == [{}, {'workspace': 1}]
    assert publish_round(store, START + 500, False, unchecked={'workspace': 'scan_incomplete'}).stuck == {
        'workspace': 1}
    assert blocked(600).stuck == {'workspace': 1}
    assert publish_round(store, START + 700, False, coverage=plain, coverage_hash=plain.digest).stuck == {}
    for index in range(name_state.UNSTABLE_LIMIT):
        blocked(800 + 10 * index)
    assert publish_round(store, START + 1500, False, workspaces=('other',)).stuck == {}
    assert blocked(1600).stuck == {}


def test_an_undone_text_starts_its_run_of_blocked_checks_again(store):
    """A correction replaces the text, so its run of checks a file being written blocked ends; an undo restores
    the text with a run that starts again, not with the count it had before."""
    from dataclasses import replace

    from tests.memory.test_name_coverage import coverage

    winner = store.remember('Call `old_function` from `old.py`.', now=NOW).record
    loser = store.remember('The previous advice.', now=NOW).record
    plain = coverage()
    writing = replace(plain, excluded=(('src/tool.py', 'unstable'),))
    publish_round(store, START + 1, True, coverage=plain, coverage_hash=plain.digest)

    def blocked(offset):
        return publish_round(store, START + offset, False, coverage=writing, coverage_hash=writing.digest)

    for index in range(1, name_state.UNSTABLE_LIMIT):
        blocked(10 * index)
    at = NOW + timedelta(days=1)
    # The reused winner is asserted afresh, so its earlier text is kept only for an undo.
    correction = supersede_record(store, loser.id, CorrectionRequest(
        reason='Use the existing advice.', now=at,
        expected_revisions=reviewed_revisions(store, loser.id, winner=winner),
    ), replacement=Replacement(winner))
    blocked(5_000)
    revert_correction(store, correction['correction_id'], now=at + timedelta(seconds=10))
    assert blocked(6_000).stuck == {}


def test_a_round_with_no_names_still_publishes_what_it_checked(store):
    assert publish_round(store, START + 1, True, workspaces=('selected',)).published
    projects = store.database.name_round_projects(published(store))
    assert list(projects) == ['selected'] and projects['selected'].scan_finished == START + 2
    assert stored_names(store) == []


def test_each_published_round_replaces_the_last_and_its_rows_go(store):
    record = store.remember('Use `old.py`.', now=NOW).record
    publish_round(store, START + 1, True)
    first = published(store)
    publish_round(store, START + 2, True)
    assert published(store) == first + 1
    connection = store.database._connection()
    assert {row[0] for row in connection.execute('SELECT DISTINCT round_id FROM name_rows')} == {first + 1}
    assert [row[0] for row in connection.execute('SELECT round_id FROM name_rounds')] == [first + 1]
    assert rows(store, (record.id,))


def test_retiring_a_round_drops_the_scope_descriptions_nothing_refers_to(store):
    store.remember('Use `old.py`.', now=NOW)

    def round_with(root, at):
        coverage = NameCoverage(root, 'recipe', True, (), (('', ()),), ())
        publish_round(store, at, True, coverage_hash=coverage.digest, coverage=coverage)
        return coverage

    round_with('first', START + 1)
    kept = round_with('second', START + 2)
    found = store.database._connection().execute('SELECT coverage_hash FROM name_coverage').fetchall()
    assert [row[0] for row in found] == [kept.digest]


def test_another_process_gets_the_store_long_before_a_round_ends(store, tmp_path, monkeypatch):
    step = 'write_name_batch'
    monkeypatch.setattr(name_state, 'ROUND_BATCH_ROWS', 1)
    names = ', '.join(f'`name{number}.py`' for number in range(24))
    store.remember(f'Use {names}.', now=NOW)
    publish_round(store, START + 1, True)
    capture = store.capture_name_targets()
    run_step = getattr(store.database, step)
    waiting, got_in = tmp_path / 'waiting', tmp_path / 'got-in'
    script = (
        'from pathlib import Path\n'
        'from daecore.memory.canonical.access_lock import store_access\n'
        f'Path({str(waiting)!r}).touch()\n'
        f'with store_access({str(store._access_home)!r}, operation="writer", timeout_seconds=60):\n'
        f'    Path({str(got_in)!r}).touch()\n'
    )
    writer, passed_steps = None, []

    def in_turn(*args, **kwargs):
        nonlocal writer
        if writer is None:  # This first step holds the store, so the writer starts out waiting.
            writer = subprocess.Popen([sys.executable, '-c', script], env={
                **os.environ, 'PYTHONPATH': str(Path(__file__).resolve().parents[2] / 'src'),
            })
            started = time.monotonic()
            while not waiting.exists() and time.monotonic() - started < 60:
                time.sleep(0.01)
        result = run_step(*args, **kwargs)
        passed_steps.append(got_in.exists())
        return result

    monkeypatch.setattr(store.database, step, in_turn)
    try:
        assert publish_round(store, START + 2, True, capture=capture).published
    finally:
        kill_process_tree(writer)
    assert True in passed_steps[:-1]


def test_a_round_stopped_partway_leaves_the_published_result_as_it_was(store, monkeypatch):
    _one_name_per_batch(monkeypatch)
    records = [store.remember(f'Use `{name}.py`.', now=NOW).record for name in ('first', 'second')]
    publish_round(store, START + 1, True)
    before = published(store)
    capture = store.capture_name_targets()
    write = store.database.write_name_batch
    calls = []

    def stop_after_the_first(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise InterruptedError('name history publication cancelled')
        return write(*args, **kwargs)

    monkeypatch.setattr(store.database, 'write_name_batch', stop_after_the_first)
    with pytest.raises(InterruptedError):
        publish_round(store, START + 2, False, capture=capture)
    assert published(store) == before
    found = rows(store, [record.id for record in records])
    assert sorted((row.history.state, row.history.checked_start) for named in found.values()
                  for row in named.values()) == [('present', START + 1), ('present', START + 1)]


def test_a_round_left_unfinished_is_deleted_before_the_next_one_stages(store, monkeypatch):
    _one_name_per_batch(monkeypatch)
    for name in ('first', 'second'):
        store.remember(f'Use `{name}.py`.', now=NOW)
    publish_round(store, START + 1, True)
    connection = store.database._connection()
    write = store.database.write_name_batch
    calls = []

    def stop_after_the_first(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise InterruptedError('name history publication cancelled')
        return write(*args, **kwargs)

    monkeypatch.setattr(store.database, 'write_name_batch', stop_after_the_first)
    with pytest.raises(InterruptedError):
        publish_round(store, START + 2, False)
    abandoned = connection.execute('SELECT max(round_id) FROM name_rounds').fetchone()[0]

    def left_behind():
        return connection.execute('SELECT COUNT(*) FROM name_rows WHERE round_id=?', (abandoned,)).fetchone()[0]

    assert abandoned != published(store) and left_behind()
    seen = []

    def staging(*args, **kwargs):
        seen.append(left_behind())
        return write(*args, **kwargs)

    monkeypatch.setattr(store.database, 'write_name_batch', staging)
    assert publish_round(store, START + 3, False).published
    assert seen and seen[0] == 0
    assert connection.execute('SELECT COUNT(*) FROM name_rounds WHERE round_id=?', (abandoned,)).fetchone()[0] == 0


def test_a_round_that_cannot_reach_the_lock_publishes_nothing(store, monkeypatch):
    _one_name_per_batch(monkeypatch)
    records = [store.remember(f'Use `{name}.py`.', now=NOW).record for name in ('first', 'second')]
    write = store.database.write_name_batch
    calls = []

    def busy_on_the_second_batch(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise MemoryStoreLockTimeout('another writer holds the store')
        return write(*args, **kwargs)

    monkeypatch.setattr(store.database, 'write_name_batch', busy_on_the_second_batch)
    assert not publish_round(store, START + 1, True).published
    assert published(store) is None and rows(store, [record.id for record in records]) == {}


def test_the_store_lease_names_the_job_holding_it(store, monkeypatch):
    from daecore.observability import rolling
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope

    store.remember('Use `old.py`.', now=NOW)
    monkeypatch.setattr(rolling, 'STORE_LEASE_HOLDS', rolling.RollingWindow())
    with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['name-observation'], initiator=Initiator.SCHEDULER):
        publish_round(store, START + 1, True)
    assert 'background name observation' in {entry['operation'] for entry in rolling.STORE_LEASE_HOLDS.entries()}


def test_a_failed_batch_rolls_back_its_names_and_rows(store):
    from daecore.storage.database import DB_ERRORS

    store.remember('Use `old.py`.', now=NOW)
    connection = store.database._connection()
    connection.execute("CREATE TEMP TRIGGER reject_row BEFORE INSERT ON name_rows "
                       "BEGIN SELECT RAISE(ABORT, 'row refused'); END")
    try:
        with pytest.raises(DB_ERRORS, match='row refused'):
            publish_round(store, START + 1, True)
        assert stored_names(store) == [] and published(store) is None
    finally:
        connection.execute('DROP TRIGGER reject_row')
    assert publish_round(store, START + 2, True).published


def test_cancellation_stops_capture_and_the_batches_still_to_come(store, monkeypatch):
    _one_name_per_batch(monkeypatch)
    store.remember('Use `old.py`.', now=NOW)
    store.remember('Use `another.py`.', now=NOW)
    with pytest.raises(InterruptedError, match='capture cancelled'):
        store.capture_name_targets(cancelled=lambda: True)
    connection = store.database._connection()

    # Cancel only after a real row has been committed by the first batch.
    def cancelled():
        return connection.execute('SELECT COUNT(*) FROM name_rows').fetchone()[0] > 0

    with pytest.raises(InterruptedError, match='publication cancelled'):
        publish_round(store, START + 1, True, cancelled=cancelled)
    # The second batch never ran, and nothing published.
    assert len(stored_names(store)) == 1 and published(store) is None


def test_rounds_leave_imported_memories_alone(tmp_path, monkeypatch):
    from daecore.memory.native_import import (
        discover_native_memory_sources,
        import_native_memory_sources,
    )
    from tests._helpers.native_import import _config, _grant_consent, _wire_home

    home = _wire_home(monkeypatch, tmp_path)
    directory = home / '.codex' / 'memories'
    directory.mkdir(parents=True)
    (directory / 'MEMORY.md').write_text('## Instructions\n\nUse `old.py`.\n', encoding='utf-8')
    source, = discover_native_memory_sources(home)
    _grant_consent(source)
    config = _config(tmp_path)
    import_native_memory_sources(config, [source])
    with closing(MemoryStore(config)) as store:
        record, = store.list_records()
        capture = store.capture_name_targets()
        # An imported memory names nothing a round checks.
        assert capture.targets == () and capture.assertions == {}
        # A stop request still ends a capture whose batches hold only imports.
        with pytest.raises(InterruptedError, match='capture cancelled'):
            store.capture_name_targets(cancelled=lambda: True)
        assert publish_round(store, START + 1, True, capture=capture).published
        assert rows(store, (record.id,)) == {} and stored_names(store) == []
