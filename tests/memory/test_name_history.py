"""Stored code name history follows the assertion through edits, undo and erasure."""
from contextlib import closing
from datetime import timedelta

import pytest

from daecore.memory import name_state
from daecore.memory.annotation_writes import annotate_record
from daecore.memory.correction import revert_correction, supersede_record
from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.correction_state import review_retirement
from daecore.memory.name_state import ABSENCE_SECONDS, assertion_basis
from daecore.memory.records.remember import ReadoptionIntent
from daecore.memory.store import MemoryStore
from daecore.name_coverage import NameCoverage
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.name_rounds import flags, name_view, publish_round
from tests.memory._name_checks import (
    NOW,
    START,
    assert_erased_everywhere,
    published,
    rows,
    seed_flag,
    stored_names,
)

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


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

    # A dotted name that may as well be code, such as worker.run, is not a file.
    winner = store.remember('Read `server/config.py` and `.env`; `worker.run` applies them.', now=NOW).record
    loser = store.remember('The previous advice.', now=NOW).record
    publish_round(store, START + 1, True)
    assert inspect_evidence(winner.id, store=store)['watched_files'] == ['.env', 'server/config.py']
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
    assert inspect_evidence(winner.id, store=store)['watched_files'] == ['.env', 'server/config.py']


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


def test_erasure_deletes_every_round_of_a_memory_and_prevents_an_inflight_recreation(store):
    record = store.remember('Use `old.py`.', now=NOW).record
    seed_flag(store, record.id)
    capture = store.capture_name_targets()
    store.database.commit_erasure({record.id: record.incarnation_id})
    assert_erased_everywhere(store, record.id)
    assert rows(store, (record.id,)) == {}
    assert not publish_round(store, START + 2 * ABSENCE_SECONDS, True, capture=capture).published
    assert_erased_everywhere(store, record.id)
    new = store.remember(record.content, now=NOW + timedelta(days=3)).record
    assert new.incarnation_id != record.incarnation_id and not flags(store, new.id)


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
