"""Real canonical transactions preserve assertion history without edit effects."""
import os
import subprocess
import sys
import threading
import time
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from daecore.memory import name_state
from daecore.memory.annotation_writes import annotate_record
from daecore.memory.canonical import access_lock
from daecore.memory.canonical.access_lock import StoreAccessBusyError, store_access
from daecore.memory.canonical.database import CanonicalDatabase
from daecore.memory.canonical.errors import MemoryStoreLockTimeout
from daecore.memory.correction import revert_correction, supersede_record
from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.correction_state import review_retirement
from daecore.memory.name_state import (
    ABSENCE_SECONDS,
    FinishedNameScan,
    NameObservation,
    NameTarget,
    assertion_basis,
    current_targets,
    missing_workspaces,
)
from daecore.memory.records.remember import ReadoptionIntent
from daecore.memory.store import MemoryStore
from daecore.name_coverage import NameCoverage
from daecore.named_references import NamedReference
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.processes import kill_process_tree

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
NOW = datetime(2026, 10, 20, tzinfo=UTC)


def capture_and_observe(store, at, present, *, capture=None, boot='boot'):
    capture = capture or store.capture_name_targets()
    observed = NameObservation('workspace', f'scan-{at}', boot, at, at + 1, 'a' * 64, present)
    observations = {target: (observed,) for target in capture.targets}
    return store.commit_name_observations(capture, observations)


def current_flags(store, record_id, *, boot='boot'):
    record = store.get(record_id)
    if record is None or not record.is_current:
        return ()
    events = store.subject_events_for_record(record_id)
    basis = assertion_basis(record, events, store.database.undone_effects_for_record(record_id))
    histories = store.name_histories((record_id,))
    return tuple(target.reference.value for target in current_targets(record, basis)
                 if missing_workspaces(histories.get((record_id, basis.identity, target.key), {}).values(),
                                       workspace_ids=('workspace',), boot_id=boot, recheck_after=basis.recheck_after))


def seed_flag(store, record_id, *, at=None):
    at = NOW.timestamp() if at is None else at
    capture_and_observe(store, at + 1, True)
    capture_and_observe(store, at + 100, False)
    capture_and_observe(store, at + 101 + ABSENCE_SECONDS, False)
    assert 'old.py' in current_flags(store, record_id)


def test_observations_preserve_record_revisions_events_and_projection_work(store):
    record = store.remember('Use `old.py`.', now=NOW).record
    before = store.observe(record.id)
    events = store.list_events()
    pending = store.database.pending_projection()
    revisions = (store.database.record_revision(), store.database.query_revision())
    seed_flag(store, record.id)
    assert store.observe(record.id) == before
    assert store.list_events() == events and store.database.pending_projection() == pending
    assert (store.database.record_revision(), store.database.query_revision()) == revisions
    assert capture_and_observe(store, NOW.timestamp() + 101 + ABSENCE_SECONDS, False) == 0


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
    capture_and_observe(store, NOW.timestamp() + 1, True, capture=captured)
    assert target in store.database.name_targets()
    capture_and_observe(store, NOW.timestamp() + 100, False)
    capture_and_observe(store, NOW.timestamp() + 101 + ABSENCE_SECONDS, False)
    assert current_flags(store, record.id) == (value,)


@pytest.mark.parametrize('kinds', ('', 'filename,filename', 'path,filename', 'unsupported', 'filename,unsupported'))
def test_stored_name_kinds_reject_empty_duplicate_unsorted_and_unknown_members(store, kinds):
    from daecore.storage.database import DB_ERRORS

    store.remember('Use `old.py`.', now=NOW)
    capture_and_observe(store, NOW.timestamp() + 1, True)
    with pytest.raises(DB_ERRORS, match='CHECK constraint'):
        with store.database._connection() as conn:
            conn.execute('UPDATE name_targets SET kinds=?', (kinds,))
    assert store.database.name_targets()[0].reference.kinds == {'filename'}


def test_notes_keep_the_flag_and_a_fresh_save_gets_a_new_assertion(store):
    record = store.remember('Use `old.py`.', now=NOW).record
    seed_flag(store, record.id)
    annotate_record(store, record.id, content='Additional context.', now=NOW + timedelta(days=1, seconds=200),
                    expected_revisions=reviewed_revisions(store, record.id))
    assert current_flags(store, record.id) == ('old.py',)
    store.remember(record.content, now=NOW + timedelta(days=1, seconds=300))
    assert not current_flags(store, record.id)


def test_lifecycle_initialization_keeps_the_original_name_assertion(store):
    from daecore.memory.records.contracts import MemoryEventType
    from daecore.memory.records.schema import MemoryEvent
    from tests._helpers.memory_state import append_historical_events

    record = store.remember('Use `old.py`.', now=NOW).record
    original = assertion_basis(record, store.subject_events_for_record(record.id), store.database.undone_effects_for_record(record.id))
    event = MemoryEvent(record_id=record.id, event_type=MemoryEventType.REAFFIRMED,
                        created_at=NOW + timedelta(days=2),
                        reason='memory-core.v6: active at lifecycle cutover',
                        metadata={'migration_id': 'memory-core.v6'})
    append_historical_events(store, [event])
    assert assertion_basis(store.get(record.id), store.subject_events_for_record(record.id), store.database.undone_effects_for_record(record.id)) == original
    seed_flag(store, record.id)
    assert event in store.subject_events_for_record(record.id)
    store.remember(record.content, now=NOW + timedelta(days=3))
    assert not current_flags(store, record.id)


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
    assert assertion_basis(store.get(record.id), store.subject_events_for_record(record.id), store.database.undone_effects_for_record(record.id)).asserted_at == at.timestamp()
    assert not current_flags(store, record.id)


def test_a_stale_capture_cannot_start_an_obsolete_assertion(store):
    record = store.remember('Use `old.py`.', now=NOW).record
    capture = store.capture_name_targets()
    store.remember(record.content, now=NOW + timedelta(seconds=50))
    assert capture_and_observe(store, NOW.timestamp() + 10, True, capture=capture) == 0
    assert store.name_histories((record.id,)) == {}


def test_an_older_round_cannot_replace_a_newer_presence_observation(store):
    record = store.remember('Use `old.py`.', now=NOW).record
    seed_flag(store, record.id)
    captured = store.capture_name_targets()
    at = NOW.timestamp() + ABSENCE_SECONDS + 300
    assert capture_and_observe(store, at, True)
    assert capture_and_observe(store, at - 10, False, capture=captured) is None
    assert not current_flags(store, record.id)


def test_correction_clears_visible_flags_and_undo_rechecks_prior_history(store):
    record = store.remember('Use `old.py`.', now=NOW).record
    seed_flag(store, record.id)
    at = NOW + timedelta(days=1, seconds=200)
    correction = supersede_record(store, record.id, CorrectionRequest(
        reason='Retire the old path.', now=at, expected_revisions=reviewed_revisions(store, record.id),
    ))
    assert not current_flags(store, record.id)
    revert_correction(store, correction['correction_id'], now=at + timedelta(seconds=10))
    assert not current_flags(store, record.id)
    capture_and_observe(store, at.timestamp() + 20, False)
    assert current_flags(store, record.id) == ('old.py',)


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
    capture_and_observe(store, at.timestamp() + 2 * ABSENCE_SECONDS, False)
    assert not current_flags(store, record.id)
    seed_flag(store, record.id, at=at.timestamp() + 3 * ABSENCE_SECONDS)


def test_undo_a_reused_winner_restores_its_old_evidence_after_a_fresh_check(store):
    winner = store.remember('Use `old.py`.', now=NOW).record
    loser = store.remember('The previous advice.', now=NOW).record
    seed_flag(store, winner.id)
    at = NOW + timedelta(days=1, seconds=200)
    result = supersede_record(store, loser.id, CorrectionRequest(
        reason='Use the existing advice.', now=at,
        expected_revisions=reviewed_revisions(store, loser.id, winner=winner),
    ), replacement=Replacement(winner))
    assert not current_flags(store, winner.id)
    revert_correction(store, result['correction_id'], now=at + timedelta(seconds=10))
    assert not current_flags(store, winner.id)
    capture_and_observe(store, at.timestamp() + 20, False)
    assert current_flags(store, winner.id) == ('old.py',)


def test_erasure_deletes_observations_and_prevents_an_inflight_recreation(store):
    record = store.remember('Use `old.py`.', now=NOW).record
    seed_flag(store, record.id)
    capture = store.capture_name_targets()
    store.database.commit_erasure({record.id: record.incarnation_id})
    assert store.name_histories((record.id,)) == {}
    assert store.database.name_targets() == ()
    assert capture_and_observe(store, NOW.timestamp() + 2 * ABSENCE_SECONDS, True, capture=capture) is None
    new = store.remember(record.content, now=NOW + timedelta(days=3)).record
    assert new.incarnation_id != record.incarnation_id and not current_flags(store, new.id)


def _one_name_per_batch(monkeypatch):
    monkeypatch.setattr(name_state, 'ROUND_BATCH_ROWS', 1)
    monkeypatch.setattr(name_state, 'ROUND_BATCH_PAUSE_SECONDS', 0)


def _observed(capture, at, present):
    observed = NameObservation('workspace', f'scan-{at}', 'boot', at, at + 1, 'a' * 64, present)
    return {target: (observed,) for target in capture.targets}


def _targets(*values, record='a'):
    return tuple(NameTarget(record, 'instance', 'assertion', 0.0, 'digest',
                            NamedReference(value, frozenset({'path'}))) for value in values)


def test_batches_split_a_long_record_by_the_rows_it_writes(monkeypatch):
    monkeypatch.setattr(name_state, 'ROUND_BATCH_ROWS', 4)
    targets = _targets(*'pqrst')
    # Every workspace that observed a name costs one more row.
    observations = {target: tuple(NameObservation(workspace, 'scan', 'boot', 1, 2, 'a' * 64, True)
                                 for workspace in ('one', 'two')) for target in targets}

    batches = name_state.round_batches(targets, observations)

    assert [len(batch) for batch in batches] == [2, 2, 1]
    assert [target for batch in batches for target in batch] == list(targets)


def test_a_record_that_fits_a_batch_stays_whole(monkeypatch):
    monkeypatch.setattr(name_state, 'ROUND_BATCH_ROWS', 4)
    monkeypatch.setattr(name_state, 'ROUND_RECORD_ROWS', 0)
    targets = (*_targets(*'pqr', record='a'), *_targets(*'stu', record='b'))

    assert [len(batch) for batch in name_state.round_batches(targets, {})] == [3, 3]


def test_batch_cost_includes_file_candidates_added_and_removed(monkeypatch):
    monkeypatch.setattr(name_state, 'ROUND_BATCH_ROWS', 12)
    targets = _targets(*'pqr')
    observation = NameObservation('workspace', 'scan', 'boot', 1, 2, 'a' * 64, True,
                                  file_paths=('a/file.py', 'b/file.py', 'c/file.py'))
    old = {(target.record_id, target.assertion_id, target.key, 'workspace'): 2 for target in targets}
    assert [len(batch) for batch in name_state.round_batches(
        targets, dict.fromkeys(targets, (observation,)), file_counts=old)] == [2, 1]


def test_each_record_costs_its_batch_the_reread_that_confirms_it():
    targets = [target for number in range(1000) for target in _targets('name.py', record=f'r{number}')]
    per_record = 1 + name_state.ROUND_RECORD_ROWS

    batches = name_state.round_batches(targets, {})

    assert {len(batch) for batch in batches[:-1]} == {name_state.ROUND_BATCH_ROWS // per_record}


def test_a_name_nobody_observed_still_counts_toward_its_batch(monkeypatch):
    monkeypatch.setattr(name_state, 'ROUND_BATCH_ROWS', 2)

    assert [len(batch) for batch in name_state.round_batches(_targets(*'pqrst'), {})] == [2, 2, 1]


def test_a_record_split_across_batches_ends_up_whole(store, monkeypatch):
    _one_name_per_batch(monkeypatch)
    record = store.remember('Use `first.py`, `second.py` and `third.py`.', now=NOW).record
    capture_and_observe(store, NOW.timestamp() + 1, True)

    capture_and_observe(store, NOW.timestamp() + 2, True)

    histories = store.name_histories((record.id,))
    assert len(histories) == 3
    assert {row.scan_id for rows in histories.values() for row in rows.values()} == {f'scan-{NOW.timestamp() + 2}'}


def test_the_real_limits_split_a_large_round_and_let_a_waiting_writer_in():
    targets = _targets(*(f'name{number}.py' for number in range(2500)))

    assert [len(batch) for batch in name_state.round_batches(targets, {})] == [1024, 1024, 452]
    # A pause shorter than the writer's poll hands the store straight back to the job.
    assert name_state.ROUND_BATCH_PAUSE_SECONDS > access_lock._RETRY_INTERVAL_SECONDS


def test_a_later_assertion_keeps_the_evidence_of_the_earlier_one(store):
    record = store.remember('Use `old.py`.', now=NOW).record
    capture_and_observe(store, NOW.timestamp() + 1, True)
    earlier = set(store.name_histories((record.id,)))

    store.remember(record.content, now=NOW + timedelta(seconds=300))
    capture_and_observe(store, NOW.timestamp() + 400, True)

    assert earlier < set(store.name_histories((record.id,)))


def test_a_round_writes_without_extracting_names_again(store, monkeypatch):
    record = store.remember('Use `old.py`.', now=NOW).record
    capture = store.capture_name_targets()

    def refuse(_text):
        raise AssertionError('extraction ran while the round was writing')

    monkeypatch.setattr(name_state, 'extract_names', refuse)

    assert store.commit_name_observations(capture, _observed(capture, NOW.timestamp() + 1, True)) == 1
    assert store.name_histories((record.id,))


def test_a_name_no_check_concluded_about_is_stored_once_and_then_takes_no_writer_turn(store, monkeypatch):
    """Every name of the current text is stored, so reads can trust the stored names whichever projects are
    enabled. Once stored, one no check concludes about, such as a path outside every project, has nothing to write."""
    record = store.remember('Run `/elsewhere/tool.py`.', now=NOW).record
    assert store.commit_name_observations(store.capture_name_targets(), {}) == 0
    assert [target.reference.value for target in store.database.name_targets()] == ['/elsewhere/tool.py']
    turns = []
    commit = store.database.commit_name_observations
    monkeypatch.setattr(store.database, 'commit_name_observations',
                        lambda *args, **kwargs: turns.append(args) or commit(*args, **kwargs))
    finished = FinishedNameScan('workspace', 'scan', NOW.timestamp() + 2)
    assert store.commit_name_observations(store.capture_name_targets(), {}, completed=(finished,)) == 0
    assert turns == [] and store.name_histories((record.id,)) == {}
    assert store.database.name_observation_markers(('workspace',))['workspace'].scan_id == 'scan'


def test_a_round_accounts_for_names_whose_memory_moved_on_while_it_ran(store, monkeypatch):
    """A round's tally gives every name it observed a reason, those it could not write included, so a
    memory saved again or a name the rules dropped never reads as one a round lost track of."""
    from daecore.memory.name_state import RoundTally
    from daecore.named_references import extract_names

    store.remember('Use `kept.py`.', now=NOW)
    store.remember('Use `dropped.py`.', now=NOW)
    capture_and_observe(store, NOW.timestamp() + 1, True)
    monkeypatch.setattr(name_state, 'extract_names',
                        lambda text: tuple(item for item in extract_names(text) if item.value != 'dropped.py'))
    saved = store.remember('Use `saved.py`.', now=NOW + timedelta(seconds=10)).record
    capture = store.capture_name_targets()
    # Saved again after the capture, so the round's binding for its name is out of date.
    store.remember(saved.content, now=NOW + timedelta(seconds=300))
    observed = NameObservation('workspace', 'scan-2', 'boot', NOW.timestamp() + 400, NOW.timestamp() + 401,
                               'a' * 64, True)
    tally = RoundTally()
    tally.observed('workspace', len(capture.targets))
    assert store.commit_name_observations(capture, {target: (observed,) for target in capture.targets},
                                          tally=tally) is not None
    assert tally.summary() == {'workspace': {'eligible': 3, 'concluded': 1, 'changed': 1, 'retired': 1}}
    assert tally.unaccounted() == 0


def test_a_name_the_rules_dropped_still_leaves_without_a_second_extraction(store, monkeypatch):
    record = store.remember('Use `old.py`.', now=NOW).record
    capture_and_observe(store, NOW.timestamp() + 1, True)
    monkeypatch.setattr(name_state, 'extract_names', lambda _text: ())
    capture = store.capture_name_targets()

    assert store.commit_name_observations(capture, _observed(capture, NOW.timestamp() + 2, True)) == 2

    assert store.name_histories((record.id,)) == {}
    assert store.database.name_targets() == ()


def test_a_write_passes_between_the_batches_of_a_round(store, monkeypatch):
    _one_name_per_batch(monkeypatch)
    for number in range(3):
        store.remember(f'Use `old{number}.py`.', now=NOW)
    capture = store.capture_name_targets()
    saved = []

    def between():
        saved.append(store.remember(f'Saved during the round, {len(saved)}.', now=NOW).record)
        return False

    observations = _observed(capture, NOW.timestamp() + 1, True)

    assert store.commit_name_observations(capture, observations, cancelled=between) == 3
    assert len(saved) == 3


@pytest.mark.parametrize(('observed_before', 'stops'), [
    (True, True),  # Removing its rows moves the history revision.
    (False, False),  # Nothing moved, and its batch finds no memory to write for.
])
def test_erasure_between_batches_leaves_nothing_of_that_memory(store, monkeypatch, observed_before, stops):
    _one_name_per_batch(monkeypatch)
    for name in ('first', 'second'):
        store.remember(f'Use `{name}.py`.', now=NOW)
    if observed_before:
        capture_and_observe(store, NOW.timestamp() + 1, True)
    capture = store.capture_name_targets()
    _written, (erased, *_rest) = name_state.round_batches(capture.targets, {})
    checks = iter([False, True])

    def between():
        if next(checks):
            store.database.commit_erasure({erased.record_id: erased.incarnation_id})
        return False

    observations = _observed(capture, NOW.timestamp() + 2, True)

    assert (store.commit_name_observations(capture, observations, cancelled=between) is None) is stops
    connection = store.database._connection()
    for table in ('name_targets', 'name_observations', 'name_reviews'):
        assert connection.execute(f'SELECT COUNT(*) FROM {table} WHERE record_id=?',
                                  (erased.record_id,)).fetchone()[0] == 0


def test_a_newer_history_change_between_batches_stops_the_round(store, monkeypatch):
    _one_name_per_batch(monkeypatch)
    for name in ('first', 'second'):
        store.remember(f'Use `{name}.py`.', now=NOW)
    capture_and_observe(store, NOW.timestamp() + 1, True)
    capture = store.capture_name_targets()
    checks = iter([False, True])

    def between():
        if next(checks):
            capture_and_observe(store, NOW.timestamp() + 3, True)
        return False

    observations = _observed(capture, NOW.timestamp() + 2, False)
    later = name_state.round_batches(capture.targets, {})[1][0]

    assert store.commit_name_observations(capture, observations, cancelled=between) is None
    # The batch after the change wrote nothing over what that change left.
    histories = store.name_histories((later.record_id,))
    assert {(row.state, row.checked_start) for rows in histories.values() for row in rows.values()} == {
        ('present', NOW.timestamp() + 3)}


def test_a_change_after_the_last_batch_keeps_the_round_from_closing(store, monkeypatch):
    _one_name_per_batch(monkeypatch)
    store.remember('Use `first.py`.', now=NOW)
    capture_and_observe(store, NOW.timestamp() + 1, True)
    capture = store.capture_name_targets()
    commit = store.database.commit_name_observations
    newer = []

    def then_a_newer_change(*args, **kwargs):
        written = commit(*args, **kwargs)
        if not newer:
            newer.append(True)
            capture_and_observe(store, NOW.timestamp() + 3, True)
        return written

    monkeypatch.setattr(store.database, 'commit_name_observations', then_a_newer_change)
    observations = _observed(capture, NOW.timestamp() + 2, True)

    assert store.commit_name_observations(capture, observations) is None


def test_a_round_with_news_advances_the_history_revision_once(store, monkeypatch):
    _one_name_per_batch(monkeypatch)
    for name in ('first', 'second'):
        store.remember(f'Use `{name}.py`.', now=NOW)

    assert capture_and_observe(store, NOW.timestamp() + 1, True) > 0

    assert store.database.name_history_revision() == 1


def test_a_finished_round_drops_coverage_nothing_refers_to(store):
    store.remember('Use `old.py`.', now=NOW)

    def round_with(root, at):
        capture = store.capture_name_targets()
        coverage = NameCoverage(root, 'recipe', True, (), (('', ()),), ())
        observed = NameObservation('workspace', f'scan-{at}', 'boot', at, at + 1, coverage.digest, True,
                                   coverage=coverage)
        store.commit_name_observations(capture, {target: (observed,) for target in capture.targets})
        return coverage

    round_with('first', NOW.timestamp() + 1)
    kept = round_with('second', NOW.timestamp() + 2)

    rows = store.database._connection().execute('SELECT coverage_hash FROM name_coverage').fetchall()
    assert [row[0] for row in rows] == [kept.digest]


def _lease_is_free(store):
    """Whether another thread can take the lease right now; the holder's own thread always can."""
    answer = []

    def probe():
        try:
            with store_access(store._access_home, operation='probe', timeout_seconds=0):
                answer.append(True)
        except StoreAccessBusyError:
            answer.append(False)

    thread = threading.Thread(target=probe)
    thread.start()
    thread.join(30)
    return answer == [True]


def _states(store, records):
    return sorted(row.state for rows in store.name_histories(record.id for record in records).values()
                  for row in rows.values())


def test_another_process_gets_the_store_long_before_a_round_ends(store, tmp_path, monkeypatch):
    step = 'commit_name_observations'
    monkeypatch.setattr(name_state, 'ROUND_BATCH_ROWS', 1)
    names = ', '.join(f'`name{number}.py`' for number in range(24))
    store.remember(f'Use {names}.', now=NOW)
    capture_and_observe(store, NOW.timestamp() + 1, True)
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
        assert store.commit_name_observations(capture, _observed(capture, NOW.timestamp() + 2, True)) == 24
    finally:
        kill_process_tree(writer)

    assert True in passed_steps[:-1]


def test_a_round_finds_unused_coverage_with_the_lease_free(store, monkeypatch):
    record = store.remember('Use `old.py`.', now=NOW).record
    capture_and_observe(store, NOW.timestamp() + 1, True)
    find = CanonicalDatabase.unused_name_coverage
    seen = []

    def checked(reader):
        seen.append(_lease_is_free(store))
        return find(reader)

    monkeypatch.setattr(CanonicalDatabase, 'unused_name_coverage', checked)

    assert capture_and_observe(store, NOW.timestamp() + 2, True) == 1
    assert seen == [True] and store.name_histories((record.id,))


def test_a_round_stopped_partway_leaves_the_rest_as_last_checked(store, monkeypatch):
    _one_name_per_batch(monkeypatch)
    records = [store.remember(f'Use `{name}.py`.', now=NOW).record for name in ('first', 'second')]
    capture_and_observe(store, NOW.timestamp() + 1, True)
    capture = store.capture_name_targets()
    checks = iter([False, True])
    observations = _observed(capture, NOW.timestamp() + 2, False)

    with pytest.raises(InterruptedError):
        store.commit_name_observations(capture, observations, cancelled=lambda: next(checks))

    # Nothing clears what the stopped round did not reach: it stays bound to the scan that concluded about it.
    histories = store.name_histories(record.id for record in records)
    assert sorted((row.state, row.checked_start) for rows in histories.values() for row in rows.values()) == [
        ('absent', NOW.timestamp() + 2), ('present', NOW.timestamp() + 1)]


def test_a_round_that_cannot_reach_the_lock_stops_and_keeps_its_progress(store, monkeypatch):
    _one_name_per_batch(monkeypatch)
    records = [store.remember(f'Use `{name}.py`.', now=NOW).record for name in ('first', 'second')]
    capture = store.capture_name_targets()
    commit = store.database.commit_name_observations
    calls = []

    def busy_on_the_second_batch(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise MemoryStoreLockTimeout('another writer holds the store')
        return commit(*args, **kwargs)

    monkeypatch.setattr(store.database, 'commit_name_observations', busy_on_the_second_batch)
    observations = _observed(capture, NOW.timestamp() + 1, True)

    assert store.commit_name_observations(capture, observations) is None
    assert len(store.name_histories(record.id for record in records)) == 1


def test_the_store_lease_names_the_job_holding_it(store, monkeypatch):
    from daecore.observability import rolling
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope

    store.remember('Use `old.py`.', now=NOW)
    monkeypatch.setattr(rolling, 'STORE_LEASE_HOLDS', rolling.RollingWindow())

    with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['name-observation'], initiator=Initiator.SCHEDULER):
        capture_and_observe(store, NOW.timestamp() + 1, True)

    assert 'background name observation' in {entry['operation'] for entry in rolling.STORE_LEASE_HOLDS.entries()}


def test_a_failed_history_write_rolls_back_its_targets_rows_and_revision(store):
    from daecore.storage.database import DB_ERRORS

    store.remember('Use `old.py`.', now=NOW)
    connection = store.database._connection()
    connection.execute("CREATE TEMP TRIGGER reject_observation BEFORE INSERT ON name_observations "
                       "BEGIN SELECT RAISE(ABORT, 'observation refused'); END")
    try:
        with pytest.raises(DB_ERRORS, match='observation refused'):
            capture_and_observe(store, NOW.timestamp() + 1, True)
        assert store.database.name_targets() == ()
        assert store.database.name_history_revision() == 0
    finally:
        connection.execute('DROP TRIGGER reject_observation')
    assert capture_and_observe(store, NOW.timestamp() + 2, True) == 1


def test_cancellation_stops_capture_and_the_batches_still_to_come(store, monkeypatch):
    _one_name_per_batch(monkeypatch)
    store.remember('Use `old.py`.', now=NOW)
    store.remember('Use `another.py`.', now=NOW)
    with pytest.raises(InterruptedError, match='capture cancelled'):
        store.capture_name_targets(cancelled=lambda: True)
    capture = store.capture_name_targets()
    at = NOW.timestamp() + 1
    observed = NameObservation('workspace', 'cancelled-scan', 'boot', at, at + 1, 'a' * 64, True)
    connection = store.database._connection()
    # Cancel only after a real row has been committed by the first batch.
    def cancelled():
        return connection.execute('SELECT COUNT(*) FROM name_observations').fetchone()[0] > 0
    with pytest.raises(InterruptedError, match='publication cancelled'):
        store.commit_name_observations(capture, {target: (observed,) for target in capture.targets}, cancelled=cancelled)
    # The second batch never ran, and the round never closed.
    assert len(store.database.name_targets()) == 1 and store.database.name_history_revision() == 0
    marker = store.database.name_observation_markers(('workspace',))['workspace']
    assert marker.revision == 1 and marker.scan_id is None and marker.finished_at is None


def seed_imported_rows(store, record):
    """Rows an imported memory kept from before only owned memories' names were tracked.

    An ordinary round no longer captures an import, so a capture built for it by hand writes them."""
    basis = assertion_basis(record, store.subject_events_for_record(record.id),
                            store.database.undone_effects_for_record(record.id))
    targets = current_targets(record, basis)
    for at, present in ((1, True), (100, False), (101 + ABSENCE_SECONDS, False)):
        capture = replace(store.capture_name_targets(), targets=targets, histories=store.name_histories((record.id,)),
                          extracted=frozenset((target.record_id, target.assertion_id, target.key) for target in targets))
        capture_and_observe(store, basis.asserted_at + at, present, capture=capture)
    assert 'old.py' in current_flags(store, record.id)
    return basis


@pytest.mark.parametrize('change', ['unchanged', 'body', 'revoked'])
def test_rounds_leave_imports_alone_and_imports_remove_replaced_or_revoked_rows(tmp_path, monkeypatch, change):
    from daecore.memory.native_import import (
        discover_native_memory_sources,
        import_native_memory_sources,
        native_mirror_record_ids,
        remove_native_mirror,
    )
    from tests._helpers.native_import import _config, _grant_consent, _revoke_consent, _wire_home

    home = _wire_home(monkeypatch, tmp_path)
    directory = home / '.codex' / 'memories'
    directory.mkdir(parents=True)
    path = directory / 'MEMORY.md'
    path.write_text('## Instructions\n\nUse `old.py`.\n', encoding='utf-8')
    source, = discover_native_memory_sources(home)
    _grant_consent(source)
    config = _config(tmp_path)
    import_native_memory_sources(config, [source])
    with closing(MemoryStore(config)) as store:
        record, = store.list_records()
        basis = seed_imported_rows(store, record)
        prior = store.name_histories((record.id,))
        # An ordinary round neither captures the import nor touches the rows it kept: a stored name it left
        # out of extraction would otherwise read as one the rules no longer find, and lose its history.
        capture = store.capture_name_targets()
        assert capture.targets == ()
        # A stop request still ends a capture whose batches hold only imports.
        with pytest.raises(InterruptedError, match='capture cancelled'):
            store.capture_name_targets(cancelled=lambda: True)
        capture_and_observe(store, basis.asserted_at + 200 + ABSENCE_SECONDS, True, capture=capture)
        assert store.name_histories((record.id,)) == prior and len(store.database.name_targets()) == 1
    if change == 'revoked':
        ids = native_mirror_record_ids(config, source.consent_key)
        _revoke_consent(source)
        remove_native_mirror(config, source.consent_key, ids)
    else:
        if change == 'body':
            path.write_text('## Instructions\n\nUse `new.py`.\n', encoding='utf-8')
        refreshed, = discover_native_memory_sources(home)
        import_native_memory_sources(config, [refreshed])
    with closing(MemoryStore(config)) as store:
        if change == 'unchanged':
            assert store.name_histories((record.id,)) == prior
        else:
            assert store.name_histories((record.id,)) == {}
            assert store.database.name_targets() == ()
