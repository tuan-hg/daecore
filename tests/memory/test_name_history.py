"""Real canonical transactions preserve assertion history without edit effects."""
from contextlib import closing
from datetime import UTC, datetime, timedelta

import pytest

from daecore.memory.annotation_writes import annotate_record
from daecore.memory.correction import revert_correction, supersede_record
from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.correction_state import review_retirement
from daecore.memory.name_state import (
    ABSENCE_SECONDS,
    NameObservation,
    assertion_basis,
    current_targets,
    missing_workspaces,
)
from daecore.memory.records.remember import ReadoptionIntent
from daecore.memory.store import MemoryStore
from tests._helpers.memory_revisions import reviewed_revisions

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
    basis = assertion_basis(record, events)
    histories = store.name_histories((record_id,))
    return tuple(target.reference.value for target in current_targets(record, events)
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
    original = assertion_basis(record, store.subject_events_for_record(record.id))
    event = MemoryEvent(record_id=record.id, event_type=MemoryEventType.REAFFIRMED,
                        created_at=NOW + timedelta(days=2),
                        reason='memory-core.v6: active at lifecycle cutover',
                        metadata={'migration_id': 'memory-core.v6'})
    append_historical_events(store, [event])
    assert assertion_basis(store.get(record.id), store.subject_events_for_record(record.id)) == original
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
    assert assertion_basis(store.get(record.id), store.subject_events_for_record(record.id)).asserted_at == at.timestamp()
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
    assert store.invalidate_name_observations(captured) is None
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


def test_cancellation_stops_capture_and_rolls_back_a_partly_written_round(store):
    store.remember('Use `old.py`.', now=NOW)
    store.remember('Use `another.py`.', now=NOW)
    with pytest.raises(InterruptedError, match='capture cancelled'):
        store.capture_name_targets(cancelled=lambda: True)
    capture = store.capture_name_targets()
    at = NOW.timestamp() + 1
    observed = NameObservation('workspace', 'cancelled-scan', 'boot', at, at + 1, 'a' * 64, True)
    connection = store.database._connection()
    # Cancel only after a real row has been inserted in the open transaction.
    def cancelled():
        return connection.execute('SELECT COUNT(*) FROM name_observations').fetchone()[0] > 0
    with pytest.raises(InterruptedError, match='publication cancelled'):
        store.commit_name_observations(capture, {target: (observed,) for target in capture.targets}, cancelled=cancelled)
    assert store.database.name_targets() == () and store.database.name_history_revision() == 0


@pytest.mark.parametrize('change', ['unchanged', 'body', 'revoked'])
def test_imports_keep_unchanged_history_and_remove_replaced_or_revoked_evidence(tmp_path, monkeypatch, change):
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
    path = directory / 'raw_memories.md'
    path.write_text('## Instructions\n\nUse `old.py`.\n', encoding='utf-8')
    source, = discover_native_memory_sources(home)
    _grant_consent(source)
    config = _config(tmp_path)
    import_native_memory_sources(config, [source])
    with closing(MemoryStore(config)) as store:
        record, = store.list_records()
        basis = assertion_basis(record, store.subject_events_for_record(record.id))
        seed_flag(store, record.id, at=basis.asserted_at)
        prior = store.name_histories((record.id,))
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
            assert 'old.py' in current_flags(store, record.id)
        else:
            assert store.name_histories((record.id,)) == {}
            assert store.database.name_targets() == ()
            assert not current_flags(store, record.id)
