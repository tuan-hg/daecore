"""Targeted reference cleanup and independent request recovery."""
from __future__ import annotations

import json
import time
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from daecore.memory.canonical.reference_cleanup import indexed_reference_rows
from daecore.memory.canonical.reference_index import rebuild_reference_index
from daecore.memory.code_references import limits, rounds
from daecore.memory.forget import (
    FORGET_DELAY,
    ForgetSweepPartialError,
    execute_due_forgets,
    find_request,
    plan_forget,
    schedule_forget,
)
from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.schema import MemoryEvent
from daecore.memory.store import MemoryStore
from tests._helpers.annotations import make_annotation
from tests._helpers.name_rounds import publish_round

pytestmark = pytest.mark.usefixtures('frozen_forget_clock', 'forget_executor_authority')

_NOW = datetime(2026, 8, 29, 12, tzinfo=UTC)
_DUE = _NOW + FORGET_DELAY + timedelta(seconds=1)


def _config(root):
    return SimpleNamespace(
        repo_root=root / 'project',
        memory_root=root / 'home' / 'memory',
    )


def _remember(store, content, **kwargs):
    return store.remember(content, now=_NOW, **kwargs).record


def _citation_of(target) -> dict:
    return {
        'edge_id': 'edge_' + 'c' * 64, 'target_id': target.id,
        'target_binding': {'incarnation_id': target.incarnation_id, 'content_revision': target.correction_revision_identity},
        'source_quote': None, 'source_span': None, 'target_quote': None, 'target_span': None,
        'at': '2026-08-29T12:00:00Z',
    }


def _schedule(config, record):
    return schedule_forget(
        config, plan_forget(config, reference=record.id), now=_NOW,
    )


def test_one_history_larger_than_sql_parameter_limit_can_be_forgotten(tmp_path, monkeypatch):
    config = _config(tmp_path)
    store = MemoryStore(config)
    target = _remember(store, 'target with a long history')
    survivor = _remember(store, 'surviving referenced memory')
    conn = store.database._connection()
    variable_limit = next(int(row[0].split('=')[1]) for row in conn.execute('PRAGMA compile_options')
                          if row[0].startswith('MAX_VARIABLE_NUMBER='))
    count = variable_limit + 1
    with store._locked():
        # Generate valid event identities inside the real encrypted driver so
        # the regression itself never constructs an unbounded Python list.
        conn.execute(
            "WITH RECURSIVE sequence(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM sequence WHERE n < ?) "
            "INSERT INTO events(event_id, record_id, event_type, created_at, reason, schema_version, payload) "
            "SELECT 'evt_' || printf('%064x', n), record_id, event_type, created_at, reason, schema_version, "
            "json_set(payload, '$.event_id', 'evt_' || printf('%064x', n), '$.metadata.peer', ?) "
            "FROM sequence CROSS JOIN (SELECT * FROM events WHERE record_id=? LIMIT 1)",
            (count, survivor.id, target.id),
        )
        conn.execute(
            "INSERT INTO durable_reference_index(owner_kind, owner_id, owner, target_id) "
            "SELECT 'event', event_id, 'structure', ? FROM events WHERE record_id=?",
            (survivor.id, target.id),
        )
        conn.commit()
    history_size = conn.execute('SELECT COUNT(*) FROM events WHERE record_id=?', (target.id,)).fetchone()[0]
    assert history_size > variable_limit
    # Run the full planning proof against the populated store on a fixed clock.
    # Selection and store admission must see the same monotonic deadline.
    instant = time.monotonic()
    with monkeypatch.context() as clock:
        clock.setattr(time, 'monotonic', lambda: instant)
        plan = plan_forget(config, reference=target.id)
    schedule_forget(config, plan, now=_NOW)
    result = execute_due_forgets(config, now=_DUE, store=store)
    assert len(result) == 1
    assert result[0].events_deleted == history_size
    assert conn.execute('SELECT COUNT(*) FROM events WHERE record_id=?', (target.id,)).fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM durable_reference_index WHERE owner_kind='event' AND target_id=?",
                        (survivor.id,)).fetchone()[0] == 0
    assert store.get(target.id) is None and store.get(survivor.id) is not None
    store.close()


@pytest.mark.parametrize('staged', (True, False), ids=('staged', 'not-yet-reached'))
def test_a_forget_between_name_batches_leaves_nothing_behind(tmp_path, monkeypatch, staged):
    """A forget between a round's batches erases the memory's names and stops the round, to run again, whether
    or not it had staged them yet: it can write nothing about an erased memory."""
    monkeypatch.setattr(limits, 'ROUND_BATCH_ROWS', 1)
    monkeypatch.setattr(limits, 'ROUND_BATCH_PAUSE_SECONDS', 0)
    config = _config(tmp_path)
    store = MemoryStore(config)
    for name in ('first', 'second'):
        _remember(store, f'Use `{name}.py`.')
    capture = store.capture_name_targets()
    (written, *_), (reached_later, *_) = rounds.round_batches((t.record_id, 1, t) for t in capture.targets)
    erased = written if staged else reached_later
    _schedule(config, store.get(erased.record_id))
    # Each step of a round first asks whether to stop: the fifth, before the second batch, runs the forget.
    checks = iter([False] * 4 + [True])

    def between():
        if next(checks, False):
            assert len(execute_due_forgets(config, now=_DUE, store=store)) == 1
        return False

    report = publish_round(store, _NOW.timestamp() + 1, True, capture=capture, cancelled=between)
    # An ordinary retry, never a miscount.
    assert not report.published and not report.missing and not report.unexpected
    assert store.database.name_published_round() is None
    assert store.get(erased.record_id) is None
    conn = store.database._connection()
    for table in ('name_targets', 'name_round_assertions', 'name_round_dropped', 'name_reviews'):
        assert conn.execute(f'SELECT COUNT(*) FROM {table} WHERE record_id=?', (erased.record_id,)).fetchone()[0] == 0
    # No row is left without its name.
    assert conn.execute('SELECT COUNT(*) FROM name_rows WHERE target_id NOT IN (SELECT target_id FROM name_targets)'
                        ).fetchone()[0] == 0
    store.close()


def test_erasure_scrubs_record_and_event_references_via_reverse_index(tmp_path):
    config = _config(tmp_path)
    store = MemoryStore(config)
    target = _remember(store, 'target')
    survivor = _remember(
        store,
        'survivor',
        evidence={'related': target.id},
        metadata={
            'annotations': [make_annotation(f'note names {target.id}', at='2026-08-29T12:00:00Z')],
        },
    )
    event = MemoryEvent(
        record_id=survivor.id,
        event_type=MemoryEventType.REAFFIRMED,
        reason=f'operator cited {target.id}',
        metadata={'merge_targets': [target.id]},
    )
    with store._locked():
        store.database.commit_correction([], [event], enqueue_projection=False)
    _schedule(config, target)

    execute_due_forgets(config, now=_DUE, store=store)

    restored = store.get(survivor.id)
    assert restored.evidence == {}
    # A note naming the erased memory is the user's own text, kept verbatim.
    assert restored.metadata['annotations'][0]['content'] == f'note names {target.id}'
    event_row = store.database._connection().execute(
        'SELECT reason, payload FROM events WHERE event_id = ?',
        (event.event_id,),
    ).fetchone()
    assert target.id not in str(event_row['reason'])
    assert '[erased-memory-reference]' in str(event_row['reason'])
    assert target.id not in str(event_row['payload'])
    conn = store.database._connection()
    # Only the kept note still names it, as text no erasure rewrites.
    assert [tuple(row) for row in conn.execute(
        'SELECT owner_kind, owner_id, owner FROM durable_reference_index WHERE target_id = ?', (target.id,),
    )] == [('record', survivor.id, 'written')]
    expected = {('record', str(row[0]), *reference) for row in conn.execute('SELECT id, document FROM records')
                for reference in indexed_reference_rows(json.loads(row[1]))}
    expected |= {('event', str(row[0]), *reference) for row in conn.execute('SELECT event_id, payload FROM events')
                 for reference in indexed_reference_rows(json.loads(row[1]), event=True)}
    assert {tuple(row) for row in conn.execute(
        'SELECT owner_kind, owner_id, owner, target_id, target_incarnation_id FROM durable_reference_index')} == expected


@pytest.mark.parametrize('merged', [False, True], ids=['supersede', 'merge'])
def test_forgetting_corrected_memories_leaves_the_winner_counting_them(tmp_path, merged):
    """The surviving winner keeps the correction's reason and a count of the targets whose identities were erased."""
    from daecore.memory.correction import merge_records, supersede_record
    from daecore.memory.correction_request import CorrectionRequest, Replacement
    from tests._helpers.memory_revisions import reviewed_revisions

    config = _config(tmp_path)
    store = MemoryStore(config)
    targets = [_remember(store, 'The interval is daily.')]
    if merged:
        targets.append(_remember(store, 'Run it once a day.'))
    winner = _remember(store, 'The interval is weekly.', _pending_winner_for=targets[0].id)
    correct = merge_records if merged else supersede_record
    correction = correct(store, [target.id for target in targets] if merged else targets[0].id, CorrectionRequest(
        reason='The schedule changed.', expected_revisions=reviewed_revisions(store, [target.id for target in targets]),
        now=_NOW,
    ), replacement=Replacement(winner, created=True, activate=True))

    for forgotten, target in enumerate(targets, start=1):
        _schedule(config, target)
        execute_due_forgets(config, now=_DUE, store=store)

        remaining = [later.id for later in targets[forgotten:]]
        (group,) = store.database.forgotten_predecessors(winner.id)
        assert group['correction_id'] == correction['correction_id'] and group['reason'] == 'The schedule changed.'
        assert group['replaced_forgotten'] == forgotten and group['visible_predecessors'] == len(remaining)
        assert set(store.database.replaced_memories(winner.id)) == set(remaining)


def test_erasure_does_not_scan_unrelated_record_payloads(tmp_path):
    config = _config(tmp_path)
    store = MemoryStore(config)
    target = _remember(store, 'bounded target')
    for index in range(100):
        _remember(store, f'unrelated {index}')
    _schedule(config, target)
    statements: list[str] = []
    store.database._connection().set_trace_callback(statements.append)

    execute_due_forgets(config, now=_DUE, store=store)

    store.database._connection().set_trace_callback(None)
    normalized = [' '.join(statement.lower().split()) for statement in statements]
    assert not any(
        statement.startswith('select id, payload from records')
        and ' where ' not in statement
        for statement in normalized
    )


def test_erasure_finds_a_malformed_citation_in_a_held_record(tmp_path):
    from contextlib import closing

    from daecore.memory.canonical.record_holds import PayloadFailure, create_hold, payload_sha256

    config = _config(tmp_path)
    with closing(MemoryStore(config)) as store:
        target = _remember(store, 'target with a damaged citation')
        survivor = _remember(store, f'Exact body quoting {target.id}.')
        citation = {**_citation_of(target), 'target_id': [target.id]}
        payload = {**survivor.to_dict(), 'origin': 'invalid-origin', 'citations': [citation]}
        raw = json.dumps(payload)
        conn = store.database._connection()
        with store._locked():
            conn.execute('UPDATE records SET payload=? WHERE id=?', (raw, survivor.id))
            create_hold(conn, record_id=survivor.id, raw_payload=raw,
                        failure=PayloadFailure('payload_schema_invalid', survivor.schema_version),
                        current_runtime_identity='erasure-test')
            conn.execute("DELETE FROM runtime_state WHERE key='durable_reference_index_revision'")
            rebuild_reference_index(conn)
            conn.commit()
        assert conn.execute(
            'SELECT owner FROM durable_reference_index WHERE owner_id=? AND target_id=?',
            (survivor.id, target.id),
        ).fetchone()[0] == 'body'
        _schedule(config, target)

        execute_due_forgets(config, now=_DUE, store=store)

        remaining = conn.execute('SELECT payload FROM records WHERE id=?', (survivor.id,)).fetchone()[0]
        held = json.loads(remaining)
        assert held['content'] == survivor.content and held['origin'] == 'invalid-origin'
        assert held['citations'] == []
        assert conn.execute('SELECT payload_sha256 FROM record_holds WHERE record_id=?',
                            (survivor.id,)).fetchone()[0] == payload_sha256(remaining)
        assert store.get(target.id) is None
        # The held body still quotes it, as text no erasure rewrites.
        assert [tuple(row) for row in conn.execute('SELECT owner_id, owner FROM durable_reference_index '
                                                   'WHERE target_id=?', (target.id,))] == [(survivor.id, 'written')]


def test_erasure_removes_a_held_record_s_citation_rows_for_the_erased_memory(tmp_path):
    """A held payload is rewritten in place, so its citation rows naming the
    erased memory are removed with it and no derived row keeps that id."""
    from contextlib import closing

    from daecore.memory.canonical.record_holds import PayloadFailure, create_hold
    from daecore.memory.records.citations import CitationInput

    config = _config(tmp_path)
    with closing(MemoryStore(config)) as store:
        target = _remember(store, 'evidence that will be forgotten')
        kept = _remember(store, 'evidence that stays')
        survivor = _remember(store, 'A claim resting on both pieces of evidence.',
                             citations=(CitationInput(target.id), CitationInput(kept.id)))
        conn = store.database._connection()
        stored = json.loads(conn.execute('SELECT payload FROM records WHERE id=?', (survivor.id,)).fetchone()[0])
        raw = json.dumps({**stored, 'origin': 'invalid-origin'})
        with store._locked():
            conn.execute('UPDATE records SET payload=? WHERE id=?', (raw, survivor.id))
            create_hold(conn, record_id=survivor.id, raw_payload=raw,
                        failure=PayloadFailure('payload_schema_invalid', survivor.schema_version),
                        current_runtime_identity='erasure-test')
            conn.commit()
        cited = 'SELECT target_id FROM canonical_citations WHERE holder_id=?'
        assert {row[0] for row in conn.execute(cited, (survivor.id,))} == {target.id, kept.id}
        _schedule(config, target)

        execute_due_forgets(config, now=_DUE, store=store)

        assert [row[0] for row in conn.execute(cited, (survivor.id,))] == [kept.id]
        held = json.loads(conn.execute('SELECT payload FROM records WHERE id=?', (survivor.id,)).fetchone()[0])
        assert held['origin'] == 'invalid-origin'
        assert [entry['target_id'] for entry in held['citations']] == [kept.id]


@pytest.mark.parametrize('damage', ['none', 'listed-target', 'object-in-targets', 'text-count'])
def test_damaged_metadata_on_a_held_memory_does_not_block_reference_erasure(tmp_path, damage):
    """Erasure scrubs a held body without interpreting its arbitrary metadata as a correction."""
    from contextlib import closing

    from daecore.memory.canonical.record_holds import PayloadFailure, create_hold, payload_sha256

    config = _config(tmp_path)
    with closing(MemoryStore(config)) as store:
        target = _remember(store, 'The interval is daily.')
        winner = _remember(store, 'The interval is weekly.')
        provenance = {'reason': 'The schedule changed.', 'correction_id': 'corr_' + 'c' * 64,
                      'at': '2026-08-29T12:00:00Z', 'target_id': target.id}
        if damage == 'listed-target':
            provenance['target_id'] = [target.id]
        elif damage == 'object-in-targets':
            del provenance['target_id']
            provenance['target_ids'] = [{'id': target.id}]
        elif damage == 'text-count':
            provenance['forgotten_targets'] = '1'
        payload = {**winner.to_dict(), 'origin': 'invalid-origin',
                   'metadata': {'old_correction': provenance}}
        raw = json.dumps(payload)
        conn = store.database._connection()
        with store._locked():
            conn.execute('UPDATE records SET payload=? WHERE id=?', (raw, winner.id))
            create_hold(conn, record_id=winner.id, raw_payload=raw,
                        failure=PayloadFailure('payload_schema_invalid', winner.schema_version),
                        current_runtime_identity='erasure-test')
            conn.execute("DELETE FROM runtime_state WHERE key='durable_reference_index_revision'")
            rebuild_reference_index(conn)
            conn.commit()
        _schedule(config, target)

        execute_due_forgets(config, now=_DUE, store=store)

        assert store.get(target.id) is None
        remaining = conn.execute('SELECT payload FROM records WHERE id=?', (winner.id,)).fetchone()[0]
        held = json.loads(remaining)
        assert held['content'] == winner.content and held['origin'] == 'invalid-origin'
        assert target.id not in remaining
        assert conn.execute('SELECT payload_sha256 FROM record_holds WHERE record_id=?',
                            (winner.id,)).fetchone()[0] == payload_sha256(remaining)
        stamped = held['metadata']['old_correction']
        assert stamped.get('forgotten_targets') == ('1' if damage == 'text-count' else None)
        assert stamped['reason'] == 'The schedule changed.'


def test_erasure_refuses_when_an_indexed_citation_event_cannot_be_decoded(tmp_path):
    from contextlib import closing

    from daecore.memory.canonical.errors import MemoryStoreIntegrityError
    from daecore.memory.records.citations import CitationInput

    config = _config(tmp_path)
    with closing(MemoryStore(config)) as store:
        target = _remember(store, 'Evidence retained by a damaged event.')
        survivor = _remember(store, 'A citing body.', citations=(CitationInput(target.id),))
        event = next(event for event in store.subject_events_for_record(survivor.id)
                     if event.event_type is MemoryEventType.CITATIONS_CHANGED)
        payload = event.to_dict()
        payload['metadata']['added'][0]['target_id'] = [target.id]
        conn = store.database._connection()
        with store._locked():
            conn.execute('UPDATE events SET payload=? WHERE event_id=?', (json.dumps(payload), event.event_id))
            conn.execute("DELETE FROM runtime_state WHERE key='durable_reference_index_revision'")
            rebuild_reference_index(conn)
            conn.commit()
        assert conn.execute('SELECT owner FROM durable_reference_index WHERE owner_id=? AND target_id=?',
                            (event.event_id, target.id)).fetchone()[0] == 'body'

        with pytest.raises(MemoryStoreIntegrityError, match='event.*cannot be decoded'):
            store.database.commit_erasure({target.id: target.incarnation_id})

        assert store.get(target.id) is not None
        assert store.get(survivor.id).citations == survivor.citations
        assert json.loads(conn.execute('SELECT payload FROM events WHERE event_id=?',
                                       (event.event_id,)).fetchone()[0]) == payload


@pytest.mark.parametrize('held', [False, True, 'missing_created', 'missing_pending', 'malformed_pending'],
                         ids=['readable', 'held', 'held-missing-date', 'held-missing-pending', 'held-bad-pending'])
def test_erasing_a_target_unlinks_its_pending_winner_without_publishing_it(tmp_path, held):
    from daecore.memory.canonical.record_holds import PayloadFailure, create_hold, payload_sha256
    from daecore.memory.canonical.reference_cleanup import scrub_record_references

    config = _config(tmp_path)
    store = MemoryStore(config)
    target = _remember(store, 'The claim being corrected.')
    pending = _remember(store, 'Uncommitted replacement.', _pending_winner_for=target.id)
    carried, changed = scrub_record_references(pending.to_dict(), {target.id})
    assert changed and carried['pending_winner_for'] is None
    assert carried['invalid_at'] == carried['created_at']
    _schedule(config, target)
    connection = store.database._connection()
    if held:
        malformed = json.loads(connection.execute('SELECT payload FROM records WHERE id=?', (pending.id,)).fetchone()[0])
        malformed['origin'] = 'invalid-origin'
        if held == 'missing_created':
            malformed.pop('created_at')
        elif held == 'missing_pending':
            malformed.pop('pending_winner_for')
        elif held == 'malformed_pending':
            malformed['pending_winner_for'] = [target.id]
        raw = json.dumps(malformed)
        with store._locked():
            connection.execute('UPDATE records SET payload = ? WHERE id = ?', (raw, pending.id))
            create_hold(connection, record_id=pending.id, raw_payload=raw,
                        failure=PayloadFailure('payload_schema_invalid', pending.schema_version),
                        current_runtime_identity='erasure-test')
            connection.commit()
    execute_due_forgets(config, now=_DUE, store=store)
    row = connection.execute(
        'SELECT payload, document, closing_operation_key, pending_winner_for, invalid_at, created_at FROM records WHERE id=?',
        (pending.id,),
    ).fetchone()
    assert row['pending_winner_for'] is None and row['invalid_at'] == row['created_at']
    if held:
        survivor = json.loads(row['payload'])
        assert survivor['pending_winner_for'] is None and 'invalid_at' not in survivor
        assert json.loads(row['document'])['invalid_at'] == row['created_at']
        if held == 'missing_created':
            assert 'created_at' not in survivor, 'erasure must not repair unrelated damaged payload fields'
        else:
            assert survivor['created_at'] == row['created_at']
        assert survivor['content'] == pending.content and survivor['origin'] == 'invalid-origin'
        assert connection.execute(
            'SELECT payload_sha256 FROM record_holds WHERE record_id = ?', (pending.id,),
        ).fetchone()[0] == payload_sha256(row['payload'])
    else:
        survivor = store.get(pending.id)
        assert survivor.content == pending.content
        assert survivor.pending_winner_for is None
        assert not survivor.is_current and survivor.invalid_at == survivor.created_at
    assert connection.execute('SELECT kind FROM correction_operations WHERE operation_key=?',
                              (row['closing_operation_key'],)).fetchone()[0] == 'abandon'
    assert store.database._connection().execute(
        'SELECT COUNT(*) FROM durable_reference_index WHERE target_id = ?', (target.id,),
    ).fetchone()[0] == 0


def test_one_failed_request_does_not_starve_a_later_due_request(
    tmp_path, monkeypatch,
):
    config = _config(tmp_path)
    store = MemoryStore(config)
    first = _remember(store, 'first request')
    second = _remember(store, 'second request')
    first_request = _schedule(config, first)
    second_request = _schedule(config, second)
    from tests._helpers.sql_faults import fail_after_write

    fail_after_write(monkeypatch, store.database,
                     matches=lambda sql, params: sql.startswith('DELETE FROM records ') and first.id in params,
                     error=OSError('first request failed'))
    with pytest.raises(ForgetSweepPartialError):
        execute_due_forgets(config, now=_DUE, store=store)

    assert find_request(config, first_request.request_id).status == 'executing'
    assert find_request(config, second_request.request_id).status == 'completed'
    assert store.get(first.id) is not None
    assert store.get(second.id) is None


def test_erasure_does_not_copy_unrelated_malformed_held_state_into_columns(tmp_path):
    from daecore.memory.canonical.record_holds import PayloadFailure, create_hold, payload_sha256

    config = _config(tmp_path)
    store = MemoryStore(config)
    target = _remember(store, 'An erased link target.')
    survivor = _remember(store, 'A quarantined survivor.', evidence={'related': [target.id]})
    _schedule(config, target)
    connection = store.database._connection()
    stored = connection.execute('SELECT payload, updated_at FROM records WHERE id=?', (survivor.id,)).fetchone()
    raw = json.dumps({**json.loads(stored['payload']), 'updated_at': 'not-a-time'})
    with store._locked():
        connection.execute('UPDATE records SET payload=? WHERE id=?', (raw, survivor.id))
        create_hold(connection, record_id=survivor.id, raw_payload=raw,
                    failure=PayloadFailure('payload_schema_invalid', survivor.schema_version),
                    current_runtime_identity='erasure-test')
        connection.commit()
    execute_due_forgets(config, now=_DUE, store=store)
    row = connection.execute(
        'SELECT r.invalid_at, r.updated_at, r.payload, h.payload_sha256 FROM records r '
        'JOIN record_holds h ON h.record_id=r.id WHERE r.id=?', (survivor.id,),
    ).fetchone()
    assert row['invalid_at'] is None and row['updated_at'] == stored['updated_at']
    assert row['payload_sha256'] == payload_sha256(row['payload'])
    payload = json.loads(row['payload'])
    assert payload['evidence']['related'] == [] and payload['updated_at'] == 'not-a-time'


def test_erasure_keeps_a_survivor_alternate_phrasing_that_quotes_the_erased_id(tmp_path):
    """A wording is a memory body; ordinary forget never rewrites one."""
    from daecore.memory.records.contracts import ALTERNATE_PHRASINGS_KEY

    config = _config(tmp_path)
    store = MemoryStore(config)
    target = _remember(store, 'target')
    wording = f'see {target.id} for the trap'
    survivor = _remember(
        store,
        'survivor',
        evidence={'related': [target.id]},
        metadata={ALTERNATE_PHRASINGS_KEY: [wording, target.id]},
    )
    _schedule(config, target)

    execute_due_forgets(config, now=_DUE, store=store)

    restored = store.get(survivor.id)
    assert restored.evidence['related'] == []
    assert restored.metadata[ALTERNATE_PHRASINGS_KEY] == [wording, target.id]


def test_erasure_commit_rolls_back_cleanup_and_deletion_after_sql_failure(tmp_path, monkeypatch):
    from daecore.memory.records.citations import CitationInput
    from tests._helpers.sql_faults import fail_after_write

    store = MemoryStore(_config(tmp_path))
    try:
        target = _remember(store, 'A memory whose erasure must be atomic.')
        survivor = _remember(
            store, 'A surviving memory with a reference.', evidence={'related': [target.id]},
            citations=(CitationInput(target.id),),
            metadata={'annotations': [make_annotation('A retained note.', at='2026-08-29T12:00:00Z')]},
        )
        observations = {record.id: store.observe(record.id) for record in (target, survivor)}
        events = store.list_events()
        targets = {target.id: target.incarnation_id}
        with store._locked(), monkeypatch.context() as fault:
            fail_after_write(fault, store.database,
                             matches=lambda sql, _params: sql.startswith('DELETE FROM records '),
                             error=OSError('injected erasure failure after deletion'))
            with pytest.raises(OSError, match='injected erasure failure after deletion'):
                store.database.commit_erasure(targets, erasure_generation=1)
        assert {identity: store.observe(identity) for identity in observations} == observations
        assert store.list_events() == events
        assert store.database.erasure_generation_floor() == 0
        assert store.database._connection().execute(
            "SELECT COUNT(*) FROM projection_outbox WHERE op='delete'",
        ).fetchone()[0] == 0

        with store._locked():
            removed = store.database.commit_erasure(targets, erasure_generation=1)
        assert removed.records_deleted == 1
        assert removed.events_deleted == sum(event.record_id == target.id for event in events)
        assert store.get(target.id) is None
        kept = store.get(survivor.id)
        assert kept.evidence['related'] == [] and kept.citations == []
        assert kept.metadata['annotations'][0]['content'] == 'A retained note.'
        assert store.database.erasure_generation_floor() == 1
    finally:
        store.close()
