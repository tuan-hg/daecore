"""Exact erasure selection differs from serving eligibility, never from filter meaning."""
from __future__ import annotations

import json
from contextlib import closing, contextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from daecore.memory.erasure_selection import ForgetError, decode_filter
from daecore.memory.filter_request import compile_filters
from daecore.memory.forget import (
    execute_due_forgets,
    find_request,
    list_requests,
    plan_forget,
    schedule_forget,
)
from daecore.memory.records.authorship import MemoryAuthor
from daecore.memory.records.schema import MemoryEvent
from daecore.memory.store import MemoryStore
from daecore.server.reads.exact import Request, fetch_stats, read_exact_page
from daecore.server.scoping import CorpusWorkspaceSelection
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.records import commit_test_records, make_record

pytestmark = pytest.mark.usefixtures('frozen_forget_clock', 'forget_executor_authority')
_NOW = datetime(2026, 8, 29, 12, tzinfo=UTC)


@pytest.fixture
def population(tmp_path):
    config = SimpleNamespace(repo_root=tmp_path / 'project', memory_root=tmp_path / 'home' / 'memory')
    with closing(MemoryStore(config)) as store:
        yield config, store


@pytest.mark.parametrize('filters,expected', [
    ({'created_by': {'client': 'cursor', 'model': 'Example Model'}}, {'a'}),
    ({'contributed_by': {'client': 'cursor', 'model': 'Example Model', 'action': 'annotated'}}, {'b'}),
    ({'contains': 'as_of', 'match': 'phrase'}, {'a'}),
    ({'recorded_from': '2026-08-29', 'recorded_to': '2026-08-29'}, {'a'}),
    ({'lifecycle': 'active', 'tier': 'short'}, {'a', 'b'}),
])
def test_filters_agree_with_browse_and_statistics_without_an_index(population, filters, expected):
    config, store = population
    records = {
        'a': make_record('as_of is a literal identifier', created_at=_NOW, updated_at=_NOW,
                         dormant_at=datetime(2100, 1, 1, tzinfo=UTC)),
        'b': make_record('as of uses separate words', created_at=_NOW-timedelta(days=1), updated_at=_NOW,
                         dormant_at=datetime(2100, 1, 1, tzinfo=UTC)),
    }
    events = [
        MemoryEvent(record_id=records['a'].id, event_type='created', created_at=_NOW,
                    metadata={'client': 'cursor', 'model': 'Example Model'}),
        MemoryEvent(record_id=records['b'].id, event_type='created', created_at=_NOW,
                    metadata={'client': 'cursor', 'model': 'different'}),
    ]
    store.database.commit_record_events(list(records.values()), events)
    from daecore.memory.annotation_writes import annotate_record

    annotate_record(store, records['b'].id, content='Matched note.', author=MemoryAuthor(client='cursor', model='Example Model'), now=_NOW,
        expected_revisions=reviewed_revisions(store, records['b'].id),
    )
    # Different events must not combine into one contributor match.
    annotate_record(store, records['a'].id, content='One contributor.', author=MemoryAuthor(client='cursor', model='different'), now=_NOW,
        expected_revisions=reviewed_revisions(store, records['a'].id),
    )
    annotate_record(store, records['a'].id, content='Another contributor.', author=MemoryAuthor(client='other', model='Example Model'), now=_NOW,
        expected_revisions=reviewed_revisions(store, records['a'].id),
    )
    compiled = compile_filters({'id_prefix': ['mem_'], **filters}, resolve_workspace=lambda value: value)
    deps = dict(searcher=None, memory_database=store.database, selection=CorpusWorkspaceSelection.pinned(),
                policy_snapshot=lambda: {'consent': {}, 'registry': {'workspaces': []}})
    expected_ids = {records[key].id for key in expected}
    assert {match.id for match in read_exact_page(Request(compiled), **deps).matches} == expected_ids
    stats = fetch_stats(Request(compiled), **deps)
    assert stats['complete'] and stats['totals']['mem_'] == len(expected_ids)
    plan = plan_forget(config, filters=filters, now=_NOW)
    assert set(plan.record_ids) == expected_ids
    assert plan.direct_match_count == len(expected_ids) and plan.historical_count == 0


@pytest.mark.parametrize('undo', [False, True])
def test_contributor_reads_follow_the_decision_even_without_a_writer_on_its_timeline_entry(population, undo):
    from daecore.memory.correction import revert_correction, supersede_record
    from daecore.memory.correction_request import CorrectionRequest

    config, store = population
    target = store.remember('The bridge opens at six.', now=_NOW).record
    author = MemoryAuthor(client='editor', model='Editor Model', session='episode')
    correction = supersede_record(store, target.id, CorrectionRequest(
        reason='The opening time is unknown.', author=author, now=_NOW,
        expected_revisions=reviewed_revisions(store, target.id)))
    if undo:
        revert_correction(store, correction['correction_id'], author=author, now=_NOW)
    conn = store.database._connection()
    with conn:
        conn.execute("UPDATE events SET payload=json_remove(payload,'$.metadata.client','$.metadata.model',"
                     "'$.metadata.session') WHERE record_id=? AND event_type=?", (
                         target.id, 'correction_reverted' if undo else 'superseded'))
    filters = {'state': 'all', 'contributed_by': {
        'client': author.client, 'model': author.model, 'action': 'reverted' if undo else 'corrected'}}
    request = Request(compile_filters({'id_prefix': ['mem_'], **filters}, resolve_workspace=lambda value: value))
    deps = dict(searcher=None, memory_database=store.database, selection=CorpusWorkspaceSelection.pinned(),
                policy_snapshot=lambda: {'consent': {}, 'registry': {'workspaces': []}})
    assert {match.id for match in read_exact_page(request, **deps).matches} == {target.id}
    stats = fetch_stats(request, **deps)
    assert stats['complete'] and stats['totals']['mem_'] == 1
    plan = plan_forget(config, filters=filters, now=_NOW)
    assert plan.direct_match_count == 1 and set(plan.record_ids) == {target.id}


@pytest.mark.parametrize('filters', [{'lifecycle': 'active'}, {'tier': 'short'}])
def test_a_lifecycle_or_tier_filter_selects_current_memories_in_any_state(population, filters):
    """A retired memory keeps deadlines it no longer follows; browse, statistics and forget read them alike."""
    config, store = population
    current = make_record('current wording', created_at=_NOW, updated_at=_NOW, dormant_at=datetime(2100, 1, 1, tzinfo=UTC))
    retired = make_record('older wording', created_at=_NOW, updated_at=_NOW, successor=current, invalid_at=_NOW,
                          dormant_at=datetime(2100, 1, 1, tzinfo=UTC))
    commit_test_records(store.database, [current, retired])
    filters = {'state': 'all', **filters}
    compiled = compile_filters({'id_prefix': ['mem_'], **filters}, resolve_workspace=lambda value: value)
    deps = dict(searcher=None, memory_database=store.database, selection=CorpusWorkspaceSelection.pinned(),
                policy_snapshot=lambda: {'consent': {}, 'registry': {'workspaces': []}})
    assert {match.id for match in read_exact_page(Request(compiled), **deps).matches} == {current.id}
    assert fetch_stats(Request(compiled), **deps)['totals']['mem_'] == 1
    plan = plan_forget(config, filters=filters, now=_NOW)
    # The retired wording goes as history of the memory that matched, never as a match of its own.
    assert (plan.direct_match_count, plan.historical_count) == (1, 1)
    assert set(plan.record_ids) == {current.id, retired.id}


def test_a_forget_date_filter_selects_local_days_as_browse_does(population, monkeypatch):
    from datetime import timezone

    from daecore import time_utils
    from daecore.local_zone import tzinfo_zone

    config, store = population
    local = time_utils.LocalCalendar(tzinfo_zone(timezone(timedelta(hours=-5))))
    monkeypatch.setattr(time_utils, 'calendar', lambda: local)
    # Saved at 21:30 on August 28 there, which is August 29 in UTC.
    saved = datetime(2026, 8, 29, 2, 30, tzinfo=UTC)
    evening = make_record('saved in the evening there', created_at=saved, updated_at=saved,
                          dormant_at=datetime(2100, 1, 1, tzinfo=UTC))
    store.database.commit_record_events([evening], [MemoryEvent(record_id=evening.id, event_type='created',
                                                               created_at=saved, metadata={})])
    filters = {'recorded_from': '2026-08-28', 'recorded_to': '2026-08-28'}
    compiled = compile_filters({'id_prefix': ['mem_'], **filters}, resolve_workspace=lambda value: value,
                               calendar=local)
    deps = dict(searcher=None, memory_database=store.database, selection=CorpusWorkspaceSelection.pinned(),
                policy_snapshot=lambda: {'consent': {}, 'registry': {'workspaces': []}})
    assert {match.id for match in read_exact_page(Request(compiled), **deps).matches} == {evening.id}
    assert set(plan_forget(config, filters=filters, now=_NOW).record_ids) == {evening.id}
    with pytest.raises(ForgetError, match='no owned memory matches'):
        plan_forget(config, filters={'recorded_from': '2026-08-29', 'recorded_to': '2026-08-29'}, now=_NOW)


def test_a_stored_tier_this_version_cannot_read_belongs_to_neither_tier(population):
    """A retired pin is neither short nor long, so a tier erasure refuses rather than choose."""
    config, store = population
    pinned = make_record('pinned before pins were retired', dormant_at=datetime(2100, 1, 1, tzinfo=UTC))
    ordinary = make_record('ordinary short memory', dormant_at=datetime(2100, 1, 1, tzinfo=UTC))
    commit_test_records(store.database, [pinned, ordinary])
    conn = store.database._connection()
    conn.execute("UPDATE records SET tier_mode='pinned_long' WHERE id=?", (pinned.id,))
    conn.commit()
    deps = dict(searcher=None, memory_database=store.database, selection=CorpusWorkspaceSelection.pinned(),
                policy_snapshot=lambda: {'consent': {}, 'registry': {'workspaces': []}})
    for tier, expected in (('short', {ordinary.id}), ('long', set())):
        compiled = compile_filters({'id_prefix': ['mem_'], 'tier': tier}, resolve_workspace=lambda value: value)
        assert {match.id for match in read_exact_page(Request(compiled), **deps).matches} == expected
        with pytest.raises(ForgetError, match='tier membership is unknown for 1 record'):
            plan_forget(config, filters={'tier': tier}, now=_NOW)
    assert plan_forget(config, reference=pinned.id, now=_NOW).record_ids == (pinned.id,)
    # Statistics say they could not read a record instead of failing outright.
    stats = fetch_stats(Request(compile_filters({'id_prefix': ['mem_']}, resolve_workspace=lambda value: value)), **deps)
    assert not stats['complete'] and stats['reason'] == 'a memory record could not be read'


def test_a_stored_pin_event_is_an_integrity_failure_of_that_record(population):
    """The retired pin event cannot be read as automatic; its record's history fails as the store's own error."""
    from daecore.memory.canonical.errors import MemoryStoreIntegrityError
    from tests._helpers.evidence_ids import evt_ref

    _config, store = population
    pinned = make_record('pinned before pins were retired')
    other = make_record('unrelated memory')
    commit_test_records(store.database, [pinned, other])
    conn = store.database._connection()
    columns = [row[1] for row in conn.execute('PRAGMA table_info(events)') if row[1] != 'rowid']
    row = dict(conn.execute("SELECT * FROM events WHERE record_id=? AND event_type='created'", (pinned.id,)).fetchone())
    payload = json.loads(row['payload'])
    payload.update(event_id=evt_ref('pin'), event_type='tier_mode_changed', metadata={'tier_mode': 'pinned_long'})
    row.update(event_id=evt_ref('pin'), event_type='tier_mode_changed', payload=json.dumps(payload))
    conn.execute(f"INSERT INTO events ({','.join(columns)}) VALUES ({','.join('?' * len(columns))})",
                 [row[column] for column in columns])
    conn.commit()

    with pytest.raises(MemoryStoreIntegrityError, match='event history'):
        store.database.subject_events_for_record(pinned.id)
    assert [event.event_type.value for event in store.database.subject_events_for_record(other.id)] == ['created']


def test_revision_selection_adds_predecessors_but_never_successors(population):
    config, store = population
    latest = make_record('newest correction', created_at=_NOW)
    middle = make_record('middle correction', successor=latest, invalid_at=_NOW)
    first = make_record('oldest wording', successor=middle, invalid_at=_NOW)
    branch = make_record('merged wording', successor=middle, invalid_at=_NOW)
    pending = make_record('unpublished correction', pending_winner_for=latest.id)
    commit_test_records(store.database, [latest, middle, first, branch, pending])
    plan = plan_forget(config, filters={'contains': 'correction'}, now=_NOW)
    assert set(plan.record_ids) == {latest.id, middle.id, first.id, branch.id}
    assert (plan.direct_match_count, plan.historical_count) == (1, 3)
    retired = plan_forget(config, filters={'contains': 'middle', 'state': 'retired'}, now=_NOW)
    assert set(retired.record_ids) == {middle.id, first.id, branch.id}
    assert (retired.direct_match_count, retired.historical_count) == (1, 2)
    exact = plan_forget(config, reference=middle.id, now=_NOW)
    assert exact.record_ids == retired.record_ids
    all_records = plan_forget(config, all_records=True, now=_NOW)
    assert set(all_records.record_ids) == {latest.id, middle.id, first.id, branch.id, pending.id}
    assert all_records.direct_match_count == 5 and all_records.historical_count == 0


def test_predecessor_closure_uses_one_query_for_a_long_chain(population, monkeypatch):
    from daecore.memory.canonical.database import CanonicalDatabase

    config, store = population
    records = [make_record('last revision')]
    for index in range(49):
        records.append(make_record(f'older revision {index}', successor=records[-1], invalid_at=_NOW))
    commit_test_records(store.database, records)
    actual_snapshot = CanonicalDatabase.metadata_snapshot
    statements = []

    @contextmanager
    def traced(database, **kwargs):
        with actual_snapshot(database, **kwargs) as connection:
            connection.set_trace_callback(statements.append)
            yield connection

    monkeypatch.setattr(CanonicalDatabase, 'metadata_snapshot', traced)
    plan = plan_forget(config, reference=records[0].id)
    assert set(plan.record_ids) == {record.id for record in records}
    assert (plan.direct_match_count, plan.historical_count) == (1, 49)
    assert len([sql for sql in statements if 'WITH RECURSIVE selected' in sql]) == 1


def test_removed_workspace_uses_retained_provenance_and_discloses_shared_origins(population, monkeypatch):
    from daecore.workspace.identity import mint_workspace_id
    from daecore.workspace.registry import Registry

    config, store = population
    old_id, other_id = mint_workspace_id(), mint_workspace_id()
    monkeypatch.setattr('daecore.workspace.registry.load_registry', lambda: Registry())
    shared = make_record('shared workspace note', workspace_id=other_id,
                         metadata={'corroboration_origins': [old_id, old_id]})
    commit_test_records(store.database, [shared])
    plan = plan_forget(config, workspace=old_id, now=_NOW)
    assert plan.record_ids == (shared.id,) and plan.shared_origin_count == 1
    assert plan_forget(config, filters={'origin_workspace': old_id}, now=_NOW).record_ids == plan.record_ids
    with pytest.raises(ForgetError):
        plan_forget(config, workspace=mint_workspace_id({old_id, other_id}), now=_NOW)


@pytest.mark.parametrize('damaged', [False, True])
def test_held_membership_is_explicit_and_exact_erasure_remains_possible(population, monkeypatch, damaged):
    from daecore.memory.canonical.record_holds import PayloadFailure, create_hold
    from daecore.schema_versions import MEMORY_SCHEMA_VERSION
    from daecore.workspace.registry import Registry, WorkspaceEntry

    config, store = population
    record = make_record('held owned content', workspace_id='held-origin')
    commit_test_records(store.database, [record])
    conn = store.database._connection()
    payload = '{' if damaged else json.dumps({**record.to_dict(), 'schema_version': -1})
    conn.execute('UPDATE records SET payload=? WHERE id=?', (payload, record.id))
    assert create_hold(conn, record_id=record.id, raw_payload=payload,
                       failure=PayloadFailure('test-hold', MEMORY_SCHEMA_VERSION), current_runtime_identity='test')
    conn.commit()
    monkeypatch.setattr('daecore.workspace.registry.load_registry', lambda: Registry(workspaces=(
        WorkspaceEntry('held-origin', 'held', str(config.repo_root)),)))
    if damaged:
        with pytest.raises(ForgetError, match='membership is unknown'):
            plan_forget(config, filters={'origin_workspace': 'held'}, now=_NOW)
        with pytest.raises(ForgetError, match='membership is unknown'):
            plan_forget(config, filters={'contains': 'held'}, now=_NOW)
    else:
        plan = plan_forget(config, filters={'origin_workspace': 'held'}, now=_NOW)
        assert plan.record_ids == (record.id,) and plan.quarantined_count == 1
    # Prefix lookup cannot reuse serving eligibility, which excludes holds.
    plan = plan_forget(config, reference=record.id[:12], now=_NOW)
    assert plan.record_ids == (record.id,) and plan.quarantined_count == 1
    assert plan.shared_origin_count == (None if damaged else 0)
    assert plan_forget(config, all_records=True, now=_NOW).record_ids == (record.id,)


def test_scheduling_freezes_matches_and_does_not_erase_a_later_replacement(population):
    config, store = population
    original = store.remember('selected topic', now=_NOW).record
    plan = plan_forget(config, filters={'contains': 'selected'}, now=_NOW)
    later = store.remember('selected topic newly added', now=_NOW+timedelta(minutes=1)).record
    request = schedule_forget(config, plan, now=_NOW)
    assert request.scope == {'kind': 'filter', 'state': 'current'}
    assert (request.direct_match_count, request.historical_count) == (1, 0)
    execute_due_forgets(config, now=_NOW+timedelta(hours=25), store=store)
    assert store.get(original.id) is None and store.get(later.id) is not None
    assert find_request(config, request.request_id).status == 'completed'


@pytest.mark.parametrize('column,value,filters', [
    ('invalid_at', 'not-a-time', {'state': 'current'}),
    ('invalid_at', 'not-a-time', {'state': 'all', 'tier': 'short'}),
    ('created_at', '2026-08-29T00:30:00+02:00', {'recorded_from': '2026-08-28', 'recorded_to': '2026-08-28'}),
    ('dormant_at', '2026-08-29T13:00:00+02:00', {'lifecycle': 'active'}),
    ('auto_long_until', '2026-08-29T13:00:00+02:00', {'tier': 'short'}),
])
def test_filter_cannot_silently_exclude_a_hold_with_unknown_time(population, column, value, filters):
    from daecore.memory.canonical.record_holds import PayloadFailure, create_hold
    from daecore.schema_versions import MEMORY_SCHEMA_VERSION

    config, store = population
    damaged, healthy = make_record('uncertain revision'), make_record('known current revision')
    commit_test_records(store.database, [damaged, healthy])
    conn = store.database._connection()
    payload = json.dumps(damaged.to_dict())
    conn.execute(f'UPDATE records SET {column}=? WHERE id=?', (value, damaged.id))
    assert create_hold(conn, record_id=damaged.id, raw_payload=payload,
                       failure=PayloadFailure('revision-damaged', MEMORY_SCHEMA_VERSION), current_runtime_identity='test')
    conn.commit()
    with pytest.raises(ForgetError, match='membership is unknown'):
        plan_forget(config, filters=filters, now=_NOW)
    assert set(plan_forget(config, all_records=True).record_ids) == {damaged.id, healthy.id}


@pytest.mark.parametrize('predicate,damage', [
    ({'contributed_by': {'client': 'cursor', 'from': '2026-08-29'}}, 'time'),
    ({'contributed_by': {'client': 'cursor'}}, 'metadata'),
    ({'created_by': {'client': 'cursor'}}, 'metadata'),
    ({'created_by': {'client': 'cursor'}}, 'missing'),
    ({'contributed_by': {'action': 'created'}}, 'missing'),
    ({'contributed_by': {'from': '2026-08-29'}}, 'offset'),
])
def test_held_attribution_must_be_known_before_filter_selection(population, predicate, damage):
    from daecore.memory.canonical.record_holds import PayloadFailure, create_hold
    from daecore.schema_versions import MEMORY_SCHEMA_VERSION

    config, store = population
    damaged, healthy = make_record('held contributor', created_at=_NOW), make_record('known contributor', created_at=_NOW)
    events = [MemoryEvent(record_id=r.id, event_type='created', created_at=_NOW,
                         metadata={'client': 'cursor'}) for r in (damaged, healthy)]
    store.database.commit_record_events([damaged, healthy], events)
    conn = store.database._connection()
    original_event = tuple(conn.execute('SELECT * FROM events WHERE event_id=?', (events[0].event_id,)).fetchone())
    payload = json.dumps({**damaged.to_dict(), 'schema_version': -1})
    conn.execute('UPDATE records SET payload=? WHERE id=?', (payload, damaged.id))
    if damage == 'time':
        conn.execute('UPDATE events SET created_at=? WHERE record_id=?', ('not-a-time', damaged.id))
    elif damage == 'offset':
        conn.execute('UPDATE events SET created_at=? WHERE record_id=?', ('2026-08-29T00:30:00+02:00', damaged.id))
    elif damage == 'missing':
        conn.execute('DELETE FROM events WHERE record_id=?', (damaged.id,))
    else:
        event_payload = json.dumps({**events[0].to_dict(), 'metadata': {'client': ['cursor']}})
        conn.execute('UPDATE events SET payload=? WHERE record_id=?', (event_payload, damaged.id))
    assert create_hold(conn, record_id=damaged.id, raw_payload=payload,
                       failure=PayloadFailure('attribution-damaged', MEMORY_SCHEMA_VERSION), current_runtime_identity='test')
    conn.commit()
    with pytest.raises(ForgetError, match='membership is unknown'):
        plan_forget(config, filters=predicate, now=_NOW)
    assert plan_forget(config, reference=damaged.id, now=_NOW).record_ids == (damaged.id,)
    assert set(plan_forget(config, all_records=True, now=_NOW).record_ids) == {damaged.id, healthy.id}
    # Unrelated metadata filters can still determine membership from the held row.
    assert set(plan_forget(config, filters={'state': 'all'}, now=_NOW).record_ids) == {damaged.id, healthy.id}
    if damage == 'missing':
        conn.execute('INSERT INTO events VALUES (?,?,?,?,?,?,?,?)', original_event)
    else:
        conn.execute('UPDATE events SET payload=?, created_at=? WHERE event_id=?',
                     (json.dumps(events[0].to_dict()), events[0].to_dict()['created_at'], events[0].event_id))
    conn.commit()
    assert set(plan_forget(config, filters=predicate, now=_NOW).record_ids) == {damaged.id, healthy.id}


@pytest.mark.parametrize('predicate,damage', [
    ({'client': 'cursor'}, None),
    ({'client': 'cursor'}, {'client': ['cursor']}),
    ({'model': 'Example Model'}, {'model': ' '}),
    ({'from': '2026-08-29'}, {'at': '2026-08-29T00:30:00+02:00'}),
    ({}, 'not a note'),
])
def test_held_notes_must_be_known_before_a_note_filter_selects(population, predicate, damage):
    """A held row's notes answer `annotated` from its own payload, so a field the filter reads must be readable."""
    from daecore.memory.canonical.record_holds import PayloadFailure, create_hold
    from daecore.schema_versions import MEMORY_SCHEMA_VERSION
    from tests._helpers.annotations import make_annotation

    config, store = population
    held = make_record('held noted memory', created_at=_NOW)
    commit_test_records(store.database, [held])
    note = make_annotation('A held note.', client='cursor', model='Example Model', at='2026-08-29T12:00:00Z')
    stored = damage if isinstance(damage, str) else {**note, **(damage or {})}
    payload = json.dumps({**held.to_dict(), 'schema_version': -1,
                          'metadata': {**held.metadata, 'annotations': [stored]}})
    conn = store.database._connection()
    conn.execute('UPDATE records SET payload=? WHERE id=?', (payload, held.id))
    assert create_hold(conn, record_id=held.id, raw_payload=payload,
                       failure=PayloadFailure('note-damaged', MEMORY_SCHEMA_VERSION), current_runtime_identity='test')
    conn.commit()
    filters = {'contributed_by': {'action': 'annotated', **predicate}}
    if damage is None:
        assert held.id in plan_forget(config, filters=filters, now=_NOW).record_ids
    else:
        with pytest.raises(ForgetError, match='membership is unknown'):
            plan_forget(config, filters=filters, now=_NOW)
    assert plan_forget(config, reference=held.id, now=_NOW).record_ids == (held.id,)


def test_workspace_excluded_hold_count_uses_final_predecessor_closure(population, monkeypatch):
    from daecore.memory.canonical.record_holds import PayloadFailure, create_hold
    from daecore.schema_versions import MEMORY_SCHEMA_VERSION
    from daecore.workspace.registry import Registry, WorkspaceEntry

    config, store = population
    origin = 'ws-' + 'a' * 26
    winner = make_record('workspace winner', created_at=_NOW, workspace_id=origin)
    predecessor = make_record('old wording', created_at=_NOW, successor=winner, invalid_at=_NOW)
    unrelated = make_record('unrelated held memory', created_at=_NOW)
    commit_test_records(store.database, [winner, predecessor, unrelated])
    conn = store.database._connection()
    for record in (predecessor, unrelated):
        conn.execute('UPDATE records SET payload=? WHERE id=?', ('{', record.id))
        assert create_hold(conn, record_id=record.id, raw_payload='{',
                           failure=PayloadFailure('payload-damaged', MEMORY_SCHEMA_VERSION), current_runtime_identity='test')
    conn.commit()
    monkeypatch.setattr('daecore.workspace.registry.load_registry', lambda: Registry(workspaces=(
        WorkspaceEntry(origin, 'selected', str(config.repo_root)),)))
    plan = plan_forget(config, workspace='selected', now=_NOW)
    assert set(plan.record_ids) == {winner.id, predecessor.id}
    assert plan.quarantined_count == 1 and plan.unattributable_held_count == 1
    assert plan.shared_origin_count is None


def test_preview_never_converges_due_erasure_or_creates_a_receipt(population):
    config, store = population
    due = store.remember('due target', now=_NOW).record
    keep = store.remember('preview target', now=_NOW).record
    request = schedule_forget(config, plan_forget(config, reference=due.id), now=_NOW-timedelta(days=2))
    plan = plan_forget(config, reference=keep.id, now=_NOW)
    assert plan.record_ids == (keep.id,)
    assert store.get(due.id) is not None
    assert find_request(config, request.request_id).status == 'pending'
    with pytest.raises(ForgetError, match='already owns'):
        plan_forget(config, reference=due.id, now=_NOW)
    assert store.get(due.id) is not None


def test_absent_store_and_incomplete_scan_never_provision_or_return_a_plan(tmp_path, population):
    config = SimpleNamespace(repo_root=tmp_path / 'none', memory_root=tmp_path / 'absent' / 'memory')
    with pytest.raises(ForgetError, match='no owned memory store'):
        plan_forget(config, all_records=True)
    assert not config.memory_root.parent.exists()
    config, store = population
    record = store.remember('deadline candidate', now=_NOW).record
    with pytest.raises(ForgetError, match='time budget|interrupted'):
        plan_forget(config, all_records=True, timeout_seconds=0)
    assert store.get(record.id) is not None
    assert list_requests(config) == []
    assert plan_forget(config, all_records=True).record_ids == (record.id,)
    assert list_requests(config) == []


@pytest.mark.parametrize('raw', ['{}', '[]', 'null', '{', '{"state":"all","state":"current"}',
                                '{"created_by":{"client":"a","client":"b"}}'])
def test_json_input_refuses_ambiguous_or_empty_filters(raw):
    with pytest.raises(ForgetError):
        decode_filter(raw)


@pytest.mark.parametrize('filters', [{}, {'links': {}}, {'source_provider': 'codex'}, {'archived': True},
                                    {'named_file': 'config.py'}, {'named_file_match': 'possible'},
                                    {'id_prefix': ['imp_']}, {'id_prefix': ['corp_']}, {'unknown': True},
                                    {'strict': False}, {'id_prefix': ['mem_']},
                                    # Read-only groupings are not erasure selections.
                                    {'state': 'all', 'retired_how': ['replaced']},
                                    {'lifecycle': 'inapplicable'}, {'tier': 'inapplicable'},
                                    # A span that moves with today's date, and a fact every memory shares.
                                    {'recorded_within': 'past_week'}, {'dated': True},
                                    # Words that filter nothing are no predicate either.
                                    {'contains': '   '}, {'contains': None}, {'contains': '', 'match': 'phrase'}])
def test_unsupported_filters_never_select_a_larger_population(population, filters):
    config, store = population
    store.remember('unrelated owned memory', now=_NOW)
    with pytest.raises(ForgetError):
        plan_forget(config, filters=filters)
