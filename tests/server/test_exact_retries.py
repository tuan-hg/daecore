"""Snapshot changes retry under one caller budget without accepting mixed data."""
import time
from contextlib import contextmanager

import pytest

from daecore.memory.canonical.database import CanonicalDatabase
from daecore.request_deadline import (
    RequestDeadline,
    RequestDeadlineExceeded,
    bind_deadline,
    read_budget,
)
from daecore.server.reads.exact import (
    PageLimits,
    Request,
    StatsLimits,
    continuation_for,
    fetch_stats,
    read_exact_page,
)
from daecore.server.reads.pagination import PageError
from tests._helpers.records import commit_test_records, make_record, source_id_fixture
from tests.server.test_exact_search import add_passage, words

pytest_plugins = ('tests.server.test_exact_search',)
pytestmark = pytest.mark.usefixtures('canonical_store_authority')

# A link condition joins the memory store to the index; every memory here cites nothing.
_JOINED = {'links': [{'kind': 'cites', 'direction': 'out', 'absent': True}]}


@pytest.mark.parametrize('surface', ['page', 'stats'])
@pytest.mark.parametrize('boundary', ['attachment', 'close'])
def test_additions_preserve_counts_but_not_pages_or_mixed_attachments(exact_population, monkeypatch, surface, boundary):
    searcher, database, deps = exact_population
    first, added = make_record('first anchor'), make_record('new anchor')
    commit_test_records(database, [first])
    corpus = add_passage(searcher, 'a.md', 'corpus anchor', '2026-10-31')
    writes = []

    def write_once():
        if not writes:
            commit_test_records(database, [added])
            writes.append(added.id)

    if boundary == 'attachment':
        original = CanonicalDatabase.attach_query_snapshot

        def attach(reader, conn, **kwargs):
            write_once()
            return original(reader, conn, **kwargs)

        monkeypatch.setattr(CanonicalDatabase, 'attach_query_snapshot', attach)
    else:
        original = CanonicalDatabase.query_snapshot

        @contextmanager
        def snapshot(owner, **kwargs):
            with original(owner, **kwargs) as reader:
                yield reader
                write_once()

        monkeypatch.setattr(CanonicalDatabase, 'query_snapshot', snapshot)
    # A link condition selects no passage, so only the closing check reads both kinds.
    where, passages = (_JOINED, []) if boundary == 'attachment' else (None, [corpus])
    with bind_deadline(RequestDeadline(time.perf_counter(), 5)):
        if surface == 'page':
            result = read_exact_page(Request(words(where), include=frozenset({'totals'})), **deps)
            assert {match.id for match in result.matches} == {first.id, added.id, *passages}
            memories, totals = 2, result.totals
        else:
            result = fetch_stats(Request(words(where)), **deps)
            assert result['complete']
            memories, totals = 1 if boundary == 'close' else 2, result['totals']
    assert (totals['records'], totals['mem_']) == (memories + len(passages), memories)
    assert totals.get('corp_', 0) == len(passages)
    assert writes == [added.id]


def test_a_real_continuation_stays_stale_under_a_request_deadline(exact_population):
    _, database, deps = exact_population
    commit_test_records(database, [make_record('anchor one'), make_record('anchor two')])
    request = Request(words({'contains': 'anchor'}))
    first = read_exact_page(request, **deps, limits=PageLimits(1))
    cursor = continuation_for(first.prefix())
    assert cursor is not None
    commit_test_records(database, [make_record('anchor three')])
    with bind_deadline(RequestDeadline(time.perf_counter(), 5)), pytest.raises(PageError) as error:
        read_exact_page(request, **deps, cursor=cursor)
    assert error.value.code == 'cursor_stale'


@pytest.mark.parametrize('surface', ['page', 'stats'])
@pytest.mark.parametrize('resumed', [False, True], ids=['first-page', 'next-page'])
def test_access_changes_are_not_retried_with_an_old_selection(exact_population, surface, resumed):
    """The read ends at once. Only a caller that sent a cursor is told to drop it; any other repeats its call."""
    searcher, database, deps = exact_population
    commit_test_records(database, [make_record('eligible anchor'), make_record('another anchor')])
    add_passage(searcher, 'a.md', 'corpus anchor', '2026-10-31')
    policy = deps['policy_snapshot']()
    observations = []

    def current_policy():
        if observations:
            policy['consent']['imported:codex'] = {'enabled': True, 'source_id': source_id_fixture()}
        observations.append(True)
        return policy

    def read(cursor=None, **changed):
        options = {**deps, **changed, 'cursor': cursor}
        if surface == 'page':
            return continuation_for(read_exact_page(Request(words(None)), **options, limits=PageLimits(1)).prefix())
        return fetch_stats(Request(words(None), group=('id_prefix',)), **options, limits=StatsLimits(groups=1))['cursor']

    cursor = read() if resumed else None
    with bind_deadline(RequestDeadline(time.perf_counter(), 5)), pytest.raises(PageError) as error:
        read(cursor, policy_snapshot=current_policy)
    assert error.value.code == ('cursor_stale' if resumed else 'retrieval_changed')


@pytest.mark.parametrize('surface', ['page', 'stats'])
def test_retries_do_not_adopt_changed_access(exact_population, monkeypatch, surface):
    searcher, database, deps = exact_population
    commit_test_records(database, [make_record('first anchor')])
    add_passage(searcher, 'a.md', 'corpus anchor', '2026-10-31')
    original = CanonicalDatabase.attach_query_snapshot
    writes = []

    def attach(reader, conn, **kwargs):
        if not writes:
            record = make_record('new anchor')
            commit_test_records(database, [record])
            writes.append(record.id)
            deps['policy_snapshot']()['consent']['imported:codex'] = {
                'enabled': True, 'source_id': source_id_fixture()}
        return original(reader, conn, **kwargs)

    monkeypatch.setattr(CanonicalDatabase, 'attach_query_snapshot', attach)
    with bind_deadline(RequestDeadline(time.perf_counter(), 5)), pytest.raises(PageError) as error:
        if surface == 'page':
            read_exact_page(Request(words(_JOINED)), **deps)
        else:
            fetch_stats(Request(words(_JOINED)), **deps)
    assert error.value.code == 'retrieval_changed' and len(writes) == 1


@pytest.mark.parametrize('surface', ['page', 'stats'])
def test_retries_release_leases_and_observe_the_original_deadline(exact_population, monkeypatch, surface):
    searcher, database, deps = exact_population
    commit_test_records(database, [make_record('initial anchor')])
    add_passage(searcher, 'a.md', 'corpus anchor', '2026-10-31')
    original = CanonicalDatabase.attach_query_snapshot
    writes = []

    class CallerDeadline(RequestDeadline):
        def remaining(self):
            # A deterministic expiry after more reads than either pool can hold.
            return 0 if len(writes) == 12 else self.timeout_sec

    def attach(reader, conn, **kwargs):
        assert len(writes) < 12, 'a retry renewed the expired caller budget'
        record = make_record(f'changing anchor {len(writes)}')
        commit_test_records(database, [record])
        writes.append(record.id)
        return original(reader, conn, **kwargs)

    monkeypatch.setattr(CanonicalDatabase, 'attach_query_snapshot', attach)
    deadline = CallerDeadline(time.perf_counter(), 5)
    # The read's own time stands still, so a slow machine cannot end the read before its caller does.
    with bind_deadline(deadline), read_budget(clock=lambda: 0.0), pytest.raises(RequestDeadlineExceeded):
        if surface == 'page':
            read_exact_page(Request(words(_JOINED)), **deps)
        else:
            fetch_stats(Request(words(_JOINED)), **deps)
    assert len(writes) == 12
    monkeypatch.setattr(CanonicalDatabase, 'attach_query_snapshot', original)
    assert fetch_stats(Request(words(None)), **deps)['totals']['records'] == 14


def test_stats_retries_share_the_aggregate_time_budget(exact_population, monkeypatch):
    searcher, database, deps = exact_population
    commit_test_records(database, [make_record('initial anchor')])
    add_passage(searcher, 'a.md', 'corpus anchor', '2026-10-31')
    original = CanonicalDatabase.attach_query_snapshot
    now, writes = [0.0], []

    def attach(reader, conn, **kwargs):
        record = make_record(f'changing anchor {len(writes)}')
        commit_test_records(database, [record])
        writes.append(record.id)
        now[0] += 0.4
        return original(reader, conn, **kwargs)

    monkeypatch.setattr(CanonicalDatabase, 'attach_query_snapshot', attach)
    with bind_deadline(RequestDeadline(time.perf_counter(), 5)), pytest.raises(PageError) as error:
        fetch_stats(Request(words(_JOINED)), **deps, clock=lambda: now[0])
    assert error.value.code == 'retrieval_changed'
    assert len(writes) == 5


def test_invalidated_pages_do_not_replenish_confirmation_work(exact_population, monkeypatch):
    searcher, database, deps = exact_population
    commit_test_records(database, [make_record('memory anchor')])
    add_passage(searcher, 'a.md', 'corpus anchor', '2026-10-31')
    original = CanonicalDatabase.query_snapshot
    writes = []

    @contextmanager
    def snapshot(owner, **kwargs):
        with original(owner, **kwargs) as reader:
            yield reader
            if not writes:
                record = make_record('new anchor')
                commit_test_records(database, [record])
                writes.append(record.id)

    monkeypatch.setattr(CanonicalDatabase, 'query_snapshot', snapshot)
    with bind_deadline(RequestDeadline(time.perf_counter(), 5)), pytest.raises(PageError) as error:
        read_exact_page(Request(words({'contains': 'anchor'})), **deps,
                        limits=PageLimits(1, ordinary_confirmations=2))
    assert error.value.code == 'retrieval_changed'
    assert len(writes) == 1


@pytest.mark.parametrize('surface', ['page', 'stats'])
@pytest.mark.parametrize('change', ['withdrawal', 'close'])
def test_data_withdrawal_retries_but_retired_searchers_refuse(exact_population, monkeypatch, surface, change):
    searcher, database, deps = exact_population
    record = make_record('retained memory')
    commit_test_records(database, [record])
    add_passage(searcher, 'a.md', 'withdrawn corpus', '2026-10-31')
    writer = searcher.conn
    original = CanonicalDatabase.query_snapshot
    changes = []

    @contextmanager
    def snapshot(owner, **kwargs):
        with original(owner, **kwargs) as reader:
            yield reader
            if not changes:
                if change == 'close':
                    searcher.close()
                else:
                    writer.execute('UPDATE chunks SET workspace_id=?', ('b',))
                    writer.commit()
                changes.append(change)

    monkeypatch.setattr(CanonicalDatabase, 'query_snapshot', snapshot)

    def read():
        if surface == 'page':
            result = read_exact_page(Request(words(None), include=frozenset({'totals'})), **deps)
            assert {match.id for match in result.matches} == {record.id}
            assert result.totals['records'] == 1
        else:
            result = fetch_stats(Request(words(None)), **deps)
            assert result['complete'] and result['totals']['records'] == 1

    with bind_deadline(RequestDeadline(time.perf_counter(), 5)):
        if change == 'close':
            with pytest.raises(PageError) as error:
                read()
            assert error.value.code == 'retrieval_changed'
        else:
            read()
    assert changes == [change]
