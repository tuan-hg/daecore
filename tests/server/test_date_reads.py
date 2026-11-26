"""Dates select and split records by local day, and every counted bucket lists exactly its records."""
from __future__ import annotations

import hashlib
from contextlib import closing
from datetime import UTC, datetime, timedelta, timezone
from itertools import combinations

import pytest

from daecore.server.reads.bucket_listing import group_listing
from daecore.server.reads.exact import (
    compile_request,
    continuation_for,
    fetch_stats,
    read_exact_page,
)
from daecore.storage.index import connections
from tests._helpers.records import commit_test_records, make_record
from tests._helpers.replies import rendered
from tests.server._link_fixture import WS
from tests.server._link_fixture import served as served
from tests.server.test_exact_search import add_passage
from tests.server.test_exact_search import exact_population as exact_population

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
NOW = datetime(2026, 11, 9, 12, tzinfo=UTC)
BOTH = {'id_prefix': ['mem_', 'corp_']}


def _request(tool, query, calendar=None):
    return compile_request(tool, query, resolve_workspace=lambda value: value, calendar=calendar)


def _ids(where, deps, calendar=None):
    """Every record a listing of ``where`` reaches, followed to its last page."""
    request = _request('browse', {'where': where}, calendar)
    ids, cursor = set(), None
    while True:
        page = read_exact_page(request, **deps, cursor=cursor)
        selected = {item.id for item in page.matches}
        assert not ids & selected
        ids.update(selected)
        cursor = continuation_for(page.prefix())
        if cursor is None:
            return ids


def _buckets(where, dimension, deps, calendar=None):
    result = fetch_stats(_request('fetch_stats', {'where': where, 'group': [dimension]}, calendar), **deps)
    assert result['complete'], result
    return result['groups'], {row['key'][dimension]: row['records'] for row in result['groups']['buckets']}


@pytest.fixture
def at_noon(monkeypatch):
    monkeypatch.setattr('daecore.memory.records.schema.utc_now', lambda: NOW)


def _boundary_records(database, searcher):
    days = [datetime(2025, 11, 9, tzinfo=UTC), datetime(2025, 11, 10, tzinfo=UTC), datetime(2026, 1, 1, tzinfo=UTC),
            datetime(2026, 10, 10, tzinfo=UTC), datetime(2026, 10, 11, tzinfo=UTC), datetime(2026, 11, 2, tzinfo=UTC),
            datetime(2026, 11, 3, tzinfo=UTC), NOW, NOW + timedelta(days=1)]
    records = [make_record(f'Observation {day.date()}.', created_at=day) for day in days]
    commit_test_records(database, records)
    passage = add_passage(searcher, 'first-day.md', 'Day precision stays on its written day.', '2026-11-03')
    return [record.id for record in records], passage


def test_rolling_windows_include_their_first_day_and_today_and_nothing_later(exact_population, at_noon):
    searcher, database, deps = exact_population
    ids, passage = _boundary_records(database, searcher)
    expected = {
        'past_week': {*ids[6:8], passage},
        'past_month': {*ids[4:8], passage},
        'past_year': {*ids[1:8], passage},
        'year_to_date': {*ids[2:8], passage},
    }
    groups, counted = _buckets(BOTH, 'recorded_within', deps)
    assert groups['overlapping'] is True
    assert counted == {name: len(members) for name, members in expected.items()}
    for name, members in expected.items():
        assert _ids({**BOTH, 'recorded_within': name}, deps) == members


def test_a_window_and_a_named_range_select_the_days_they_share(exact_population, at_noon):
    searcher, database, deps = exact_population
    ids, passage = _boundary_records(database, searcher)
    shared = {**BOTH, 'recorded_within': 'past_month', 'recorded_from': '2026-11-03'}
    assert _ids(shared, deps) == {*ids[6:8], passage}
    apart = {**BOTH, 'recorded_within': 'past_week', 'recorded_to': '2026-10-31'}
    assert _ids(apart, deps) == set()
    counted = fetch_stats(_request('fetch_stats', {'where': apart}), **deps)
    assert counted['complete'] and counted['totals']['records'] == 0


def test_calendar_splits_follow_the_local_day_and_keep_undated_records_apart(exact_population, at_noon):
    from daecore.local_zone import tzinfo_zone
    from daecore.time_utils import LocalCalendar

    searcher, database, deps = exact_population
    local = LocalCalendar(tzinfo_zone(timezone(timedelta(hours=-6))))
    # 05:59Z is still Sunday 8 November there; 06:00Z is Monday the 9th.
    sunday, monday = (make_record(f'Local midnight boundary {index}.', created_at=at) for index, at in enumerate(
        [datetime(2026, 11, 9, 5, 59, tzinfo=UTC), datetime(2026, 11, 9, 6, tzinfo=UTC)]))
    new_year = make_record('Saved in the first local hour of the year.', created_at=datetime(2026, 1, 1, 6, tzinfo=UTC))
    old_year = make_record('Saved in the last local hour of the year.', created_at=datetime(2026, 1, 1, 5, tzinfo=UTC))
    commit_test_records(database, [sunday, monday, new_year, old_year])
    day_only = add_passage(searcher, 'day.md', 'Written on a day with no hour.', '2026-11-09')
    undated = add_passage(searcher, 'undated.md', 'No known writing date.', None)
    expected = {
        'week': {'2026-11-02': {sunday.id}, '2026-11-09': {monday.id, day_only}, '2025-12-29': {new_year.id, old_year.id},
                 None: {undated}},
        'month': {'2026-11': {sunday.id, monday.id, day_only}, '2026-01': {new_year.id}, '2025-12': {old_year.id},
                  None: {undated}},
        'year': {'2026': {sunday.id, monday.id, day_only, new_year.id}, '2025': {old_year.id}, None: {undated}},
    }
    for dimension, buckets in expected.items():
        groups, counted = _buckets(BOTH, dimension, deps, local)
        assert groups['overlapping'] is False
        assert counted == {key: len(members) for key, members in buckets.items()}
        for key, members in buckets.items():
            listing, _notes = group_listing({'where': BOTH, 'group': [dimension]}, {dimension: key})
            assert _ids(listing['where'], deps, local) == members, (dimension, key, listing)
    # Two calendar splits: each group holds what both name, and its listing lists exactly those records.
    for first, second in combinations(expected, 2):
        query = {'where': BOTH, 'group': [first, second]}
        result = fetch_stats(_request('fetch_stats', query, local), **deps)
        assert result['complete'] and result['groups']['buckets'], result
        for bucket in result['groups']['buckets']:
            key = bucket['key']
            members = expected[first][key[first]] & expected[second][key[second]]
            listing, _notes = group_listing(query, key)
            assert bucket['records'] == len(members) and _ids(listing['where'], deps, local) == members, (
                key, listing)


def test_dated_separates_records_with_a_date_of_their_own(exact_population, at_noon):
    searcher, database, deps = exact_population
    memory = make_record('A memory is dated by when it was saved.', created_at=NOW)
    commit_test_records(database, [memory])
    dated = add_passage(searcher, 'dated.md', 'A file that says when it was written.', '2026-11-01')
    undated = add_passage(searcher, 'undated.md', 'A file known only by when it was indexed.', None)
    assert _ids({**BOTH, 'dated': True}, deps) == {memory.id, dated}
    assert _ids({**BOTH, 'dated': False}, deps) == {undated}
    for flag, total in ((True, 2), (False, 1)):
        counted = fetch_stats(_request('fetch_stats', {'where': {**BOTH, 'dated': flag}}), **deps)
        assert counted['totals']['records'] == total
    # A range names dates, so an undated record meets none of them.
    assert _ids({**BOTH, 'dated': False, 'recorded_from': '2000-01-01'}, deps) == set()


def test_a_date_grouping_crosses_another_one_record_at_a_time(exact_population, at_noon):
    searcher, database, deps = exact_population
    ids, passage = _boundary_records(database, searcher)
    request = _request('fetch_stats', {'where': BOTH, 'group': ['year', 'id_prefix']})
    result = fetch_stats(request, **deps)
    counted = {(row['key']['year'], row['key']['id_prefix']): row['records'] for row in result['groups']['buckets']}
    assert counted == {('2025', 'mem_'): 2, ('2026', 'mem_'): 7, ('2026', 'corp_'): 1}
    assert sum(counted.values()) == result['totals']['records'] == len(ids) + 1


def test_whole_documents_split_by_their_own_date(served):
    from daecore.documents.outline import outline_document
    from daecore.storage.index.document_writers import IndexedDocument, write_document

    with closing(connections.open_db(served.base)) as conn:
        for name, day in (('a', '2026-08-31'), ('b', '2026-09-01'), ('c', '2026-09-30')):
            text = f'# Dated {name}\n\nWritten on {day}.\n'
            write_document(conn, IndexedDocument(
                workspace_id=WS, source_path=f'dated/{name}.md', corpus_state='live',
                input_sha256=hashlib.sha256(text.encode()).hexdigest(), outline=outline_document(text, markdown=True),
                recorded_at=day, time_basis='dated_in_document'))
        conn.commit()
    documents = {'id_prefix': ['doc_']}
    counted = rendered(served.stats(query={'where': documents, 'group': ['month']}, workspaces=['test']))
    buckets = {row['key']['month']: row['records'] for row in counted['groups']['buckets']}
    # The fixture's own three files carry no date.
    assert buckets == {'2026-08': 1, '2026-09': 2, None: 3}
    september = {**documents, 'recorded_from': '2026-09-01', 'recorded_to': '2026-09-30'}
    listed = rendered(served.browse(query={'where': september}, workspaces=['test']))
    assert sorted(item['source_path'] for item in listed['items']) == ['dated/b.md', 'dated/c.md']
    undated = rendered(served.browse(query={'where': {**documents, 'dated': False}}, workspaces=['test']))
    assert len(undated['items']) == 3 and all(item['time_basis'] == 'first_indexed' for item in undated['items'])
