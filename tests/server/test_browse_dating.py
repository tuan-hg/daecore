"""How browse dates source passages: each date names its basis, and a passage
known only by when it was first indexed sorts last and falls outside date
filters."""
import json

import pytest

from daecore.memory.filter_request import compile_filters
from daecore.server.reads.exact import Request, fetch_stats
from daecore.server.scoping import CorpusWorkspaceSelection
from tests._helpers.chunks import make_chunk, project_chunks
from tests.server.test_exact_search import read_browse

POLICY = {'consent': {}, 'registry': {'workspaces': []}, 'workspaces': ['a']}


@pytest.fixture
def dated(native_text_searcher):
    from daecore.storage.index import chunk_projection

    # (path, document date, stored basis, first indexed)
    passages = [
        ('authored.md', '2026-09-03', 'dated_in_document', '2026-10-01T00:00:00Z'),
        ('committed.md', '2026-09-02T08:00:00Z', 'last_committed', '2026-10-01T00:00:00Z'),
        ('legacy.md', '2026-09-01', None, '2026-10-01T00:00:00Z'),
        ('undated.md', None, None, '2026-09-02T12:00:00Z'),
    ]
    for path, corpus_date, basis, first_indexed in passages:
        chunk = project_chunks([make_chunk(f'Dated passage from {path}.', source_path=path, workspace_id='a')])[0]
        chunk['corpus_date'] = corpus_date
        chunk['updated_at'] = first_indexed
        if basis is not None:
            chunk['metadata'] = {**(chunk.get('metadata') or {}), 'corpus_date_basis': basis}
        chunk_projection.insert_chunk(native_text_searcher.conn, chunk=chunk, embedding=[1., 0., 0.], now_epoch=1)
    native_text_searcher.conn.commit()
    return native_text_searcher


def _page(searcher, filters=None, order='newest_first'):
    return read_browse(compile_filters({'id_prefix': ['corp_'], **(filters or {})}, resolve_workspace=lambda v: v),
                       searcher=searcher, memory_database=None, selection=CorpusWorkspaceSelection.pinned('a'),
                       policy_snapshot=lambda: json.loads(json.dumps(POLICY)), order=order)


@pytest.mark.parametrize('order', ['newest_first', 'oldest_first'])
def test_an_undated_passage_sorts_after_every_dated_one(dated, order):
    items = _page(dated, order=order)['items']
    paths = [item['source_path'] for item in items]
    dated_paths = ['authored.md', 'committed.md', 'legacy.md']
    assert paths == (dated_paths if order == 'newest_first' else dated_paths[::-1]) + ['undated.md']


def test_each_passage_names_where_its_date_came_from(dated):
    bases = {item['source_path']: item['time_basis'] for item in _page(dated)['items']}
    assert bases == {'authored.md': 'dated_in_document', 'committed.md': 'last_committed',
                     'legacy.md': 'unknown', 'undated.md': 'first_indexed'}


def test_date_filters_admit_only_dated_passages(dated):
    # The undated passage was first indexed inside the window, yet has no date.
    window = {'recorded_from': '2026-09-02', 'recorded_to': '2026-09-02'}
    assert [item['source_path'] for item in _page(dated, window)['items']] == ['committed.md']
    counted = fetch_stats(Request(compile_filters({'id_prefix': ['corp_'], **window}, resolve_workspace=lambda v: v)),
                          searcher=dated, memory_database=None, selection=CorpusWorkspaceSelection.pinned('a'),
                          policy_snapshot=lambda: json.loads(json.dumps(POLICY)))
    assert counted['totals']['corp_'] == 1


@pytest.mark.parametrize(('window', 'expected'), [
    # A passage dated only by day matches by that date at either edge of a range.
    ({'recorded_from': '2026-09-01', 'recorded_to': '2026-09-02'}, ['committed.md', 'legacy.md']),
    ({'recorded_from': '2026-09-02', 'recorded_to': '2026-09-03'}, ['authored.md', 'committed.md']),
    ({'recorded_to': '2026-09-02'}, ['committed.md', 'legacy.md']),
    ({'recorded_from': '2026-09-03'}, ['authored.md']),
])
def test_a_day_only_passage_matches_by_its_written_date(dated, window, expected):
    assert [item['source_path'] for item in _page(dated, window)['items']] == expected
    counted = fetch_stats(Request(compile_filters({'id_prefix': ['corp_'], **window}, resolve_workspace=lambda v: v)),
                          searcher=dated, memory_database=None, selection=CorpusWorkspaceSelection.pinned('a'),
                          policy_snapshot=lambda: json.loads(json.dumps(POLICY)))
    assert counted['totals']['corp_'] == len(expected)


def test_a_selection_open_at_both_ends_still_bounds_day_only_dates(dated):
    from daecore.time_utils import Calendar, DateSelection

    class Clamped(Calendar):
        # A bound beyond the calendar's conversion range opens its end; a date written as a day still
        # bounds the passages dated only by day.
        def select(self, first, last):
            return DateSelection((first, last), ((None, None),))

    filters = compile_filters({'id_prefix': ['corp_'], 'recorded_from': '2026-09-02'}, resolve_workspace=lambda v: v,
                              calendar=Clamped())
    dependencies = dict(searcher=dated, memory_database=None, selection=CorpusWorkspaceSelection.pinned('a'),
                        policy_snapshot=lambda: json.loads(json.dumps(POLICY)))
    items = read_browse(filters, order='newest_first', **dependencies)['items']
    assert [item['source_path'] for item in items] == ['authored.md', 'committed.md']
    assert fetch_stats(Request(filters), **dependencies)['totals']['corp_'] == 2


def test_a_filter_compiled_without_a_request_calendar_selects_utc_days(monkeypatch):
    from daecore import time_utils

    def request_calendar():
        raise AssertionError('only an agent request takes the request calendar')

    monkeypatch.setattr(time_utils, 'calendar', request_calendar)
    compiled = compile_filters({'recorded_from': '2026-09-02', 'recorded_to': '2026-09-02'},
                               resolve_workspace=lambda v: v)
    assert (compiled.recorded_from, compiled.recorded_to) == (
        '2026-09-02T00:00:00.000000Z', '2026-09-02T23:59:59.999999Z')


def test_an_undated_passage_continues_across_pages(dated, monkeypatch):
    from daecore.server.reads.exact import PageLimits

    seen, cursor = [], None
    while True:
        page = read_browse(compile_filters({'id_prefix': ['corp_']}, resolve_workspace=lambda v: v),
                           searcher=dated, memory_database=None, selection=CorpusWorkspaceSelection.pinned('a'),
                           policy_snapshot=lambda: json.loads(json.dumps(POLICY)), cursor=cursor, limits=PageLimits(2))
        seen.extend(item['source_path'] for item in page['items'])
        cursor = page['cursor']
        if cursor is None:
            break
    assert seen == ['authored.md', 'committed.md', 'legacy.md', 'undated.md']


@pytest.fixture
def evening(native_text_searcher):
    from daecore.storage.index import chunk_projection

    # A document dated only by its day, one written the evening before at -05:00, and one the next morning.
    for path, corpus_date in (('day.md', '2026-09-03'), ('evening.md', '2026-09-03T03:00:00Z'),
                              ('morning.md', '2026-09-03T06:00:00Z')):
        chunk = project_chunks([make_chunk(f'Dated passage from {path}.', source_path=path, workspace_id='a')])[0]
        chunk['corpus_date'] = corpus_date
        chunk['metadata'] = {**(chunk.get('metadata') or {}), 'corpus_date_basis': 'dated_in_document'}
        chunk_projection.insert_chunk(native_text_searcher.conn, chunk=chunk, embedding=[1., 0., 0.], now_epoch=1)
    native_text_searcher.conn.commit()
    return native_text_searcher


@pytest.mark.parametrize('order', ['newest_first', 'oldest_first'])
def test_a_day_only_date_sorts_at_its_local_midnight_across_pages(evening, order):
    from datetime import timedelta, timezone

    from daecore.local_zone import tzinfo_zone
    from daecore.server.reads.exact import PageLimits
    from daecore.time_utils import LocalCalendar

    local = LocalCalendar(tzinfo_zone(timezone(timedelta(hours=-5))))
    dependencies = dict(searcher=evening, memory_database=None, selection=CorpusWorkspaceSelection.pinned('a'),
                        policy_snapshot=lambda: json.loads(json.dumps(POLICY)))
    filters = compile_filters({'id_prefix': ['corp_']}, resolve_workspace=lambda v: v)
    # September 3 begins at 05:00Z there: after the evening before and before the morning. At UTC
    # midnight it would sort ahead of the evening.
    oldest_first = ['evening.md', 'day.md', 'morning.md']
    seen, cursor = [], None
    while True:
        page = read_browse(filters, order=order, calendar=local, cursor=cursor, limits=PageLimits(1),
                           **dependencies)
        seen.extend(item['source_path'] for item in page['items'])
        if (cursor := page['cursor']) is None:
            break
    assert seen == (oldest_first if order == 'oldest_first' else oldest_first[::-1])
    from daecore.server.reads.browse import browse_projection
    from daecore.server.reads.exact import read_exact_page

    page = read_exact_page(Request(filters, order=order, calendar=local), **dependencies)
    shown = {item['source_path']: item['recorded_at'] for item in browse_projection(page.prefix(), calendar=local)['items']}
    # The day shows as written; an instant shows in the request's local time.
    assert (shown['day.md'], shown['evening.md']) == ('2026-09-03', '2026-09-02T22:00:00-05:00')


def test_a_cursor_binds_the_dates_it_was_issued_for_as_well_as_their_spans(evening):
    from datetime import date

    from daecore.server.reads.exact import PageLimits
    from daecore.server.reads.pagination import PageError
    from daecore.time_utils import Calendar, DateSelection

    class Skipping(Calendar):
        # September 4 was skipped, so a range ending on it selects what one ending the day before does.
        def select(self, first, last):
            spans = super().select(first, min(last, date(2026, 9, 3))).spans
            return DateSelection((first, last), spans)

    def compiled(last):
        return compile_filters({'id_prefix': ['corp_'], 'recorded_from': '2026-09-01', 'recorded_to': last},
                               resolve_workspace=lambda v: v, calendar=Skipping())

    dependencies = dict(searcher=evening, memory_database=None, selection=CorpusWorkspaceSelection.pinned('a'),
                        policy_snapshot=lambda: json.loads(json.dumps(POLICY)))
    through_skipped, through_before = compiled('2026-09-04'), compiled('2026-09-03')
    assert through_skipped.recorded.spans == through_before.recorded.spans
    page = read_browse(through_before, order='oldest_first', limits=PageLimits(1), **dependencies)
    assert page['cursor']
    with pytest.raises(PageError, match='different where'):
        read_browse(through_skipped, order='oldest_first', cursor=page['cursor'], limits=PageLimits(1),
                    **dependencies)


def test_a_filter_date_outside_the_supported_range_is_refused():
    from daecore.memory.filtering import FilterError

    with pytest.raises(FilterError, match='from 1601-01-03 through 9999-12-28'):
        compile_filters({'recorded_to': '1500-01-01'}, resolve_workspace=lambda v: v)
