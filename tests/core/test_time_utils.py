from __future__ import annotations

from datetime import UTC, date, datetime, timedelta, timezone

import pytest

from daecore.time_utils import (
    UTC_CALENDAR,
    DateSelection,
    civil_date,
    format_seconds,
    leading_instant,
    parse_time,
    shown_epoch,
    utc_instant,
)

ARABIC_INDIC_DIGITS = str.maketrans('0123456789', ''.join(map(chr, range(0x0660, 0x066A))))
FULLWIDTH_DIGITS = str.maketrans('0123456789', ''.join(map(chr, range(0xFF10, 0xFF1A))))


def test_parse_time_accepts_z_and_normalizes_offsets_to_utc():
    assert parse_time('2026-07-16T12:00:00Z') == datetime(
        2026, 7, 16, 12, tzinfo=UTC,
    )
    assert parse_time('2026-07-16T07:00:00-05:00') == datetime(
        2026, 7, 16, 12, tzinfo=UTC,
    )


def test_a_compact_time_is_utc_cut_to_whole_seconds():
    saved = datetime(2026, 10, 7, 21, 20, 55, 999999, tzinfo=timezone(timedelta(hours=-5)))
    # The fraction is cut, never rounded up into the next second, and the zone becomes UTC.
    assert format_seconds(saved) == '2026-10-08T02:20:55Z'
    assert format_seconds(datetime(2026, 10, 8, 2, 20, 55, tzinfo=UTC)) == '2026-10-08T02:20:55Z'


def test_the_utc_calendar_shows_stored_times_and_selects_whole_utc_days():
    saved = datetime(2026, 10, 21, 23, 52, 9, 123456, tzinfo=UTC)
    assert UTC_CALENDAR.show(saved) == '2026-10-21T23:52:09Z'
    # One span of whole UTC days, inclusive at stored precision; an open end stays open.
    assert UTC_CALENDAR.select(date(2026, 10, 20), date(2026, 10, 21)) == DateSelection(
        (date(2026, 10, 20), date(2026, 10, 21)), (('2026-10-20T00:00:00.000000Z', '2026-10-21T23:59:59.999999Z'),))
    assert UTC_CALENDAR.select(None, date(2026, 10, 21)).spans == ((None, '2026-10-21T23:59:59.999999Z'),)


def test_a_stored_epoch_shows_as_its_instant_or_as_unknown():
    assert shown_epoch(1792626729.5, UTC_CALENDAR) == shown_epoch('1792626729', UTC_CALENDAR) == '2026-10-21T23:52:09Z'
    # Text that is not a number, or a number no time can name, is unknown rather than an error.
    for stored in (None, 'bad', 'nan', 'inf', '-inf', '1e100', 1e12, -1e12):
        assert shown_epoch(stored, UTC_CALENDAR) is None, stored


def test_shown_times_shows_the_times_at_their_paths_and_leaves_everything_else():
    from daecore.local_zone import tzinfo_zone
    from daecore.time_utils import LocalCalendar, shown_times

    local = LocalCalendar(tzinfo_zone(timezone(timedelta(hours=-5))))
    stored = {'at': '2026-10-22T02:52:00.5Z', 'epoch': 100000, 'flag': True, 'note': 'not a time',
              'rows': [{'at': '2026-10-22T02:52:00+00:00'}, {'at': None}], 'by': {'a': {'at': 0.5}, 'b': {}}}
    paths = (('at',), ('epoch',), ('flag',), ('note',), ('rows', '[]', 'at'), ('by', '*', 'at'), ('absent', 'at'))
    assert shown_times(stored, paths, local) == {
        'at': '2026-10-21T21:52:00-05:00', 'epoch': '1970-01-01T22:46:40-05:00', 'flag': True,
        'note': 'not a time', 'rows': [{'at': '2026-10-21T21:52:00-05:00'}, {'at': None}],
        'by': {'a': {'at': '1969-12-31T19:00:00-05:00'}, 'b': {}}}
    # The stored value is left as it was.
    assert stored['at'] == '2026-10-22T02:52:00.5Z' and stored['by']['a']['at'] == 0.5
    # A path may end in a list's items or a mapping's values.
    ending = {'times': [0, 'not a time'], 'by_id': {'corr_a': '2026-10-22T02:52:00Z'}, 'flag': [True]}
    assert shown_times(ending, (('times', '[]'), ('by_id', '*'), ('flag', '[]'), ('absent', '*')), local) == {
        'times': ['1969-12-31T19:00:00-05:00', 'not a time'], 'by_id': {'corr_a': '2026-10-21T21:52:00-05:00'},
        'flag': [True]}


def test_a_date_selection_tests_and_renders_its_spans():
    first, second = ('2026-07-16T00:00:00.000000Z', '2026-07-16T03:59:59.999999Z'), ('2026-07-16T08:00:00.000000Z', None)
    gap = DateSelection((date(2026, 7, 16), None), (first, second))
    assert gap.hull == ('2026-07-16T00:00:00.000000Z', None)
    assert [gap.contains(at) for at in ('2026-07-16T01:00:00.000000Z', '2026-07-16T05:00:00.000000Z',
                                        '2027-01-01T00:00:00.000000Z')] == [True, False, True]
    # Several spans sit inside their hull, so an index still seeks one range.
    assert gap.sql('t') == ('((t >= ?) AND ((t >= ? AND t <= ?) OR (t >= ?)))', [
        '2026-07-16T00:00:00.000000Z', *first, '2026-07-16T08:00:00.000000Z'])
    assert UTC_CALENDAR.select(date(2026, 7, 16), None).sql('t') == ('(t >= ?)', ['2026-07-16T00:00:00.000000Z'])
    assert DateSelection((None, None), ((None, None),)).sql('t') == ('1', [])
    # No span selects no instant, unlike an absent bound.
    skipped = DateSelection((date(2011, 12, 30), date(2011, 12, 30)), ())
    assert (skipped.hull, skipped.contains('2011-12-30T12:00:00.000000Z'), skipped.sql('t')) == (None, False, ('0', []))


@pytest.mark.parametrize('written', [
    '2026-1-05', '20261005', '2026-10-05T00:00:00Z', ' 2026-10-05', '2026-02-30', '0000-01-01',
    # Digits outside ASCII match a regular-expression digit; browse uses the date text as written.
    '2026-10-05'.translate(ARABIC_INDIC_DIGITS), '2026-10-05'.translate(FULLWIDTH_DIGITS),
])
def test_a_filter_date_is_a_canonical_ascii_calendar_date(written):
    with pytest.raises(ValueError):
        civil_date(written)
    assert civil_date('2026-10-05') == date(2026, 10, 5) and civil_date(None) is None


@pytest.mark.parametrize('written', ['1601-01-02', '1500-06-01', '0001-01-01', '9999-12-29', '9999-12-31'])
def test_a_filter_date_falls_where_every_system_can_bound_its_local_day(written):
    # Windows converts from 1601, and a local day's bounds need the day either side.
    with pytest.raises(ValueError, match='from 1601-01-03 through 9999-12-28'):
        civil_date(written)
    assert (civil_date('1601-01-03'), civil_date('9999-12-28')) == (date(1601, 1, 3), date(9999, 12, 28))


def test_parse_time_rejects_unprovable_values():
    assert parse_time('not-a-time') is None
    assert parse_time('2026-07-16T12:00:00') is None
    assert parse_time(None) is None
    # Local times whose UTC instant falls outside the datetime range.
    assert parse_time('0001-01-01T00:00:00+01:00') is None
    assert parse_time('9999-12-31T23:59:59-01:00') is None


@pytest.mark.parametrize(('written', 'expected'), [
    ('2026-09-22T23:30:00-07:00', '2026-09-23T06:30:00Z'),
    ('2026-09-22T23:30:00Z', '2026-09-22T23:30:00Z'),
    # RFC 3339 lets the separator and the zone letter be lower case.
    ('2026-09-22t23:30:00z', '2026-09-22T23:30:00Z'),
    # A site generator's space before the offset still names the offset.
    ('2016-03-23 12:00:00 +0100', '2016-03-23T11:00:00Z'),
    ('  2026-09-22T23:30:00.123456789+02:00\n', '2026-09-22T21:30:00.123456Z'),
])
def test_a_written_time_that_names_its_offset_becomes_its_utc_instant(written, expected):
    assert utc_instant(written) == expected


@pytest.mark.parametrize('written', [
    '2026-09-22T23:30:00', '2026-09-22', 'soon', '', None,
    # Converting these would leave the representable years; they are no instant.
    '0001-01-01T00:00:00+01:00', '9999-12-31T23:00:00-05:00',
])
def test_a_written_time_without_a_placeable_instant_has_none(written):
    assert utc_instant(written) is None


@pytest.mark.parametrize(('written', 'expected'), [
    ('2026-09-22T23:30:00-07:00', '2026-09-23T06:30:00Z'),
    # A comment or word after the timestamp does not keep it from UTC.
    ('2026-09-22T23:30:00-07:00 # draft', '2026-09-23T06:30:00Z'),
    ('2026-09-22T23:30:00.123456-07:00 # draft', '2026-09-23T06:30:00.123456Z'),
    ('2016-03-23 12:00:00 +0100 approx', '2016-03-23T11:00:00Z'),
    ('2026-09-22t23:30z  # lower case, no seconds', '2026-09-22T23:30:00Z'),
])
def test_a_value_starting_with_an_offset_timestamp_has_its_utc_instant(written, expected):
    assert leading_instant(written) == expected


@pytest.mark.parametrize('written', [
    '2026-09-22T23:30:00 # no offset', '2026-09-22T23:30:00-07:00abc', '2026-09-22 # a day',
    'updated 2026-09-22T23:30:00Z', 'soon', None,
])
def test_a_value_not_starting_with_an_offset_timestamp_has_no_leading_instant(written):
    assert leading_instant(written) is None
