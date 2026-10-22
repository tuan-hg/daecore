"""A local calendar shows wall time with the offset then in force and selects the instants of local dates.

Hand-written zones test the calendar without zone data; named zones test it against real transitions,
from the zone database and, on Windows, from the operating system's own rules.
"""
from __future__ import annotations

import bisect
import os
from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import pytest

from daecore import local_zone
from daecore.local_zone import Zone, tzinfo_zone
from daecore.time_utils import LocalCalendar, parse_time, sortable_time

HOUR = timedelta(hours=1)
FIRST = datetime(1601, 1, 2, tzinfo=UTC)
LAST = datetime(9999, 12, 30, 23, 59, 59, 999999, tzinfo=UTC)
windows = pytest.mark.skipif(os.name != 'nt', reason="Windows' time-zone API")


def table(before: timedelta, *changes: tuple[str, timedelta]) -> Zone:
    """A zone whose offset is ``before`` until its first change, each change an (instant, offset) pair."""
    instants = [datetime.fromisoformat(at) for at, _ in changes]
    offsets = [before, *(offset for _, offset in changes)]
    return Zone('table', lambda instant: offsets[bisect.bisect_right(instants, instant)], FIRST, LAST)


CHICAGO = table(-6 * HOUR, ('2025-03-09T08:00:00Z', -5 * HOUR), ('2025-11-02T07:00:00Z', -6 * HOUR))
ST_JOHNS = table(timedelta(hours=-2, minutes=-30), ('2009-11-01T02:31:00Z', timedelta(hours=-3, minutes=-30)))
HAVANA = table(-5 * HOUR, ('2020-03-08T05:00:00Z', -4 * HOUR), ('2020-11-01T05:00:00Z', -5 * HOUR))
APIA = table(-10 * HOUR, ('2011-12-30T10:00:00Z', 14 * HOUR))
KATHMANDU = table(timedelta(hours=5, minutes=45))
UTC_ZONE = table(timedelta(0))

ST_JOHNS_NOVEMBER_FIRST = (('2009-11-01T02:30:00.000000Z', '2009-11-01T02:30:59.999999Z'),
                           ('2009-11-01T03:30:00.000000Z', '2009-11-02T03:29:59.999999Z'))


@pytest.mark.parametrize(('zone', 'first', 'last', 'spans'), [
    # 23- and 25-hour days.
    (CHICAGO, date(2025, 3, 9), date(2025, 3, 9), (('2025-03-09T06:00:00.000000Z', '2025-03-10T04:59:59.999999Z'),)),
    (CHICAGO, date(2025, 11, 2), date(2025, 11, 2), (('2025-11-02T05:00:00.000000Z', '2025-11-03T05:59:59.999999Z'),)),
    # November 1 returns to October 31 for an hour, so it is two spans.
    (ST_JOHNS, date(2009, 11, 1), date(2009, 11, 1), ST_JOHNS_NOVEMBER_FIRST),
    # A day without a local midnight starts at its first instant, local 01:00; one with two, at the first.
    (HAVANA, date(2020, 3, 8), date(2020, 3, 8), (('2020-03-08T05:00:00.000000Z', '2020-03-09T03:59:59.999999Z'),)),
    (HAVANA, date(2020, 11, 1), date(2020, 11, 1), (('2020-11-01T04:00:00.000000Z', '2020-11-02T04:59:59.999999Z'),)),
    # A skipped day selects nothing, and a range across it stays one span.
    (APIA, date(2011, 12, 30), date(2011, 12, 30), ()),
    (APIA, date(2011, 12, 29), date(2011, 12, 31), (('2011-12-29T10:00:00.000000Z', '2011-12-31T09:59:59.999999Z'),)),
    (KATHMANDU, date(2026, 10, 21), date(2026, 10, 21),
     (('2026-10-20T18:15:00.000000Z', '2026-10-21T18:14:59.999999Z'),)),
    (UTC_ZONE, date(2026, 10, 21), date(2026, 10, 21),
     (('2026-10-21T00:00:00.000000Z', '2026-10-21T23:59:59.999999Z'),)),
    # An absent bound stays open.
    (CHICAGO, None, date(2025, 3, 9), ((None, '2025-03-10T04:59:59.999999Z'),)),
    (CHICAGO, date(2025, 3, 9), None, (('2025-03-09T06:00:00.000000Z', None),)),
    (CHICAGO, None, None, ((None, None),)),
])
def test_a_local_calendar_selects_the_instants_of_its_local_dates(zone, first, last, spans):
    selection = LocalCalendar(zone).select(first, last)
    assert (selection.days, selection.spans) == ((first, last), spans)


def _assert_selects_by_local_date(zone: Zone, first: date, last: date) -> None:
    """Every instant from two days before ``first`` to three after ``last``, every seven minutes and at
    each span edge, is selected exactly when the zone puts it on a date from ``first`` through ``last``."""
    selection = LocalCalendar(zone).select(first, last)
    start = datetime.combine(first, time.min, UTC) - timedelta(days=2)
    end = datetime.combine(last, time.min, UTC) + timedelta(days=3)
    instants = {start + timedelta(minutes=7 * step) for step in range((end - start) // timedelta(minutes=7))}
    for edge in (edge for span in selection.spans for edge in span if edge is not None):
        instants |= {datetime.fromisoformat(edge) + timedelta(microseconds=nudge) for nudge in (-1, 0, 1)}
    assert instants
    for instant in sorted(instants):
        local_date = (instant + zone.offset(instant)).date()
        assert selection.contains(sortable_time(instant.isoformat())) == (first <= local_date <= last), instant


@pytest.mark.parametrize(('zone', 'first', 'last'), [
    (CHICAGO, date(2025, 3, 9), date(2025, 3, 9)),
    (CHICAGO, date(2025, 11, 2), date(2025, 11, 2)),
    (ST_JOHNS, date(2009, 10, 31), date(2009, 11, 1)),
    (HAVANA, date(2020, 3, 8), date(2020, 3, 8)),
    (HAVANA, date(2020, 11, 1), date(2020, 11, 1)),
    (APIA, date(2011, 12, 30), date(2011, 12, 31)),
    (KATHMANDU, date(2026, 10, 21), date(2026, 10, 21)),
])
def test_membership_follows_the_local_date_of_every_instant(zone, first, last):
    _assert_selects_by_local_date(zone, first, last)


@pytest.mark.parametrize(('key', 'first', 'last'), [
    ('America/Chicago', date(2025, 3, 9), date(2025, 3, 9)),
    ('America/Chicago', date(2025, 11, 1), date(2025, 11, 2)),
    ('America/St_Johns', date(2009, 11, 1), date(2009, 11, 1)),
    ('America/Havana', date(2020, 3, 8), date(2020, 3, 8)),
    ('America/Havana', date(2020, 11, 1), date(2020, 11, 1)),
    ('America/Sao_Paulo', date(2018, 11, 4), date(2018, 11, 4)),
    ('Pacific/Apia', date(2011, 12, 30), date(2011, 12, 30)),
    ('Pacific/Apia', date(2011, 12, 29), date(2011, 12, 31)),
    ('Asia/Kathmandu', date(2026, 10, 21), date(2026, 10, 21)),
    ('UTC', date(2026, 10, 21), date(2026, 10, 21)),
])
def test_named_zones_select_by_their_real_transitions(key, first, last):
    _assert_selects_by_local_date(tzinfo_zone(ZoneInfo(key)), first, last)


def test_the_zone_database_agrees_on_the_split_and_skipped_days():
    assert LocalCalendar(tzinfo_zone(ZoneInfo('America/St_Johns'))).select(
        date(2009, 11, 1), date(2009, 11, 1)).spans == ST_JOHNS_NOVEMBER_FIRST
    apia = LocalCalendar(tzinfo_zone(ZoneInfo('Pacific/Apia')))
    assert apia.select(date(2011, 12, 30), date(2011, 12, 30)).spans == ()
    assert apia.place(date(2011, 12, 30)) == '2011-12-30T10:00:00.000000Z'


def test_a_day_only_date_sorts_at_the_first_instant_of_its_local_day():
    assert LocalCalendar(CHICAGO).place(date(2025, 3, 10)) == '2025-03-10T05:00:00.000000Z'
    # Without a local midnight, its first instant; with two, the first of them.
    assert LocalCalendar(HAVANA).place(date(2020, 3, 8)) == '2020-03-08T05:00:00.000000Z'
    assert LocalCalendar(HAVANA).place(date(2020, 11, 1)) == '2020-11-01T04:00:00.000000Z'
    # A skipped day sorts at the first instant after it, the next day's midnight.
    apia = LocalCalendar(APIA)
    assert apia.place(date(2011, 12, 30)) == apia.place(date(2011, 12, 31)) == '2011-12-30T10:00:00.000000Z'


def test_a_local_calendar_shows_wall_time_to_the_second_with_the_offset_then_in_force():
    chicago = LocalCalendar(CHICAGO)
    # The repeated hour shows twice, told apart by its offset.
    assert chicago.show(datetime(2025, 11, 2, 6, 50, tzinfo=UTC)) == '2025-11-02T01:50:00-05:00'
    assert chicago.show(datetime(2025, 11, 2, 7, 10, tzinfo=UTC)) == '2025-11-02T01:10:00-06:00'
    # The fraction is cut, never rounded into the next second.
    assert chicago.show(datetime(2025, 10, 22, 2, 52, 0, 999999, tzinfo=UTC)) == '2025-10-21T21:52:00-05:00'
    # The offset is the one at the exact instant, so an offset changing within a second, as Windows
    # names Sao Paulo's 2018 change, shows the date a filter selects the instant by.
    change = datetime(2018, 11, 4, 2, 59, 59, 999000, tzinfo=UTC)
    sao_paulo = LocalCalendar(table(-3 * HOUR, (change.isoformat(), -2 * HOUR)))
    assert sao_paulo.show(change - timedelta(microseconds=1)) == '2018-11-03T23:59:59-03:00'
    assert sao_paulo.show(change) == '2018-11-04T00:59:59-02:00'
    assert sao_paulo.select(date(2018, 11, 4), date(2018, 11, 4)).contains(sortable_time(change.isoformat()))
    assert LocalCalendar(UTC_ZONE).show(datetime(2026, 10, 22, 2, 52, tzinfo=UTC)) == '2026-10-22T02:52:00+00:00'
    assert LocalCalendar(KATHMANDU).show(datetime(2026, 10, 22, 2, 52, tzinfo=UTC)) == '2026-10-22T08:37:00+05:45'
    # A historical offset keeps its seconds.
    paris = LocalCalendar(tzinfo_zone(ZoneInfo('Europe/Paris')))
    assert paris.show(datetime(1900, 1, 1, 12, tzinfo=UTC)) == '1900-01-01T12:09:21+00:09:21'


def test_a_local_calendar_gives_an_instant_its_wall_clock_time():
    chicago = LocalCalendar(CHICAGO)
    moment = chicago.wall(datetime(2025, 11, 2, 7, 10, 0, 500000, tzinfo=UTC))
    assert (moment.isoformat(), moment.utcoffset()) == ('2025-11-02T01:10:00.500000-06:00', -6 * HOUR)
    # An instant the zone cannot convert keeps UTC.
    assert chicago.wall(datetime(1500, 6, 1, 12, tzinfo=UTC)).utcoffset() == timedelta(0)


def test_dates_the_zone_cannot_convert_fall_at_their_utc_midnight():
    chicago = LocalCalendar(CHICAGO)
    # The zone converts from 1601. Filters refuse earlier dates, but stored dates can be earlier, and
    # the C runtime's narrower range meets dates a filter accepts.
    assert chicago.select(None, date(1500, 1, 1)).spans == ((None, '1500-01-01T23:59:59.999999Z'),)
    assert chicago.select(date(1500, 1, 1), date(1500, 1, 1)).spans == (
        ('1500-01-01T00:00:00.000000Z', '1500-01-01T23:59:59.999999Z'),)
    assert chicago.place(date(1500, 1, 1)) == '1500-01-01T00:00:00.000000Z'
    # The first and last accepted dates leave nothing out.
    assert chicago.select(date.min, date.max).spans == ((None, None),)
    # An instant it cannot convert shows in UTC.
    assert chicago.show(datetime(1500, 6, 1, 12, tzinfo=UTC)) == '1500-06-01T12:00:00Z'


def test_a_zone_failing_within_its_range_is_an_error_never_an_open_end():
    def broken(instant):
        raise OSError(87, 'the conversion failed')

    calendar = LocalCalendar(Zone('broken', broken, FIRST, LAST))
    for action in (lambda: calendar.select(date(2026, 10, 21), None), lambda: calendar.place(date(2026, 10, 21)),
                   lambda: calendar.show(datetime(2026, 10, 21, tzinfo=UTC))):
        with pytest.raises(OSError, match='conversion failed'):
            action()
    # An offset of a day or more is no zone's.
    with pytest.raises(ValueError, match='a day or more'):
        LocalCalendar(Zone('wide', lambda instant: 24 * HOUR, FIRST, LAST)).select(date(2026, 10, 21), None)


@windows
def test_windows_converts_with_each_years_own_rules():
    central = local_zone.windows_zone('Central Standard Time')
    # Central was on standard time on both days, though today's rules would put them in daylight time.
    assert central.offset(datetime(2006, 3, 20, 12, tzinfo=UTC)) == -6 * HOUR
    assert central.offset(datetime(2006, 10, 30, 12, tzinfo=UTC)) == -6 * HOUR
    calendar = LocalCalendar(central)
    assert calendar.select(date(2025, 3, 9), date(2025, 3, 9)).spans == (
        ('2025-03-09T06:00:00.000000Z', '2025-03-10T04:59:59.999999Z'),)
    assert calendar.show(datetime(2025, 11, 2, 7, 10, tzinfo=UTC)) == '2025-11-02T01:10:00-06:00'
    # SYSTEMTIME starts in 1601, and Central needs the day before for local time.
    assert calendar.show(datetime(1601, 1, 1, 12, tzinfo=UTC)) == '1601-01-01T12:00:00Z'
    newfoundland = LocalCalendar(local_zone.windows_zone('Newfoundland Standard Time'))
    assert newfoundland.select(date(2009, 11, 1), date(2009, 11, 1)).spans == ST_JOHNS_NOVEMBER_FIRST
    with pytest.raises(LookupError):
        local_zone.windows_zone('Nowhere Standard Time')


@windows
def test_windows_offsets_change_at_the_millisecond_windows_names():
    # Bangladesh left daylight time at the last millisecond of 2009, local time. Windows converts
    # whole milliseconds, so microseconds either side of that one read the offset of their millisecond.
    bangladesh = local_zone.windows_zone('Bangladesh Standard Time')
    change = datetime(2009, 12, 31, 16, 59, 59, 999000, tzinfo=UTC)
    assert [bangladesh.offset(change + timedelta(microseconds=nudge)) for nudge in (-1001, -1, 0, 1, 999)] == [
        7 * HOUR, 7 * HOUR, 6 * HOUR, 6 * HOUR, 6 * HOUR]
    # So its December 31 had 25 hours, from 17:00Z to 18:00Z the next day.
    assert LocalCalendar(bangladesh).select(date(2009, 12, 31), date(2009, 12, 31)).spans == (
        ('2009-12-30T17:00:00.000000Z', '2009-12-31T17:59:59.999999Z'),)
    assert LocalCalendar(bangladesh).show(change) == '2009-12-31T22:59:59+06:00'


@windows
def test_the_machine_zone_on_windows_is_its_dynamic_time_zone():
    now = datetime.now(UTC)
    machine = local_zone.machine_zone()
    assert machine.offset(now) == now.astimezone().utcoffset()
    # Past years follow their own rules, as the zone of the same name converts them, not today's.
    named = local_zone.windows_zone(machine.name)
    for instant in (datetime(2006, 3, 20, 12, tzinfo=UTC), datetime(2006, 10, 30, 12, tzinfo=UTC)):
        assert machine.offset(instant) == named.offset(instant)


@windows
@pytest.mark.parametrize('key', ['Line Islands Standard Time', 'Dateline Standard Time', 'Central Standard Time'])
def test_windows_bounds_the_first_and_last_accepted_dates_exactly(key):
    calendar = LocalCalendar(local_zone.windows_zone(key))
    for day in (date(1601, 1, 3), date(9999, 12, 28)):
        ((start, end),) = calendar.select(day, day).spans
        # Each span runs from the date's local midnight to the instant before the next one.
        assert calendar.show(parse_time(start)).startswith(f'{day.isoformat()}T00:00:00')
        after = parse_time(end) + timedelta(microseconds=1)
        assert calendar.show(after).startswith(f'{(day + timedelta(days=1)).isoformat()}T00:00:00')


def _posix(monkeypatch, *, tz=None, zone_file=True):
    """Run the zone lookup as Linux or macOS would, with ``TZ`` and the system zone file as given."""
    from types import SimpleNamespace

    environ = {key: value for key, value in os.environ.items() if key != 'TZ'}
    if tz is not None:
        environ['TZ'] = tz
    monkeypatch.setattr(local_zone, 'os', SimpleNamespace(name='posix', environ=environ, path=SimpleNamespace(
        exists=lambda path: zone_file, isabs=os.path.isabs)))


def test_linux_and_macos_read_the_zone_tz_names(monkeypatch):
    _posix(monkeypatch, tz=':America/Chicago')
    zone = local_zone.machine_zone()
    assert zone.name == 'America/Chicago'
    assert zone.offset(datetime(2006, 3, 20, 12, tzinfo=UTC)) == -6 * HOUR


def test_a_system_without_a_zone_file_keeps_utc_without_a_warning(monkeypatch, caplog):
    _posix(monkeypatch, zone_file=False)
    with caplog.at_level('WARNING', logger='daecore.local_zone'):
        zone = local_zone.machine_zone()
    assert zone.name == 'UTC' and not caplog.text
    assert zone.offset(datetime(2026, 7, 1, tzinfo=UTC)) == timedelta(0)


def test_an_unreadable_zone_falls_back_to_the_c_runtime(monkeypatch, caplog):
    if os.name == 'nt':
        def unreadable(key=None):
            raise OSError(1, 'unreadable')

        monkeypatch.setattr(local_zone, 'windows_zone', unreadable)
    else:
        monkeypatch.setenv('TZ', 'Nowhere/Unknown')
    with caplog.at_level('WARNING', logger='daecore.local_zone'):
        zone = local_zone.machine_zone()
    assert zone.name == 'C runtime'
    # One line with the cause, never a traceback a command line would print whole.
    assert 'could not be read' in caplog.text and 'Traceback' not in caplog.text
    assert all(record.exc_info is None for record in caplog.records)
    now = datetime.now(UTC)
    assert zone.offset(now) == now.astimezone().utcoffset()
