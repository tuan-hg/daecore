from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone

import pytest

from daecore.time_utils import format_seconds, leading_instant, parse_time, utc_instant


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
