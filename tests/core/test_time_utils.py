from __future__ import annotations

from datetime import UTC, datetime

from daecore.time_utils import parse_time


def test_parse_time_accepts_z_and_normalizes_offsets_to_utc():
    assert parse_time('2026-07-16T12:00:00Z') == datetime(
        2026, 7, 16, 12, tzinfo=UTC,
    )
    assert parse_time('2026-07-16T07:00:00-05:00') == datetime(
        2026, 7, 16, 12, tzinfo=UTC,
    )


def test_parse_time_rejects_unprovable_values():
    assert parse_time('not-a-time') is None
    assert parse_time('2026-07-16T12:00:00') is None
    assert parse_time(None) is None
