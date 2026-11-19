"""Clock refusals preserve the stored instants independently of the local display zone."""
from datetime import UTC, datetime, timedelta, timezone

from daecore import time_utils
from daecore.local_zone import tzinfo_zone
from daecore.transfer.publication import SourceClockSkewRefusal


def test_publication_clock_check_retains_the_instants_for_display():
    now = datetime(2026, 10, 22, 2, 52, tzinfo=UTC)
    written = now + timedelta(days=2)
    refusal = SourceClockSkewRefusal(written, now)
    local = time_utils.LocalCalendar(tzinfo_zone(timezone(timedelta(hours=-5))))
    assert '2026-10-23T21:52:00-05:00' in refusal.describe(local.show)
    assert '2026-10-21T21:52:00-05:00' in refusal.describe(local.show)
    assert '2026-10-24T02:52:00Z' in refusal.reason
    assert (refusal.horizon, refusal.now) == (written, now)
