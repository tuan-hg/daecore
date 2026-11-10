"""A boot scan delays readiness work and joins the ordinary retry cadence."""
from __future__ import annotations

import pytest

from daecore.daemon import scheduler as scheduling
from daecore.daemon.scheduler import DEFERRED, Scheduler

pytestmark = pytest.mark.usefixtures('daemon_scheduler_authority')


@pytest.mark.parametrize('last_run', [None, -3000, 999])
def test_startup_scan_waits_then_runs_once_before_resuming_hourly(tmp_path, monkeypatch, last_run):
    path = tmp_path / 'scheduler.json'
    if last_run is not None:
        earlier = Scheduler(path)
        earlier.register('names', 3600, lambda: None)
        earlier.replay_overdue(now=last_run)
    monkeypatch.setattr(scheduling.time, 'time', lambda: 1000)
    ran = []
    scheduler = Scheduler(path)
    scheduler.register('names', 3600, lambda: ran.append('names'), startup_delay_sec=120)
    assert scheduler.seconds_until_due(now=1000) == 120
    assert not scheduler.has_overdue(now=1119)
    assert scheduler.replay_overdue(now=1119) == []
    assert scheduler.has_overdue(now=1120)
    assert scheduler.replay_overdue(now=1120) == ['names']
    assert scheduler.replay_overdue(now=1120) == []
    assert scheduler.seconds_until_due(now=1120) == 3600
    assert scheduler.replay_overdue(now=4719) == []
    assert scheduler.replay_overdue(now=4720) == ['names']
    assert ran == ['names', 'names']


@pytest.mark.parametrize('outcome', [DEFERRED, 30.0, OSError('temporarily unavailable')])
def test_startup_attempt_uses_the_existing_followup_rules(tmp_path, monkeypatch, outcome):
    monkeypatch.setattr(scheduling.time, 'time', lambda: 1000)
    outcomes = [outcome, None]

    def run():
        value = outcomes.pop(0)
        if isinstance(value, Exception):
            raise value
        return value

    scheduler = Scheduler(tmp_path / 'scheduler.json')
    scheduler.register('names', 3600, run, startup_delay_sec=120)
    assert scheduler.replay_overdue(now=1120) == ['names']
    delay = 30 if outcome == 30 else 300
    assert scheduler.seconds_until_due(now=1120) == delay
    assert scheduler.replay_overdue(now=1120 + delay - 1) == []
    assert scheduler.replay_overdue(now=1120 + delay) == ['names']
    assert not outcomes


def test_each_boot_requests_a_scan_even_after_a_recent_success(tmp_path, monkeypatch):
    path = tmp_path / 'scheduler.json'
    for boot in (1000, 1300):
        monkeypatch.setattr(scheduling.time, 'time', lambda boot=boot: boot)
        scheduler = Scheduler(path)
        scheduler.register('names', 3600, lambda: None, startup_delay_sec=120)
        assert scheduler.replay_overdue(now=boot) == []
        assert scheduler.replay_overdue(now=boot + 120) == ['names']
