"""What the monitor records when nothing was watching: no service ran, or the computer slept."""
from __future__ import annotations

from datetime import timedelta

import pytest

from daecore.assurance.contracts import FreshnessPolicy
from daecore.assurance.events import AssuranceEventType
from daecore.assurance.monitoring import AssuranceMonitor
from daecore.assurance.providers import ObservationVerdict, ProviderResult
from daecore.time_utils import format_time
from tests.assurance.test_monitoring import (
    StubProvider,
    _catalog,
    _clock,
    _open,
    _pass_result,
    _registry,
)

pytestmark = pytest.mark.usefixtures("canonical_store_authority")


class _Watched:
    """Two passing checks over one store, with the passes the service makes."""

    def __init__(self, store, *, max_age=60.0, slow_cadence=30.0):
        self.now, self.clock = _clock()
        self.catalog = _catalog(slow_cadence=slow_cadence, freshness=FreshnessPolicy(max_age, 30.0, 20.0))
        self.fast = StubProvider("test.provider.fast", _pass_result())
        self.slow = StubProvider("test.provider.slow", _pass_result("b" * 64))
        self.ledger = store.assurance_ledger()
        self.start()

    def start(self):
        self.monitor = AssuranceMonitor(
            self.catalog, _registry(self.fast, self.slow), self.ledger, clock=self.clock)

    def one_pass(self, after=0):
        """Let ``after`` seconds go by, make one pass, and return the permanent events it wrote."""
        self.now[0] += timedelta(seconds=after)
        seen, self.findings = len(self.ledger.events()), self.ledger.findings()
        self.monitor.catch_up()
        self.monitor.reconcile_all_freshness()
        self.monitor.run_due()
        self.ledger.verify_projection_consistency()
        return self.ledger.events()[seen:]


@pytest.fixture
def watched(tmp_path, request):
    store = _open(tmp_path)
    opened = _Watched(store, **getattr(request, "param", {}))
    opened.one_pass()
    yield opened
    store.close()


@pytest.mark.parametrize("restarted", [True, False], ids=["new service", "same service after sleep"])
def test_checks_unchanged_across_a_gap_in_watching_add_one_event_between_them(watched, restarted) -> None:
    """No service ran, or the computer slept. Going stale and coming back used
    to add several permanent records for each check, every time."""
    began = watched.now[0]
    if restarted:
        watched.start()
    (resumed,) = watched.one_pass(after=7200)

    assert resumed.event_type is AssuranceEventType.MONITOR_RESUMED
    assert resumed.payload == {
        "window_started_at": format_time(began),
        "window_ended_at": format_time(watched.now[0]),
        "health_ids": ["test.health.fast", "test.health.slow"],
    }
    assert (watched.fast.calls, watched.slow.calls) == (2, 2)
    assert watched.ledger.findings() == watched.findings
    for health_id in resumed.payload["health_ids"]:
        snapshot = watched.monitor.snapshot(health_id)
        assert (snapshot.verdict, snapshot.evaluated_at) == (ObservationVerdict.PASS, watched.now[0])
    # The passes that follow are ordinary ones.
    assert watched.one_pass(after=31) == ()


def test_a_quick_restart_adds_no_event(watched) -> None:
    """Checks fell due meanwhile, but none of their evidence had aged out."""
    watched.start()
    assert watched.one_pass(after=31) == ()
    assert (watched.fast.calls, watched.slow.calls) == (2, 2)


def test_until_it_is_checked_again_a_result_from_before_a_gap_reads_stale(watched) -> None:
    watched.start()
    watched.now[0] += timedelta(hours=2)
    assert watched.monitor.snapshot("test.health.fast").reason_code == "evidence_stale"


def test_a_result_that_changed_across_a_gap_is_recorded_stale_first(watched) -> None:
    watched.fast.result = ProviderResult(ObservationVerdict.FAIL, "c" * 64, reason_code="broken")
    watched.start()
    events = watched.one_pass(after=7200)

    resumed = [event for event in events if event.event_type is AssuranceEventType.MONITOR_RESUMED]
    assert [event.payload["health_ids"] for event in resumed] == [["test.health.slow"]]
    recorded = [
        (event.event_type, event.payload["health_id"], event.payload.get("reason_code"))
        for event in events
        if event.event_type in {AssuranceEventType.MONITOR_TRANSITION, AssuranceEventType.OBSERVATION_RECORDED}
    ]
    assert recorded == [
        (AssuranceEventType.MONITOR_TRANSITION, "test.health.fast", "evidence_stale"),
        (AssuranceEventType.OBSERVATION_RECORDED, "test.health.fast", "broken"),
    ]
    assert watched.monitor.snapshot("test.health.fast").reason_code == "broken"


def test_a_gap_after_which_every_result_changed_names_no_unchanged_check(watched) -> None:
    for provider in (watched.fast, watched.slow):
        provider.result = ProviderResult(ObservationVerdict.FAIL, "c" * 64, reason_code="broken")
    watched.start()
    assert AssuranceEventType.MONITOR_RESUMED not in {event.event_type for event in watched.one_pass(after=7200)}


@pytest.mark.parametrize(
    "watched", [{"slow_cadence": 45.0, "max_age": 40.0}], indirect=True, ids=["passes 50 s apart"])
def test_evidence_that_ages_while_the_monitor_is_watching_is_still_recorded_stale(watched) -> None:
    """A check that could not keep up is a real fault, unlike a service that was not running."""
    events = watched.one_pass(after=50)
    stale = [event.payload["health_id"] for event in events
             if event.event_type is AssuranceEventType.MONITOR_TRANSITION
             and event.payload["reason_code"] == "evidence_stale_grace"]
    assert stale == ["test.health.fast", "test.health.slow"]
    assert AssuranceEventType.MONITOR_RESUMED not in {event.event_type for event in events}


def test_a_check_already_recorded_stale_before_a_gap_recovers_in_the_open(watched) -> None:
    """Its last record is the stale one, so its return is a change."""
    watched.now[0] += timedelta(hours=2)
    watched.monitor.reconcile_freshness("test.health.fast")
    watched.start()
    events = watched.one_pass(after=7200)
    recorded = [event.payload["health_id"] for event in events
                if event.event_type is AssuranceEventType.OBSERVATION_RECORDED]
    resumed = [event.payload["health_ids"] for event in events
               if event.event_type is AssuranceEventType.MONITOR_RESUMED]
    assert (recorded, resumed) == (["test.health.fast"], [["test.health.slow"]])


def test_a_clock_set_back_never_dates_a_gap_from_the_future(watched) -> None:
    watched.now[0] += timedelta(hours=1)
    watched.monitor.run_health("test.health.slow")
    watched.now[0] -= timedelta(minutes=50)
    # A new monitor has only the recorded times to go by, and the latest of them is now ahead of the clock.
    watched.start()
    resumed = [event for event in watched.one_pass() if event.event_type is AssuranceEventType.MONITOR_RESUMED]
    at = format_time(watched.now[0])
    assert [event.payload for event in resumed] == [
        {"window_started_at": at, "window_ended_at": at, "health_ids": ["test.health.fast"]}]
