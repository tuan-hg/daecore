from __future__ import annotations

import threading
import time

import pytest


@pytest.mark.parametrize(('updating', 'intact', 'expected', 'checked'), [
    (False, True, True, True),
    (False, False, False, True),
    (True, True, False, False),
])
def test_a_page_breach_closes_only_once_no_update_can_roll_back(
    tmp_path, monkeypatch, updating, intact, expected, checked,
) -> None:
    from daecore.daemon.update import ownership as update_ownership
    from daecore.daemon_process import services
    from daecore.storage import integrity

    calls = []
    monkeypatch.setattr(update_ownership, 'update_in_progress', lambda: updating)
    monkeypatch.setattr(integrity, 'pages_proven_intact', lambda home: calls.append(home) or intact)

    assert services.page_breach_disproved(tmp_path) is expected
    assert calls == ([tmp_path] if checked else [])


def test_assurance_monitor_default_poll_avoids_one_hertz_idle_work() -> None:
    from daecore.daemon_process.services import ASSURANCE_MONITOR_POLL_SECONDS

    assert ASSURANCE_MONITOR_POLL_SECONDS == 5.0


def test_the_monitor_seeds_every_check_then_runs_budgeted_passes(
    tmp_path, monkeypatch, canonical_store_authority,
) -> None:
    from daecore.assurance.monitoring import AssuranceMonitor
    from daecore.daemon_process.services import (
        ASSURANCE_MONITOR_PASS_BUDGET_SECONDS,
        start_assurance_monitor,
    )

    del canonical_store_authority
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    stop, budgets, steps = threading.Event(), [], []

    def run_due(_monitor, *, budget_seconds=None):
        budgets.append(budget_seconds)
        steps.append("run_due")
        if len(budgets) == 3:
            stop.set()
        return ()

    monkeypatch.setattr(AssuranceMonitor, "run_due", run_due)
    for step in ("catch_up", "reconcile_all_freshness"):
        monkeypatch.setattr(AssuranceMonitor, step, lambda _monitor, step=step: steps.append(step))
    start_assurance_monitor(home=tmp_path, master_key=b"d" * 32, stop_event=stop, poll_seconds=0.01)
    try:
        assert stop.wait(30)
    finally:
        stop.set()
        for thread in threading.enumerate():
            if thread.name == "daecore-assurance-monitor":
                thread.join(10)

    # The first pass seeds every check; each later one stops starting checks at the budget.
    assert budgets[:3] == [None, ASSURANCE_MONITOR_PASS_BUDGET_SECONDS, ASSURANCE_MONITOR_PASS_BUDGET_SECONDS]
    # Checks missed during a gap run before their age is judged, or each would first be recorded stale.
    assert steps[:3] == ["catch_up", "reconcile_all_freshness", "run_due"]


def test_managed_checkpoint_schedule_rate_limits_and_backs_off() -> None:
    from daecore.daemon_process.services import _ManagedCheckpointSchedule

    schedule = _ManagedCheckpointSchedule(
        normal_interval=60.0,
        failure_base=30.0,
        failure_cap=120.0,
    )
    assert schedule.due(0.0)

    schedule.record_success(0.0)
    assert not schedule.due(59.9)
    assert schedule.due(60.0)

    schedule.record_failure(60.0)
    assert not schedule.due(89.9)
    assert schedule.due(90.0)
    schedule.record_failure(90.0)
    assert not schedule.due(149.9)
    assert schedule.due(150.0)
    schedule.record_failure(150.0)
    assert not schedule.due(269.9)
    assert schedule.due(270.0)

    schedule.record_success(270.0)
    assert not schedule.due(329.9)
    assert schedule.due(330.0)

    # A persistent fault must remain capped, without exponent overflow. A
    # later success must restore both the normal cadence and first retry.
    now = 330.0
    for attempt in range(2000):
        delay = (30.0, 60.0)[attempt] if attempt < 2 else 120.0
        schedule.record_failure(now)
        assert not schedule.due(now + delay - 0.1)
        assert schedule.due(now + delay)
        now += delay
    schedule.record_success(now)
    assert not schedule.due(now + 59.9)
    assert schedule.due(now + 60.0)
    schedule.record_failure(now + 60.0)
    assert not schedule.due(now + 89.9)
    assert schedule.due(now + 90.0)


@pytest.mark.parametrize('failure', ['catalog', 'thread'])
def test_monitor_startup_failure_closes_its_real_store(tmp_path, monkeypatch, failure):
    from daecore.daemon_process.services import (
        start_assurance_monitor as _start_assurance_monitor_loop,
    )
    from daecore.storage import meta_store

    opened = []
    closed = []
    real_open = meta_store.open_meta_store

    def open_owned(*args, **kwargs):
        store = real_open(*args, **kwargs)
        opened.append(store)
        close = store.close

        def close_owned():
            close()
            closed.append(store)

        monkeypatch.setattr(store, 'close', close_owned)
        return store

    def fail(*args, **kwargs):
        raise RuntimeError(f'{failure} failed')

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setattr(meta_store, 'open_meta_store', open_owned)
    if failure == 'catalog':
        monkeypatch.setattr('daecore.assurance_runtime.builtin.build_builtin_catalog', fail)
    else:
        monkeypatch.setattr(threading.Thread, 'start', fail)
    with pytest.raises(RuntimeError, match=f'{failure} failed'):
        _start_assurance_monitor_loop(home=tmp_path, master_key=b'd' * 32)
    assert len(opened) == 1
    assert closed == opened


def test_monitor_loop_without_master_key_is_inert(tmp_path) -> None:
    from daecore.daemon_process.services import (
        start_assurance_monitor as _start_assurance_monitor_loop,
    )

    assert _start_assurance_monitor_loop(home=tmp_path, master_key=None) is None
    assert not any(tmp_path.iterdir())


def test_managed_backup_waits_through_short_gaps_and_runs_in_a_quiet_conversation(
    tmp_path, monkeypatch, canonical_store_authority,
):
    from daecore.assurance.events import AssuranceEventType
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
    from daecore.daemon import attachments
    from daecore.daemon.quiescence import background_mutation_unit
    from daecore.daemon_process import services
    from daecore.storage.meta_store import open_meta_store

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    key = b'd' * 32
    store = open_meta_store(tmp_path, key)
    try:
        store.assurance_ledger().append(
            AssuranceEventType.DECISION_COMMITTED, {'decision_kind': 'fixture', 'outcome': 'accepted'},
            correlation_id='scheduled-checkpoint-fixture')
    finally:
        store.close()

    now = 0.0
    registry = attachments.AttachmentRegistry(monotonic=lambda: now, lease_ttl_sec=180)
    monkeypatch.setattr(attachments, 'get_registry', lambda: registry)
    lease = registry.acquire('conversation')
    engine = CanonicalCheckpointEngine(tmp_path, key)
    # Drive real monitor polls without making the outcome depend on sleep timing.
    from queue import Queue

    completed = Queue()
    resume = threading.Event()

    class Polls(threading.Event):
        def wait(self, timeout=None):
            completed.put(threading.current_thread())
            resume.wait()
            resume.clear()
            return self.is_set()

    def poll():
        resume.set()
        completed.get(timeout=30)

    stop = Polls()
    services.start_assurance_monitor(home=tmp_path, master_key=key, stop_event=stop)
    thread = completed.get(timeout=30)
    try:
        assert not engine.managed_inventory()
        now = 40
        registry.begin_request()
        now = 85
        poll()
        assert not engine.managed_inventory()
        registry.end_request(content_call=True)
        now = 100
        registry.begin_request()
        assert registry.renew(lease['attachment_id'])
        registry.end_request()
        now = 144
        poll()
        assert not engine.managed_inventory()
        now = 145
        with background_mutation_unit('projection-outbox') as projecting:
            assert projecting
            poll()
            assert not engine.managed_inventory()
        poll()
        assert len(engine.managed_inventory()) == 1
    finally:
        stop.set()
        resume.set()
        thread.join(30)
        assert not thread.is_alive()


def test_busy_sessions_get_the_next_idle_gap_after_five_minutes_and_retries_start_fresh():
    from daecore.daemon_process.services import _ManagedCheckpointSchedule

    schedule = _ManagedCheckpointSchedule(60, 60, 3600)
    assert not schedule.quiet_enough(1000, (3, True))
    assert not schedule.quiet_enough(1299, (1, True))
    assert not schedule.quiet_enough(1300, None)
    assert schedule.quiet_enough(1301, (0.2, True))
    schedule.record_failure(1302)
    assert not schedule.due(1361)
    assert schedule.due(1362)
    assert not schedule.quiet_enough(1362, (3, True))
    assert schedule.quiet_enough(1363, (10, False))
    schedule.record_success(1364)
    assert not schedule.quiet_enough(1424, (5, False))
    assert schedule.quiet_enough(1429, (10, False))


def test_monitor_loop_creates_first_managed_checkpoint_for_governed_state(
    tmp_path,
    monkeypatch,
    canonical_store_authority,
) -> None:
    from daecore.assurance.events import AssuranceEventType
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
    from daecore.daemon_process.services import (
        start_assurance_monitor as _start_assurance_monitor_loop,
    )
    from daecore.storage import meta_store
    from daecore.storage.meta_store import open_meta_store

    del canonical_store_authority
    master_key = b"d" * 32
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    store = open_meta_store(tmp_path, master_key)
    store.assurance_ledger().append(
        AssuranceEventType.DECISION_COMMITTED,
        {"decision_kind": "fixture", "outcome": "accepted"},
        correlation_id="managed-checkpoint-fixture",
    )
    store.close()

    stop = threading.Event()
    closed = threading.Event()
    watched = []
    real_close = meta_store.MetaStore.close

    def open_owned(*args, **kwargs):
        owned = open_meta_store(*args, **kwargs)
        watched.append(owned)
        return owned

    def close_owned(owned):
        real_close(owned)
        if watched and owned is watched[0]:
            closed.set()

    monkeypatch.setattr(meta_store, 'open_meta_store', open_owned)
    monkeypatch.setattr(meta_store.MetaStore, 'close', close_owned)
    monitor = _start_assurance_monitor_loop(
        home=tmp_path,
        master_key=master_key,
        stop_event=stop,
        poll_seconds=0.01,
    )
    try:
        deadline = time.monotonic() + 30.0
        inventory = ()
        recovery = monitor.snapshot("recovery.checkpoints.health")
        while time.monotonic() < deadline:
            inventory = CanonicalCheckpointEngine(
                tmp_path, master_key
            ).managed_inventory()
            recovery = monitor.snapshot("recovery.checkpoints.health")
            if inventory and recovery.verdict.value == "pass":
                break
            time.sleep(0.02)
        assert len(inventory) == 1
        assert recovery.verdict.value == "pass", recovery.reason_code
        assert recovery.reason_code == "recovery_checkpoint_fresh"
    finally:
        stop.set()
        assert closed.wait(5), 'the monitor retained its metadata store after stopping'
