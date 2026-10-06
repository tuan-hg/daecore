from __future__ import annotations

import threading
import time


def test_assurance_monitor_default_poll_avoids_one_hertz_idle_work() -> None:
    from daecore.cli.daemon_commands import ASSURANCE_MONITOR_POLL_SECONDS

    assert ASSURANCE_MONITOR_POLL_SECONDS == 5.0


def test_managed_checkpoint_schedule_rate_limits_and_backs_off() -> None:
    from daecore.cli.daemon_commands.services import _ManagedCheckpointSchedule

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


def test_monitor_loop_without_master_key_is_inert(tmp_path) -> None:
    from daecore.cli.daemon_commands import _start_assurance_monitor_loop

    assert _start_assurance_monitor_loop(home=tmp_path, master_key=None) is None
    assert not any(tmp_path.iterdir())


def test_monitor_loop_creates_first_managed_checkpoint_for_governed_state(
    tmp_path,
    monkeypatch,
    canonical_store_authority,
) -> None:
    from daecore.assurance.events import AssuranceEventType
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
    from daecore.cli.daemon_commands import _start_assurance_monitor_loop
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
    monitor = _start_assurance_monitor_loop(
        home=tmp_path,
        master_key=master_key,
        stop_event=stop,
        poll_seconds=0.01,
    )
    try:
        deadline = time.monotonic() + 5.0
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
