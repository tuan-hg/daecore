from __future__ import annotations

import os
import threading
from contextlib import contextmanager
from pathlib import Path

import pytest

from daecore.daemon.maintenance.intent import (
    begin_maintenance_intent,
    maintenance_intent_path,
)
from daecore.daemon.maintenance.manifest import begin_maintenance_manifest
from daecore.daemon.quiescence import (
    background_mutation_unit,
    get_quiescence_controller,
    reset_quiescence_controller_for_tests,
)
from daecore.lifecycle_gate import LifecycleMode, acquire_lifecycle_lease
from daecore.operations.registry import policy_binding_for

_RESTORE_OPERATION = "daecore.cli.store.restore"


@pytest.fixture(autouse=True)
def isolated_control(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "system-home"))
    if os.name == "nt":
        monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local-app-data"))
    else:
        monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
        monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg-state"))
    reset_quiescence_controller_for_tests()
    yield
    reset_quiescence_controller_for_tests()


def _intent() -> None:
    attempt = acquire_lifecycle_lease(
        LifecycleMode.MAINTENANCE,
        operation="test maintenance",
    )
    assert attempt.lease is not None
    try:
        begin_maintenance_intent(lease=attempt.lease)
    finally:
        attempt.lease.release()


def test_background_unit_is_counted_until_it_exits() -> None:
    controller = get_quiescence_controller()

    with background_mutation_unit("projection-outbox") as admitted:
        assert admitted is True
        assert controller.snapshot().active_units == (("projection-outbox", 1),)

    assert controller.snapshot().active_units == ()
    assert controller.wait_for_quiescence(timeout_sec=0.01) is True


@pytest.mark.parametrize('state', ['disabled', 'indeterminate'])
def test_background_refusal_does_not_register_work(monkeypatch, state):
    monkeypatch.setattr('daecore.enablement.sentinel_state', lambda **_kw: state)
    with background_mutation_unit('projection-outbox') as admitted:
        assert admitted is False
        assert get_quiescence_controller().snapshot().active_units == ()


def test_user_disable_sentinel_refuses_new_background_mutation(
    tmp_path, monkeypatch,
) -> None:
    """The durable kill switch must fence workers already inside the daemon."""
    home = tmp_path / "home"
    home.mkdir()
    (home / "disabled").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("DAECORE_HOME", str(home))

    with background_mutation_unit("live-reindex-watcher") as admitted:
        assert admitted is False

    assert get_quiescence_controller().snapshot().active_units == ()


def test_durable_intent_blocks_new_background_units() -> None:
    _intent()

    with background_mutation_unit("daemon-scheduler") as admitted:
        assert admitted is False

    snapshot = get_quiescence_controller().snapshot()
    assert snapshot.durable_blocked is True
    assert snapshot.active_units == ()


# An unsafe control folder stays refused until someone changes its access,
# so background work waits quietly instead of failing on every tick.
@pytest.mark.parametrize("code", ["operation.uninstall_pending", "operation.control_unsafe"])
def test_a_paused_installation_pauses_new_background_units(monkeypatch, code) -> None:
    from daecore.operations import runtime
    from daecore.operations.errors import OperationRefusal, OperationRefusedError

    @contextmanager
    def refused_scope(*_args, **_kwargs):
        raise OperationRefusedError(OperationRefusal(
            code=code,
            requested_operation="daecore.background.projection_outbox",
            blocked_by="uninstall",
            posture="offline",
            retryable=True,
            retry_after_class="after-maintenance",
            recovery_action="converge the interrupted uninstall",
            correlation_id=None,
            reason="an interrupted uninstall requires convergence",
        ))
        yield  # pragma: no cover

    monkeypatch.setattr(runtime, "operation_scope", refused_scope)

    with background_mutation_unit("projection-outbox") as admitted:
        assert admitted is False

    assert get_quiescence_controller().snapshot().active_units == ()


def test_corrupt_intent_fails_closed_without_rewrite() -> None:
    path = maintenance_intent_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"{not-json")

    with background_mutation_unit("live-reindex-watcher") as admitted:
        assert admitted is False

    assert path.read_bytes() == b"{not-json"


def test_orphan_manifest_blocks_new_background_units() -> None:
    attempt = acquire_lifecycle_lease(
        LifecycleMode.MAINTENANCE,
        operation=_RESTORE_OPERATION,
    )
    assert attempt.lease is not None
    intent = begin_maintenance_intent(lease=attempt.lease)
    begin_maintenance_manifest(
        lease=attempt.lease,
        intent=intent,
        operation_journal_kind="store-restore",
        operation_journal_id="restore-orphan",
        daemon_was_running=False,
        operation_binding=policy_binding_for(_RESTORE_OPERATION),
    )
    maintenance_intent_path().unlink()
    attempt.lease.release()

    with background_mutation_unit("live-reindex-watcher") as admitted:
        assert admitted is False

    assert get_quiescence_controller().snapshot().durable_blocked is True


def test_requested_pause_waits_for_active_unit_then_quiesces() -> None:
    controller = get_quiescence_controller()
    entered = threading.Event()
    release = threading.Event()

    def worker() -> None:
        with background_mutation_unit("package-convergence") as admitted:
            assert admitted is True
            entered.set()
            release.wait(2.0)

    thread = threading.Thread(target=worker)
    thread.start()
    assert entered.wait(1.0)
    controller.request_quiescence("maintenance admission closed")

    with background_mutation_unit("daemon-scheduler") as admitted:
        assert admitted is False
    assert controller.wait_for_quiescence(timeout_sec=0.01) is False

    release.set()
    thread.join(1.0)
    assert controller.wait_for_quiescence(timeout_sec=1.0) is True
    assert controller.snapshot().reason == "maintenance admission closed"


def test_failed_entry_can_reopen_background_admission() -> None:
    controller = get_quiescence_controller()
    controller.request_quiescence("maintenance entry")

    assert controller.reopen_after_failed_maintenance() is True
    assert controller.snapshot().requested is False

    with background_mutation_unit("projection-outbox") as admitted:
        assert admitted is True


def test_index_mutation_admission_defers_to_manual_priority(monkeypatch):
    from daecore.daemon import quiescence
    from daecore.storage.index.generations import build_priority

    monkeypatch.setattr(
        build_priority, 'manual_build_priority_requested_by_other', lambda: True,
    )
    controller = quiescence.MaintenanceQuiescenceController()
    # Both lease-contending units defer while a manual refresh holds
    # priority. `automatic-index-build` is the one whose absence broke the
    # refresh's convergence argument: a query-triggered rebuild could re-take
    # the generation lease and burn the manual run's whole priority-wait
    # budget.
    with controller.mutation_unit('live-reindex-watcher') as admitted:
        assert admitted is False
    with controller.mutation_unit('automatic-index-build') as admitted:
        assert admitted is False
    # ...and store-side units keep flowing: the fence scopes to the units
    # that contend for the generation lifecycle.
    with controller.mutation_unit('native-memory-sync') as admitted:
        assert admitted is True


@pytest.mark.parametrize("failure", ["schema", "unreadable"])
def test_index_mutation_admission_fails_closed_on_unknown_priority_fence(monkeypatch, failure):
    from daecore.daemon import quiescence
    from daecore.storage.index.generations import build_priority

    def _unknown_fence():
        if failure == "unreadable":
            raise OSError('priority check unavailable')
        raise build_priority.BuildPriorityFenceError('unsupported fence schema')

    monkeypatch.setattr(
        build_priority,
        'manual_build_priority_requested_by_other',
        _unknown_fence,
    )
    controller = quiescence.MaintenanceQuiescenceController()

    with controller.mutation_unit('automatic-index-build') as admitted:
        assert admitted is False
    monkeypatch.setattr(build_priority, 'manual_build_priority_requested_by_other', lambda: False)
    with controller.mutation_unit('automatic-index-build') as admitted:
        assert admitted is True


def test_a_failing_priority_check_is_reported_once_per_failure(monkeypatch, caplog):
    from daecore.daemon import quiescence
    from daecore.storage.index.generations import build_priority

    state = {'fail': True}

    def _probe():
        if state['fail']:
            raise OSError('priority check unavailable')
        return False

    monkeypatch.setattr(build_priority, 'manual_build_priority_requested_by_other', _probe)
    controller = quiescence.MaintenanceQuiescenceController()

    def attempt():
        with controller.mutation_unit('automatic-index-build') as admitted:
            return admitted

    def warnings():
        return [r for r in caplog.records if 'manual build priority' in r.getMessage()]

    with caplog.at_level('WARNING', logger=quiescence.__name__):
        assert [attempt(), attempt()] == [False, False]
        assert len(warnings()) == 1
        state['fail'] = False
        assert attempt() is True
        state['fail'] = True
        assert attempt() is False
        assert len(warnings()) == 2


def test_unreadable_priority_file_defers_only_index_writes_until_recovery(isolated_daecore_home):
    from daecore.daemon import quiescence
    from daecore.storage.index.generations import build_priority

    path = build_priority.build_priority_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'\xff')
    with pytest.raises(build_priority.BuildPriorityFenceError):
        build_priority.manual_build_priority_requested_by_other()
    controller = quiescence.MaintenanceQuiescenceController()
    with controller.mutation_unit('automatic-index-build') as admitted:
        assert not admitted
    with controller.mutation_unit('native-memory-sync') as admitted:
        assert admitted
    path.unlink()
    with controller.mutation_unit('automatic-index-build') as admitted:
        assert admitted
