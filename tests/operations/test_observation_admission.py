"""Diagnostic waiting preserves existing work and owns locks through cancellation."""
from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

from daecore.operations.admission import admit_operation, resume_operation_admission
from daecore.operations.contract import Authority, Effect, Initiator, Posture
from daecore.operations.errors import OperationAuthorityError, OperationRefusedError
from daecore.operations.lease import acquire_operation_admission_lease
from daecore.operations.registry import INTERNAL_OPERATION_TYPES, descriptor_for
from daecore.operations.runtime import operation_scope


@pytest.mark.parametrize('index', range(4), ids=['global-gate', 'global-lock', 'writer-gate', 'writer-lock'])
@pytest.mark.parametrize('boundary', ['factory', 'after-acquire'])
def test_interrupted_acquisition_closes_every_untransferred_handle(isolated_control, monkeypatch, index, boundary):
    from daecore.operations import lease

    original = lease.lock_operations
    calls = 0

    def interrupt(*, exclusive):
        nonlocal calls
        targeted = calls == index
        calls += 1
        if targeted and boundary == 'factory':
            raise KeyboardInterrupt
        lock, unlock = original(exclusive=exclusive)

        def acquire(fd):
            lock(fd)
            if targeted:
                raise KeyboardInterrupt

        return acquire, unlock

    monkeypatch.setattr(lease, 'lock_operations', interrupt)
    with pytest.raises(KeyboardInterrupt) as caught:
        acquire_operation_admission_lease(exclusive=True, observation=True)
    # Keep the entire traceback alive. Garbage collection must not be the
    # mechanism that releases any just-acquired native handle.
    assert caught.value.__traceback__ is not None
    monkeypatch.setattr(lease, 'lock_operations', original)
    recovered = acquire_operation_admission_lease(exclusive=True, observation=True)
    assert recovered is not None
    recovered.release()


def _failing_admission_lock(monkeypatch, *, code, winerror=None, index=None):
    """Fail the admission lock attempt at ``index`` (every attempt when None) with ``code``."""
    import os

    from daecore.operations import lease

    original = lease.lock_operations
    calls = 0

    def failing(*, exclusive):
        nonlocal calls
        targeted = index is None or calls == index
        calls += 1
        lock, unlock = original(exclusive=exclusive)

        def acquire(fd):
            if not targeted:
                return lock(fd)
            failure = OSError(code, os.strerror(code))
            if winerror is not None:
                failure.winerror = winerror
            raise failure

        return acquire, unlock

    monkeypatch.setattr(lease, 'lock_operations', failing)
    return original


@pytest.mark.parametrize('index, name', enumerate([
    'operation admission gate', 'operation admission lock', 'operation writer gate', 'operation writer lock']))
def test_a_denied_admission_lock_is_a_fault_at_once_and_releases_every_handle(isolated_control, monkeypatch,
                                                                               index, name):
    import errno
    import time

    from daecore._exclusive_lock import OperationAdmissionLockError
    from daecore.operations import lease

    # Windows reports a denied lock with EACCES and its own code, which names no holder.
    original = _failing_admission_lock(monkeypatch, code=errno.EACCES, winerror=5, index=index)
    polled = []
    started = time.monotonic()
    with pytest.raises(OperationAdmissionLockError) as raised:
        acquire_operation_admission_lease(exclusive=True, observation=True, timeout_sec=5,
                                          on_poll=lambda: polled.append(True))
    assert time.monotonic() - started < 1 and polled == []
    assert (raised.value.errno, raised.value.winerror, raised.value.lock) == (errno.EACCES, 5, name)
    assert raised.value.problem == 'Daecore could not acquire its operation lock (EACCES).'
    monkeypatch.setattr(lease, 'lock_operations', original)
    # Nothing leaked: the writer lock (observation) and the main lock (plain exclusive) are each free.
    for observation in (True, False):
        recovered = acquire_operation_admission_lease(exclusive=True, observation=observation)
        assert recovered is not None
        recovered.release()


@pytest.mark.parametrize('code, winerror, contended', [
    (13, 33, True), (13, 32, True), (11, None, True), (16, None, False), (9, None, False),
], ids=['lock-violation', 'sharing-violation', 'errno-contention', 'errno-busy', 'errno-fault'])
def test_admission_reads_only_a_contention_signal_as_another_holder(isolated_control, monkeypatch,
                                                                     code, winerror, contended):
    from daecore._exclusive_lock import OperationAdmissionLockError
    from daecore.operations.lease import exclusive_admission_held

    created = acquire_operation_admission_lease(exclusive=True, observation=True)
    assert created is not None
    created.release()
    _failing_admission_lock(monkeypatch, code=code, winerror=winerror)
    if contended:
        assert acquire_operation_admission_lease(exclusive=True, observation=True, timeout_sec=0.0) is None
        assert exclusive_admission_held() is True
    else:
        with pytest.raises(OperationAdmissionLockError):
            acquire_operation_admission_lease(exclusive=True, observation=True, timeout_sec=0.0)
        # A lock that failed is no proof that another process holds admission.
        with pytest.raises(OperationAdmissionLockError):
            exclusive_admission_held()


@pytest.mark.parametrize('end_parent', ['close', 'suspend'])
def test_internal_child_borrows_custody_but_keeps_its_authority_and_lifetime(isolated_control, end_parent):
    child_type = INTERNAL_OPERATION_TYPES['key-material-provision']
    with operation_scope('daecore.cli.absorb', initiator=Initiator.CLI) as parent:
        with operation_scope(child_type, initiator=Initiator.INTERNAL) as child:
            assert child.has_admission_lease and child.active
            child.require(Authority.KEY_MATERIAL, Effect.MUTATE)
            with pytest.raises(OperationAuthorityError):
                parent.require(Authority.KEY_MATERIAL, Effect.MUTATE)
            with pytest.raises(OperationAuthorityError, match='borrowed'):
                child.suspend_admission_lease()
        assert parent.active
        assert acquire_operation_admission_lease(exclusive=True, observation=True) is None
        with operation_scope(child_type, initiator=Initiator.INTERNAL) as child:
            if end_parent == 'close':
                parent.close()
            else:
                parent.suspend_admission_lease()
            assert not child.active
            with pytest.raises(OperationAuthorityError):
                child.require(Authority.KEY_MATERIAL, Effect.MUTATE)
            recovered = acquire_operation_admission_lease(exclusive=True, observation=True)
            assert recovered is not None
            recovered.release()
            if end_parent == 'suspend':
                resume_operation_admission(parent)
                assert parent.active
                assert not child.active
                with pytest.raises(OperationAuthorityError):
                    child.require(Authority.KEY_MATERIAL, Effect.MUTATE)


def test_doctor_and_its_readers_cannot_lend_write_custody(isolated_control):
    child_type = INTERNAL_OPERATION_TYPES['key-material-provision']
    with operation_scope('daecore.cli.doctor', initiator=Initiator.CLI):
        with pytest.raises(OperationRefusedError):
            admit_operation(child_type, initiator=Initiator.INTERNAL)
        with operation_scope('daecore.mcp.inspect', initiator=Initiator.MCP) as reader:
            assert reader.read_only
            with pytest.raises(OperationRefusedError):
                admit_operation(child_type, initiator=Initiator.INTERNAL)


def test_borrowed_children_still_recheck_maintenance_barriers(isolated_control, monkeypatch):
    from daecore.daemon.automatic_recovery import AutomaticRecoveryResult, AutomaticRecoveryState
    from daecore.daemon.maintenance.intent import maintenance_intent_path

    monkeypatch.setattr('daecore.daemon.automatic_recovery.attempt_automatic_maintenance_recovery',
                        lambda **_options: AutomaticRecoveryResult(AutomaticRecoveryState.NOT_NEEDED))
    with operation_scope('daecore.cli.absorb', initiator=Initiator.CLI):
        path = maintenance_intent_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('invalid maintenance owner', encoding='utf-8')
        with pytest.raises(OperationRefusedError) as caught:
            admit_operation(INTERNAL_OPERATION_TYPES['key-material-provision'], initiator=Initiator.INTERNAL)
        assert caught.value.refusal.code == 'operation.maintenance_active'


def test_doctor_excludes_writes_and_offline_changes_but_admits_readers(
    isolated_control: Path,
) -> None:
    operation_type = "daecore.cli.doctor"
    descriptor = descriptor_for(operation_type)
    assert descriptor is not None
    assert descriptor.minimum_posture is Posture.RESTRICTED_READ
    assert descriptor.lock_plan == ('operation-admission-shared', 'operation-writes-exclusive')

    shared = acquire_operation_admission_lease(exclusive=False)
    assert shared is not None
    try:
        with pytest.raises(OperationRefusedError) as raised:
            admit_operation(
                operation_type,
                initiator=Initiator.CLI,
                timeout_sec=0,
            )
        assert raised.value.refusal.code == "operation.admission_busy"
        assert raised.value.refusal.posture == Posture.RESTRICTED_READ.value
    finally:
        shared.release()

    context = admit_operation(operation_type, initiator=Initiator.CLI)
    try:
        assert context.effective_posture is Posture.RESTRICTED_READ
        context.require(Authority.CANONICAL_STORE, Effect.MUTATE)
        assert acquire_operation_admission_lease(exclusive=False) is None
        assert acquire_operation_admission_lease(exclusive=True) is None
        for operation, initiator in (
            ('daecore.cli.search', Initiator.CLI),
            ('daecore.mcp.recall', Initiator.MCP),
            ('daecore.mcp.inspect', Initiator.MCP),
        ):
            with operation_scope(operation, initiator=initiator) as reader:
                from daecore import read_posture

                assert reader.read_only
                assert read_posture.active()
        assert not read_posture.active()
    finally:
        context.close()

    reopened = acquire_operation_admission_lease(exclusive=False)
    assert reopened is not None
    reopened.release()


def test_deep_observation_defers_background_without_refusal_log_churn(
    isolated_control: Path,
    tmp_path: Path,
) -> None:
    from daecore.daemon.quiescence import background_mutation_unit

    event_path = tmp_path / "system-home" / "daemon_events.jsonl"
    with operation_scope(
        "daecore.cli.doctor",
        initiator=Initiator.CLI,
    ):
        with background_mutation_unit("assurance-monitor") as admitted:
            assert admitted is False

    rows = [
        json.loads(line)
        for line in event_path.read_text(encoding="utf-8").splitlines()
    ]
    assert [row["kind"] for row in rows] == [
        "operation.started",
        "operation.completed",
    ]


def test_deep_observation_never_advances_maintenance_recovery(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "daecore.daemon.automatic_recovery.attempt_automatic_maintenance_recovery",
        lambda **_options: (_ for _ in ()).throw(
            AssertionError("diagnosis must not advance recovery")
        ),
    )

    context = admit_operation(
        "daecore.cli.doctor",
        initiator=Initiator.CLI,
        timeout_sec=0,
    )
    context.close()


def test_doctor_writer_priority_keeps_new_reads_open_and_releases_every_lock(isolated_control):

    writer = acquire_operation_admission_lease(exclusive=False)
    assert writer is not None
    waiting, admitted, finish = threading.Event(), threading.Event(), threading.Event()
    errors = []

    def doctor():
        try:
            with operation_scope('daecore.cli.doctor', initiator=Initiator.CLI, on_wait=waiting.set):
                admitted.set()
                assert finish.wait(5)
        except Exception as exc:  # noqa: BLE001 - return the worker failure to the test thread
            errors.append(exc)

    worker = threading.Thread(target=doctor)
    worker.start()
    try:
        assert waiting.wait(5)
        with operation_scope('daecore.mcp.inspect', initiator=Initiator.MCP) as reader:
            assert reader.read_only
            assert not admitted.is_set()
            assert acquire_operation_admission_lease(exclusive=False) is None
            writer.release()
            assert admitted.wait(5)  # the effect-free reader does not hold up Doctor
            assert acquire_operation_admission_lease(exclusive=False) is None
            finish.set()
            worker.join(5)
            assert not worker.is_alive()
            assert not errors
            # Offline replacement still has to drain this reader.
            assert acquire_operation_admission_lease(exclusive=True) is None
        recovered = acquire_operation_admission_lease(exclusive=True)
        assert recovered is not None
        recovered.release()
    finally:
        writer.release()
        finish.set()
        worker.join(5)


@pytest.mark.parametrize('tool', ['recall', 'inspect', 'browse', 'fetch_stats', 'recent_context', 'explore_link'])
def test_memory_reads_never_admit_automatic_recovery(isolated_control, monkeypatch, tool):
    monkeypatch.setattr('daecore.daemon.automatic_recovery.attempt_automatic_maintenance_recovery',
                        lambda **_options: pytest.fail('a read attempted mutation recovery'))
    with operation_scope(f'daecore.mcp.{tool}', initiator=Initiator.MCP):
        pass


def test_doctor_does_not_wait_for_corrupt_maintenance(isolated_control, monkeypatch):
    from daecore.daemon.maintenance.intent import maintenance_intent_path

    path = maintenance_intent_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('corrupt', encoding='utf-8')
    with pytest.raises(OperationRefusedError) as caught:
        admit_operation('daecore.cli.doctor', initiator=Initiator.CLI,
                        on_wait=lambda: pytest.fail('corruption was treated as live work'))
    assert caught.value.refusal.code == 'operation.maintenance_active'
