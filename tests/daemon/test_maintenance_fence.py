from __future__ import annotations

import contextlib
import logging
import os
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from daecore.daemon import fence as fence_module
from daecore.daemon.fence import (
    DaemonStopResult,
    MaintenanceFenceError,
    enter_offline_maintenance,
)
from daecore.daemon.maintenance.intent import read_maintenance_intent
from daecore.daemon.maintenance.manifest import read_maintenance_manifest
from daecore.daemon.maintenance.records import (
    InstallationIdentity,
    MaintenancePhase,
)
from daecore.daemon.maintenance.verification import (
    MaintenanceVerification,
    installation_identity_sha256,
)
from daecore.lifecycle_gate import read_lifecycle_decision
from daecore.memory.canonical.store_schema import ENCRYPTED_SCHEMA_VERSION
from daecore.operations.contract import Initiator
from daecore.operations.runtime import operation_scope
from daecore.storage.index.schema import SCHEMA_VERSION

_CLASSIFIER_OPERATION = "daecore.cli.memory.reclassify.apply"
_RESTORE_OPERATION = "daecore.cli.store.restore"


def _identity(seed: str = "a") -> InstallationIdentity:
    return InstallationIdentity(
        runtime_fingerprint=seed * 32,
        store_semantic_sha256=seed * 64,
        store_schema_version=str(ENCRYPTED_SCHEMA_VERSION),
        store_record_count=12,
        projection_outbox_count=2,
        projection_outbox_max_seq=19,
        index_generation=7,
        index_pointer_sha256=seed * 64,
        index_semantic_sha256=seed * 64,
        index_schema_version=str(SCHEMA_VERSION),
        index_config_hash=seed * 16,
        index_chunk_count=120,
        source_indexed_at_micro="1784300000.25",
        config_sha256=seed * 64,
        config_index_signature=seed * 16,
        captured_at="2026-07-17T12:00:00Z",
    )


def _config(tmp_path: Path):
    return SimpleNamespace(index_path=tmp_path / "index.db")


def _verification(seed: str = "b") -> MaintenanceVerification:
    identity = _identity(seed)
    return MaintenanceVerification(
        selected_identity=identity,
        selected_identity_sha256=installation_identity_sha256(identity),
        operation_verification_sha256="e" * 64,
        verification_sha256="f" * 64,
    )


def _completed_restore_with_snapshot(tmp_path, monkeypatch, *, legacy=False):
    """Use the real fence and work protocol with fixed installation proof inputs."""
    from daecore.backup.core import _RESTORE_ROLLBACK_FAMILY

    home = tmp_path / 'owner-home'
    monkeypatch.setenv('DAECORE_HOME', str(home))
    config = SimpleNamespace(memory_root=home / 'memory', index_path=home / 'index.db')
    monkeypatch.setattr(fence_module, '_daemon_service_was_running', lambda: False)
    monkeypatch.setattr(fence_module, '_quiesce_and_stop_daemon', lambda *_a, **_k: DaemonStopResult(False, 'offline'))
    monkeypatch.setattr(fence_module, '_daemon_lock_context', contextlib.nullcontext)
    monkeypatch.setattr(fence_module, 'capture_installation_identity', lambda _config: _identity())
    monkeypatch.setattr(fence_module, 'verify_reopen_state', lambda *_a, **_k: _verification('a'))
    journal_id = uuid4().hex
    if legacy:
        snapshot = home / f'restore-{journal_id}.rollback'
        snapshot.mkdir(parents=True)
        (snapshot / 'store.enc').write_bytes(b'recovery bytes')
    else:
        with _RESTORE_ROLLBACK_FAMILY.allocate(home, journal_id) as group:
            snapshot = group.payload
            snapshot.mkdir()
            (snapshot / 'store.enc').write_bytes(b'recovery bytes')
            group.retain('resumable', reason='the restore still owns this snapshot')
    return home, config, journal_id, snapshot


@pytest.mark.parametrize('legacy', [False, True])
def test_completed_restore_reopens_while_its_reader_keeps_the_snapshot(
    isolated_control, tmp_path, monkeypatch, legacy,
):
    from daecore.backup.core import _RESTORE_ROLLBACK_FAMILY
    from daecore.daemon.recovery import collect_completed_operation_work
    from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES

    home, config, journal_id, snapshot = _completed_restore_with_snapshot(tmp_path, monkeypatch, legacy=legacy)
    with _RESTORE_ROLLBACK_FAMILY.read(home, journal_id):
        with operation_scope(_RESTORE_OPERATION, initiator=Initiator.CLI) as operation:
            with enter_offline_maintenance(config, operation_context=operation,
                                          operation_journal_kind='store-restore-v1',
                                          operation_journal_id=journal_id) as handle:
                handle.verify_current_and_reopen(evidence={'outcome': 'restored'})
        assert read_maintenance_manifest() is None
        assert read_maintenance_intent() is None
        assert not read_lifecycle_decision().active
        assert (snapshot / 'store.enc').read_bytes() == b'recovery bytes'
        proofs = list((home / 'work').glob('maintenance-release-*/payload'))
        assert len(proofs) == 1
        assert read_maintenance_manifest(proofs[0]).phase is MaintenancePhase.REOPENING
    with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['artifact-prune'], initiator=Initiator.SCHEDULER):
        outcomes = collect_completed_operation_work(home)
    assert outcomes and all(item.status in {'removed', 'absent'} for item in outcomes)
    assert not snapshot.exists()
    assert not list((home / 'work').glob('maintenance-release-*'))


def test_cleanup_exception_keeps_completion_proof_without_stranding_the_fence(
    isolated_control, tmp_path, monkeypatch,
):
    from daecore.backup import core
    from daecore.daemon.recovery import collect_completed_operation_work
    from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES

    home, config, journal_id, snapshot = _completed_restore_with_snapshot(tmp_path, monkeypatch)
    def fail(*_args, **_kwargs):
        raise PermissionError('a scanner still holds the rollback copy')
    with monkeypatch.context() as failure:
        failure.setattr(core.STORE_RESTORE_RECOVERY_ADAPTER, 'release_verified_work', fail)
        with operation_scope(_RESTORE_OPERATION, initiator=Initiator.CLI) as operation:
            with enter_offline_maintenance(config, operation_context=operation,
                                          operation_journal_kind='store-restore-v1',
                                          operation_journal_id=journal_id) as handle:
                handle.verify_current_and_reopen(evidence={'outcome': 'restored'})
    assert read_maintenance_manifest() is None and read_maintenance_intent() is None
    assert snapshot.exists()
    assert list((home / 'work').glob('maintenance-release-*/payload'))
    with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['artifact-prune'], initiator=Initiator.SCHEDULER):
        assert all(item.status in {'removed', 'absent'} for item in collect_completed_operation_work(home))
    assert not snapshot.exists()


@pytest.mark.parametrize('legacy', [False, True])
def test_process_death_after_completion_leaves_a_collectable_rollback_copy(
    isolated_control, tmp_path, monkeypatch, legacy,
):
    import json
    import subprocess
    import sys

    from daecore.daemon.recovery import collect_completed_operation_work
    from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES
    from daecore.testing.crashpoints import CRASH_EXIT_CODE

    home, _config_value, journal_id, snapshot = _completed_restore_with_snapshot(tmp_path, monkeypatch, legacy=legacy)
    code = '''
import contextlib, json, sys
from pathlib import Path
from types import SimpleNamespace
from daecore.daemon import fence
from daecore.daemon.maintenance.records import InstallationIdentity
from daecore.daemon.maintenance.verification import MaintenanceVerification, installation_identity_sha256
from daecore.operations.contract import Initiator
from daecore.operations.runtime import operation_scope
home = Path(sys.argv[1])
identity = InstallationIdentity(**json.loads(sys.argv[3]))
fence._daemon_service_was_running = lambda: False
fence._quiesce_and_stop_daemon = lambda *_a, **_k: fence.DaemonStopResult(False, 'offline')
fence._daemon_lock_context = contextlib.nullcontext
fence.capture_installation_identity = lambda _config: identity
fence.verify_reopen_state = lambda *_a, **_k: MaintenanceVerification(
    identity, installation_identity_sha256(identity), 'e' * 64, 'f' * 64)
config = SimpleNamespace(memory_root=home / 'memory', index_path=home / 'index.db')
with operation_scope('daecore.cli.store.restore', initiator=Initiator.CLI) as operation:
    with fence.enter_offline_maintenance(config, operation_context=operation,
            operation_journal_kind='store-restore-v1', operation_journal_id=sys.argv[2]) as handle:
        handle.verify_current_and_reopen(evidence={'outcome': 'restored'})
'''
    result = subprocess.run([sys.executable, '-c', code, str(home), journal_id, json.dumps(_identity().as_dict())],
                            env={**os.environ, 'DAECORE_CRASHPOINT': 'drill:maintenance-completed-before-work-release'},
                            capture_output=True, text=True, timeout=25)
    assert result.returncode == CRASH_EXIT_CODE, result.stdout + result.stderr
    assert read_maintenance_manifest() is None and read_maintenance_intent() is None
    assert snapshot.exists()
    assert list((home / 'work').glob('maintenance-release-*/payload'))
    with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['artifact-prune'], initiator=Initiator.SCHEDULER):
        outcomes = collect_completed_operation_work(home)
    assert outcomes and all(item.status in {'removed', 'absent'} for item in outcomes)
    assert not snapshot.exists()
    assert not list((home / 'work').glob('maintenance-release-*'))


def test_changed_completion_proof_cannot_release_a_legacy_snapshot(
    isolated_control, tmp_path, monkeypatch,
):
    import json

    from daecore.backup.core import _RESTORE_ROLLBACK_FAMILY
    from daecore.daemon.recovery import collect_completed_operation_work
    from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES

    home, config, journal_id, snapshot = _completed_restore_with_snapshot(tmp_path, monkeypatch, legacy=True)
    with _RESTORE_ROLLBACK_FAMILY.read(home, journal_id):
        with operation_scope(_RESTORE_OPERATION, initiator=Initiator.CLI) as operation:
            with enter_offline_maintenance(config, operation_context=operation,
                                          operation_journal_kind='store-restore-v1',
                                          operation_journal_id=journal_id) as handle:
                handle.verify_current_and_reopen(evidence={'outcome': 'restored'})
    proof, = (home / 'work').glob('maintenance-release-*/payload')
    record = json.loads(proof.read_text(encoding='utf-8'))
    record['operation_journal_id'] = 'd' * 32
    proof.write_text(json.dumps(record), encoding='utf-8')
    with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['artifact-prune'], initiator=Initiator.SCHEDULER):
        outcomes = collect_completed_operation_work(home)
    assert any(item.status == 'failed' for item in outcomes)
    assert (snapshot / 'store.enc').read_bytes() == b'recovery bytes'
    assert proof.exists()


@pytest.mark.parametrize('legacy', [False, True])
def test_reopen_needs_no_new_work_allocation_after_mutation(
    isolated_control, tmp_path, monkeypatch, legacy,
):
    from daecore.work import WorkArea, WorkError

    home, config, journal_id, snapshot = _completed_restore_with_snapshot(tmp_path, monkeypatch, legacy=legacy)
    def full(*_args, **_kwargs):
        raise WorkError('work capacity was consumed by another operation')
    with operation_scope(_RESTORE_OPERATION, initiator=Initiator.CLI) as operation:
        with enter_offline_maintenance(config, operation_context=operation,
                                      operation_journal_kind='store-restore-v1',
                                      operation_journal_id=journal_id) as handle:
            handle.mark_cutover()
            with monkeypatch.context() as capacity:
                capacity.setattr(WorkArea, 'allocate', full)
                handle.verify_current_and_reopen(evidence={'outcome': 'restored'})
    assert read_maintenance_manifest() is None and read_maintenance_intent() is None
    assert not read_lifecycle_decision().active
    if legacy:
        assert snapshot.exists()
        assert list((home / 'work').glob('maintenance-release-*/payload'))
    else:
        assert not snapshot.exists()


def test_completion_capacity_refusal_happens_before_mutation_and_clears_entry(
    isolated_control, tmp_path, monkeypatch,
):
    from daecore.work import WorkArea, WorkError

    _home, config, journal_id, snapshot = _completed_restore_with_snapshot(tmp_path, monkeypatch)
    def full(*_args, **_kwargs):
        raise WorkError('work area is full')
    monkeypatch.setattr(WorkArea, 'allocate', full)
    with operation_scope(_RESTORE_OPERATION, initiator=Initiator.CLI) as operation:
        with pytest.raises(MaintenanceFenceError, match='work area is full'):
            enter_offline_maintenance(config, operation_context=operation,
                                      operation_journal_kind='store-restore-v1',
                                      operation_journal_id=journal_id)
    assert read_maintenance_manifest() is None and read_maintenance_intent() is None
    assert not read_lifecycle_decision().active
    assert (snapshot / 'store.enc').read_bytes() == b'recovery bytes'


def test_entry_stops_daemon_holds_lock_then_captures_frozen_identity(
    isolated_control: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []

    def stop(_intent, *, timeout_sec):
        events.append(f"stop:{timeout_sec}")
        return DaemonStopResult(was_running=True, detail="stopped")

    @contextlib.contextmanager
    def daemon_lock():
        events.append("lock-enter")
        try:
            yield object()
        finally:
            events.append("lock-exit")

    monkeypatch.setattr(fence_module, "_quiesce_and_stop_daemon", stop)
    monkeypatch.setattr(fence_module, "_daemon_service_was_running", lambda: True)
    monkeypatch.setattr(fence_module, "_daemon_lock_context", daemon_lock)
    monkeypatch.setattr(
        fence_module,
        "capture_installation_identity",
        lambda _config: events.append("identity") or _identity(),
    )

    with operation_scope(_CLASSIFIER_OPERATION, initiator=Initiator.CLI) as operation:
        handle = enter_offline_maintenance(
            _config(tmp_path),
            operation_context=operation,
            operation_journal_kind="classifier-promotion",
            operation_journal_id="promotion-1",
            timeout_sec=4.0,
        )
        try:
            assert events == ["stop:4.0", "lock-enter", "identity"]
            assert handle.manifest.phase is MaintenancePhase.FENCED
            assert handle.manifest.frozen_identity == _identity()
            assert read_maintenance_intent() is not None
        finally:
            handle.defer_to_recovery()

    assert events[-1] == "lock-exit"
    assert read_maintenance_manifest().phase is MaintenancePhase.RECOVERY_REQUIRED
    assert read_lifecycle_decision().active is False


def test_entry_never_extends_the_caller_timeout_for_admission(
    isolated_control: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed_timeouts: list[float] = []
    real_acquire = fence_module.acquire_operation_admission_lease
    clock = iter((100.0, 102.5, 102.5))

    monkeypatch.setattr(
        fence_module,
        "_quiesce_and_stop_daemon",
        lambda _intent, *, timeout_sec: DaemonStopResult(False, "not running"),
    )
    monkeypatch.setattr(fence_module, "_daemon_service_was_running", lambda: False)
    monkeypatch.setattr(
        fence_module,
        "capture_installation_identity",
        lambda _config: _identity(),
    )
    monkeypatch.setattr(
        fence_module,
        "time",
        SimpleNamespace(monotonic=lambda: next(clock)),
    )

    def acquire(*, exclusive: bool, timeout_sec: float):
        observed_timeouts.append(timeout_sec)
        return real_acquire(exclusive=exclusive, timeout_sec=timeout_sec)

    monkeypatch.setattr(
        fence_module,
        "acquire_operation_admission_lease",
        acquire,
    )

    with operation_scope(_RESTORE_OPERATION, initiator=Initiator.CLI) as operation:
        handle = enter_offline_maintenance(
            _config(tmp_path),
            operation_context=operation,
            operation_journal_kind="store-restore-v1",
            operation_journal_id=uuid4().hex,
            timeout_sec=2.0,
        )
        handle.defer_to_recovery()

    assert observed_timeouts == [0.0]


def test_safe_entry_failure_removes_provisional_barriers(
    isolated_control: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_stop(_intent, *, timeout_sec):
        raise fence_module._SafeMaintenanceEntryError("daemon quiescence failed")

    monkeypatch.setattr(fence_module, "_quiesce_and_stop_daemon", fail_stop)
    monkeypatch.setattr(fence_module, "_daemon_service_was_running", lambda: False)

    with operation_scope(_RESTORE_OPERATION, initiator=Initiator.CLI) as operation:
        with pytest.raises(MaintenanceFenceError, match="quiescence failed"):
            enter_offline_maintenance(
                _config(tmp_path),
                operation_context=operation,
                operation_journal_kind="store-restore",
                operation_journal_id=uuid4().hex,
            )

    assert read_maintenance_intent() is None
    assert read_maintenance_manifest() is None
    assert read_lifecycle_decision().active is False


def test_unproven_daemon_identity_is_a_safe_entry_abort(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nothing was sent to a listener that cannot prove the secret, so the
    provisional entry unwinds instead of leaving the installation awaiting
    recovery; the challenge is retried before giving up."""
    seen_attempts: list[int] = []

    def no_credential(_host, _port, *, timeout, attempts=1):
        seen_attempts.append(attempts)
        return None

    monkeypatch.setattr(fence_module, "_admin_credential", no_credential)
    intent = SimpleNamespace(intent_hash="a" * 64, correlation_id="b" * 32)

    with pytest.raises(
        fence_module._SafeMaintenanceEntryError, match="did not prove its identity",
    ):
        fence_module._request_daemon_quiescence(
            "127.0.0.1", 7424, intent, timeout_sec=3.0,
        )

    assert seen_attempts == [3]


def test_ambiguous_entry_failure_leaves_durable_recovery_barrier(
    isolated_control: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_stop(_intent, *, timeout_sec):
        raise MaintenanceFenceError("daemon quiescence outcome is unknown")

    monkeypatch.setattr(fence_module, "_quiesce_and_stop_daemon", fail_stop)
    monkeypatch.setattr(fence_module, "_daemon_service_was_running", lambda: True)

    with operation_scope(_RESTORE_OPERATION, initiator=Initiator.CLI) as operation:
        with pytest.raises(MaintenanceFenceError, match="outcome is unknown"):
            enter_offline_maintenance(
                _config(tmp_path),
                operation_context=operation,
                operation_journal_kind="store-restore",
                operation_journal_id=uuid4().hex,
            )

    assert read_maintenance_intent() is not None
    assert read_maintenance_manifest().phase is MaintenancePhase.RECOVERY_REQUIRED
    assert read_lifecycle_decision().active is False


def test_a_failed_recovery_mark_and_log_keep_the_entry_error_and_release_controls(
    isolated_control: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from daecore.operations.lease import acquire_operation_admission_lease

    events: list[str] = []
    real_transition = fence_module.transition_maintenance_manifest

    @contextlib.contextmanager
    def daemon_lock():
        events.append("lock-enter")
        try:
            yield object()
        finally:
            events.append("lock-exit")

    def unreadable_identity(_config):
        raise MaintenanceFenceError("installation identity is unreadable")

    def refuse_recovery_mark(**kwargs):
        if kwargs["target_phase"] is MaintenancePhase.RECOVERY_REQUIRED:
            raise OSError("the manifest volume went away")
        return real_transition(**kwargs)

    class BrokenHandler(logging.Handler):
        def emit(self, record):
            raise ValueError("I/O operation on closed file")

    monkeypatch.setattr(
        fence_module,
        "_quiesce_and_stop_daemon",
        lambda _intent, *, timeout_sec: DaemonStopResult(was_running=True, detail="stopped"),
    )
    monkeypatch.setattr(fence_module, "_daemon_service_was_running", lambda: True)
    monkeypatch.setattr(fence_module, "_daemon_lock_context", daemon_lock)
    monkeypatch.setattr(fence_module, "capture_installation_identity", unreadable_identity)
    monkeypatch.setattr(fence_module, "abort_maintenance_entry", lambda **_kwargs: False)
    monkeypatch.setattr(fence_module, "transition_maintenance_manifest", refuse_recovery_mark)
    logger = logging.getLogger(fence_module.__name__)
    handler = BrokenHandler()
    logger.addHandler(handler)
    try:
        with operation_scope(_RESTORE_OPERATION, initiator=Initiator.CLI) as operation:
            with pytest.raises(MaintenanceFenceError, match="identity is unreadable"):
                enter_offline_maintenance(
                    _config(tmp_path),
                    operation_context=operation,
                    operation_journal_kind="store-restore",
                    operation_journal_id=uuid4().hex,
                )
    finally:
        logger.removeHandler(handler)

    assert events == ["lock-enter", "lock-exit"]
    assert read_lifecycle_decision().active is False
    admission = acquire_operation_admission_lease(exclusive=True, timeout_sec=0.0)
    assert admission is not None, "the fence kept its exclusive admission"
    admission.release()


def test_reopen_treats_mid_window_user_disable_as_deliberate_service_posture(
    isolated_control: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from daecore.enablement import disable

    monkeypatch.setattr(
        fence_module,
        "_quiesce_and_stop_daemon",
        lambda _intent, *, timeout_sec: DaemonStopResult(True, "stopped"),
    )
    monkeypatch.setattr(fence_module, "_daemon_service_was_running", lambda: True)
    monkeypatch.setattr(
        fence_module,
        "capture_installation_identity",
        lambda _config: _identity(),
    )
    monkeypatch.setattr(
        fence_module,
        "verify_reopen_state",
        lambda *_args, **_kwargs: _verification("a"),
    )
    with operation_scope(_RESTORE_OPERATION, initiator=Initiator.CLI) as operation:
        handle = enter_offline_maintenance(
            _config(tmp_path),
            operation_context=operation,
            operation_journal_kind="store-restore-v1",
            operation_journal_id=uuid4().hex,
        )
        handle.begin_verification(
            expected_identity_sha256=installation_identity_sha256(_identity()),
            operation_verification_sha256="e" * 64,
        )
        with operation_scope("daecore.cli.disable", initiator=Initiator.CLI):
            assert disable(scope="user")[0].status == "created"

        handle.reopen()

    assert read_maintenance_intent() is None
    assert read_maintenance_manifest() is None
    assert read_lifecycle_decision().active is False


def test_daemon_identity_change_during_quiescence_refuses_termination(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from daecore.daemon import process_control as control
    from daecore.relay_support import identity

    pid_reads = iter((101, 202))
    terminated: list[int] = []
    intent = SimpleNamespace(intent_hash="a" * 64, correlation_id="b" * 32)

    monkeypatch.setattr(
        control,
        "resolve_endpoint",
        lambda: ("http://127.0.0.1:7424", "127.0.0.1", 7424, False),
    )
    monkeypatch.setattr(identity, "tcp_alive", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(
        control,
        "daemon_health",
        lambda *_args, **_kwargs: {"version": "1", "drain": {}},
    )
    monkeypatch.setattr(identity, "health_identifies_daecore", lambda _health: True)
    monkeypatch.setattr(control, "owned_daemon_pid", lambda *_a, **_k: next(pid_reads))
    monkeypatch.setattr(
        fence_module,
        "_request_daemon_quiescence",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        control,
        "terminate",
        lambda pid: terminated.append(pid) or True,
    )

    with pytest.raises(MaintenanceFenceError, match="changed while quiescing"):
        fence_module._quiesce_and_stop_daemon(intent, timeout_sec=3.0)

    assert terminated == []


def test_verified_reopen_clears_barriers_before_restarting_prior_daemon(
    isolated_control: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    identities = iter((_identity("a"), _identity("b")))
    restarted: list[bool] = []

    monkeypatch.setattr(
        fence_module,
        "_quiesce_and_stop_daemon",
        lambda _intent, *, timeout_sec: DaemonStopResult(True, "stopped"),
    )
    monkeypatch.setattr(fence_module, "_daemon_service_was_running", lambda: True)
    monkeypatch.setattr(
        fence_module,
        "capture_installation_identity",
        lambda _config: next(identities),
    )
    monkeypatch.setattr(
        fence_module,
        "verify_reopen_state",
        lambda *_args, **_kwargs: _verification("b"),
    )

    def restart() -> bool:
        assert read_maintenance_intent() is None
        assert read_maintenance_manifest() is None
        assert read_lifecycle_decision().active is False
        restarted.append(True)
        return True

    monkeypatch.setattr(fence_module, "_restart_daemon", restart)

    with operation_scope(_RESTORE_OPERATION, initiator=Initiator.CLI) as operation:
        handle = enter_offline_maintenance(
            _config(tmp_path),
            operation_context=operation,
            operation_journal_kind="store-restore-v1",
            operation_journal_id=uuid4().hex,
        )
        selected = handle.begin_verification(
            expected_identity_sha256=installation_identity_sha256(_identity("b")),
            operation_verification_sha256="e" * 64,
        )
        assert selected.selected_identity == _identity("b")

        handle.reopen()

    assert restarted == [True]
    assert read_maintenance_intent() is None
    assert read_maintenance_manifest() is None


def test_recovery_artifacts_finalize_only_after_selected_identity_is_sealed(
    isolated_control: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    identities = iter((_identity("a"), _identity("b")))
    events: list[str] = []
    monkeypatch.setattr(
        fence_module,
        "_quiesce_and_stop_daemon",
        lambda _intent, *, timeout_sec: DaemonStopResult(False, "not running"),
    )
    monkeypatch.setattr(fence_module, "_daemon_service_was_running", lambda: False)
    monkeypatch.setattr(
        fence_module,
        "capture_installation_identity",
        lambda _config: next(identities),
    )
    monkeypatch.setattr(
        fence_module,
        "verify_reopen_state",
        lambda *_args, **_kwargs: _verification("b"),
    )

    def finalize() -> None:
        persisted = read_maintenance_manifest()
        assert persisted is not None
        assert persisted.phase is MaintenancePhase.VERIFYING
        assert persisted.selected_identity == _identity("b")
        assert read_maintenance_intent() is not None
        events.append("finalize")

    with operation_scope(_RESTORE_OPERATION, initiator=Initiator.CLI) as operation:
        handle = enter_offline_maintenance(
            _config(tmp_path),
            operation_context=operation,
            operation_journal_kind="store-restore-v1",
            operation_journal_id=uuid4().hex,
        )
        handle.verify_current_and_reopen(
            evidence={"outcome": "restored"},
            finalize=finalize,
        )

    assert events == ["finalize"]
    assert read_maintenance_intent() is None
    assert read_maintenance_manifest() is None


def test_reopen_restart_failure_is_reported_after_safe_barrier_clear(
    isolated_control: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        fence_module,
        "_quiesce_and_stop_daemon",
        lambda _intent, *, timeout_sec: DaemonStopResult(True, "stopped"),
    )
    monkeypatch.setattr(fence_module, "_daemon_service_was_running", lambda: True)
    monkeypatch.setattr(
        fence_module,
        "capture_installation_identity",
        lambda _config: _identity(),
    )
    monkeypatch.setattr(
        fence_module,
        "verify_reopen_state",
        lambda *_args, **_kwargs: _verification("a"),
    )
    monkeypatch.setattr(fence_module, "_restart_daemon", lambda: False)
    with operation_scope(_RESTORE_OPERATION, initiator=Initiator.CLI) as operation:
        handle = enter_offline_maintenance(
            _config(tmp_path),
            operation_context=operation,
            operation_journal_kind="store-restore-v1",
            operation_journal_id=uuid4().hex,
        )
        handle.begin_verification(
            expected_identity_sha256=installation_identity_sha256(_identity()),
            operation_verification_sha256="e" * 64,
        )

        with pytest.raises(MaintenanceFenceError, match="verified.*restart"):
            handle.reopen()

    assert read_maintenance_intent() is None
    assert read_maintenance_manifest() is None
    assert read_lifecycle_decision().active is False


def test_admin_credential_retries_the_identity_proof_not_only_the_challenge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A daemon still loading its models answers /health late, so the first
    pidfile-to-health proof can fail; the proof is retried with the challenge
    instead of one late answer reading as a listener that never proves
    itself."""
    import time as time_module

    from daecore.relay_support import identity

    proofs = iter([None, None, "secret"])
    seen: list[str] = []

    def secret_for(_host, _port):
        value = next(proofs)
        seen.append("proof:none" if value is None else "proof:ok")
        return value

    def header(_host, _port, secret, *, timeout):
        seen.append(f"challenge:{secret}")
        return {"Authorization": "Ticket t"}

    monkeypatch.setattr(identity, "daemon_secret_for", secret_for)
    monkeypatch.setattr(identity, "credential_header", header)
    monkeypatch.setattr(time_module, "sleep", lambda _seconds: None)

    credential = fence_module._admin_credential(
        "127.0.0.1", 7424, timeout=5.0, attempts=3,
    )

    assert credential == {"Authorization": "Ticket t"}
    assert seen == ["proof:none", "proof:none", "proof:ok", "challenge:secret"]


def test_admin_credential_gives_up_after_its_attempts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time as time_module

    from daecore.relay_support import identity

    proofs: list[int] = []
    monkeypatch.setattr(
        identity, "daemon_secret_for", lambda _h, _p: proofs.append(1),
    )
    monkeypatch.setattr(
        identity, "credential_header",
        lambda *_a, **_k: pytest.fail("no challenge without a proven secret"),
    )
    monkeypatch.setattr(time_module, "sleep", lambda _seconds: None)

    assert fence_module._admin_credential(
        "127.0.0.1", 7424, timeout=5.0, attempts=3,
    ) is None
    assert len(proofs) == 3
