from __future__ import annotations

import contextlib
import io
import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from daecore import daemon_lock as daemon_locks
from daecore.daemon import fence as fence_module
from daecore.daemon import replacement, trust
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
from daecore.operation_files.work_area import WorkArea
from daecore.operations import context as context_module
from daecore.operations.contract import Initiator
from daecore.operations.runtime import operation_scope
from daecore.relay_support import identity as relay_identity
from daecore.storage.index.schema import SCHEMA_VERSION
from tests._helpers.processes import PROCESS_START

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


@pytest.fixture
def serving_daemon(tmp_path, monkeypatch):
    """A proven listener at the public process/HTTP boundaries; no daemon runs."""
    from daecore import lifecycle_gate

    # ``bound_to`` holds, for each request, the process that had to prove itself first.
    observed = SimpleNamespace(requests=[], stopped=[], bound_to=[])
    host, port = "127.0.0.1", 12348
    monkeypatch.setattr(trust, "resolve_endpoint", lambda: (f"https://{host}:{port}", host, port, False))
    monkeypatch.setattr(trust, "pidfile_path", lambda: tmp_path / "daemon.pid")
    monkeypatch.setattr(trust, "daemon_health", lambda *_a, **_k: {"version": "test", "pid": 101, "drain": {}})
    monkeypatch.setattr(trust, "owned_daemon_pid", lambda *_a, **_k: 101)
    monkeypatch.setattr(replacement, "stop_drained_daemon",
                        lambda _host, _port, pid, _start: observed.stopped.append(pid) or True)
    monkeypatch.setattr(replacement, "wait_for_endpoint_down", lambda *_a, **_k: True)
    monkeypatch.setattr(relay_identity, "tcp_alive", lambda *_a, **_k: True)

    def secret_for(_host, _port, *, expected_pid, timeout):
        observed.bound_to.append(expected_pid)
        return "fixture-secret"

    monkeypatch.setattr(relay_identity, "daemon_secret_for", secret_for)
    monkeypatch.setattr(relay_identity, "credential_header_detail",
                        lambda *_a, **_k: ({"Authorization": "Ticket fixture"}, "ok"))
    process_identity = lifecycle_gate.process_start_identity
    monkeypatch.setattr(lifecycle_gate, "process_start_identity", lambda pid: "fixture-start" if pid == 101 else process_identity(pid))

    def response(request, *, timeout):
        payload = json.loads(request.data)
        observed.requests.append((request.full_url, payload, request.get_header("Authorization"), timeout))
        field = "quiesced" if request.full_url.endswith("/quiesce") else "reopened"
        body = io.BytesIO(json.dumps({field: getattr(observed, field, True),
                                     'capabilities': getattr(observed, 'capabilities', {})}).encode())
        body.status = 200
        return body

    monkeypatch.setattr(relay_identity, "urlopen", response)
    return observed


def _completed_restore_with_snapshot(tmp_path, monkeypatch):
    """Use the real fence and work protocol with fixed installation proof inputs."""
    from daecore.backup.core import RESTORE_ROLLBACK_FAMILY

    home = tmp_path / 'owner-home'
    monkeypatch.setenv('DAECORE_HOME', str(home))
    config = SimpleNamespace(memory_root=home / 'memory', index_path=home / 'index.db')
    monkeypatch.setattr(relay_identity, "tcp_alive", lambda *_a, **_k: False)
    monkeypatch.setattr(fence_module, 'quiesce_and_stop_daemon', lambda *_a, **_k: DaemonStopResult(False, 'offline'))
    monkeypatch.setattr(daemon_locks, 'acquire_exclusive', lambda _path: contextlib.nullcontext())
    monkeypatch.setattr(fence_module, 'capture_held_identity', lambda _config, **_: (_identity(), None))
    monkeypatch.setattr(fence_module, 'verify_reopen_state', lambda *_a, **_k: _verification('a'))
    journal_id = uuid4().hex
    with RESTORE_ROLLBACK_FAMILY.allocate(home, journal_id) as group:
        snapshot = group.payload
        snapshot.mkdir()
        (snapshot / 'store.enc').write_bytes(b'recovery bytes')
        group.retain('resumable', reason='the restore still owns this snapshot')
    return home, config, journal_id, snapshot


def test_completed_restore_reopens_while_its_reader_keeps_the_snapshot(
    isolated_control, tmp_path, monkeypatch,
):
    from daecore.backup.core import RESTORE_ROLLBACK_FAMILY
    from daecore.daemon.maintenance.completion import collect_completed_operation_work
    from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES

    home, config, journal_id, snapshot = _completed_restore_with_snapshot(tmp_path, monkeypatch)
    with RESTORE_ROLLBACK_FAMILY.read(home, journal_id):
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
    from daecore.daemon.maintenance.completion import collect_completed_operation_work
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


def test_verifying_the_current_state_leaves_its_one_capture_to_the_verifier(
    isolated_control, tmp_path, monkeypatch,
):
    _home, config, journal_id, _snapshot = _completed_restore_with_snapshot(tmp_path, monkeypatch)
    verified, captured = [], []
    monkeypatch.setattr(fence_module, 'verify_reopen_state',
                        lambda _config, **kwargs: verified.append(kwargs) or _verification('a'))
    with operation_scope(_RESTORE_OPERATION, initiator=Initiator.CLI) as operation:
        with enter_offline_maintenance(config, operation_context=operation,
                                      operation_journal_kind='store-restore-v1',
                                      operation_journal_id=journal_id) as handle:
            monkeypatch.setattr(fence_module, 'capture_held_identity',
                                lambda _config, **_: (captured.append(True) or _identity(), None))
            handle.verify_current_and_reopen(evidence={'outcome': 'restored'})
    assert [(kwargs['select_captured'], kwargs['expected_identity_sha256']) for kwargs in verified] == [(True, None)]
    assert captured == []


def test_process_death_after_completion_leaves_a_collectable_rollback_copy(
    isolated_control, tmp_path, monkeypatch,
):
    import subprocess
    import sys

    from daecore.daemon.maintenance.completion import collect_completed_operation_work
    from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES
    from daecore.testing.crashpoints import CRASH_EXIT_CODE

    home, _config_value, journal_id, snapshot = _completed_restore_with_snapshot(tmp_path, monkeypatch)
    code = '''
import contextlib, json, sys
from pathlib import Path
from types import SimpleNamespace
from daecore import daemon_lock as daemon_locks
from daecore.daemon import fence
from daecore.relay_support import identity as relay_identity
from daecore.daemon.maintenance.records import InstallationIdentity
from daecore.daemon.maintenance.verification import MaintenanceVerification, installation_identity_sha256
from daecore.operations.contract import Initiator
from daecore.operations.runtime import operation_scope
home = Path(sys.argv[1])
identity = InstallationIdentity(**json.loads(sys.argv[3]))
relay_identity.tcp_alive = lambda *_a, **_k: False
fence.quiesce_and_stop_daemon = lambda *_a, **_k: fence.DaemonStopResult(False, 'offline')
daemon_locks.acquire_exclusive = lambda _path: contextlib.nullcontext()
fence.capture_held_identity = lambda _config, **_: (identity, None)
fence.verify_reopen_state = lambda *_a, **_k: MaintenanceVerification(
    identity, installation_identity_sha256(identity), 'e' * 64, 'f' * 64)
config = SimpleNamespace(memory_root=home / 'memory', index_path=home / 'index.db')
with operation_scope('daecore.cli.store.restore', initiator=Initiator.CLI) as operation:
    with fence.enter_offline_maintenance(config, operation_context=operation,
            operation_journal_kind='store-restore-v1', operation_journal_id=sys.argv[2]) as handle:
        handle.verify_current_and_reopen(evidence={'outcome': 'restored'})
'''
    result = subprocess.run([sys.executable, '-c', PROCESS_START + code, str(home), journal_id, json.dumps(_identity().as_dict())],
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


def test_changed_completion_proof_cannot_release_a_retained_snapshot(
    isolated_control, tmp_path, monkeypatch,
):

    from daecore.backup import core
    from daecore.daemon.maintenance.completion import collect_completed_operation_work
    from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES

    home, config, journal_id, snapshot = _completed_restore_with_snapshot(tmp_path, monkeypatch)
    def fail(*_args, **_kwargs):
        raise PermissionError('a scanner still holds the rollback copy')
    # The release fails before the copy's retention changes, as a crash in that window would.
    with monkeypatch.context() as failure:
        failure.setattr(core.STORE_RESTORE_RECOVERY_ADAPTER, 'release_verified_work', fail)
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


def test_reopen_needs_no_new_work_allocation_after_mutation(
    isolated_control, tmp_path, monkeypatch,
):
    from daecore.operation_files.results import WorkError
    from daecore.operation_files.work_area import WorkArea

    _home, config, journal_id, snapshot = _completed_restore_with_snapshot(tmp_path, monkeypatch)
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
    assert not snapshot.exists()


@pytest.mark.parametrize('released', [False, True])
def test_a_completion_record_that_a_dead_process_left_is_reserved_again(isolated_control, tmp_path, monkeypatch, released):
    """Recovery reserves the same name again. Without a record, or once released, the folder refused every attempt."""
    home, config, journal_id, snapshot = _completed_restore_with_snapshot(tmp_path, monkeypatch)
    begin, left = fence_module.begin_maintenance_manifest, []

    def begin_after_a_dead_process(**options):
        manifest = begin(**options)
        with WorkArea(home).allocate('maintenance-release', work_id=manifest.operation_id, reason='died', cleanup_on_exit=False) as group:
            left.append(group.path)
        if not released:
            (group.path / 'control.json').unlink()
        return manifest

    monkeypatch.setattr(fence_module, 'begin_maintenance_manifest', begin_after_a_dead_process)
    with operation_scope(_RESTORE_OPERATION, initiator=Initiator.CLI) as operation:
        with enter_offline_maintenance(config, operation_context=operation,
                                       operation_journal_kind='store-restore-v1',
                                       operation_journal_id=journal_id) as handle:
            assert WorkArea(home).retention(left[0]) == 'retained'
            handle.verify_current_and_reopen(evidence={'outcome': 'restored'})
    assert read_maintenance_manifest() is None and read_maintenance_intent() is None
    assert not snapshot.exists() and not left[0].exists()


def test_completion_capacity_refusal_happens_before_mutation_and_clears_entry(
    isolated_control, tmp_path, monkeypatch,
):
    from daecore.operation_files.results import WorkError
    from daecore.operation_files.work_area import WorkArea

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

    monkeypatch.setattr(fence_module, "quiesce_and_stop_daemon", stop)
    monkeypatch.setattr(relay_identity, "tcp_alive", lambda *_a, **_k: True)
    monkeypatch.setattr(daemon_locks, "acquire_exclusive", lambda _path: daemon_lock())
    monkeypatch.setattr(
        fence_module,
        "capture_held_identity",
        lambda _config, **_: (events.append("identity") or _identity(), None),
    )

    with operation_scope(_RESTORE_OPERATION, initiator=Initiator.CLI) as operation:
        handle = enter_offline_maintenance(
            _config(tmp_path),
            operation_context=operation,
            operation_journal_kind="store-restore-v1",
            operation_journal_id="restore-1",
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
    assert read_maintenance_manifest().phase is MaintenancePhase.FENCED
    from daecore.daemon.maintenance.status import read_maintenance_status

    assert read_maintenance_status().recovery_required is True
    assert read_lifecycle_decision().active is False


def test_entry_never_extends_the_caller_timeout_for_admission(
    isolated_control: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed_timeouts: list[float] = []
    real_acquire = context_module.acquire_operation_admission_lease
    clock = iter((100.0, 102.5, 102.5))

    monkeypatch.setattr(
        fence_module,
        "quiesce_and_stop_daemon",
        lambda _intent, *, timeout_sec: DaemonStopResult(False, "not running"),
    )
    monkeypatch.setattr(relay_identity, "tcp_alive", lambda *_a, **_k: False)
    monkeypatch.setattr(
        fence_module,
        "capture_held_identity",
        lambda _config, **_: (_identity(), None),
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
        context_module,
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


def test_a_failed_admission_lock_at_entry_keeps_its_fault_after_cleanup(
    isolated_control: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import errno

    from daecore._exclusive_lock import OperationAdmissionLockError, lock_fault

    fault = OperationAdmissionLockError.from_fault("operation admission lock", OSError(errno.EACCES, "denied"))
    monkeypatch.setattr(
        fence_module,
        "quiesce_and_stop_daemon",
        lambda _intent, *, timeout_sec: DaemonStopResult(False, "not running"),
    )
    monkeypatch.setattr(relay_identity, "tcp_alive", lambda *_a, **_k: False)
    monkeypatch.setattr(fence_module, "capture_held_identity", lambda _config, **_: (_identity(), None))

    def denied(*, exclusive: bool, timeout_sec: float):
        raise fault

    monkeypatch.setattr(context_module, "acquire_operation_admission_lease", denied)
    with operation_scope(_RESTORE_OPERATION, initiator=Initiator.CLI) as operation:
        with pytest.raises(MaintenanceFenceError) as raised:
            enter_offline_maintenance(
                _config(tmp_path), operation_context=operation,
                operation_journal_kind="store-restore-v1", operation_journal_id=uuid4().hex,
            )
    # Every command reports the operator's repair from the fault this error still carries.
    assert lock_fault(raised.value) is fault
    assert read_maintenance_intent() is None
    assert read_maintenance_manifest() is None
    assert read_lifecycle_decision().active is False


def test_entry_refuses_while_other_operations_keep_admission(isolated_control, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        fence_module,
        "quiesce_and_stop_daemon",
        lambda _intent, *, timeout_sec: DaemonStopResult(False, "not running"),
    )
    monkeypatch.setattr(relay_identity, "tcp_alive", lambda *_a, **_k: False)
    monkeypatch.setattr(context_module, "acquire_operation_admission_lease", lambda *, exclusive, timeout_sec: None)

    with operation_scope(_RESTORE_OPERATION, initiator=Initiator.CLI) as operation:
        with pytest.raises(MaintenanceFenceError, match="did not release admission"):
            enter_offline_maintenance(
                _config(tmp_path), operation_context=operation,
                operation_journal_kind="store-restore-v1", operation_journal_id=uuid4().hex,
            )

    assert read_maintenance_intent() is None
    assert read_maintenance_manifest() is None
    assert read_lifecycle_decision().active is False


def test_safe_entry_failure_removes_provisional_barriers(
    isolated_control, tmp_path, monkeypatch, serving_daemon,
) -> None:
    monkeypatch.setattr(trust, "daemon_health", lambda *_a, **_k: {})
    with operation_scope(_RESTORE_OPERATION, initiator=Initiator.CLI) as operation:
        with pytest.raises(MaintenanceFenceError, match="not as a proven Daecore"):
            enter_offline_maintenance(
                _config(tmp_path), operation_context=operation,
                operation_journal_kind="store-restore", operation_journal_id=uuid4().hex,
            )
    assert serving_daemon.requests == []
    assert serving_daemon.stopped == []
    assert read_maintenance_intent() is None
    assert read_maintenance_manifest() is None
    assert read_lifecycle_decision().active is False


@pytest.mark.parametrize('reopened', [True, False])
def test_retained_entry_failure_reopens_only_after_acknowledgement(
    isolated_control, tmp_path, monkeypatch, serving_daemon, reopened,
):
    from daecore.relay_support import protocol

    serving_daemon.capabilities = {protocol.UPDATE_WINDOW_CAPABILITY: protocol.UPDATE_WINDOW_VERSION}
    serving_daemon.reopened = reopened

    def failed_capture(_config, **_):
        raise OSError('capture failed before the frozen identity')

    monkeypatch.setattr(fence_module, 'capture_held_identity', failed_capture)
    with operation_scope('daecore.internal.runtime.update', initiator=Initiator.INTERNAL) as operation:
        with pytest.raises(MaintenanceFenceError, match='capture failed'):
            enter_offline_maintenance(_config(tmp_path), operation_context=operation,
                                      operation_journal_kind='runtime-update-v1', operation_journal_id=uuid4().hex,
                                      update_read_measurement=([], {}))
    assert [url.rsplit('/', 1)[-1] for url, *_ in serving_daemon.requests] == ['quiesce', 'reopen']
    assert serving_daemon.stopped == []
    assert (read_maintenance_intent() is None) is reopened
    assert (read_maintenance_manifest() is None) is reopened
    assert not read_lifecycle_decision().active


@pytest.mark.parametrize('finish', ['rollback', 'defer'])
def test_retained_daemon_releases_readers_and_keeps_owed_lock_handoff(
    isolated_control, tmp_path, monkeypatch, serving_daemon, finish,
):
    from daecore.daemon.maintenance import identity
    from daecore.paths import home
    from daecore.relay_support import protocol

    serving_daemon.capabilities = {protocol.UPDATE_WINDOW_CAPABILITY: protocol.UPDATE_WINDOW_VERSION}
    monkeypatch.setattr(fence_module, 'capture_held_identity', lambda _config, **_: (_identity(), None))
    monkeypatch.setattr(identity, 'frozen_read_sources', lambda _config, **_: {
        'index_generation': 7, 'config_signature': _identity().config_index_signature})
    response = relay_identity.urlopen
    window_actions = []

    def window_response(request, *, timeout):
        if request.full_url.endswith(protocol.UPDATE_WINDOW_ROUTE):
            payload = json.loads(request.data)
            window_actions.append(payload['action'])
            body = io.BytesIO(json.dumps({**payload, 'state': 'open' if payload['action'] == 'open' else 'closed',
                'snapshot_sha256': installation_identity_sha256(_identity()),
                'frozen_at': _identity().captured_at, 'forget_at': None}).encode())
            body.status = 200
            return body
        return response(request, timeout=timeout)

    monkeypatch.setattr(relay_identity, 'urlopen', window_response)
    result = {'id': 'previous', 'status': 'committed', 'daemon_restarted': True}
    timings = [{'kind': 'update.phase_duration', 'update_id': 'previous', 'duration_ms': 1000, 'phase': phase}
               for phase in ('fence_entry', 'fence_to_checkpoint_manifest', 'manifest_to_cutover',
                             'cutover_to_reopen', 'restart')]
    with operation_scope('daecore.internal.runtime.update', initiator=Initiator.INTERNAL) as operation:
        handle = enter_offline_maintenance(_config(tmp_path), operation_context=operation,
            operation_journal_kind='runtime-update-v1', operation_journal_id=uuid4().hex,
            update_read_measurement=(timings, result))
        try:
            assert serving_daemon.stopped == []
            if finish == 'defer':
                handle.defer_to_recovery()
                from daecore.daemon.maintenance.status import read_maintenance_status

                assert window_actions == ['open', 'close']
                assert serving_daemon.bound_to == [101, 101, 101]
                assert serving_daemon.stopped == [101]
                assert handle.manifest.phase is MaintenancePhase.FENCED
                assert read_maintenance_status().recovery_required is True
                assert not read_lifecycle_decision().active
                with daemon_locks.acquire_exclusive(home() / 'daemon.lock'):
                    pass
                return
            with daemon_locks.acquire_exclusive(home() / 'daemon.lock'):
                with pytest.raises(daemon_locks.LockHeldError):
                    handle.close_read_window()
                with pytest.raises(daemon_locks.LockHeldError):
                    handle.begin_rollback(reason='retry after cutover refusal')
                assert handle.manifest.phase is MaintenancePhase.FENCED
            handle.begin_rollback(reason='retry after lock release')
            assert handle.manifest.phase is MaintenancePhase.ROLLBACK
            assert serving_daemon.stopped == [101]
            with pytest.raises(daemon_locks.LockHeldError):
                with daemon_locks.acquire_exclusive(home() / 'daemon.lock'):
                    pytest.fail('rollback proceeded without holding the daemon lock')
        finally:
            handle.defer_to_recovery()


def test_unproven_daemon_identity_is_a_safe_entry_abort(
    isolated_control, tmp_path, monkeypatch, serving_daemon,
) -> None:
    """An unproven listener gets the whole proof budget, but no challenge, request or signal."""
    proofs = []
    monkeypatch.setattr(relay_identity, "daemon_secret_for", lambda *_a, **bound: proofs.append(bound))
    monkeypatch.setattr(relay_identity, "credential_header_detail",
                        lambda *_a, **_k: pytest.fail("no challenge without a proven secret"))
    with operation_scope(_RESTORE_OPERATION, initiator=Initiator.CLI) as operation:
        with pytest.raises(MaintenanceFenceError, match="did not prove its identity"):
            enter_offline_maintenance(
                _config(tmp_path), operation_context=operation,
                operation_journal_kind="store-restore", operation_journal_id=uuid4().hex,
            )
    assert proofs == [{"expected_pid": 101, "timeout": 2 * trust.IDENTITY_PROOF_TIMEOUT_SEC}]
    assert serving_daemon.requests == []
    assert serving_daemon.stopped == []
    assert read_maintenance_intent() is None
    assert read_maintenance_manifest() is None
    assert read_lifecycle_decision().active is False


def _exits_on_its_own(monkeypatch, serving_daemon, exit_point: str) -> None:
    """Make the fixture daemon end its own run (as at the end of its idle grace) at one point of the pause."""
    def gone() -> None:
        monkeypatch.setattr(relay_identity, 'tcp_alive', lambda *_a, **_k: False)
        monkeypatch.setattr(trust, 'owned_daemon_pid', lambda *_a, **_k: None)
        monkeypatch.setattr(trust, 'daemon_health', lambda *_a, **_k: None)

    if exit_point == 'before_the_pause':
        looks = []
        monkeypatch.setattr(relay_identity, 'tcp_alive', lambda *_a, **_k: looks.append(1) or len(looks) == 1)
        return
    if exit_point == 'while_proving_itself':
        # Its record is gone before its endpoint closes, which the pause gives it a moment to do.
        monkeypatch.setattr(relay_identity, 'daemon_secret_for', lambda *_a, **_k: None)
        monkeypatch.setattr(replacement, 'wait_for_endpoint_down', lambda *_a, **_k: gone() or True)
        return
    answer = relay_identity.urlopen

    def respond(request, *, timeout):
        if exit_point == 'during_the_pause_request' or request.full_url.endswith('/reopen'):
            gone()
            raise ConnectionResetError('the daemon exited')
        reply = answer(request, timeout=timeout)
        gone()
        return reply

    monkeypatch.setattr(relay_identity, 'urlopen', respond)


@pytest.mark.parametrize('exit_point', [
    'before_the_pause', 'while_proving_itself', 'during_the_pause_request', 'after_pausing',
])
@pytest.mark.parametrize('operation_type', [_RESTORE_OPERATION, 'daecore.internal.runtime.update'])
def test_a_daemon_that_exits_on_its_own_during_entry_counts_as_stopped(
    isolated_control, tmp_path, monkeypatch, serving_daemon, exit_point, operation_type,
) -> None:
    """The daemon ended its run while being paused: no daemon is left to pause, so entry goes on."""
    from daecore.paths import home
    from daecore.relay_support import protocol

    serving_daemon.capabilities = {protocol.UPDATE_WINDOW_CAPABILITY: protocol.UPDATE_WINDOW_VERSION}
    _exits_on_its_own(monkeypatch, serving_daemon, exit_point)
    monkeypatch.setattr(fence_module, 'capture_held_identity', lambda _config, **_: (_identity(), None))
    update = operation_type != _RESTORE_OPERATION
    with operation_scope(operation_type, initiator=Initiator.INTERNAL if update else Initiator.CLI) as operation:
        handle = enter_offline_maintenance(
            _config(tmp_path), operation_context=operation,
            operation_journal_kind='runtime-update-v1' if update else 'store-restore', operation_journal_id=uuid4().hex,
            update_read_measurement=([], {}) if update else None,
        )
        try:
            assert handle.manifest.phase is MaintenancePhase.FENCED
            assert handle.daemon_was_running is True
            assert serving_daemon.stopped == []
            with pytest.raises(daemon_locks.LockHeldError):
                with daemon_locks.acquire_exclusive(home() / 'daemon.lock'):
                    pytest.fail('the fence went on without holding the daemon lock')
        finally:
            handle.defer_to_recovery()


def test_an_unanswering_daemon_that_keeps_its_lock_is_not_taken_as_stopped(
    isolated_control, tmp_path, monkeypatch, serving_daemon,
) -> None:
    """A closed port alone proves nothing: the process still holds the lock, so entry stops and clears itself."""
    from daecore.paths import home

    _exits_on_its_own(monkeypatch, serving_daemon, 'before_the_pause')
    with daemon_locks.acquire_exclusive(home() / 'daemon.lock'):
        with operation_scope(_RESTORE_OPERATION, initiator=Initiator.CLI) as operation:
            with pytest.raises(MaintenanceFenceError, match='process did not exit'):
                enter_offline_maintenance(
                    _config(tmp_path), operation_context=operation, timeout_sec=0.5,
                    operation_journal_kind='store-restore', operation_journal_id=uuid4().hex,
                )
    assert read_maintenance_intent() is None
    assert read_maintenance_manifest() is None


def test_a_daemon_that_starts_during_entry_is_refused(isolated_control, tmp_path, monkeypatch, serving_daemon) -> None:
    looks = []
    monkeypatch.setattr(relay_identity, 'tcp_alive', lambda *_a, **_k: looks.append(1) or len(looks) > 1)
    with operation_scope(_RESTORE_OPERATION, initiator=Initiator.CLI) as operation:
        with pytest.raises(MaintenanceFenceError, match='started during maintenance entry'):
            enter_offline_maintenance(
                _config(tmp_path), operation_context=operation,
                operation_journal_kind='store-restore', operation_journal_id=uuid4().hex,
            )
    assert serving_daemon.stopped == [101]


def test_ambiguous_entry_failure_leaves_durable_recovery_barrier(
    isolated_control: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_stop(_intent, *, timeout_sec):
        raise MaintenanceFenceError("daemon quiescence outcome is unknown")

    monkeypatch.setattr(fence_module, "quiesce_and_stop_daemon", fail_stop)
    monkeypatch.setattr(relay_identity, "tcp_alive", lambda *_a, **_k: True)
    events = []
    monkeypatch.setattr(fence_module, "emit_maintenance_event",
                        lambda kind, *_level, **fields: events.append((kind, fields.get("reason"))))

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
    # The event log keeps why the entry was left for recovery, not only the error's type.
    assert events[-1] == ("maintenance.entry_failed", "daemon quiescence outcome is unknown")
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

    def unreadable_identity(_config, **_):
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
        "quiesce_and_stop_daemon",
        lambda _intent, *, timeout_sec: DaemonStopResult(was_running=True, detail="stopped"),
    )
    monkeypatch.setattr(relay_identity, "tcp_alive", lambda *_a, **_k: True)
    monkeypatch.setattr(daemon_locks, "acquire_exclusive", lambda _path: daemon_lock())
    monkeypatch.setattr(fence_module, "capture_held_identity", unreadable_identity)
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
        "quiesce_and_stop_daemon",
        lambda _intent, *, timeout_sec: DaemonStopResult(True, "stopped"),
    )
    monkeypatch.setattr(relay_identity, "tcp_alive", lambda *_a, **_k: True)
    monkeypatch.setattr(
        fence_module,
        "capture_held_identity",
        lambda _config, **_: (_identity(), None),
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
    isolated_control, monkeypatch, serving_daemon,
) -> None:
    pid_reads = iter((101, 202))
    intent = SimpleNamespace(intent_hash="a" * 64, correlation_id="b" * 32)
    monkeypatch.setattr(trust, "owned_daemon_pid", lambda *_a, **_k: next(pid_reads))
    with pytest.raises(MaintenanceFenceError, match="changed while pausing"):
        fence_module.quiesce_and_stop_daemon(intent, timeout_sec=3.0)
    assert serving_daemon.stopped == []
    assert [request[0].rsplit("/", 1)[-1] for request in serving_daemon.requests] == ["quiesce", "reopen"]
    assert all(request[1]["intent_hash"] == intent.intent_hash for request in serving_daemon.requests)
    # The pause is for the first process alone; whichever Daecore serves now may be told to resume.
    assert serving_daemon.bound_to == [101, None]


def test_verified_reopen_clears_barriers_before_restarting_prior_daemon(
    isolated_control: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    identities = iter((_identity("a"), _identity("b")))
    restarted: list[bool] = []

    monkeypatch.setattr(
        fence_module,
        "quiesce_and_stop_daemon",
        lambda _intent, *, timeout_sec: DaemonStopResult(True, "stopped"),
    )
    monkeypatch.setattr(relay_identity, "tcp_alive", lambda *_a, **_k: True)
    monkeypatch.setattr(
        fence_module,
        "capture_held_identity",
        lambda _config, **_: (next(identities), None),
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

    monkeypatch.setattr(fence_module, "restart_daemon", restart)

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
        "quiesce_and_stop_daemon",
        lambda _intent, *, timeout_sec: DaemonStopResult(False, "not running"),
    )
    monkeypatch.setattr(relay_identity, "tcp_alive", lambda *_a, **_k: False)
    monkeypatch.setattr(
        fence_module,
        "capture_held_identity",
        lambda _config, **_: (next(identities), None),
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
        "quiesce_and_stop_daemon",
        lambda _intent, *, timeout_sec: DaemonStopResult(True, "stopped"),
    )
    monkeypatch.setattr(relay_identity, "tcp_alive", lambda *_a, **_k: True)
    monkeypatch.setattr(
        fence_module,
        "capture_held_identity",
        lambda _config, **_: (_identity(), None),
    )
    monkeypatch.setattr(
        fence_module,
        "verify_reopen_state",
        lambda *_args, **_kwargs: _verification("a"),
    )
    monkeypatch.setattr(fence_module, "restart_daemon", lambda: False)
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


def test_a_daemon_that_misses_a_challenge_proves_itself_again_before_the_one_pause_request(
    monkeypatch, serving_daemon,
) -> None:
    from daecore.relay_support import protocol

    answers = iter([(None, protocol.TICKET_TIMED_OUT), ({"Authorization": "Ticket fixture"}, protocol.TICKET_OK)])
    seen = []

    def secret_for(_host, _port, *, expected_pid, timeout):
        seen.append(("proof", expected_pid))
        return "fixture-secret"

    def challenge(_host, _port, secret, *, timeout):
        seen.append(("challenge", secret))
        return next(answers)

    monkeypatch.setattr(relay_identity, "daemon_secret_for", secret_for)
    monkeypatch.setattr(relay_identity, "credential_header_detail", challenge)
    intent = SimpleNamespace(intent_hash="a" * 64, correlation_id="b" * 32)
    result = fence_module.quiesce_and_stop_daemon(intent, timeout_sec=3.0)
    assert result.was_running is True
    assert serving_daemon.stopped == [101]
    assert seen == [("proof", 101), ("challenge", "fixture-secret")] * 2
    assert len(serving_daemon.requests) == 1
    url, payload, credential, timeout = serving_daemon.requests[0]
    assert url.endswith("/admin/maintenance/quiesce")
    assert payload == {"intent_hash": intent.intent_hash, "correlation_id": intent.correlation_id, "timeout_sec": 3.0}
    assert credential == "Ticket fixture" and timeout == 4.0
