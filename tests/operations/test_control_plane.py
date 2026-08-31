from __future__ import annotations

import json
import os
import pickle
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.operations.admission import admit_operation
from daecore.operations.context import current_operation_context
from daecore.operations.contract import Authority, Effect, Initiator, Posture
from daecore.operations.errors import OperationAuthorityError, OperationRefusedError
from daecore.operations.lease import acquire_operation_admission_lease
from daecore.operations.registry import (
    INTERNAL_OPERATION_TYPES,
    descriptor_for,
    registry_generation,
)
from daecore.operations.runtime import domain_authority_scope, operation_scope
from tests._helpers.evidence_ids import mem_ref


@pytest.fixture
def isolated_control(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "system-home"))
    monkeypatch.setenv(
        "DAECORE_MEMORY_HOME",
        str(tmp_path / "memory-home" / "projects"),
    )
    if os.name == "nt":
        base = tmp_path / "local-app-data"
        monkeypatch.setenv("LOCALAPPDATA", str(base))
        return base / "DaecoreControl" / "control"
    base = tmp_path / "xdg-state"
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    monkeypatch.setenv("XDG_STATE_HOME", str(base))
    return base / "daecore-control" / "control"


def test_registry_descriptor_hash_is_stable_and_material(
    isolated_control: Path,
) -> None:
    descriptor = descriptor_for("daecore.cli.refresh")
    assert descriptor is not None
    assert descriptor.descriptor_hash == descriptor.descriptor_hash
    assert len(registry_generation()) == 64
    assert descriptor.as_dict()["minimum_posture"] == "live"


def test_update_declares_the_data_it_now_converges() -> None:
    descriptor = descriptor_for("daecore.cli.update")
    assert descriptor is not None
    claims = {(claim.authority, claim.effect) for claim in descriptor.authorities}
    assert (Authority.RUNTIME, Effect.REPLACE) in claims
    assert (Authority.INDEX_GENERATION, Effect.REPLACE) in claims
    assert (Authority.CANONICAL_STORE, Effect.MUTATE) in claims
    assert (Authority.HOST_INTEGRATION, Effect.MUTATE) in claims


def test_runtime_pointer_repair_declares_runtime_replacement() -> None:
    from daecore.operations.registry import REPAIR_OPERATION_TYPES

    operation_type = REPAIR_OPERATION_TYPES["runtime.current-pointer.repair"]
    descriptor = descriptor_for(operation_type)
    assert descriptor is not None
    claims = {(claim.authority, claim.effect) for claim in descriptor.authorities}
    assert (Authority.RUNTIME, Effect.REPLACE) in claims


def test_operation_lifecycle_events_reach_the_registered_daemon_log(
    isolated_control: Path,
    tmp_path: Path,
) -> None:
    event_path = tmp_path / "system-home" / "daemon_events.jsonl"

    with operation_scope("daecore.cli.refresh", initiator=Initiator.CLI):
        pass
    with pytest.raises(RuntimeError, match="expected failure"):
        with operation_scope("daecore.cli.refresh", initiator=Initiator.CLI):
            raise RuntimeError("expected failure")
    with pytest.raises(OperationRefusedError):
        admit_operation("daecore.cli.not_registered", initiator=Initiator.CLI)

    rows = [
        json.loads(line)
        for line in event_path.read_text(encoding="utf-8").splitlines()
    ]
    kinds = [row["kind"] for row in rows]
    assert kinds == [
        "operation.started",
        "operation.completed",
        "operation.started",
        "operation.failed",
        "operation.refused",
    ]
    assert rows[-1]["refusal_code"] == "operation.unknown"
    assert all("operation_type" in row for row in rows)
    assert all("operation_correlation_id" in row for row in rows[:-1])


def test_successful_system_exit_is_traced_as_help_not_failure(
    isolated_control: Path,
    tmp_path: Path,
) -> None:
    event_path = tmp_path / "system-home" / "daemon_events.jsonl"

    with pytest.raises(SystemExit) as raised:
        with operation_scope("daecore.cli.setup", initiator=Initiator.CLI):
            raise SystemExit(0)

    assert raised.value.code == 0
    rows = [
        json.loads(line)
        for line in event_path.read_text(encoding="utf-8").splitlines()
    ]
    assert [row["kind"] for row in rows] == [
        "operation.started",
        "operation.completed",
    ]
    assert rows[-1]["outcome"] == "help"


def test_shared_admission_leases_coexist_and_exclude_writer(
    isolated_control: Path,
) -> None:
    first = acquire_operation_admission_lease(exclusive=False)
    second = acquire_operation_admission_lease(exclusive=False)
    assert first is not None
    assert second is not None
    try:
        assert acquire_operation_admission_lease(exclusive=True) is None
    finally:
        first.release()
        second.release()

    exclusive = acquire_operation_admission_lease(exclusive=True)
    assert exclusive is not None
    try:
        assert acquire_operation_admission_lease(exclusive=False) is None
    finally:
        exclusive.release()


def test_waiting_exclusive_lease_prevents_new_shared_work_from_overtaking(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A foreground observation must drain, not starve behind new work."""
    from daecore.operations import lease as lease_module

    first = acquire_operation_admission_lease(exclusive=False)
    assert first is not None
    writer_waiting = threading.Event()
    writer_acquired = threading.Event()
    release_writer = threading.Event()
    outcome: list[object | None] = []
    real_lock_ops = lease_module._lock_ops

    def observed_lock_ops(*, exclusive: bool):
        lock, unlock = real_lock_ops(exclusive=exclusive)
        if not exclusive:
            return lock, unlock

        def observed_lock(fd: int) -> None:
            try:
                lock(fd)
            except OSError:
                writer_waiting.set()
                raise

        return observed_lock, unlock

    monkeypatch.setattr(lease_module, "_lock_ops", observed_lock_ops)

    def writer() -> None:
        lease = acquire_operation_admission_lease(
            exclusive=True,
            timeout_sec=2.0,
        )
        outcome.append(lease)
        if lease is None:
            return
        writer_acquired.set()
        release_writer.wait(2.0)
        lease.release()

    thread = threading.Thread(target=writer)
    thread.start()
    try:
        assert writer_waiting.wait(1.0)
        newcomer = acquire_operation_admission_lease(exclusive=False)
        if newcomer is not None:
            newcomer.release()
        assert newcomer is None

        first.release()
        assert writer_acquired.wait(1.0)
    finally:
        first.release()
        release_writer.set()
        thread.join(2.0)

    assert not thread.is_alive()
    assert outcome and outcome[0] is not None
    reopened = acquire_operation_admission_lease(exclusive=False)
    assert reopened is not None
    reopened.release()


def test_exclusive_wait_timeout_reopens_shared_admission(
    isolated_control: Path,
) -> None:
    first = acquire_operation_admission_lease(exclusive=False)
    assert first is not None
    writer_waiting = threading.Event()
    outcome: list[object | None] = []

    def writer() -> None:
        outcome.append(acquire_operation_admission_lease(
            exclusive=True,
            timeout_sec=0.1,
            on_wait=writer_waiting.set,
        ))

    thread = threading.Thread(target=writer)
    thread.start()
    try:
        assert writer_waiting.wait(1.0)
        assert acquire_operation_admission_lease(exclusive=False) is None
        thread.join(1.0)
        assert not thread.is_alive()
        assert outcome == [None]

        reopened = acquire_operation_admission_lease(exclusive=False)
        assert reopened is not None
        reopened.release()
    finally:
        first.release()
        thread.join(1.0)


def test_cancelled_exclusive_wait_reopens_shared_admission(
    isolated_control: Path,
) -> None:
    first = acquire_operation_admission_lease(exclusive=False)
    assert first is not None

    def cancel_wait() -> None:
        raise KeyboardInterrupt

    try:
        with pytest.raises(KeyboardInterrupt):
            acquire_operation_admission_lease(
                exclusive=True,
                timeout_sec=1.0,
                on_wait=cancel_wait,
            )

        reopened = acquire_operation_admission_lease(exclusive=False)
        assert reopened is not None
        reopened.release()
    finally:
        first.release()


def test_deep_doctor_uses_a_bounded_exclusive_observation_lease(
    isolated_control: Path,
) -> None:
    operation_type = "daecore.cli.doctor.deep"
    descriptor = descriptor_for(operation_type)
    assert descriptor is not None
    assert descriptor.minimum_posture is Posture.RESTRICTED_READ
    assert descriptor.lock_plan == ("operation-admission-exclusive",)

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
    finally:
        context.close()

    reopened = acquire_operation_admission_lease(exclusive=False)
    assert reopened is not None
    reopened.release()


def test_deep_observation_defers_background_without_refusal_log_churn(
    isolated_control: Path,
    tmp_path: Path,
) -> None:
    from daecore.daemon.maintenance.quiescence import background_mutation_unit

    event_path = tmp_path / "system-home" / "daemon_events.jsonl"
    with operation_scope(
        "daecore.cli.doctor.deep",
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
        "daecore.daemon.maintenance.automatic.attempt_automatic_maintenance_recovery",
        lambda: (_ for _ in ()).throw(
            AssertionError("diagnosis must not advance recovery")
        ),
    )

    context = admit_operation(
        "daecore.cli.doctor.deep",
        initiator=Initiator.CLI,
        timeout_sec=0,
    )
    context.close()


def test_background_monitor_can_suppress_routine_lifecycle_churn(
    isolated_control: Path,
    tmp_path: Path,
) -> None:
    from daecore.daemon.maintenance.quiescence import background_mutation_unit

    event_path = tmp_path / "system-home" / "daemon_events.jsonl"
    with background_mutation_unit(
        "assurance-monitor",
        trace_routine_lifecycle=False,
    ) as admitted:
        assert admitted is True

    assert not event_path.exists()


def test_suppressed_routine_lifecycle_still_records_failures(
    isolated_control: Path,
    tmp_path: Path,
) -> None:
    from daecore.daemon.maintenance.quiescence import background_mutation_unit

    event_path = tmp_path / "system-home" / "daemon_events.jsonl"
    with pytest.raises(RuntimeError, match="monitor failed"):
        with background_mutation_unit(
            "assurance-monitor",
            trace_routine_lifecycle=False,
        ) as admitted:
            assert admitted is True
            raise RuntimeError("monitor failed")

    rows = [
        json.loads(line)
        for line in event_path.read_text(encoding="utf-8").splitlines()
    ]
    assert [row["kind"] for row in rows] == ["operation.failed"]


def test_unknown_operation_fails_closed_before_context_mint(
    isolated_control: Path,
) -> None:
    with pytest.raises(OperationRefusedError) as raised:
        admit_operation("daecore.cli.not_registered", initiator=Initiator.CLI)

    assert raised.value.refusal.code == "operation.unknown"
    assert raised.value.refusal.requested_operation == "daecore.cli.not_registered"


def _stage_uninstall_transaction(*, commit: bool) -> None:
    from daecore.daemon.uninstall_transaction import (
        begin_uninstall_transaction,
        build_uninstall_intent,
        commit_uninstall_transaction,
    )

    intent = build_uninstall_intent(
        items=[],
        scope="all",
        purge=False,
        system_home=Path("C:/nonexistent-home") if os.name == "nt" else Path("/nonexistent-home"),
        home_id=None,
        manifest_version="0.0.0",
        manifest_created_at="2026-07-18T00:00:00+00:00",
        record_count=None,
    )
    transaction = begin_uninstall_transaction(intent)
    if commit:
        commit_uninstall_transaction(transaction)


@pytest.mark.parametrize("commit", [False, True])
def test_pending_uninstall_transaction_refuses_ordinary_admission(
    isolated_control: Path,
    commit: bool,
) -> None:
    """A prepared or committed uninstall journal is a durable admission
    barrier: ordinary operations must not run against a home that is (or was,
    when the coordinator died) mid-destruction. Only the uninstall verb stays
    admissible so it can converge its own journal."""
    _stage_uninstall_transaction(commit=commit)

    with pytest.raises(OperationRefusedError) as raised:
        admit_operation("daecore.cli.refresh", initiator=Initiator.CLI)
    assert raised.value.refusal.code == "operation.uninstall_pending"
    assert raised.value.refusal.retryable is True

    context = admit_operation(
        "daecore.cli.uninstall.preview", initiator=Initiator.CLI,
    )
    try:
        assert context.active
    finally:
        context.close()


def test_corrupt_uninstall_transaction_fails_admission_closed(
    isolated_control: Path,
) -> None:
    from daecore.daemon.uninstall_transaction import uninstall_journal_path

    path = uninstall_journal_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"{not-json")

    with pytest.raises(OperationRefusedError) as raised:
        admit_operation("daecore.cli.refresh", initiator=Initiator.CLI)
    assert raised.value.refusal.code == "operation.uninstall_pending"
    assert path.read_bytes() == b"{not-json"


def test_normal_operation_refuses_corrupt_maintenance_artifact_but_health_remains_safe(
    isolated_control: Path,
) -> None:
    (isolated_control / "maintenance-intent.json").parent.mkdir(parents=True)
    (isolated_control / "maintenance-intent.json").write_bytes(b"not-json")

    with pytest.raises(OperationRefusedError) as raised:
        admit_operation("daecore.cli.refresh", initiator=Initiator.CLI)
    assert raised.value.refusal.code == "operation.maintenance_active"
    assert raised.value.refusal.recovery_action is not None
    assert "Preserve the maintenance artifacts" in raised.value.refusal.recovery_action
    assert "doctor --deep" not in raised.value.refusal.recovery_action

    context = admit_operation("daecore.mcp.health", initiator=Initiator.MCP)
    try:
        assert context.descriptor.safe_during_maintenance is True
        assert context.active
    finally:
        context.close()


def test_context_is_process_local_and_authority_checked(
    isolated_control: Path,
) -> None:
    context = admit_operation("daecore.cli.refresh", initiator=Initiator.CLI)
    try:
        with pytest.raises(TypeError):
            pickle.dumps(context)
        context.require(Authority.INDEX_GENERATION, Effect.REPLACE)
        with pytest.raises(OperationAuthorityError):
            context.require(Authority.KEY_MATERIAL, Effect.DESTROY)
    finally:
        context.close()

    with pytest.raises(OperationAuthorityError):
        context.require(Authority.INDEX_GENERATION, Effect.OBSERVE)


def test_offline_context_requires_exclusive_admission_before_authority(
    isolated_control: Path,
) -> None:
    context = admit_operation(
        "daecore.cli.store.restore",
        initiator=Initiator.CLI,
    )
    assert context.effective_posture is Posture.OFFLINE
    with pytest.raises(OperationAuthorityError):
        context.require(Authority.CANONICAL_STORE, Effect.REPLACE)

    lease = acquire_operation_admission_lease(exclusive=True)
    assert lease is not None
    context.bind_admission_lease(lease)
    try:
        with pytest.raises(OperationAuthorityError, match="cutover or rollback"):
            context.require(Authority.CANONICAL_STORE, Effect.REPLACE)
        context._set_offline_phase("cutover")
        context.require(Authority.CANONICAL_STORE, Effect.REPLACE)
        context._set_offline_phase("verifying")
        with pytest.raises(OperationAuthorityError, match="cutover or rollback"):
            context.require(Authority.CANONICAL_STORE, Effect.REPLACE)
    finally:
        context.close()


def test_offline_context_allows_recovery_artifact_lifecycle(
    isolated_control: Path,
) -> None:
    context = admit_operation("daecore.cli.store.restore", initiator=Initiator.CLI)
    lease = acquire_operation_admission_lease(exclusive=True)
    assert lease is not None
    context.bind_admission_lease(lease)
    try:
        context._set_offline_phase("fenced")
        context.require(Authority.RECOVERY_ARTIFACT, Effect.MUTATE)
        context._set_offline_phase("verifying")
        context.require(Authority.RECOVERY_ARTIFACT, Effect.DESTROY)
        with pytest.raises(OperationAuthorityError, match="cutover or rollback"):
            context.require(Authority.CANONICAL_STORE, Effect.REPLACE)
    finally:
        context.close()


def test_operation_scope_activates_and_invalidates_context(
    isolated_control: Path,
) -> None:
    held = None
    with operation_scope(
        "daecore.cli.refresh",
        initiator=Initiator.CLI,
    ) as context:
        held = context
        assert current_operation_context() is context
        assert context.active

    assert held is not None
    assert not held.active
    assert current_operation_context() is None


def test_low_level_canonical_store_write_requires_runtime_authority(
    isolated_control: Path,
    tmp_path: Path,
) -> None:
    from daecore.memory.store import MemoryStore

    store = MemoryStore(tmp_path / "memory", encryption_key=b"k" * 32)
    try:
        with pytest.raises(OperationAuthorityError, match="admitted operation context"):
            store.backend.enqueue_projection(mem_ref("authority_probe"))

        with operation_scope(
            INTERNAL_OPERATION_TYPES["canonical-store-mutation"],
            initiator=Initiator.INTERNAL,
        ):
            store.backend.enqueue_projection(mem_ref("authority_probe"))
    finally:
        store.close()


def test_generation_publication_rejects_missing_operation_context(
    isolated_control: Path,
    tmp_path: Path,
) -> None:
    from daecore.storage.index_generations import commit_generation

    with pytest.raises(OperationAuthorityError, match="admitted operation context"):
        commit_generation(tmp_path / "index.db", tmp_path / "index.db.gen-0001")


def test_configuration_publish_requires_matching_operation_authority(
    isolated_control: Path,
) -> None:
    from daecore.workspace.registry import Registry, _save_registry_unlocked

    registry = Registry(workspaces=())
    with pytest.raises(OperationAuthorityError, match="admitted operation context"):
        _save_registry_unlocked(registry)

    with operation_scope("daecore.cli.absorb", initiator=Initiator.CLI):
        written = _save_registry_unlocked(registry)
    assert written.is_file()


def test_domain_coordinator_uses_a_separate_scope_when_parent_lacks_authority(
    isolated_control: Path,
) -> None:
    with operation_scope("daecore.cli.refresh", initiator=Initiator.INTERNAL) as parent:
        with domain_authority_scope(
            internal_operation_type=INTERNAL_OPERATION_TYPES["configuration-mutation"],
            authority=Authority.CONFIGURATION,
            effect=Effect.MUTATE,
        ) as nested:
            assert nested is not parent
            assert nested.descriptor.operation_type == INTERNAL_OPERATION_TYPES[
                "configuration-mutation"
            ]
            assert current_operation_context() is nested
        assert current_operation_context() is parent


def test_runtime_pointer_replace_requires_matching_operation_authority(
    isolated_control: Path,
    tmp_path: Path,
) -> None:
    from daecore.daemon import runtime

    target = tmp_path / "system-home" / "runtime" / "daecore-test"
    target.mkdir(parents=True)
    with pytest.raises(OperationAuthorityError, match="admitted operation context"):
        runtime.flip_to(target)

    with operation_scope("daecore.cli.update", initiator=Initiator.CLI):
        runtime.flip_to(target)
    assert runtime.current_target() == target


def test_live_coordinator_is_inactive_while_child_owns_admission(
    isolated_control: Path,
) -> None:
    from daecore.operations.runtime import yield_operation_admission

    with operation_scope(
        "daecore.cli.update", initiator=Initiator.CLI,
    ) as parent:
        assert parent.active is True
        with yield_operation_admission():
            assert parent.active is False
            exclusive = acquire_operation_admission_lease(exclusive=True)
            assert exclusive is not None
            exclusive.release()
        assert parent.active is True


def test_failed_child_and_failed_readmission_preserve_both_failures(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from daecore.operations import runtime

    class ChildFailure(RuntimeError):
        pass

    class ResumeFailure(RuntimeError):
        pass

    parent = None
    monkeypatch.setattr(
        runtime,
        'resume_operation_admission',
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            ResumeFailure('readmission failed')
        ),
    )

    with pytest.raises(BaseExceptionGroup) as caught:
        with operation_scope(
            'daecore.cli.update', initiator=Initiator.CLI,
        ) as parent:
            with runtime.yield_operation_admission():
                raise ChildFailure('child failed')

    assert parent is not None
    assert parent.active is False
    assert {type(exc) for exc in caught.value.exceptions} == {
        ChildFailure,
        ResumeFailure,
    }


def test_successful_child_cannot_leave_a_failed_parent_suspended(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from daecore.operations import runtime

    class ResumeFailure(RuntimeError):
        pass

    parent = None
    monkeypatch.setattr(
        runtime,
        'resume_operation_admission',
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            ResumeFailure('readmission failed')
        ),
    )

    with pytest.raises(ResumeFailure):
        with operation_scope(
            'daecore.cli.update', initiator=Initiator.CLI,
        ) as parent:
            with runtime.yield_operation_admission():
                pass

    assert parent is not None
    assert parent.active is False


def test_key_material_creation_requires_matching_operation_authority(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from daecore.security import sqlcipher_keystore as keystore

    expected = keystore.KeystoreVerdict(
        backend=keystore.KeystoreBackend.TPM,
        key=b"k" * 32,
    )
    monkeypatch.setattr(keystore, "_try_tpm_backend", lambda **_kwargs: expected)
    with pytest.raises(OperationAuthorityError, match="admitted operation context"):
        keystore.resolve_key(encryption_required=True, create=True)

    with operation_scope(
        INTERNAL_OPERATION_TYPES["key-material-provision"],
        initiator=Initiator.INTERNAL,
    ):
        verdict = keystore.resolve_key(encryption_required=True, create=True)
    assert verdict == expected


def test_platform_keychain_creation_requires_operation_authority(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from daecore.security import keychain_common

    fake_keyring = SimpleNamespace(
        get_password=lambda *_args: None,
        set_password=lambda *_args: None,
    )
    monkeypatch.setitem(sys.modules, "keyring", fake_keyring)
    with pytest.raises(OperationAuthorityError, match="admitted operation context"):
        keychain_common.resolve_key(create=True, existing_store=False)


def test_platform_sealed_key_creation_requires_operation_authority(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from daecore.security import tpm_windows

    monkeypatch.setattr(tpm_windows, "_sealed_path", lambda: tmp_path / "sealed")
    with pytest.raises(OperationAuthorityError, match="admitted operation context"):
        tpm_windows.resolve_key(create=True)


def test_platform_key_promotion_requires_operation_authority(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from daecore.security import keychain_common

    monkeypatch.setitem(
        sys.modules,
        "keyring",
        SimpleNamespace(get_password=lambda *_args: None),
    )
    with pytest.raises(OperationAuthorityError, match="admitted operation context"):
        keychain_common.promote_legacy_key()


def test_platform_key_destruction_requires_operation_authority(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from daecore.security import keychain_common

    monkeypatch.setitem(
        sys.modules,
        "keyring",
        SimpleNamespace(get_password=lambda *_args: None),
    )
    with pytest.raises(OperationAuthorityError, match="admitted operation context"):
        keychain_common.delete_all_keys(home_id="a" * 32)


def test_fresh_encrypted_store_provisions_key_in_a_nested_operation(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from daecore.memory.store import _resolve_memory_store_key
    from daecore.security import sqlcipher_keystore as keystore

    home = tmp_path / "encrypted-home"
    home.mkdir()
    config = SimpleNamespace(memory_root=home / "memory")
    observed: list[str] = []

    def resolve_key(**_kwargs):
        current = current_operation_context()
        assert current is not None
        observed.append(current.descriptor.operation_type)
        return keystore.KeystoreVerdict(
            backend=keystore.KeystoreBackend.TPM,
            key=b"k" * 32,
        )

    monkeypatch.setattr(keystore, "resolve_key", resolve_key)
    with operation_scope("daecore.cli.absorb", initiator=Initiator.CLI):
        resolved = _resolve_memory_store_key(config)

    assert resolved is not None
    assert observed == [INTERNAL_OPERATION_TYPES["key-material-provision"]]


def test_setup_plan_application_requires_host_authority(
    isolated_control: Path,
) -> None:
    from daecore.setup.execute import apply_plans

    with pytest.raises(OperationAuthorityError, match="admitted operation context"):
        apply_plans([])


def test_setup_merge_writer_requires_host_authority(
    isolated_control: Path,
    tmp_path: Path,
) -> None:
    from daecore.setup.merge import MarkdownSectionEngine

    engine = MarkdownSectionEngine()
    plan = engine.plan(
        None,
        "<!-- daecore-setup:begin section=test -->\nbody\n"
        "<!-- daecore-setup:end section=test -->\n",
        "1",
        template_hash="a" * 8,
    )
    with pytest.raises(OperationAuthorityError, match="admitted operation context"):
        engine.apply(tmp_path / "AGENTS.md", plan)


def test_stable_relay_publication_requires_host_authority(
    isolated_control: Path,
    tmp_path: Path,
) -> None:
    from daecore.setup.execute import provision_stable_relay

    with pytest.raises(OperationAuthorityError, match="admitted operation context"):
        provision_stable_relay(source=tmp_path / "missing.py")


def test_runtime_relay_refresh_requires_host_authority(
    isolated_control: Path,
    tmp_path: Path,
) -> None:
    from daecore.daemon.update import refresh_stable_relay

    with pytest.raises(OperationAuthorityError, match="admitted operation context"):
        refresh_stable_relay(tmp_path / "missing-runtime")


def test_virtualized_filesystem_ack_requires_configuration_authority(
    isolated_control: Path,
    tmp_path: Path,
) -> None:
    from daecore.setup.fs_probe import (
        FsVirtualizationFinding,
        write_virtualization_ack,
    )

    finding = FsVirtualizationFinding(
        kind='test',
        path=tmp_path,
        detail='test',
        action_hint='test',
    )
    with pytest.raises(OperationAuthorityError, match='admitted operation context'):
        write_virtualization_ack(finding, daecore_home=tmp_path / 'home')


def test_artifact_prune_execution_requires_recovery_authority(
    isolated_control: Path,
) -> None:
    from daecore.storage.janitor import execute_prune

    with pytest.raises(OperationAuthorityError, match="admitted operation context"):
        execute_prune([])


def test_new_encrypted_store_provisions_through_internal_coordinator(
    isolated_control: Path,
    tmp_path: Path,
) -> None:
    """First open provisions the empty schema via the registered internal
    store-mutation coordinator, so a read-only operation on a fresh
    encrypted home reads an empty store instead of crashing; data writes
    still demand an admitted context of their own."""
    from daecore.memory.sqlcipher_backend import SqlcipherBackend

    (tmp_path / "memory").mkdir()
    backend = SqlcipherBackend(tmp_path / "memory", b"k" * 32)
    try:
        assert backend.read_records() == {}
        assert backend.store_path.exists()
        with pytest.raises(
            OperationAuthorityError, match="admitted operation context"
        ):
            backend.enqueue_projection(mem_ref("authority_probe"))
    finally:
        backend.close()


def test_new_meta_store_provisions_through_internal_coordinator(
    isolated_control: Path,
    tmp_path: Path,
) -> None:
    from daecore.storage.meta_store import MetaStore

    store = MetaStore(tmp_path / "meta-home", b"k" * 32)
    try:
        assert not store.assurance_ledger().events()
        assert store.store_path.exists()
    finally:
        store.close()


def test_meta_store_append_requires_store_authority(
    isolated_control: Path,
    tmp_path: Path,
) -> None:
    from daecore.storage.meta_store import MetaStore

    with operation_scope(
        INTERNAL_OPERATION_TYPES["canonical-store-mutation"],
        initiator=Initiator.INTERNAL,
    ):
        store = MetaStore(tmp_path / "meta-home", b"k" * 32)
        store.assurance_ledger().events()
        store.close()

    store = MetaStore(tmp_path / "meta-home", b"k" * 32)
    try:
        from daecore.assurance.events import AssuranceEventType
        with pytest.raises(OperationAuthorityError, match="admitted operation context"):
            store.assurance_ledger().append(
                AssuranceEventType.DECISION_COMMITTED,
                {"decision_kind": "test", "outcome": "accepted"},
                correlation_id="authority-test",
            )
    finally:
        store.close()


def test_scheduler_state_write_requires_control_plane_authority(
    isolated_control: Path,
    tmp_path: Path,
) -> None:
    from daecore.daemon.scheduler import Scheduler

    scheduler = Scheduler(tmp_path / "scheduler.json")
    with pytest.raises(OperationAuthorityError, match="admitted operation context"):
        scheduler.mark_run("task", ts=1.0)


def test_lifecycle_sentinel_mutation_requires_control_plane_authority(
    isolated_control: Path,
) -> None:
    from daecore.sentinel import lifecycle

    sentinel = lifecycle.sentinel_path("user")
    with pytest.raises(OperationAuthorityError, match="admitted operation context"):
        lifecycle.disable(scope="user")
    assert not sentinel.exists()

    sentinel.parent.mkdir(parents=True, exist_ok=True)
    sentinel.write_text("operator-disabled\n", encoding="utf-8")
    with pytest.raises(OperationAuthorityError, match="admitted operation context"):
        lifecycle.enable(scope="user")
    assert sentinel.read_text(encoding="utf-8") == "operator-disabled\n"


def test_drift_control_state_write_requires_control_plane_authority(
    isolated_control: Path,
    tmp_path: Path,
) -> None:
    from daecore.daemon.drift_state import DriftSnapshot, write_snapshot

    state_dir = tmp_path / "state"
    state_dir.mkdir()
    snapshot = DriftSnapshot(
        captured_at="2026-07-17T00:00:00+00:00",
        source="test",
        axes={},
        axes_probed=(),
        drifted_rules=(),
        seed_drift=None,
    )
    with pytest.raises(OperationAuthorityError, match="admitted operation context"):
        write_snapshot(snapshot, state_dir / "drift-state.json")


def test_update_state_writer_uses_configuration_coordinator(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from daecore.daemon import update

    marker = tmp_path / "update-state.json"
    observed_operation_types: list[str] = []

    def _capture_write(path: Path, payload: bytes) -> bool:
        context = current_operation_context()
        assert context is not None
        context.require(Authority.CONFIGURATION, Effect.MUTATE)
        observed_operation_types.append(context.descriptor.operation_type)
        assert path == marker
        assert payload.endswith(b"\n")
        return True

    monkeypatch.setattr(update, "atomic_write_bytes", _capture_write)
    update.write_update_state(
        update.UpdateState(
            source_kind="published",
            installed_version="1.0.0",
            runtime_target="C:/runtime/daecore-1.0.0",
        ),
        marker,
    )
    assert observed_operation_types == [
        INTERNAL_OPERATION_TYPES["configuration-mutation"]
    ]
    assert not marker.exists()


def test_encrypted_store_restore_requires_store_replacement_authority(
    isolated_control: Path,
    tmp_path: Path,
) -> None:
    from daecore.backup.core import restore_encrypted_store

    with pytest.raises(OperationAuthorityError, match="admitted operation context"):
        restore_encrypted_store(
            tmp_path / "missing-backup.enc",
            tmp_path / "store.enc",
            b"k" * 32,
        )


def test_migration_backup_requires_recovery_artifact_authority(
    isolated_control: Path,
    tmp_path: Path,
) -> None:
    from daecore.memory.facet_restamp import backup_store
    from daecore.memory.store import MemoryStore

    store = MemoryStore(tmp_path / "source", encryption_key=b"k" * 32)
    try:
        with pytest.raises(OperationAuthorityError, match="admitted operation context"):
            backup_store(store, tmp_path / "backup")
    finally:
        store.close()


def test_background_unit_uses_its_registered_operation_context(
    isolated_control: Path,
) -> None:
    from daecore.daemon.maintenance.quiescence import background_mutation_unit

    with background_mutation_unit("due-forget-sweep") as admitted:
        assert admitted is True
        context = current_operation_context()
        assert context is not None
        assert context.descriptor.operation_type == (
            "daecore.background.due_forget_sweep"
        )


@pytest.mark.parametrize('parent_operation', [
    'daecore.cli.status',
    'daecore.cli.refresh',
])
def test_due_forget_unit_restores_a_foreground_operation(
    isolated_control: Path, parent_operation: str,
) -> None:
    from daecore.memory.forget import due_forget_mutation_unit

    with operation_scope(
        parent_operation, initiator=Initiator.CLI,
    ) as parent:
        with due_forget_mutation_unit() as admitted:
            assert admitted is True
            child = current_operation_context()
            assert child is not None
            assert child.descriptor.operation_type == (
                'daecore.background.due_forget_sweep'
            )
        assert current_operation_context() is parent


def test_background_unit_refuses_while_exclusive_admission_is_held(
    isolated_control: Path,
) -> None:
    from daecore.daemon.maintenance.quiescence import background_mutation_unit

    exclusive = acquire_operation_admission_lease(exclusive=True)
    assert exclusive is not None
    try:
        with background_mutation_unit("due-forget-sweep") as admitted:
            assert admitted is False
    finally:
        exclusive.release()
