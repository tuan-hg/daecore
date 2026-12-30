from __future__ import annotations

import json
import os
import pickle
import threading
from dataclasses import replace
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
from tests._helpers.memory_store import store_config
from tests._helpers.setup_targets import on_disk


def test_registry_descriptor_hash_is_stable_and_material(
    isolated_control: Path,
) -> None:
    descriptor = descriptor_for("daecore.cli.refresh")
    assert descriptor is not None
    assert replace(descriptor).descriptor_hash == descriptor.descriptor_hash
    changed = replace(descriptor, cancellation=f'{descriptor.cancellation}-changed')
    assert changed.descriptor_hash != descriptor.descriptor_hash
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


@pytest.mark.parametrize("initiator", [Initiator.MCP, Initiator.HTTP, Initiator.CLI])
def test_only_a_serving_call_gives_up_its_trace_to_a_held_daemon_log(
    isolated_control: Path,
    tmp_path: Path,
    initiator: Initiator,
) -> None:
    import time

    from daecore import path_lock
    from daecore.operations.errors import OperationRefusal
    from daecore.operations.trace import emit_operation_refusal

    event_path = tmp_path / "system-home" / "daemon_events.jsonl"
    hold = path_lock.SERVING_LOCK_TIMEOUT_SECONDS + 0.6
    held = threading.Event()

    def reader() -> None:
        with path_lock.serialized_path(event_path):
            held.set()
            time.sleep(hold)

    holder = threading.Thread(target=reader)
    holder.start()
    assert held.wait(5)
    refusal = OperationRefusal(
        code="maintenance_active", requested_operation="daecore.mcp.recall", blocked_by=None, posture="read",
        retryable=True, retry_after_class=None, recovery_action=None, correlation_id=None, reason="test refusal",
    )
    started = time.monotonic()
    emit_operation_refusal(refusal, initiator=initiator)
    waited = time.monotonic() - started
    holder.join(5)
    serving = initiator is not Initiator.CLI
    recorded = event_path.exists() and "operation.refused" in event_path.read_text(encoding="utf-8")
    assert recorded is not serving
    if serving:
        # Lock waits on Windows can wake a few milliseconds early.
        assert path_lock.SERVING_LOCK_TIMEOUT_SECONDS - 0.1 <= waited < hold
    else:
        assert waited >= hold - 0.1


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
    real_lock_ops = lease_module.lock_operations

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

    monkeypatch.setattr(lease_module, "lock_operations", observed_lock_ops)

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


def test_background_monitor_can_suppress_routine_lifecycle_churn(
    isolated_control: Path,
    tmp_path: Path,
) -> None:
    from daecore.daemon.quiescence import background_mutation_unit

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
    from daecore.daemon.quiescence import background_mutation_unit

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


@pytest.mark.parametrize(("delay", "waited", "fails", "kinds"), [
    (0.0, 0.0, False, []),
    (1.2, 0.0, False, ["operation.completed"]),
    # Waiting for admission before the call is minted makes it slow too.
    (0.0, 1.2, False, ["operation.completed"]),
    (0.0, 0.0, True, ["operation.failed"]),
])
def test_routine_health_checks_record_only_slow_or_failed_calls(
    isolated_control: Path,
    tmp_path: Path,
    monkeypatch,
    delay,
    waited,
    fails,
    kinds,
) -> None:
    import time

    from starlette.applications import Starlette
    from starlette.testclient import TestClient

    from daecore.operations import runtime
    from daecore.relay_support.protocol import HEALTH_ROUTE
    from daecore.server import health as server_health
    from daecore.server.http.builder import wrap_http_app

    admit = runtime.admit_operation

    def slow_admission(*args, **kwargs):
        time.sleep(waited)
        return admit(*args, **kwargs)

    monkeypatch.setattr(runtime, "admit_operation", slow_admission)

    def snapshot(*, include_private):
        time.sleep(delay)
        if fails:
            raise RuntimeError("health failed")
        return {"version": "test"}

    monkeypatch.setattr(server_health, "build_health_snapshot", snapshot)
    with TestClient(wrap_http_app(Starlette()), raise_server_exceptions=False) as client:
        assert client.get(HEALTH_ROUTE).status_code == (500 if fails else 200)
    event_path = tmp_path / "system-home" / "daemon_events.jsonl"
    rows = [json.loads(line) for line in event_path.read_text(encoding="utf-8").splitlines()] \
        if event_path.exists() else []
    assert [row["kind"] for row in rows if row["kind"].startswith("operation.")] == kinds


def test_a_read_only_reader_never_asks_for_a_notable_completion(
    isolated_control: Path,
    tmp_path: Path,
) -> None:
    asked = []
    with operation_scope("daecore.cli.doctor", initiator=Initiator.CLI, trace_routine_lifecycle=False):
        with operation_scope("daecore.mcp.inspect", initiator=Initiator.MCP, trace_routine_lifecycle=False,
                             trace_completion=lambda duration_ms: asked.append(duration_ms) or True) as reader:
            assert reader.read_only
    event_path = tmp_path / "system-home" / "daemon_events.jsonl"
    rows = [json.loads(line) for line in event_path.read_text(encoding="utf-8").splitlines()] \
        if event_path.exists() else []
    # A diagnostic read under Doctor writes nothing, however notable.
    assert asked == []
    assert [row["kind"] for row in rows if row["kind"].startswith("operation.")] == []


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
        commit_uninstall_transaction,
    )
    from daecore.setup.uninstall_intent import build_uninstall_intent

    system_home = (
        Path("C:/nonexistent-home")
        if os.name == "nt"
        else Path("/nonexistent-home")
    )
    intent = build_uninstall_intent(
        items=[],
        purge=False,
        system_home=system_home,
        home_id=None,
        manifest_version="0.0.0",
        manifest_created_at="2026-07-18T00:00:00+00:00",
        record_count=0,
        bundle_proof={
            'home': str(system_home.resolve(strict=False)),
            'home_id': None,
            'provider': None,
            'stores': [],
            'erasure_present': False,
            'erasure_marker_count': 0,
            'record_count': 0,
        },
    )
    transaction = begin_uninstall_transaction(intent)
    if commit:
        commit_uninstall_transaction(transaction)


def test_an_uninstall_that_never_began_stops_no_work(isolated_control: Path) -> None:
    """Its process died before the commit, so it removed nothing."""
    _stage_uninstall_transaction(commit=False)

    context = admit_operation("daecore.cli.refresh", initiator=Initiator.CLI)
    context.close()


def test_an_unfinished_uninstall_refuses_ordinary_admission(isolated_control: Path) -> None:
    """Ordinary operations must not run against a home that is, or was, half removed. Only the uninstall
    itself stays admissible, because it alone can finish."""
    _stage_uninstall_transaction(commit=True)

    with pytest.raises(OperationRefusedError) as raised:
        admit_operation("daecore.cli.refresh", initiator=Initiator.CLI)
    refusal = raised.value.refusal
    assert refusal.code == "operation.uninstall_pending" and refusal.retryable is False
    assert "`daecore uninstall`" in refusal.recovery_action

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
    assert "doctor" not in raised.value.refusal.recovery_action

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
        context._set_offline_phase("reopening")
        context.require(Authority.RECOVERY_ARTIFACT, Effect.DESTROY)
        for authority, effect in (
            (Authority.CANONICAL_STORE, Effect.REPLACE),
            (Authority.RECOVERY_ARTIFACT, Effect.MUTATE),
            (Authority.KEY_MATERIAL, Effect.MUTATE),
        ):
            with pytest.raises(OperationAuthorityError, match="cutover or rollback"):
                context.require(authority, effect)
    finally:
        context.close()


@pytest.mark.parametrize('phase', ['verifying', 'reopening'])
def test_a_verified_relocation_can_change_neither_data_nor_host_settings(isolated_control, phase):
    """Recording the new location is the whole activation: no AI tool's configuration is touched."""
    context = admit_operation('daecore.cli.store.relocate.apply', initiator=Initiator.CLI)
    lease = acquire_operation_admission_lease(exclusive=True)
    assert lease is not None
    context.bind_admission_lease(lease)
    try:
        context._set_offline_phase(phase)
        with pytest.raises(OperationAuthorityError, match='cutover or rollback'):
            context.require(Authority.CANONICAL_STORE, Effect.REPLACE)
        with pytest.raises(OperationAuthorityError, match='cutover or rollback'):
            context.require(Authority.HOST_INTEGRATION, Effect.MUTATE)
        context._set_offline_phase('cutover')
        context.require(Authority.CANONICAL_STORE, Effect.REPLACE)
        with pytest.raises(OperationAuthorityError):
            context.require(Authority.HOST_INTEGRATION, Effect.MUTATE)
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

    store = MemoryStore(store_config(tmp_path / "memory"), encryption_key=b"k" * 32)
    try:
        with pytest.raises(OperationAuthorityError, match="admitted operation context"):
            store.database.enqueue_projection(mem_ref("authority_probe"))

        with operation_scope(
            INTERNAL_OPERATION_TYPES["canonical-store-mutation"],
            initiator=Initiator.INTERNAL,
        ):
            store.database.enqueue_projection(mem_ref("authority_probe"))
    finally:
        store.close()


def test_generation_publication_rejects_missing_operation_context(
    isolated_control: Path,
    tmp_path: Path,
) -> None:
    from daecore.storage.index.generations.publication import commit_generation

    with pytest.raises(OperationAuthorityError, match="admitted operation context"):
        commit_generation(tmp_path / "index.db", tmp_path / "index.db.gen-0001")


def test_configuration_publish_requires_matching_operation_authority(
    isolated_control: Path,
) -> None:
    from daecore.workspace.registry import Registry, save_registry_unlocked

    registry = Registry(workspaces=())
    with pytest.raises(OperationAuthorityError, match="admitted operation context"):
        save_registry_unlocked(registry)

    with operation_scope("daecore.cli.absorb", initiator=Initiator.CLI):
        written = save_registry_unlocked(registry)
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


@pytest.mark.parametrize('state', [
    'closed', 'suspended', 'ordinary-lease-free', 'unfenced-offline', 'exclusive',
])
def test_child_handoff_refuses_invalid_parent_contexts(isolated_control, state):
    from daecore.operations.runtime import yield_operation_admission

    operation_type = (
        'daecore.cli.serve' if state == 'closed'
        else 'daecore.cli.store.restore' if state in {'unfenced-offline', 'exclusive'}
        else 'daecore.cli.update'
    )
    with operation_scope(operation_type, initiator=Initiator.CLI) as parent:
        if state == 'closed':
            parent.close()
        elif state == 'suspended':
            parent.suspend_admission_lease()
        elif state == 'ordinary-lease-free':
            parent.release_admission_lease()
        elif state == 'exclusive':
            lease = acquire_operation_admission_lease(exclusive=True, timeout_sec=0.1)
            assert lease is not None
            parent.bind_admission_lease(lease)

        message = (
            'exclusive operation admission cannot be delegated'
            if state == 'exclusive'
            else 'no active admission lease to suspend'
        )
        with pytest.raises(OperationAuthorityError, match=message):
            with yield_operation_admission():
                pytest.fail('invalid parent reached the child window')


def test_child_handoff_exempts_only_a_lease_free_maintenance_safe_parent(isolated_control):
    from daecore.operations.runtime import yield_operation_admission

    with operation_scope('daecore.cli.serve', initiator=Initiator.CLI) as parent:
        lease = acquire_operation_admission_lease(exclusive=False, timeout_sec=0.1)
        assert lease is not None
        parent.bind_admission_lease(lease)

        # A lease bound to a maintenance-safe parent is still handed to the
        # child, and that parent cannot take it back.
        with pytest.raises(ValueError, match='only an admitted live operation can resume'):
            with yield_operation_admission():
                assert parent.active is False
        assert parent.active is False


def test_failed_child_and_failed_readmission_preserve_both_failures(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from daecore.operations import runtime

    class ChildFailure(RuntimeError):
        pass

    class ResumeFailure(RuntimeError):
        pass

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


def test_only_minting_claims_key_material_mutation_authority(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Provisioning is recorded as a key-material mutation; resolving is not.

    The claim lives on the interface rather than on each platform adapter:
    adapters are private to ``daecore.security.key_material`` and no operation
    can reach one directly.
    """
    from daecore.security import key_material as keystore
    from daecore.security.key_material import _bootstrap

    # An explicitly empty home: minting is the branch under test, and the
    # operator's own home must never be what this reads.
    home = tmp_path / "fresh-home"
    home.mkdir()
    monkeypatch.delenv("DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK", raising=False)
    observed: list[str | None] = []

    def order():
        context = current_operation_context()
        observed.append(None if context is None else context.descriptor.operation_type)
        return ()

    monkeypatch.setattr(_bootstrap, "provisioning_order", order)

    with pytest.raises(keystore.KeyMaterialUnavailableError):
        keystore.bootstrap_master(home=home)
    assert observed == [INTERNAL_OPERATION_TYPES["key-material-provision"]]

    # A home that already holds ciphertext resolves instead of minting, and
    # resolution claims no mutation authority at all.
    (home / "meta.enc").write_bytes(b"ciphertext")
    observed.clear()
    with pytest.raises(keystore.KeyMaterialUnavailableError):
        keystore.bootstrap_master(home=home)
    assert observed and set(observed) == {None}


@pytest.mark.parametrize('doctor_waiting', [False, True])
def test_fresh_encrypted_store_provisions_key_in_a_nested_operation(
    isolated_control: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    doctor_waiting: bool,
) -> None:
    from daecore.memory.store import ensure_master_key_provisioned
    from daecore.security import key_material as keystore
    from daecore.security.key_material import _bootstrap, _registry

    home = tmp_path / "encrypted-home"
    home.mkdir()
    config = SimpleNamespace(memory_root=home / "memory")
    observed: list[str] = []

    # Drive the real ``bootstrap_master`` and observe the context it opens,
    # rather than replacing the function that opens it.
    def order():
        current = current_operation_context()
        assert current is not None
        observed.append(current.descriptor.operation_type)
        return (keystore.ProviderId.OS_KEYCHAIN,)

    stub = SimpleNamespace(
        available=lambda: True,
        get=lambda **_kwargs: None,
        create=lambda **_kwargs: b"k" * 32,
    )
    monkeypatch.setattr(_bootstrap, "provisioning_order", order)
    monkeypatch.setattr(_registry, "adapter", lambda _provider: stub)
    waiting, admitted = threading.Event(), threading.Event()
    failures = []

    def doctor():
        try:
            with operation_scope('daecore.cli.doctor', initiator=Initiator.CLI,
                                 timeout_sec=3, on_wait=waiting.set):
                admitted.set()
        except BaseException as exc:  # noqa: BLE001 - surface every worker failure on the test thread
            failures.append(exc)

    thread = None
    try:
        with operation_scope("daecore.cli.absorb", initiator=Initiator.CLI):
            if doctor_waiting:
                thread = threading.Thread(target=doctor)
                thread.start()
                assert waiting.wait(2)
                assert not admitted.is_set()
            ensure_master_key_provisioned(config)
    finally:
        if thread is not None:
            thread.join(4)
            assert not thread.is_alive()
    if doctor_waiting:
        assert admitted.is_set() and failures == []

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
    from daecore.setup.merge.markdown_section import MarkdownSectionEngine

    engine = MarkdownSectionEngine()
    plan = engine.plan(
        None,
        "<!-- daecore-setup:begin section=test -->\nbody\n"
        "<!-- daecore-setup:end section=test -->\n",
        "1",
        template_hash="a" * 8,
    )
    with pytest.raises(OperationAuthorityError, match="admitted operation context"):
        engine.apply(tmp_path / "AGENTS.md", plan, preimage=on_disk(tmp_path / "AGENTS.md"))


def test_stable_relay_publication_requires_host_authority(
    isolated_control: Path,
    tmp_path: Path,
) -> None:
    from daecore.daemon import runtime

    with pytest.raises(OperationAuthorityError, match="admitted operation context"):
        runtime.publish_relay(tmp_path / "missing-runtime")


def test_virtualized_filesystem_ack_requires_configuration_authority(
    isolated_control: Path,
    tmp_path: Path,
) -> None:
    from daecore.storage.database import FsVirtualizationFinding, write_virtualization_ack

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
    from daecore.memory.canonical.database import CanonicalDatabase

    (tmp_path / "memory").mkdir()
    database = CanonicalDatabase(tmp_path / "memory", b"k" * 32)
    try:
        assert database.read_records() == {}
        assert database.store_path.exists()
        with pytest.raises(
            OperationAuthorityError, match="admitted operation context"
        ):
            database.enqueue_projection(mem_ref("authority_probe"))
    finally:
        database.close()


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
    fired = []
    scheduler.register("task", 3600, lambda: fired.append("task"))
    with pytest.raises(OperationAuthorityError, match="admitted operation context"):
        scheduler.replay_overdue(now=1.0)
    assert fired == []
    assert not (tmp_path / "scheduler.json").exists()


def test_lifecycle_sentinel_mutation_requires_control_plane_authority(
    isolated_control: Path,
) -> None:
    from daecore import enablement as lifecycle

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
    from daecore.daemon.update import state as update_state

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

    monkeypatch.setattr(update_state, "atomic_write_bytes", _capture_write)
    update_state.write_update_state(
        update_state.UpdateState(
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


def test_checkpoint_publication_requires_store_replacement_authority(
    isolated_control: Path,
    tmp_path: Path,
) -> None:
    from daecore.backup.checkpoint.contracts import CheckpointError
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine

    home = tmp_path / 'home'
    home.mkdir()
    target = home / 'meta.enc'
    target.write_bytes(b'keep the existing store')
    config = SimpleNamespace(memory_root=home / 'memory')
    plan = SimpleNamespace(destination_home=home)
    with operation_scope(INTERNAL_OPERATION_TYPES['recovery-checkpoint-verify'], initiator=Initiator.INTERNAL):
        with pytest.raises(CheckpointError, match='cannot borrow authority from another operation'):
            CanonicalCheckpointEngine(home, None).restore_explicit(config, plan)
    assert target.read_bytes() == b'keep the existing store'


def test_background_unit_uses_its_registered_operation_context(
    isolated_control: Path,
) -> None:
    from daecore.daemon.quiescence import background_mutation_unit

    with background_mutation_unit("due-forget-sweep") as admitted:
        assert admitted is True
        context = current_operation_context()
        assert context is not None
        assert context.descriptor.operation_type == (
            "daecore.background.due_forget_sweep"
        )


@pytest.mark.parametrize(('parent_operation', 'initiator'), [
    ('daecore.cli.status', Initiator.CLI),
    ('daecore.cli.refresh', Initiator.CLI),
    # Maintenance-safe work holds no admission lease, so there is nothing to yield.
    ('daecore.mcp.health', Initiator.MCP),
])
def test_due_forget_unit_restores_a_foreground_operation(
    isolated_control: Path, parent_operation: str, initiator: Initiator,
) -> None:
    from daecore.memory.forget import due_forget_mutation_unit

    with operation_scope(
        parent_operation, initiator=initiator,
    ) as parent:
        with due_forget_mutation_unit() as admitted:
            assert admitted is True
            child = current_operation_context()
            assert child is not None
            assert child.descriptor.operation_type == (
                'daecore.background.due_forget_sweep'
            )
        assert current_operation_context() is parent
        assert parent.active


def test_due_forget_unit_refuses_a_closed_caller(isolated_control: Path) -> None:
    """A caller whose admission could not resume is closed and must stay
    unusable, maintenance-safe or not."""
    from daecore.memory.forget import due_forget_mutation_unit

    with operation_scope('daecore.mcp.health', initiator=Initiator.MCP) as parent:
        parent.close()
        with pytest.raises(OperationAuthorityError):
            with due_forget_mutation_unit():
                pass


@pytest.mark.parametrize('give_up', ['close', 'suspend_admission_lease'])
def test_a_sweep_in_scope_is_reused_only_while_active(
    isolated_control: Path, give_up: str,
) -> None:
    from daecore.daemon.quiescence import background_mutation_unit
    from daecore.memory.forget import due_forget_mutation_unit

    with background_mutation_unit('due-forget-sweep') as admitted:
        assert admitted is True
        sweep = current_operation_context()
        with due_forget_mutation_unit() as reused:
            assert reused is True
            assert current_operation_context() is sweep
        getattr(sweep, give_up)()
        with due_forget_mutation_unit() as reused:
            assert reused is False


def test_background_unit_refuses_while_exclusive_admission_is_held(
    isolated_control: Path,
) -> None:
    from daecore.daemon.quiescence import background_mutation_unit

    exclusive = acquire_operation_admission_lease(exclusive=True)
    assert exclusive is not None
    try:
        with background_mutation_unit("due-forget-sweep") as admitted:
            assert admitted is False
    finally:
        exclusive.release()
