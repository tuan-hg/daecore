"""Candidate-owned, journaled convergence for the normal updater.

The predecessor stages bytes and holds update.lock. One candidate process owns
the maintenance fence and all data changes. A durable request binds that process
to its installed payload; recovery dispatches to those same bytes before taking
any maintenance authority. No operation context crosses the process boundary.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

from daecore import file_probe, paths, runtime_use
from daecore._exclusive_lock import lock_fault
from daecore.daemon.maintenance.events import measure_update_phases, measure_update_step
from daecore.daemon.update import artifacts as update_artifacts
from daecore.daemon.update import completion as update_completion
from daecore.daemon.update import journal as update_journal
from daecore.daemon.update import model_evidence
from daecore.daemon.update import progress as update_progress
from daecore.daemon.update import proof as update_proof
from daecore.daemon.update import protocol as update_protocol
from daecore.daemon.update.protocol import PROTOCOL_VERSION as PROTOCOL_VERSION
from daecore.operations.rollback_snapshot import RollbackSnapshotFamily
from daecore.relay_support.environment import child_environment
from daecore.tree_copy import remove_control_tree

OPERATION = "daecore.internal.runtime.update"


JOURNAL_KIND = "runtime-update-v1"


_FAMILY = RollbackSnapshotFamily("runtime-update", OPERATION, RuntimeError)


_FORWARD_MISMATCH = {
    "runtime": "selected runtime does not match the update candidate",
    "profile": "selected profile does not match the update candidate",
    "receipt": "selected runtime provenance is not the candidate receipt",
}


_RESTORED_MISMATCH = {
    "runtime": "predecessor runtime did not read back after restoration",
    "profile": "predecessor profile did not read back after restoration",
    "receipt": "predecessor provenance did not read back after restoration",
    "pending": "predecessor provenance did not read back after restoration",
}


def _child_environment() -> dict[str, str]:
    from daecore.daemon.update.ownership import update_convergence_environment

    env = child_environment(handoff=update_convergence_environment())
    for name in ("PYTHONPATH", "PYTHONHOME"):
        env.pop(name, None)
    return env


def verify_protocol(candidate: Path) -> None:
    """Reject unsupported candidates before publishing a durable request."""
    from daecore.daemon.runtime_switch import candidate_exe
    from daecore.subprocesses import no_window_kwargs

    probe = runtime_use.runtime_run(
        [candidate_exe(candidate, "python"), "-I", "-X", "utf8", "-m", "daecore.entry", "update-protocol"],
        env=child_environment(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        check=False,
        **no_window_kwargs(),
    )
    try:
        supported = probe.returncode == 0 and json.loads(probe.stdout) == {
            "runtime_update_protocol": PROTOCOL_VERSION
        }
    except ValueError:
        supported = False
    if not supported:
        raise RuntimeError("candidate does not support the required normal-update protocol")


def _refuse_unstarted(journal: update_journal.Journal, summary: str, exc: BaseException, *,
                      repair: str | None = None) -> None:
    """Record an update that failed before maintenance changed anything, and leave no pending update.

    A failed coordination lock's own text names its repair, so every screen that shows the detail shows it;
    ``repair``, which cannot cure such a fault, is then left out.
    """
    from daecore import term

    fault = lock_fault(exc)
    reason = term.reason(fault or exc)
    if summary.startswith("Daecore ") and reason.startswith("Daecore "):
        reason = "it " + reason.removeprefix("Daecore ")
    result = {"id": journal.id, "request_sha256": update_protocol.digest(journal.request), "status": "failed",
              "detail": f"{summary}: {reason}", "daemon_restarted": False,
              "completed_order": update_artifacts.next_completed_order(paths.home(), journal.directory)}
    if repair is not None and fault is None:
        result["repair"] = repair
    update_protocol.write_record(journal.directory / "result.json", result)
    with contextlib.suppress(OSError):
        from daecore.daemon.runtime import record_runtime_outcome

        if journal.request['candidate'] != journal.request['old_runtime']:
            record_runtime_outcome(journal.candidate, verified=False)
    update_journal.active_path().unlink()


def dispatch(*, update_lock, journal_id: str | None = None, restart_service: bool = True):
    """Run the selected candidate once; custody and execution use real locks."""
    from daecore import term
    from daecore.daemon.runtime_switch import ActivationOutcome, candidate_exe
    from daecore.daemon.update.ownership import update_lock_path
    from daecore.lifecycle_gate import process_start_identity
    from daecore.operations.runtime import yield_operation_admission
    from daecore.subprocesses import console_handoff_kwargs

    if not update_lock.is_held or update_lock.path.resolve() != update_lock_path().resolve():
        raise RuntimeError("update continuation requires the actual held update lock")
    request, directory = update_journal.read_request(journal_id)
    # The worker owns the terminal until it returns. Capturing its output hides
    # real model/index progress and accumulates an unbounded transcript in RAM.
    # Suspension transfers the existing live row; the durable result still owns
    # success, failure and recovery, never terminal output.
    with yield_operation_admission(), term.suspend_live_output(stream=sys.stdout):
        completed = runtime_use.runtime_run(
            [
                candidate_exe(Path(request["candidate"]), "python"),
                "-I",
                # Isolation ignores PYTHONUTF8. Keep a UTF-8 parent's forwarded
                # output UTF-8, while legacy terminals retain their encoding.
                *(['-X', 'utf8'] if (getattr(sys.stdout, 'encoding', '') or '').lower().replace('-', '') == 'utf8' else []),
                "-u",
                "-m",
                "daecore.entry",
                "update",
                request["id"],
                str(os.getpid()),
                str(process_start_identity(os.getpid())),
                *([] if restart_service else ["--defer-service-start"]),
            ],
            env=_child_environment(),
            cwd=request["home"],
            check=False,
            **console_handoff_kwargs(),
        )
        update_protocol.write_record(
            directory / "child-exit.json",
            {
                "id": request["id"],
                "request_sha256": update_protocol.digest(request),
                "returncode": completed.returncode,
            },
        )
    # A crash cannot be converted into success by an older receipt.
    result_path = directory / "result.json"
    if completed.returncode != 0 or not file_probe.path_is_file(result_path):
        return ActivationOutcome(
            "restoration-failed",
            "update was interrupted; its recovery evidence was kept. Retry `daecore update`.",
            target_dir=Path(request["candidate"]),
        )
    result = json.loads(result_path.read_text(encoding="utf-8"))
    if result.get("id") != request["id"] or result.get("request_sha256") != update_protocol.digest(request):
        raise RuntimeError("update result does not belong to the dispatched candidate")
    return ActivationOutcome(
        status=result["status"],
        detail=result["detail"],
        target_dir=Path(request["candidate"]),
        daemon_restarted=result["daemon_restarted"],
        repair=result.get("repair"),
    )


def recover_pending(*, update_lock=None, restart_service: bool = True):
    """Route abandoned maintenance to its pinned package before fence adoption."""
    from contextlib import nullcontext

    from daecore.daemon.update.ownership import recovery_marked, update_lock_path
    from daecore.held_lock import acquire_held_lock

    if not file_probe.path_exists(update_journal.active_path()):
        return None
    owns_lock = update_lock is None
    lock = update_lock or acquire_held_lock(update_lock_path())
    if lock is None:
        raise RuntimeError("update recovery is still owned by another updater")
    try:
        with recovery_marked() if owns_lock else nullcontext():
            return dispatch(update_lock=lock, restart_service=restart_service)
    finally:
        if owns_lock:
            lock.release()


def unresolved_recovery(update_lock) -> str | None:
    """Finish an interrupted runtime change first; return why it still blocks a new one."""
    recovered = recover_pending(update_lock=update_lock)
    if recovered is not None and recovered.status not in update_journal.RESOLVED_RECOVERY:
        return recovered.detail
    return None


def _select_profile(journal: update_journal.Journal):
    from daecore.daemon.runtime_switch import candidate_exe
    from daecore.inference import profile

    request = journal.request
    previous = profile.load_state_strict()
    selected = profile.select_update_target(
        request["requested_mode"] if request["explicit_accelerator"] else None,
        previous,
        candidate_exe(Path(request["predecessor_exe"]).parent.parent, "python")
        if request["predecessor_exe"]
        else sys.executable,
    )
    if request["explicit_accelerator"]:
        target, mode, _source, reason = selected
        return target, mode, request["requested_source"], reason
    return selected


def _capture_predecessor(journal: update_journal.Journal, fence) -> None:
    """Capture small predecessor metadata before fallible snapshot preparation."""
    from daecore.daemon.update import state as update_state
    from daecore.inference import profile

    if "previous_profile" in journal.state:
        return
    previous = profile.load_state_strict()
    receipt = update_state.read_update_state()
    pending = update_state.read_pending_update_state()
    journal.record(
        previous_profile=previous.payload() if previous else None,
        previous_update=update_state.update_state_payload(receipt) if receipt else None,
        previous_pending=update_state.update_state_payload(pending) if pending else None,
        daemon_was_running=fence.daemon_was_running,
    )


def _capture_preimage(config, journal: update_journal.Journal, fence, *, next_phase) -> None:
    from daecore.backup import core
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
    from daecore.security.key_material import resolve_master
    from daecore.testing.crashpoints import crashpoint

    directory = journal.directory
    if journal.state.get("preimage_sha256"):
        update_progress.progress_stage("Verifying the saved recovery copy")
        if _FAMILY.snapshot_sha256(directory / "preimage") != journal.state["preimage_sha256"]:
            raise RuntimeError("update predecessor snapshot changed")
        return
    # Only the exclusive fence reaches this branch; no candidate mutation is
    # permitted before both the verified checkpoint and sealed preimage exist.
    _capture_predecessor(journal, fence)
    update_progress.progress_stage("Backing up memories and settings")
    crashpoint("update-before-checkpoint")
    key = resolve_master(config=config).key
    with measure_update_step('checkpoint', update_id=journal.id):
        checkpoint = CanonicalCheckpointEngine(
            paths.home(), key,
            on_manifest_sealed=lambda: next_phase('manifest_to_cutover'),
        ).ensure_pre_mutation(held_store=fence.store_read)
    if checkpoint is None:
        raise RuntimeError("update did not produce a canonical checkpoint")
    update_progress.progress_stage("Saving the previous index for recovery")
    staging = directory / ".preimage-stage"
    if file_probe.path_exists(staging):
        remove_control_tree(staging)
    with measure_update_step('preimage', update_id=journal.id):
        core.snapshot_restore_targets(
            config, staging, journal_id=journal.id, family=_FAMILY,
            measure_index=lambda: measure_update_step('preimage_index', update_id=journal.id),
        )
    if file_probe.path_exists(directory / "preimage"):
        remove_control_tree(directory / "preimage")
    from daecore.storage.index.snapshots import protect_snapshot_move

    index_items = _FAMILY.load_manifest_header(staging, journal_id=journal.id)['index']
    with protect_snapshot_move(staging, directory / "preimage", items=index_items):
        staging.rename(directory / "preimage")
    with measure_update_step('preimage_digest', update_id=journal.id):
        preimage_sha256 = _FAMILY.snapshot_sha256(directory / "preimage")
    journal.record(
        preimage_sha256=preimage_sha256,
        checkpoint={**asdict(checkpoint), "path": str(checkpoint.path)},
    )
    crashpoint("update-checkpoint-sealed")


def _run_planned_migrations(config, fence, update_id: str) -> None:
    """Apply what the data plan asks for, and stop if an attempt changes nothing."""
    from daecore.reconcile import plan_current, stored_fingerprints_for
    from daecore.retrieval.rebuild import rebuild_in_maintenance

    seen = set()
    while rules := plan_current(config):
        signature = update_protocol.digest(stored_fingerprints_for(config))
        if signature in seen:
            raise RuntimeError("normal update data migration made no progress")
        seen.add(signature)
        command = tuple(rules[0].command)
        if command != ("refresh", "--all"):
            raise RuntimeError(f"update has no owned implementation for migration {command}")
        update_progress.progress_stage("Rebuilding the search index")
        with measure_update_step('index_rebuild', update_id=update_id):
            rebuild_in_maintenance(config, before_publish=fence.before_index_publication)


def _build_missing_memory_index(config, store, fence, update_id: str) -> None:
    """Give stored memories an index when the installation has none yet."""
    from daecore.retrieval.rebuild import rebuild_in_maintenance
    from daecore.storage.index.generations import index_exists

    if index_exists(config.index_path) or store is None or not store.list_records(include_inactive=True):
        return
    update_progress.progress_stage("Building the memory search index")
    with measure_update_step('index_rebuild', update_id=update_id):
        rebuild_in_maintenance(config, before_publish=fence.before_index_publication)


def _project_memories(config, store, fence, update_id: str) -> dict:
    """Bring searchable memories up to date, loading the embedder only if a change needs it."""
    from daecore import term
    from daecore.memory.index_projection import converge_projection
    from daecore.retrieval.embedders import make_embedder

    embedder = None

    def embed(texts):
        nonlocal embedder
        if embedder is None:
            embedder = make_embedder(model_id=config.embedder_model)
        return embedder.embed(texts)

    update_progress.progress_stage("Updating searchable memories")
    with (term.task("Updating searchable memories", stream=sys.stdout) as progress,
          measure_update_step('projection', update_id=update_id)):
        return converge_projection(
            config, store, fence=fence, embed_fn=embed,
            on_progress=lambda done: progress.set_note(f"{term.count(done, 'change')} applied"),
        )


def _converge_data(config, fence) -> dict:
    from daecore.memory.store import MemoryStore, StoreNotProvisionedError
    from daecore.reconcile import plan_current

    update_id = fence.manifest.operation_journal_id
    _run_planned_migrations(config, fence, update_id)
    try:
        # A corpus-only installation never gains a phantom memory authority.
        store = MemoryStore(config, create=False)
    except StoreNotProvisionedError:
        store = None
    try:
        _build_missing_memory_index(config, store, fence, update_id)
        result = _project_memories(config, store, fence, update_id)
        update_progress.progress_stage("Verifying the rebuilt data")
        if plan_current(config):
            raise RuntimeError("data drift remains after projection convergence")
        return result
    finally:
        if store is not None:
            store.close()


def _prepare_profile(journal: update_journal.Journal):
    """Persist the selected profile before publishing its pending activation."""
    from daecore.inference import profile
    from daecore.inference.accelerator import runtime_install_plan

    request = journal.request
    if "new_profile" not in journal.state:
        update_progress.progress_stage("Verifying hardware and preparing acceleration support")
        with measure_update_step('profile', update_id=journal.id):
            selected, mode, source, reason = _select_profile(journal)
        record = profile.build_activation_record(
            requested_mode=mode,
            requested_source=source,
            profile=selected,
            runtime_target=request["candidate"],
            onnx_runtime_version=runtime_install_plan(selected.mode).runtime_version,
            selection_reason=reason,
            verification_detail="verified by the candidate-owned normal update",
        )
        # Taken before this update replaces the record: a profile awaiting
        # repair must test its models again, never reuse an earlier check.
        journal.record(models_proven=profile.activation_proven(), new_profile=record.payload())
    record = profile.record_from_payload(journal.state["new_profile"])
    selected = profile.get_profile(record.active_profile)
    # Publish only a candidate-keyed pending record while old runtime/current
    # remains selected. The package's normal role resolver owns realization.
    previous = profile.load_state_strict()
    if previous is None:
        profile.restore_record(record)
    else:
        profile.record_pending(
            profile=selected,
            runtime_target=request["candidate"],
            reason="runtime-transition",
            served_generation=None,
            requested_mode=record.requested_mode,
            requested_source=record.requested_source,
            selection_reason=record.selection_reason,
            onnx_runtime_version=runtime_install_plan(selected.mode).runtime_version,
        )
    return record, selected


def _models_already_proven(config, journal: update_journal.Journal, fingerprint: str | None) -> bool:
    """Whether the last passing check proved these exact models, code, runtime, profile and GPU.

    This version then only takes over the lease.
    """
    from daecore.inference.model_preparation import lease_prepared_models

    return (
        journal.state.get("models_proven") is True
        and fingerprint is not None
        and fingerprint == update_artifacts.verified_model_fingerprint(paths.home())
        and lease_prepared_models(config)
    )


def _check_models(config):
    """Prepare and test the models; ``None`` when the disk has no room for them."""
    from daecore.artifact_cleanup import prepare_model_capacity
    from daecore.daemon import runtime
    from daecore.inference.model.cache import collect_model_cache
    from daecore.inference.model_progress import prepare_or_refuse

    update_progress.progress_stage("Preparing and verifying the models")
    return prepare_or_refuse(
        config, rerun="daecore update", stream=sys.stdout,
        collect=lambda: collect_model_cache(runtime_targets=runtime.lease_runtime_targets),
        capacity=lambda: prepare_model_capacity(config),
    )


def _refuse_unservable_models(prepared) -> None:
    if prepared is None:
        raise update_progress.ShownFailure("not enough disk space for model preparation")
    if not prepared.servable:
        # Each failing model already showed its own row and cause.
        raise update_progress.ShownFailure(
            "required model preparation failed: "
            + "; ".join(r.detail for r in prepared.roles if r.state != "ready")
        )


def _prepare_models(config, journal: update_journal.Journal, record, selected) -> None:
    """Reuse only proven model checks; persist the evidence of this attempt."""
    from daecore import term
    from daecore.inference.accelerator import model_runtime_notice
    from daecore.inference.hardware import detect_gpu_hardware
    from daecore.inference.model_preparation import PREPARE_READY

    with measure_update_step('hardware', update_id=journal.id):
        _detected, gpu_detail = detect_gpu_hardware()
    term.step("info", "Model execution", detail=model_runtime_notice(selected.mode, gpu_detail=gpu_detail), stream=sys.stdout)
    fingerprint = model_evidence.model_fingerprint(config, record, gpu_detail)
    prepared = None
    with measure_update_step('models', update_id=journal.id):
        reused = _models_already_proven(config, journal, fingerprint)
        if not reused:
            prepared = _check_models(config)
    if reused:
        term.step("skip", "Model check", detail="models unchanged since the last verified update", stream=sys.stdout)
    else:
        _refuse_unservable_models(prepared)
        journal.state["model_preparation"] = [asdict(role) for role in prepared.roles]
    # Only this attempt's check, when every model passed it, is evidence a
    # later update may reuse.
    journal.record(
        model_fingerprint=fingerprint if reused or prepared.state == PREPARE_READY else None,
        models_reused=reused,
    )


def _converge(config, journal: update_journal.Journal, fence, *, next_phase) -> None:
    from daecore.daemon import runtime
    from daecore.daemon.maintenance.records import MaintenancePhase
    from daecore.daemon.update import state as update_state
    from daecore.inference import profile
    from daecore.testing.crashpoints import crashpoint

    _capture_preimage(config, journal, fence, next_phase=next_phase)
    if fence.manifest.phase is MaintenancePhase.FENCED:
        fence.mark_cutover()
    next_phase('cutover_to_reopen')
    record, selected = _prepare_profile(journal)
    _prepare_models(config, journal, record, selected)
    with measure_update_step('data', update_id=journal.id):
        journal.state["projection"] = _converge_data(config, fence)
    crashpoint("update-projection-converged")
    update_progress.progress_stage("Trying a real search on the new version")
    with measure_update_step('proof', update_id=journal.id):
        update_proof.prove(config, journal)
    update_progress.progress_stage("Activating the new version")
    with measure_update_step('activation', update_id=journal.id):
        runtime.publish_relay(journal.candidate)
        if runtime.current_target() != journal.candidate:
            runtime.flip_to(journal.candidate)
    crashpoint("update-runtime-selected")
    profile.restore_record(record)
    update_state.write_update_state(update_state.update_state_from_payload(journal.request["new_update_state"]))
    update_state.clear_pending_update_state()
    update_progress.progress_stage("Verifying the new version, models and stored data")
    with measure_update_step('verification', update_id=journal.id):
        _verify_candidate(config, journal, plan_read_back=True)
    journal.record(data_verified=True)
    crashpoint("update-data-verified")


def _verify_candidate(
    config, journal: update_journal.Journal, *, check_data: bool = True, plan_read_back: bool = False,
) -> None:
    from daecore.reconcile import plan_current

    mismatch = journal.forward_selection().mismatch()
    if mismatch is not None:
        raise RuntimeError(_FORWARD_MISMATCH[mismatch])
    if check_data:
        from daecore.config import resolve_daemon_authority
        from daecore.daemon.maintenance.manifest import read_maintenance_manifest

        _, authority = resolve_daemon_authority('exact')
        current_sha256 = authority.content_sha256 if authority.path is not None else None
        manifest = read_maintenance_manifest()
        if (manifest is None or manifest.operation_journal_id != journal.id
                or manifest.frozen_identity is None):
            raise RuntimeError('candidate verification requires its frozen maintenance identity')
        if current_sha256 != manifest.frozen_identity.config_sha256:
            raise RuntimeError('configuration changed during update; candidate cannot be certified')
        # Data convergence ends by reading the plan back. In that same process
        # and fence, activation changes no stored data and the candidate's
        # pending profile is the one activated, so the plan cannot differ.
        if not plan_read_back and plan_current(config):
            raise RuntimeError("selected candidate still owes a data migration")


def _roll_back_before_mutation(config, journal: update_journal.Journal, fence) -> None:
    """Prove nothing changed, which is all a rollback owes before the preimage is sealed.

    No candidate mutation is admitted before that point. The proof uses the fence's frozen identity, so it also
    holds after a process death before predecessor metadata was persisted.
    """
    from daecore.daemon.maintenance.records import MaintenancePhase
    from daecore.daemon.maintenance.verification import (
        installation_identity_sha256,
        verify_reopen_state,
    )
    from daecore.operations.recovery_contracts import operation_evidence_sha256

    verify_reopen_state(
        config,
        expected_identity_sha256=installation_identity_sha256(fence.manifest.frozen_identity),
        operation_verification_sha256=operation_evidence_sha256({"update": journal.id}),
        entry_identity=fence.manifest.frozen_identity,
    )
    _capture_predecessor(journal, fence)
    _verify_predecessor(journal)
    if fence.manifest.phase is not MaintenancePhase.ROLLBACK:
        fence.begin_rollback(reason="update preparation failed before candidate mutation")


def _restore_selection(journal: update_journal.Journal) -> None:
    """Put back what the predecessor had selected: its runtime, profile and both update receipts."""
    from daecore.daemon import runtime
    from daecore.daemon.update import state as update_state
    from daecore.inference import profile

    state = journal.state
    runtime.restore_current_target(journal.old_runtime)
    previous = state["previous_profile"]
    if previous is None:
        profile.remove_state()
    else:
        profile.restore_record(profile.record_from_payload(previous))
    if state["previous_update"] is None:
        update_state.restore_update_state(None)
    else:
        update_state.write_update_state(update_state.update_state_from_payload(state["previous_update"]))
    if state["previous_pending"] is None:
        update_state.clear_pending_update_state()
    else:
        update_state.write_pending_update_state(
            update_state.update_state_from_payload(state["previous_pending"])
        )
    if journal.predecessor is not None:
        runtime.publish_relay(journal.predecessor)


def _rollback(config, journal: update_journal.Journal, fence) -> None:
    from daecore.backup import core
    from daecore.daemon.maintenance.records import MaintenancePhase
    from daecore.testing.crashpoints import crashpoint

    update_progress.progress_stage("Restoring the previous version and data")
    if not journal.state.get("preimage_sha256"):
        _roll_back_before_mutation(config, journal, fence)
        journal.record(rolled_back=True)
        return
    if _FAMILY.snapshot_sha256(journal.directory / "preimage") != journal.state["preimage_sha256"]:
        raise RuntimeError("update predecessor snapshot failed its byte verification")
    if fence.manifest.phase is not MaintenancePhase.ROLLBACK:
        fence.begin_rollback(reason="normal update did not complete before reopening")
    core.restore_rollback(config, journal.directory / "preimage", journal_id=journal.id, family=_FAMILY)
    crashpoint("update-predecessor-data-restored")
    _restore_selection(journal)
    _verify_predecessor(journal)
    journal.record(rolled_back=True)


def _verify_predecessor(journal: update_journal.Journal) -> None:
    mismatch = journal.restored_selection().mismatch()
    if mismatch is not None:
        raise RuntimeError(_RESTORED_MISMATCH[mismatch])


def _finalize(journal: update_journal.Journal) -> None:
    # The domain decision is durable before the fence reopens. Cleanup belongs
    # after reopening and is never a reason to restore a historical checkpoint.
    journal.record(decided=True)


class _UpdateRecoveryAdapter:
    @staticmethod
    def inspect(config, request):
        from daecore.operations.recovery_contracts import OperationRecoveryPlan

        payload, directory = update_journal.read_request(request.journal_id, executing=True)
        state = update_journal.read_state(directory)
        rollback = state["decision"] == "rollback"
        return OperationRecoveryPlan(
            request=request,
            disposition="roll_back" if rollback else "roll_forward",
            resume_phase="rollback" if rollback else "cutover",
            expected_identity_sha256=request.frozen_identity_sha256 if rollback else None,
            artifact_sha256=update_protocol.digest({"request": payload, "decision": state["decision"]}),
            reason="finish the pinned normal-update transaction before service reopens",
            verification_mode="preselected" if rollback else "post_commit_reobservation",
        )

    @staticmethod
    def apply(config, plan, *, operation_context, recovery_fence):
        journal = update_journal.Journal.open(*update_journal.read_request(plan.request.journal_id, executing=True))
        recovery_fence.restart_on_reopen = False
        update_proof.stop_survivor(journal)
        if not journal.forward:
            _rollback(config, journal, recovery_fence)
        else:
            # The recovery coordinator owns reopening after this adapter returns;
            # do not label its domain-convergence interval as a complete reopen.
            with measure_update_phases('recovery_convergence', update_id=journal.id):
                _converge(config, journal, recovery_fence, next_phase=lambda _: None)
        _finalize(journal)

    @staticmethod
    def verify(config, plan):
        from daecore.daemon.maintenance.identity import capture_installation_identity
        from daecore.daemon.maintenance.verification import installation_identity_sha256
        from daecore.operations.recovery_contracts import (
            OperationRecoveryVerification,
            operation_evidence_sha256,
        )

        journal = update_journal.Journal.open(*update_journal.read_request(plan.request.journal_id, executing=True))
        if journal.forward:
            _verify_candidate(config, journal)
        elif not journal.state.get("rolled_back"):
            raise RuntimeError("predecessor restoration is incomplete")
        else:
            _verify_predecessor(journal)
        identity = installation_identity_sha256(capture_installation_identity(config))
        return OperationRecoveryVerification(
            identity,
            operation_evidence_sha256(
                {"update": journal.id, "decision": journal.state["decision"], "identity": identity}
            ),
        )

    @staticmethod
    def finalize(config, plan, *, operation_context):
        _finalize(update_journal.Journal.open(*update_journal.read_request(plan.request.journal_id, executing=True)))


UPDATE_RECOVERY_ADAPTER = _UpdateRecoveryAdapter()


def _prepare_execution(journal: update_journal.Journal, status):
    """Resolve configuration and provider support before any new maintenance entry."""
    from daecore.config import resolve_daemon_authority
    from daecore.inference.accelerator import ensure_runtime_provider, runtime_install_plan

    try:
        config, authority = resolve_daemon_authority('exact')
        from daecore.inference.memory_budget import pin_gpu_reserve_mb

        pin_gpu_reserve_mb(config.resources.gpu_reserve_mb)
        configuration_sha256 = authority.content_sha256 if authority.path is not None else None
        if not status.active and not journal.state.get("decided"):
            update_progress.progress_stage("Preparing acceleration support")
            selected, _, _, _ = _select_profile(journal)
            ensure_runtime_provider(
                runtime_install_plan(selected.mode), python_executable=sys.executable,
                allow_install=journal.replaces_runtime,
            )
    except Exception as exc:
        if status.active or journal.state != {"schema": PROTOCOL_VERSION, "decision": "forward"}:
            raise
        # No maintenance entry, predecessor capture or live mutation began.
        # Retrying an immutable failing accelerator/config request must not
        # prevent the next ordinary update from selecting a working request.
        _refuse_unstarted(journal, "update preparation failed before maintenance", exc)
        return
    return config, configuration_sha256


def _recover_interrupted(config, journal: update_journal.Journal) -> bool:
    """Resume the existing fence, returning whether an aborted entry needs a fresh attempt."""
    from daecore import term
    from daecore.daemon.maintenance.manifest import read_maintenance_manifest
    from daecore.daemon.recovery import recover_offline_maintenance

    update_progress.progress_stage("Recovering the interrupted update")
    state = journal.state
    if not state.get("decided") and not state.get("preimage_sha256"):
        journal.record(
            decision="rollback",
            failure=state.get("failure") or "update preparation was interrupted before mutation",
        )
    if state.get("decision") == "rollback" and state.get("failure"):
        # The interrupted run's cause, told once on this run's screen.
        update_progress.show_failure(RuntimeError(state["failure"]))
    manifest = read_maintenance_manifest()
    if (manifest is not None and manifest.operation_journal_id == journal.id
            and manifest.daemon_was_running and state.get("daemon_was_running") is not True):
        # Recovery leaves service start to this update. An entry that died
        # before capturing its predecessor never recorded the service it had
        # stopped, so record it before recovery removes the manifest.
        journal.record(daemon_was_running=True)
    # Already inside the selected candidate: call the central adoption
    # owner directly; automatic dispatch must never recursively spawn us.
    try:
        recover_offline_maintenance(config, apply=True, restart_daemon=False)
    except Exception as exc:
        failed = update_journal.read_state(journal.directory)
        if (
            failed.get("decided")
            or failed["decision"] == "rollback"
        ):
            raise
        # The first recovery fence has closed without reopening. Record
        # compensation, then obtain a NEW adjudication bound to rollback;
        # never change a disposition inside an already adjudicated plan.
        update_progress.show_failure(exc)
        failed.update(decision="rollback", failure=term.reason(exc))
        update_protocol.write_record(journal.directory / "state.json", failed)
        recover_offline_maintenance(config, apply=True, restart_daemon=False)
    # An interrupted entry may be safely aborted by the central owner before a
    # domain transaction existed; the next pass then starts it again.
    return not update_journal.read_state(journal.directory).get("decided")


def _start_unstarted_again(journal: update_journal.Journal, *, restart_service: bool) -> None:
    """Return an attempt that changed nothing to the state of a new update.

    With no maintenance active, an undecided journal without a captured
    predecessor is an entry recovery cleared, in this run or in one that died
    before starting again. The service that entry stopped comes back first,
    and the journal forgets it only afterwards, so a run that dies here still
    owes the start. A caller that is the starting service gets no second one.
    """
    from daecore.daemon import fence
    from daecore.daemon.spawn_guard import user_disabled_spawn_refusal

    state = journal.state
    unstarted = {"schema": PROTOCOL_VERSION, "decision": "forward"}
    if state.get("decided") or state.get("preimage_sha256") or state == unstarted:
        return
    if (restart_service and state.get("daemon_was_running") is True
            and not fence.restart_daemon() and user_disabled_spawn_refusal() is None):
        raise RuntimeError("the interrupted update was cleared, but Daecore did not restart; retry the update")
    journal.state = unstarted
    journal.save()


def _run_fenced_update(config, journal: update_journal.Journal, configuration_sha256, timings) -> bool:
    """Keep convergence, compensation, decision persistence and reopening under one fence."""
    from daecore import term
    from daecore.config import ConfigError
    from daecore.daemon.fence import enter_offline_maintenance
    from daecore.daemon.maintenance.status import read_maintenance_status
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    update_progress.progress_stage("Pausing Daecore and waiting for active work to finish")
    with (
        operation_scope(OPERATION, initiator=Initiator.INTERNAL) as operation,
        measure_update_phases('fence_entry', update_id=journal.id, record=timings) as next_phase,
    ):
        try:
            fence = enter_offline_maintenance(
                config,
                operation_context=operation,
                operation_journal_kind=JOURNAL_KIND,
                operation_journal_id=journal.id,
                update_read_measurement=update_artifacts.update_read_measurement(paths.home()),
            )
        except Exception as exc:
            if read_maintenance_status().active or update_journal.read_state(journal.directory) != {
                "schema": PROTOCOL_VERSION, "decision": "forward",
            }:
                raise
            # Daecore refused to pause and nothing began: like a failure
            # before maintenance, report it and leave no pending update.
            _refuse_unstarted(journal, "Daecore could not be paused safely", exc,
                              repair="daecore disable, then daecore update")
            return False
        fence.restart_on_reopen = False
        next_phase('checkpoint_revalidation' if journal.state.get('preimage_sha256')
                   else 'fence_to_checkpoint_manifest')
        with fence:
            try:
                if configuration_sha256 != fence.manifest.frozen_identity.config_sha256:
                    raise ConfigError('configuration changed during update preparation; retry the update')
                _converge(config, journal, fence, next_phase=next_phase)
            except Exception as exc:  # noqa: BLE001 - any convergence failure rolls the update back
                update_progress.show_failure(exc)
                next_phase('rollback')
                journal.reload()
                journal.record(decision="rollback", failure=term.reason(exc))
                _rollback(config, journal, fence)
            # Persist the domain decision BEFORE selected identity can
            # authorize reopening. Recovery of VERIFYING may select that
            # identity without calling the domain adapter again.
            _finalize(journal)
            verify = fence.verify_current_and_reopen if journal.forward else fence.verify_frozen_and_reopen
            update_progress.progress_stage("Verifying that Daecore can reopen safely")
            with measure_update_step('reopen', update_id=journal.id):
                verify(
                    evidence={"update": journal.id, "decision": journal.state["decision"]},
                )
    return True


def _finish_execution(config, journal: update_journal.Journal, timings, *, restart_service: bool) -> None:
    """Finish service and evidence after reopening, without replaying historical data work."""
    if journal.forward:
        _verify_candidate(config, journal, check_data=False)
    else:
        _verify_predecessor(journal)
    completion = update_completion.complete_service(journal, timings, restart_service=restart_service)
    update_completion.complete_order(journal, completion)
    result = update_completion.terminal_result(journal, completion, timings)
    update_protocol.write_record(journal.directory / "result.json", result)
    if result['status'] == 'committed':
        from daecore.daemon.labeler import report_labeling

        report_labeling(config)
    if result['status'] == 'committed' and completion.order is not None:
        # Without this record the next update only stays offline and tests
        # its models in full; it never revokes this success. A record left
        # naming an older receipt is never trusted: its order is older.
        with contextlib.suppress(OSError, RuntimeError):
            update_protocol.write_record(journal.directory.parent / '.last-committed', journal.id)
    if not completion.error:
        update_journal.active_path().unlink()
        (paths.home() / "runtime" / "current.rollback").unlink(missing_ok=True)
        update_completion.release_recovery_kit(journal)


def _execute(request, directory, *, restart_service: bool = True):
    """Run preparation, fenced work and post-decision completion in their ownership order."""
    from daecore.daemon.maintenance.status import read_maintenance_status

    journal = update_journal.Journal.open(request, directory)
    status = read_maintenance_status()
    if not status.active:
        _start_unstarted_again(journal, restart_service=restart_service)
    timings: dict[str, float] = {}
    prepared = _prepare_execution(journal, status)
    if prepared is None:
        return
    config, configuration_sha256 = prepared
    if status.active:
        if _recover_interrupted(config, journal):
            return _execute(request, directory, restart_service=restart_service)
    elif not journal.state.get("decided"):
        if not _run_fenced_update(config, journal, configuration_sha256, timings):
            return
    journal.reload()
    _finish_execution(config, journal, timings, restart_service=restart_service)


def run_candidate(arguments: list[str]) -> int:
    """Carry out the update a predecessor dispatched to this candidate (the ``update`` entry of daecore.entry).

    ``arguments`` are the journal id, the predecessor's process id and start identity, and
    ``--defer-service-start`` when the predecessor restarts the daemon itself.
    """
    from daecore import term
    from daecore.daemon.update.ownership import update_owner_is_live
    from daecore.held_lock import acquire_held_lock

    args = list(arguments)
    restart_service = not (len(args) == 4 and args[-1] == "--defer-service-start")
    if not restart_service:
        args.pop()
    if len(args) != 3:
        raise RuntimeError("candidate continuation requires a request and live parent custody")
    journal_id, pid_text, start = args
    parent = int(pid_text)
    if not update_owner_is_live(parent, start):
        raise RuntimeError("update parent custody is no longer live or does not hold the OS update lock")
    executor = acquire_held_lock(update_journal.executor_lock_path())
    if executor is None:
        raise RuntimeError("the update candidate is already executing")
    with executor:
        # Indexing writes to stderr, while model preparation writes to stdout.
        # This dedicated CLI worker has no stdout data protocol: its result is
        # journaled. Give both existing renderers one stream and one child row;
        # captured output uses the same child flow, so only problems print.
        flow = term.ChildFlow(stream=sys.stderr)
        with contextlib.redirect_stdout(sys.stderr), flow:
            update_progress.progress_stage("Checking the prepared update")
            try:
                request, directory = update_journal.read_request(journal_id, executing=True)
                _execute(request, directory, restart_service=restart_service)
            except Exception as exc:  # noqa: BLE001 - the journal keeps recovery; the screen gets one cause
                update_progress.show_failure(exc)
                return 1
    return 0
