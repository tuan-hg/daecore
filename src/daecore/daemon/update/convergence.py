"""The forward half of an update, run by the candidate inside the maintenance fence.

It saves the predecessor, prepares the profile and the models, brings stored data up to date, proves a real
search, selects the candidate, and checks what it left selected.
"""
from __future__ import annotations

import sys
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

from daecore import paths
from daecore.daemon.maintenance.events import measure_update_step
from daecore.daemon.update import artifacts as update_artifacts
from daecore.daemon.update import journal as update_journal
from daecore.daemon.update import model_evidence
from daecore.daemon.update import preimage as update_preimage
from daecore.daemon.update import progress as update_progress
from daecore.daemon.update import proof as update_proof
from daecore.daemon.update import protocol as update_protocol

_FORWARD_MISMATCH = {
    "runtime": "selected runtime does not match the update candidate",
    "profile": "selected profile does not match the update candidate",
    "receipt": "selected runtime provenance is not the candidate receipt",
}


def select_profile(journal: update_journal.Journal):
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


def rebuild_blocker(config) -> tuple[str, str] | None:
    """What would stop the index rebuild this update owes, and how to fix it, found before the update pauses Daecore.

    None when nothing would stop it, and when that cannot be told yet, as for a rebuild only a new acceleration
    profile needs: the build then refuses by itself.
    """
    from daecore.reconcile import plan_current
    from daecore.retrieval.build.candidate_start import ModelNotPrepared, served_copy_refusal
    from daecore.retrieval.build.source_selection import build_blocker

    try:
        owed = {rule.name for rule in plan_current(config)}
        if not owed:
            return None  # Nearly every update ends here.
        update_progress.progress_stage("Checking that the search index can be rebuilt")
        try:
            copies = served_copy_refusal(config) is None
        except ModelNotPrepared:
            # The update prepares its models after the pause. A new one gives every text new vectors.
            copies = 'embedder' not in owed
        return build_blocker(config, copies=copies)
    except Exception:  # noqa: BLE001 - only a certain finding may stop an update, and the build checks again
        return None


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

    update_progress.progress_stage("Indexing memories")
    with (term.Progress("Indexing memories", None, tally="updated", heading=("Memory search", None),
                        stream=sys.stdout) as progress,
          measure_update_step('projection', update_id=update_id)):
        return converge_projection(config, store, fence=fence, embed_fn=embed, on_progress=progress.update)


def _compact_memory_store(store, update_id: str) -> None:
    """Rewrite a store an earlier version made, once; if that fails the update continues on the store as it was."""
    from daecore import term
    from daecore.storage.encrypted_snapshot import BackupRestoreError

    with measure_update_step('memory_compaction', update_id=update_id):
        try:
            sizes = store.compact(
                on_start=lambda: update_progress.progress_stage("Removing unused space from memory storage"))
        except BackupRestoreError as exc:
            term.step("warn", "Memory storage", detail=f"kept as it was: {term.reason(exc)}", stream=sys.stdout)
            return
    if sizes is not None:
        before, after = map(term.format_bytes, sizes)
        term.step("ok", "Memory storage", detail=f"now {after}, was {before}", stream=sys.stdout)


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
        if store is not None:
            _compact_memory_store(store, update_id)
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
            selected, mode, source, reason = select_profile(journal)
        if journal.state.get('verified_auto_profile', selected.profile_id) != selected.profile_id:
            raise RuntimeError('the automatic profile changed after provider verification; retry the update')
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
    from daecore.retrieval.searcher import require_relevance_mapping

    update_progress.progress_stage("Preparing and verifying the models")
    return prepare_or_refuse(
        config, rerun="daecore update", stream=sys.stdout,
        collect=lambda: collect_model_cache(runtime_targets=runtime.lease_runtime_targets),
        capacity=lambda: prepare_model_capacity(config),
        require_mapping=lambda reranker: require_relevance_mapping(reranker, config.embedder_model),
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


def show_gpu_timing_notice(record, gpu) -> None:
    """A stale or inconclusive timing still needs advice. A journaled candidate cannot start a new trial."""
    from daecore import term
    from daecore.inference import profile
    from daecore.runtime_contracts import ACCELERATOR_RECHECK_COMMAND

    due = profile.gpu_recheck_due(record, profile.load_speed_check(), adapter=gpu.detail, driver=gpu.driver)
    if due is not None:
        term.step("warn", "GPU timing out of date", detail=due, fix=ACCELERATOR_RECHECK_COMMAND, stream=sys.stdout)


def _prepare_models(config, journal: update_journal.Journal, record, selected) -> None:
    """Reuse only proven model checks; persist the evidence of this attempt."""
    from daecore import term
    from daecore.inference.accelerator import model_runtime_notice
    from daecore.inference.hardware import detect_gpu_hardware
    from daecore.inference.model_preparation import PREPARE_READY
    from daecore.package_install import holds_unused_files

    with measure_update_step('hardware', update_id=journal.id):
        gpu = detect_gpu_hardware()
    term.step("info", "Model execution", detail=model_runtime_notice(selected.mode, gpu_detail=gpu.detail), stream=sys.stdout)
    show_gpu_timing_notice(record, gpu)
    fingerprint = model_evidence.model_fingerprint(config, record, gpu)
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
    # later update may reuse. Models that passed with the files a release
    # leaves out prove nothing about the next runtime, which starts without them.
    proven = reused or (prepared.state == PREPARE_READY and not holds_unused_files(journal.candidate))
    journal.record(
        model_fingerprint=fingerprint if proven else None,
        models_reused=reused,
    )


def converge(config, journal: update_journal.Journal, fence, *, next_phase) -> None:
    from daecore.daemon import runtime
    from daecore.daemon.maintenance.records import MaintenancePhase
    from daecore.daemon.update import state as update_state
    from daecore.inference import profile
    from daecore.testing.crashpoints import crashpoint

    update_preimage.capture(config, journal, fence, next_phase=next_phase)
    if fence.manifest.phase is MaintenancePhase.FENCED:
        # Cutover closes the paused old daemon's read window, which stops that daemon.
        with measure_update_step('cutover', update_id=journal.id):
            fence.mark_cutover()
    next_phase('cutover_to_reopen')
    record, selected = _prepare_profile(journal)
    _prepare_models(config, journal, record, selected)
    from daecore.decoder_activation import enroll_reader

    # A cold candidate can need documents before the runtime pointer flips. Use its own packages and pin.
    with ExitStack() as reader:
        with measure_update_step('reader', update_id=journal.id):
            reader.enter_context(enroll_reader(journal.candidate))
        with measure_update_step('data', update_id=journal.id):
            journal.state["projection"] = _converge_data(config, fence)
    crashpoint("update-projection-converged")
    update_progress.progress_stage("Trying a real search on the prepared installation")
    with measure_update_step('proof', update_id=journal.id):
        update_proof.prove(config, journal)
    update_progress.progress_stage("Activating the installation")
    with measure_update_step('activation', update_id=journal.id):
        runtime.publish_relay(journal.candidate)
        if runtime.current_target() != journal.candidate:
            runtime.flip_to(journal.candidate)
    crashpoint("update-runtime-selected")
    profile.restore_record(record)
    update_state.write_update_state(update_state.update_state_from_payload(journal.request["new_update_state"]))
    update_state.clear_pending_update_state()
    update_progress.progress_stage(update_progress.VERIFICATION_STAGE)
    with measure_update_step('verification', update_id=journal.id):
        verify_candidate(config, journal, plan_read_back=True)
    journal.record(data_verified=True)
    crashpoint("update-data-verified")


def verify_candidate(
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
