"""Candidate-owned, journaled convergence for the normal updater.

The predecessor stages bytes and holds update.lock. One candidate process owns
the maintenance fence and all data changes. A durable request binds that process
to its installed payload; recovery dispatches to those same bytes before taking
any maintenance authority. No operation context crosses the process boundary.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import stat
import sys
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

from daecore import file_probe, paths, runtime_use
from daecore._atomic_file import atomic_write_bytes
from daecore._exclusive_lock import lock_fault
from daecore.artifact_observation import (
    ArtifactObservation,
    ArtifactVerification,
    ObservationBudget,
    ObservationLimit,
)
from daecore.daemon.maintenance.events import measure_update_phases, measure_update_step
from daecore.operations.rollback_snapshot import RollbackSnapshotFamily
from daecore.relay_support.environment import capture_handoffs, child_environment

PROTOCOL_VERSION = 1
OPERATION = "daecore.internal.runtime.update"
JOURNAL_KIND = "runtime-update-v1"
_FAMILY = RollbackSnapshotFamily("runtime-update", OPERATION, RuntimeError)
_COMPLETED_RESULTS_KEPT = 5
_REQUEST_KEYS = frozenset(
    {
        "schema",
        "id",
        "home",
        "home_id",
        "candidate",
        "candidate_sha256",
        "candidate_fingerprint",
        "candidate_version",
        "old_runtime",
        "predecessor_exe",
        "requested_mode",
        "requested_source",
        "explicit_accelerator",
        "skip_models",
        "restart_daemon",
        "new_update_state",
        "cwd",
    }
)


def _encode(value) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def _sha(value) -> str:
    return hashlib.sha256(_encode(value)).hexdigest()


def _write(path: Path, value) -> None:
    if path.name == "state.json":
        value = {**value, "state_sha256": _sha(value)}
    if not atomic_write_bytes(path, _encode(value)):
        raise RuntimeError(f"update evidence could not be published: {path.name}")


def active_path() -> Path:
    return paths.home() / "runtime-update.json"


def executor_lock_path() -> Path:
    return paths.home() / "runtime-update.lock"


def _directory(journal_id: str) -> Path:
    if len(journal_id) != 32 or any(c not in "0123456789abcdef" for c in journal_id):
        raise RuntimeError("update journal identity is invalid")
    return paths.home() / "recovery" / "updates" / journal_id


def _validate_request(request, *, executing: bool = False) -> None:
    """The same contract gates publication and every subsequent consumption."""
    from daecore.daemon import update_state
    from daecore.daemon.identity import installed_payload_sha256, runtime_fingerprint_for_install
    from daecore.daemon.switching import _same_public_version
    from daecore.relay_support.protocol import is_lower_hex
    from daecore.security.key_material import home_identity

    if (
        not isinstance(request, dict)
        or set(request) != _REQUEST_KEYS
        or type(request["schema"]) is not int
        or request["schema"] != PROTOCOL_VERSION
    ):
        raise RuntimeError("update request identity is invalid")
    if not is_lower_hex(request["id"], 32):
        raise RuntimeError("update journal identity is invalid")
    for name in ("home", "candidate", "old_runtime", "predecessor_exe", "cwd"):
        value = request[name]
        if value is None and name in {"old_runtime", "predecessor_exe"}:
            continue
        if not isinstance(value, str) or not value or not Path(value).is_absolute():
            raise RuntimeError(f"update path {name} is invalid")
    if request["old_runtime"] is None and request["predecessor_exe"] is None:
        raise RuntimeError("update predecessor runtime is missing")
    if Path(request["home"]).resolve() != paths.home().resolve():
        raise RuntimeError("update request belongs to another installation")
    if request["home_id"] is not None and request["home_id"] != home_identity():
        raise RuntimeError("update request home identity changed")
    candidate = Path(request["candidate"]).resolve()
    if candidate.parent != (paths.home() / "runtime").resolve() or not candidate.name.startswith(
        "daecore-"
    ):
        raise RuntimeError("update candidate escapes the managed runtime directory")
    if executing and Path(sys.prefix).resolve() != candidate:
        raise RuntimeError("update continuation must execute in its exact candidate runtime")
    if (
        not is_lower_hex(request["candidate_sha256"], 64)
        or not is_lower_hex(request["candidate_fingerprint"], 32)
        or installed_payload_sha256(candidate) != request["candidate_sha256"]
        or runtime_fingerprint_for_install(candidate) != request["candidate_fingerprint"]
    ):
        raise RuntimeError("update candidate bytes changed; recovery remains fenced")
    for name in ("skip_models", "restart_daemon", "explicit_accelerator"):
        if type(request[name]) is not bool:
            raise RuntimeError(f"update option {name} is invalid")
    if request["requested_mode"] not in ("auto", "cpu", "cuda", "vulkan"):
        raise RuntimeError("update accelerator mode is invalid")
    if request["requested_source"] not in ("auto", "explicit"):
        raise RuntimeError("update accelerator source is invalid")
    receipt = update_state.update_state_from_payload(request["new_update_state"])
    if (
        Path(receipt.runtime_target).resolve() != candidate
        or not isinstance(request["candidate_version"], str)
        or not _same_public_version(receipt.installed_version, request["candidate_version"])
    ):
        raise RuntimeError("update provenance does not match the candidate")


def _read_request(journal_id: str | None = None, *, executing: bool = False):
    active = json.loads(active_path().read_text(encoding="utf-8"))
    if (
        not isinstance(active, dict)
        or set(active) != {"schema", "id", "request_sha256"}
        or type(active["schema"]) is not int
        or active["schema"] != PROTOCOL_VERSION
    ):
        raise RuntimeError("update handoff protocol is invalid")
    if journal_id is not None and active["id"] != journal_id:
        raise RuntimeError("maintenance names a different update request")
    directory = _directory(active["id"])
    request = json.loads((directory / "request.json").read_text(encoding="utf-8"))
    _validate_request(request, executing=executing)
    if request["id"] != active["id"] or _sha(request) != active["request_sha256"]:
        raise RuntimeError("update request identity is invalid")
    return request, directory


def _state(directory: Path) -> dict:
    value = json.loads((directory / "state.json").read_text(encoding="utf-8"))
    digest = value.pop("state_sha256", None)
    if (
        digest != _sha(value)
        or type(value.get("schema")) is not int
        or value["schema"] != PROTOCOL_VERSION
        or value.get("decision") not in {"forward", "rollback"}
    ):
        raise RuntimeError("update continuation state is invalid")
    if value.get("decided") and not value.get(
        "data_verified" if value["decision"] == "forward" else "rolled_back"
    ):
        raise RuntimeError("update decision has no completed domain verification")
    return value


def prepare_request(request, candidate: Path, *, explicit_accelerator: bool = False) -> str:
    """Publish one immutable handoff while the predecessor owns update.lock."""
    from daecore.daemon import runtime
    from daecore.daemon.identity import installed_payload_sha256, runtime_fingerprint_for_install
    from daecore.security.key_material import home_identity

    if file_probe.path_exists(active_path()):
        raise RuntimeError("an earlier update still needs recovery")
    journal_id = uuid.uuid4().hex
    directory = _directory(journal_id)
    old = runtime.current_target()
    payload = {
        "schema": PROTOCOL_VERSION,
        "id": journal_id,
        "home": str(paths.home().resolve()),
        "home_id": home_identity(),
        "candidate": str(candidate.resolve()),
        "candidate_sha256": installed_payload_sha256(candidate),
        "candidate_fingerprint": runtime_fingerprint_for_install(candidate),
        "candidate_version": request.candidate_version,
        "old_runtime": str(old.resolve()) if old is not None else None,
        "predecessor_exe": request.predecessor_exe,
        "requested_mode": request.requested_mode,
        "requested_source": request.requested_source,
        "explicit_accelerator": explicit_accelerator,
        "skip_models": request.skip_models,
        "restart_daemon": request.restart_daemon,
        "new_update_state": request.new_update_state,
        # Caller origin is provenance only. Recovery runs from the stable home
        # even if that checkout/directory no longer exists.
        "cwd": str(Path.cwd().resolve()),
    }
    _validate_request(payload)
    directory.mkdir(parents=True, exist_ok=False)
    _write(directory / "request.json", payload)
    _write(directory / "state.json", {"schema": PROTOCOL_VERSION, "decision": "forward"})
    _write(
        active_path(),
        {"schema": PROTOCOL_VERSION, "id": journal_id, "request_sha256": _sha(payload)},
    )
    return journal_id


def _child_environment() -> dict[str, str]:
    from daecore.daemon.update import update_convergence_environment

    env = child_environment(handoff=update_convergence_environment())
    for name in ("PYTHONPATH", "PYTHONHOME"):
        env.pop(name, None)
    return env


def verify_protocol(candidate: Path) -> None:
    """Reject unsupported candidates before publishing a durable request."""
    from daecore.daemon.switching import candidate_exe
    from daecore.subprocesses import no_window_kwargs

    probe = runtime_use.runtime_run(
        [candidate_exe(candidate, "python"), "-I", "-X", "utf8", "-m", __name__, "--protocol"],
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


# The stage a failure belongs to; this single-use worker reports one at a time.
_STAGE = ["Updating Daecore"]


class _ShownFailure(RuntimeError):
    """A failure the worker already showed where it happened."""


def _progress_stage(label: str) -> None:
    """Name actual work on the worker's live row; captured output keeps only
    problems and the parent's settled stages, like the finished screen."""
    from daecore import term

    _STAGE[0] = label
    with contextlib.suppress(OSError, ValueError):
        term.step("info", label, stream=sys.stdout)


def _show_failure(exc: BaseException) -> None:
    """Tell a failure once, on the stage it stopped, instead of a traceback,
    and keep an unexpected failure's traceback in the crash log."""
    from daecore import term
    from daecore.observability.crash_log import write_crash_log
    from daecore.private_files import ControlCustodyError, custody_refusal

    if isinstance(exc, ControlCustodyError):
        problem, remedy = custody_refusal(exc)
        with contextlib.suppress(OSError, ValueError):
            term.step("fail", _STAGE[0], detail=problem, path=exc.path,
                      fix=f"{remedy}, then run daecore update", stream=sys.stdout)
    elif (fault := lock_fault(exc)) is not None:
        # The operator's to repair, not a crash: its fix, and no crash log.
        with contextlib.suppress(OSError, ValueError):
            term.step("fail", _STAGE[0], detail=fault.problem, fix=fault.action, stream=sys.stdout)
    elif not isinstance(exc, _ShownFailure):
        with contextlib.suppress(OSError, ValueError):
            term.step("fail", _STAGE[0], detail=term.reason(exc), stream=sys.stdout)
        # A failure re-told from an interrupted run has no traceback to keep.
        if exc.__traceback__ is not None:
            write_crash_log(exc, ["update"])


def _refuse_unstarted(directory: Path, request: dict, summary: str, exc: BaseException, *,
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
    result = {"id": request["id"], "request_sha256": _sha(request), "status": "failed",
              "detail": f"{summary}: {reason}", "daemon_restarted": False,
              "completed_order": _next_completed_order(paths.home(), directory)}
    if repair is not None and fault is None:
        result["repair"] = repair
    _write(directory / "result.json", result)
    with contextlib.suppress(OSError):
        from daecore.daemon.runtime import record_runtime_outcome

        if request['candidate'] != request['old_runtime']:
            record_runtime_outcome(Path(request['candidate']), verified=False)
    active_path().unlink()


def dispatch(*, update_lock, journal_id: str | None = None, restart_service: bool = True):
    """Run the selected candidate once; custody and execution use real locks."""
    from daecore import term
    from daecore.daemon.switching import ActivationOutcome, candidate_exe, update_lock_path
    from daecore.lifecycle_gate import process_start_identity
    from daecore.operations.runtime import yield_operation_admission
    from daecore.subprocesses import console_handoff_kwargs

    if not update_lock.is_held or update_lock.path.resolve() != update_lock_path().resolve():
        raise RuntimeError("update continuation requires the actual held update lock")
    request, directory = _read_request(journal_id)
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
                __name__,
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
        _write(
            directory / "child-exit.json",
            {
                "id": request["id"],
                "request_sha256": _sha(request),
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
    if result.get("id") != request["id"] or result.get("request_sha256") != _sha(request):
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
    from daecore.daemon.switching import update_lock_path
    from daecore.held_lock import acquire_held_lock

    if not file_probe.path_exists(active_path()):
        return None
    owns_lock = update_lock is None
    lock = update_lock or acquire_held_lock(update_lock_path())
    if lock is None:
        raise RuntimeError("update recovery is still owned by another updater")
    try:
        return dispatch(update_lock=lock, restart_service=restart_service)
    finally:
        if owns_lock:
            lock.release()


def _select_profile(request):
    from daecore.daemon.switching import candidate_exe
    from daecore.inference import profile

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


def _capture_predecessor(directory, state, fence) -> None:
    """Capture small predecessor metadata before fallible snapshot preparation."""
    from daecore.daemon import update_state
    from daecore.inference import profile

    if "previous_profile" in state:
        return
    previous = profile.load_state_strict()
    receipt = update_state.read_update_state()
    pending = update_state.read_pending_update_state()
    state.update(
        previous_profile=previous.payload() if previous else None,
        previous_update=update_state.update_state_payload(receipt) if receipt else None,
        previous_pending=update_state.update_state_payload(pending) if pending else None,
        daemon_was_running=fence.daemon_was_running,
    )
    _write(directory / "state.json", state)


def _capture_preimage(config, request, directory, state, fence, *, next_phase) -> None:
    from daecore.backup import core
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
    from daecore.security.key_material import resolve_master
    from daecore.testing.crashpoints import crashpoint

    if state.get("preimage_sha256"):
        _progress_stage("Verifying the saved recovery copy")
        if _FAMILY.snapshot_sha256(directory / "preimage") != state["preimage_sha256"]:
            raise RuntimeError("update predecessor snapshot changed")
        return
    # Only the exclusive fence reaches this branch; no candidate mutation is
    # permitted before both the verified checkpoint and sealed preimage exist.
    _capture_predecessor(directory, state, fence)
    _progress_stage("Backing up memories and settings")
    crashpoint("update-before-checkpoint")
    key = resolve_master(config=config).key
    with measure_update_step('checkpoint', update_id=request['id']):
        checkpoint = CanonicalCheckpointEngine(
            paths.home(), key,
            on_manifest_sealed=lambda: next_phase('manifest_to_cutover'),
        ).ensure_pre_mutation()
    if checkpoint is None:
        raise RuntimeError("update did not produce a canonical checkpoint")
    _progress_stage("Saving the previous index for recovery")
    staging = directory / ".preimage-stage"
    if file_probe.path_exists(staging):
        shutil.rmtree(staging)
    staging.mkdir()
    with measure_update_step('preimage', update_id=request['id']):
        core.snapshot_restore_targets(
            config, staging, journal_id=request["id"], family=_FAMILY,
            measure_index=lambda: measure_update_step('preimage_index', update_id=request['id']),
        )
    if file_probe.path_exists(directory / "preimage"):
        shutil.rmtree(directory / "preimage")
    from daecore.storage.index.snapshots import protect_snapshot_move

    index_items = _FAMILY.load_manifest_header(staging, journal_id=request['id'])['index']
    with protect_snapshot_move(staging, directory / "preimage", items=index_items):
        staging.rename(directory / "preimage")
    with measure_update_step('preimage_digest', update_id=request['id']):
        preimage_sha256 = _FAMILY.snapshot_sha256(directory / "preimage")
    state.update(
        preimage_sha256=preimage_sha256,
        checkpoint={**asdict(checkpoint), "path": str(checkpoint.path)},
    )
    _write(directory / "state.json", state)
    crashpoint("update-checkpoint-sealed")


def _converge_data(config, fence) -> dict:
    from daecore import term
    from daecore.memory.index_projection import converge_projection
    from daecore.memory.store import MemoryStore, StoreNotProvisionedError
    from daecore.reconcile import plan_current, stored_fingerprints_for
    from daecore.retrieval.embedders import make_embedder
    from daecore.retrieval.rebuild import rebuild_in_maintenance
    from daecore.storage.index.generations import index_exists
    from daecore.storage.index.pointer import read_pointer

    update_id = fence.manifest.operation_journal_id
    # A readable pre-generation index can carry current model stamps but still
    # needs governed publication. Malformed activated pointers raise; they are
    # never interpreted as an unactivated base file.
    if index_exists(config.index_path) and read_pointer(config.index_path) is None:
        _progress_stage("Rebuilding the search index")
        with measure_update_step('index_rebuild', update_id=update_id):
            rebuild_in_maintenance(config, before_publish=fence.before_index_publication)
    seen = set()
    while rules := plan_current(config):
        signature = _sha(stored_fingerprints_for(config))
        if signature in seen:
            raise RuntimeError("normal update data migration made no progress")
        seen.add(signature)
        command = tuple(rules[0].command)
        if command == ("refresh", "--all"):
            _progress_stage("Rebuilding the search index")
            with measure_update_step('index_rebuild', update_id=update_id):
                rebuild_in_maintenance(config, before_publish=fence.before_index_publication)
        else:
            raise RuntimeError(f"update has no owned implementation for migration {command}")
    try:
        # A corpus-only installation never gains a phantom memory authority.
        store = MemoryStore(config, create=False)
    except StoreNotProvisionedError:
        store = None
    try:
        if (
            not index_exists(config.index_path)
            and store is not None
            and store.list_records(include_inactive=True)
        ):
            _progress_stage("Building the memory search index")
            with measure_update_step('index_rebuild', update_id=update_id):
                rebuild_in_maintenance(config, before_publish=fence.before_index_publication)
        embedder = None

        def embed(texts):
            nonlocal embedder
            if embedder is None:
                embedder = make_embedder(model_id=config.embedder_model)
            return embedder.embed(texts)

        _progress_stage("Updating searchable memories")
        with (term.task("Updating searchable memories", stream=sys.stdout) as progress,
              measure_update_step('projection', update_id=update_id)):
            result = converge_projection(
                config, store, fence=fence, embed_fn=embed,
                on_progress=lambda done: progress.set_note(f"{term.count(done, 'change')} applied"),
            )
        _progress_stage("Verifying the rebuilt data")
        if plan_current(config):
            raise RuntimeError("data drift remains after projection convergence")
        return result
    finally:
        if store is not None:
            store.close()


def _converge(config, request, directory, state, fence, *, next_phase) -> None:
    from daecore.daemon import runtime, update_state
    from daecore.daemon.maintenance.records import MaintenancePhase
    from daecore.inference import profile
    from daecore.inference.accelerator import runtime_install_plan
    from daecore.inference.model_preparation import PREPARE_READY, lease_prepared_models
    from daecore.inference.model_progress import prepare_or_refuse
    from daecore.testing.crashpoints import crashpoint

    _capture_preimage(config, request, directory, state, fence, next_phase=next_phase)
    if fence.manifest.phase is MaintenancePhase.FENCED:
        fence.mark_cutover()
    next_phase('cutover_to_reopen')
    if "new_profile" not in state:
        _progress_stage("Verifying hardware and preparing acceleration support")
        with measure_update_step('profile', update_id=request['id']):
            selected, mode, source, reason = _select_profile(request)
        record = profile.build_activation_record(
            requested_mode=mode,
            requested_source=source,
            profile=selected,
            runtime_target=request["candidate"],
            onnx_runtime_version=runtime_install_plan(selected.mode).runtime_version,
            selection_reason=reason,
            verification_detail=(
                "runtime and data verified; model preparation explicitly skipped"
                if request["skip_models"]
                else "verified by the candidate-owned normal update"
            ),
        )
        # Taken before this update replaces the record: a profile awaiting
        # repair must test its models again, never reuse an earlier check.
        state["models_proven"] = profile.activation_proven()
        state["new_profile"] = record.payload()
        _write(directory / "state.json", state)
    record = profile.record_from_payload(state["new_profile"])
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
    from daecore import term
    from daecore.inference.accelerator import model_runtime_notice
    from daecore.inference.hardware import detect_gpu_hardware

    with measure_update_step('hardware', update_id=request['id']):
        _detected, gpu_detail = detect_gpu_hardware()
    term.step("info", "Model execution", detail=model_runtime_notice(selected.mode, gpu_detail=gpu_detail), stream=sys.stdout)
    if not request["skip_models"]:
        fingerprint = _model_fingerprint(config, record, gpu_detail)
        with measure_update_step('models', update_id=request['id']):
            # The last passing check already proved these exact models, code,
            # runtime, profile and GPU; this version only takes over the lease.
            reused = (
                state.get("models_proven") is True
                and fingerprint is not None
                and fingerprint == _verified_model_fingerprint(paths.home())
                and lease_prepared_models(config)
            )
            if not reused:
                from daecore.artifact_cleanup import prepare_model_capacity
                from daecore.inference.model.cache import collect_model_cache

                _progress_stage("Preparing and verifying the models")
                prepared = prepare_or_refuse(
                    config, rerun="daecore update", stream=sys.stdout,
                    collect=lambda: collect_model_cache(runtime_targets=runtime.lease_runtime_targets),
                    capacity=lambda: prepare_model_capacity(config),
                )
        if reused:
            term.step("skip", "Model check", detail="models unchanged since the last verified update", stream=sys.stdout)
        else:
            if prepared is None:
                raise _ShownFailure("not enough disk space for model preparation")
            if not prepared.servable:
                # Each failing model already showed its own row and cause.
                raise _ShownFailure(
                    "required model preparation failed: "
                    + "; ".join(r.detail for r in prepared.roles if r.state != "ready")
                )
            state["model_preparation"] = [asdict(role) for role in prepared.roles]
        # Only this attempt's check, when every model passed it, is evidence a
        # later update may reuse.
        state["model_fingerprint"] = fingerprint if reused or prepared.state == PREPARE_READY else None
        state["models_reused"] = reused
        _write(directory / "state.json", state)
    with measure_update_step('data', update_id=request['id']):
        state["projection"] = _converge_data(config, fence)
    crashpoint("update-projection-converged")
    _progress_stage("Activating the new version")
    with measure_update_step('activation', update_id=request['id']):
        runtime.publish_relay(Path(request["candidate"]))
        if runtime.current_target() != Path(request["candidate"]):
            runtime.flip_to(Path(request["candidate"]))
    crashpoint("update-runtime-selected")
    profile.restore_record(record)
    update_state.write_update_state(update_state.update_state_from_payload(request["new_update_state"]))
    update_state.clear_pending_update_state()
    _progress_stage("Verifying the new version, models and stored data")
    with measure_update_step('verification', update_id=request['id']):
        _verify_candidate(config, request, state, plan_read_back=True)
    state["data_verified"] = True
    _write(directory / "state.json", state)
    crashpoint("update-data-verified")


# Distributions the inference code imports to load and run models: the ONNX
# runtimes and NVIDIA libraries, the embedding and tokenizer libraries, and
# what they read models and devices through.
_MODEL_PACKAGES = ('onnxruntime', 'nvidia', 'pynvml', 'fastembed', 'tokenizers', 'numpy',
                   'huggingface-hub', 'transformers', 'torch', 'psutil')


def _model_packages() -> list[tuple[str, str]]:
    """The installed model-loading distributions and every distribution
    they require, each with its version. Their code runs whenever a model
    loads; optional extras do not count."""
    import importlib.metadata

    def normalized(name) -> str:
        return re.sub(r"[-_.]+", "-", str(name or "")).lower()

    installed = {}
    for dist in importlib.metadata.distributions():
        try:
            # The first on the path is the one imports load.
            installed.setdefault(normalized(dist.metadata["Name"]), dist)
        except Exception:  # noqa: BLE001 - a package without metadata loads no model
            continue
    pending = [name for name in installed if name.startswith(_MODEL_PACKAGES)]
    seen = set()
    while pending:
        name = pending.pop()
        if name in seen or name not in installed:
            continue
        seen.add(name)
        try:
            requirements = installed[name].requires or ()
        except Exception:  # noqa: BLE001 - unreadable requirements add nothing
            requirements = ()
        for requirement in requirements:
            if "extra" not in requirement.partition(";")[2]:
                pending.append(normalized(re.match(r"[A-Za-z0-9._-]*", requirement).group()))
    return sorted((name, installed[name].version) for name in seen)


def _model_code_sources() -> dict[str, bytes]:
    """The code a model check runs, by path: the preparation and every Daecore
    module it imports, directly or through another, with their packages.
    Operation admission governs publication of the installed choice, not model
    execution; its control-plane dependencies do not invalidate model proof.
    The choice and its reader remain part of the fingerprint."""
    import ast

    import daecore

    root = Path(daecore.__file__).parent.parent

    def module_file(parts):
        base = root.joinpath(*parts)
        return next((path for path in (base.with_suffix(".py"), base / "__init__.py") if file_probe.path_is_file(path)), None)

    # A runtime without this source names nothing, and no check is reused.
    pending = list(filter(None, [module_file(("daecore", "inference", "model_preparation"))]))
    seen = {}
    while pending:
        path = pending.pop()
        if path in seen:
            continue
        seen[path] = source = path.read_bytes()
        package = path.relative_to(root).parent.parts
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                names = [tuple(alias.name.split(".")) for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                stem = (*(package[:len(package) - node.level + 1] if node.level else ()),
                        *(node.module.split(".") if node.module else ()))
                names = [stem, *((*stem, alias.name) for alias in node.names)]
            else:
                continue
            for parts in names:
                if parts[:1] != ("daecore",):
                    continue
                if parts[:2] == ('daecore', 'operations'):
                    continue
                # Importing a module also runs every package above it.
                pending.extend(filter(None, map(module_file, (parts[:end] for end in range(1, len(parts) + 1)))))
    return {path.relative_to(root).as_posix(): source for path, source in seen.items()}


def _model_code() -> str | None:
    """Digest of the code :func:`_model_code_sources` names, or ``None``
    when this runtime has none to read."""
    sources = _model_code_sources()
    if not sources:
        return None
    code = hashlib.sha256()
    for name, source in sorted(sources.items()):
        code.update(name.encode("utf-8") + b"\0")
        code.update(hashlib.sha256(source).digest())
    return code.hexdigest()


def _model_fingerprint(config, record, gpu_detail) -> str | None:
    """Everything a passing model check proves: the configured models, the
    code the check runs, the packages and interpreter it runs on, the
    execution profile and the GPU. ``None`` when the preparation source is
    absent, so nothing can show that the code is unchanged."""
    from daecore.classifier_installation import requested_for_preparation

    model_code = _model_code()
    if model_code is None:
        return None
    # Each update builds a fresh environment, so unrelated packages can move
    # between builds; only a change to one whose code runs as models load
    # tests again.
    return _sha({
        "models": [str(config.embedder_model), str(config.reranker_model)],
        "classifier_requested": requested_for_preparation(),
        "model_code": model_code,
        "packages": _model_packages(),
        "python": sys.version,
        "profile": [record.active_profile, record.active_runtime["distribution"], record.roles,
                    record.embedding_compatibility, record.acceleration_unfinished is None],
        "gpu": gpu_detail,
    })


def _verify_candidate(
    config, request, state, *, check_data: bool = True, plan_read_back: bool = False,
) -> None:
    from daecore.daemon import runtime, update_state
    from daecore.daemon.switching import profile_payload_matches
    from daecore.inference import profile
    from daecore.reconcile import plan_current

    if runtime.current_target() != Path(request["candidate"]):
        raise RuntimeError("selected runtime does not match the update candidate")
    record = profile.load_state_strict()
    expected = profile.record_from_payload(state["new_profile"])
    if (
        record is None
        or not profile_payload_matches(record.payload(), expected.payload())
        or record.pending is not None
    ):
        raise RuntimeError("selected profile does not match the update candidate")
    receipt = update_state.read_update_state()
    if receipt is None or not update_state.same_update_provenance(
        receipt, update_state.update_state_from_payload(request["new_update_state"])
    ):
        raise RuntimeError("selected runtime provenance is not the candidate receipt")
    if check_data:
        from daecore.config import resolve_daemon_authority
        from daecore.daemon.maintenance.manifest import read_maintenance_manifest

        _, authority = resolve_daemon_authority('exact')
        current_sha256 = authority.content_sha256 if authority.path is not None else None
        manifest = read_maintenance_manifest()
        if (manifest is None or manifest.operation_journal_id != request['id']
                or manifest.frozen_identity is None):
            raise RuntimeError('candidate verification requires its frozen maintenance identity')
        if current_sha256 != manifest.frozen_identity.config_sha256:
            raise RuntimeError('configuration changed during update; candidate cannot be certified')
        # Data convergence ends by reading the plan back. In that same process
        # and fence, activation changes no stored data and the candidate's
        # pending profile is the one activated, so the plan cannot differ.
        if not plan_read_back and plan_current(config):
            raise RuntimeError("selected candidate still owes a data migration")


def _rollback(config, request, directory, state, fence) -> None:
    _progress_stage("Restoring the previous version and data")
    from daecore.backup import core
    from daecore.daemon import runtime, update_state
    from daecore.daemon.maintenance.records import MaintenancePhase
    from daecore.inference import profile
    from daecore.testing.crashpoints import crashpoint

    if not state.get("preimage_sha256"):
        # No candidate mutation is admitted before the preimage is sealed.
        # Prove that premise against the fence's frozen identity, including
        # after a process death before predecessor metadata was persisted.
        from daecore.daemon.maintenance.verification import (
            installation_identity_sha256,
            operation_evidence_sha256,
            verify_reopen_state,
        )

        verify_reopen_state(
            config,
            expected_identity_sha256=installation_identity_sha256(fence.manifest.frozen_identity),
            operation_verification_sha256=operation_evidence_sha256({"update": request["id"]}),
            entry_identity=fence.manifest.frozen_identity,
        )
        _capture_predecessor(directory, state, fence)
        _verify_predecessor(request, state)
        if fence.manifest.phase is not MaintenancePhase.ROLLBACK:
            fence.begin_rollback(reason="update preparation failed before candidate mutation")
        state["rolled_back"] = True
        _write(directory / "state.json", state)
        return
    if _FAMILY.snapshot_sha256(directory / "preimage") != state["preimage_sha256"]:
        raise RuntimeError("update predecessor snapshot failed its byte verification")
    if fence.manifest.phase is not MaintenancePhase.ROLLBACK:
        fence.begin_rollback(reason="normal update did not complete before reopening")
    core.restore_rollback(config, directory / "preimage", journal_id=request["id"], family=_FAMILY)
    crashpoint("update-predecessor-data-restored")
    old = Path(request["old_runtime"]) if request["old_runtime"] else None
    runtime.restore_current_target(old)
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
    predecessor = old or (
        Path(request["predecessor_exe"]).parent.parent if request["predecessor_exe"] else None
    )
    if predecessor is not None:
        runtime.publish_relay(predecessor)
    _verify_predecessor(request, state)
    state["rolled_back"] = True
    _write(directory / "state.json", state)


def _verify_predecessor(request, state) -> None:
    from daecore.daemon import runtime, update_state
    from daecore.daemon.switching import profile_payload_matches
    from daecore.inference import profile

    expected_runtime = Path(request["old_runtime"]) if request["old_runtime"] else None
    if runtime.current_target() != expected_runtime:
        raise RuntimeError("predecessor runtime did not read back after restoration")
    observed = profile.load_state_strict()
    expected = state["previous_profile"]
    if (observed is None) != (expected is None) or (
        observed is not None and not profile_payload_matches(observed.payload(), expected)
    ):
        raise RuntimeError("predecessor profile did not read back after restoration")
    for read, name in (
        (update_state.read_update_state, "previous_update"),
        (update_state.read_pending_update_state, "previous_pending"),
    ):
        actual = read()
        expected_receipt = state[name]
        if (actual is None) != (expected_receipt is None) or (
            actual is not None
            and not update_state.same_update_provenance(
                actual, update_state.update_state_from_payload(expected_receipt)
            )
        ):
            raise RuntimeError("predecessor provenance did not read back after restoration")


def _finalize(directory: Path, state: dict) -> None:
    # The domain decision is durable before the fence reopens. Cleanup belongs
    # after reopening and is never a reason to restore a historical checkpoint.
    state["decided"] = True
    _write(directory / "state.json", state)


def _cleanup_committed(request, directory, state):
    from daecore._exclusive_lock import LockHeldError
    from daecore.daemon.switching import _emit_flip_event, _emit_rollback_event, gc_runtimes
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect, Initiator
    from daecore.operations.runtime import operation_scope
    from daecore.work import WorkError

    if not state.get("decided"):
        raise RuntimeError("update cleanup requires a durable domain decision")
    with operation_scope("daecore.internal.runtime.update.cleanup", initiator=Initiator.INTERNAL):
        require_operation_authority(Authority.RECOVERY_ARTIFACT, Effect.DESTROY)
        candidate = Path(request["candidate"])
        old = Path(request["old_runtime"]) if request["old_runtime"] else None
        notes = []
        try:
            from daecore.daemon.runtime import record_runtime_outcome

            record_runtime_outcome(candidate, verified=state['decision'] == 'forward' or candidate == old)
        except OSError as exc:
            notes.append(f'runtime outcome could not be published: {exc}')
        try:
            cleanup = _release_preimages(paths.home(), directory)
            notes.extend(f'{result.path}: {result.reason}' for result in cleanup
                         if result.status not in {'removed', 'absent'})
        except (OSError, WorkError, LockHeldError) as exc:
            notes.append(f'predecessor cleanup refused: {exc}')
        try:
            notes.extend(gc_runtimes(candidate.parent, keep=set()))
        except (OSError, RuntimeError) as exc:
            notes.append(f'runtime cleanup refused: {exc}')
        if state["decision"] == "forward" and not state.get("completion_reported"):
            _emit_flip_event(
                target_version=request["candidate_version"], target_dir=candidate, prior_dir=old
            )
        elif state["decision"] == "rollback" and not state.get("completion_reported"):
            _emit_rollback_event(target_dir=old, prior_dir=candidate)
        state["completion_reported"] = True
        state["cleanup_notes"] = list(notes)
        _write(directory / "state.json", state)


def _update_directory_identity(home, directory):
    """Bind removal to this home's physical update record directory."""
    from daecore.work import WorkError

    root = Path(home).resolve() / 'recovery' / 'updates'
    directory = Path(directory).absolute()
    if (not re.fullmatch('[0-9a-f]{32}', directory.name)
            or directory.parent.resolve() != root):
        raise WorkError('update cleanup target is outside its owning directory')
    identities = []
    for path in (root.parent, root, directory):
        info = path.lstat()
        if not stat.S_ISDIR(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
            raise WorkError('update cleanup directory was replaced or linked')
        identities.append((info.st_dev, info.st_ino))
    return tuple(identities)


def _release_preimages(home, directory, *, deadline=None):
    from daecore._exclusive_lock import LockHeldError
    from daecore.work import WorkArea, WorkError, WorkResult

    identity = _update_directory_identity(home, directory)
    deadline = time.monotonic() + 2.0 if deadline is None else deadline
    results = []
    for name in ('preimage', '.preimage-stage'):
        path = directory / name
        try:
            info = path.lstat()
            if not stat.S_ISDIR(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
                raise WorkError('update predecessor cleanup target was replaced or linked')
            if time.monotonic() >= deadline:
                results.append(WorkResult(path, 'deferred', 'update cleanup budget exhausted'))
                continue
            area = WorkArea.for_publication(home, path)
            with area.allocate('update-preimage', reason='verified reopening released the predecessor copy',
                               cleanup_on_exit=False, timeout=0) as work:
                current = path.lstat()
                if (_update_directory_identity(home, directory) != identity
                        or (current.st_dev, current.st_ino) != (info.st_dev, info.st_ino)):
                    raise WorkError('update predecessor changed before removal')
                path.rename(work.payload)
            results.append(area.collect_released(work.path, seconds=deadline - time.monotonic()))
        except FileNotFoundError:
            continue
        except LockHeldError as exc:
            results.append(WorkResult(path, 'deferred', str(exc)))
        except (OSError, WorkError) as exc:
            results.append(WorkResult(path, 'failed', str(exc)))
    return results


class _UnownedUpdateReceipt(RuntimeError):
    """A receipt contains files that this collector has no authority to remove."""


def _completed_result(home, directory, observations, *, checkpoint_only=False, read_metadata=None):
    """Validate one terminal receipt for retention and measured update reads."""
    from daecore.work import WorkResult

    try:
        identity = _update_result_identity(home, directory, checkpoint_only=checkpoint_only)
        records = {}
        record_names = ['request.json', 'state.json', 'result.json']
        if identity[-1] is not None:
            record_names.append('child-exit.json')
        for name in record_names:
            path = directory / name
            records[name] = json.loads(path.read_bytes() if read_metadata is None else read_metadata(path))
        request, result = records['request.json'], records['result.json']
        state = records['state.json']
        digest = state.pop('state_sha256', None)
        if (set(request) != _REQUEST_KEYS or type(request['schema']) is not int or request['schema'] != PROTOCOL_VERSION
            or request['id'] != directory.name or request['home'] != str(home.resolve())
            or result.get('id') != directory.name or result.get('request_sha256') != _sha(request)
            or type(state.get('schema')) is not int or state['schema'] != PROTOCOL_VERSION or digest != _sha(state)):
            raise RuntimeError('update receipt does not match its request and state')
        forward = result.get('status') == 'committed' and state.get('data_verified') is True and state.get('decision') == 'forward'
        restored = (result.get('status') == 'failed-restored'
                    and state.get('rolled_back') is True and state.get('decision') == 'rollback')
        unstarted = (result.get('status') == 'failed'
                     and result.get('daemon_restarted') is False
                     and state == {'schema': PROTOCOL_VERSION, 'decision': 'forward'})
        if not unstarted and (state.get('decided') is not True or not (forward or restored)):
            observations.append(WorkResult(directory, 'retained', 'failed or unfinished update evidence remains available'))
            return None
        durations = result.get('phase_durations_ms', {})
        if (set(result) - {'id', 'request_sha256', 'status', 'detail', 'daemon_restarted', 'completed_order',
                           'phase_durations_ms', 'model_fingerprint', 'repair'}
                or not isinstance(result.get('detail'), str) or type(result.get('daemon_restarted')) is not bool
                or 'repair' in result and not isinstance(result['repair'], str)
                or not isinstance(durations, dict)
                or any(not isinstance(phase, str) or type(ms) not in (int, float) for phase, ms in durations.items())
                or not re.fullmatch('[0-9a-f]{64}', str(result.get('model_fingerprint', '0' * 64)))):
            raise RuntimeError('update result has an invalid terminal format')
        child_exit = records.get('child-exit.json')
        if 'child-exit.json' in records:
            if (not isinstance(child_exit, dict) or set(child_exit) != {'id', 'request_sha256', 'returncode'}
                    or child_exit['id'] != directory.name or child_exit['request_sha256'] != _sha(request)
                    or type(child_exit['returncode']) is not int):
                raise RuntimeError('update child exit does not match its request')
            if child_exit['returncode'] != 0 and forward and not checkpoint_only:
                observations.append(WorkResult(directory, 'retained', 'the update process did not exit successfully'))
                return None
        notes = state.get('cleanup_notes', [])
        if not isinstance(notes, list) or any(not isinstance(note, str) for note in notes):
            raise RuntimeError('update cleanup notes are invalid')
        if checkpoint_only:
            # A verified reopening releases recovery snapshots. Receipt
            # ordering and extra diagnostic files affect receipt deletion,
            # not whether this completed update still needs a checkpoint.
            if _update_result_identity(home, directory, checkpoint_only=True) != identity:
                raise RuntimeError('update receipt changed during inspection')
            return 0, directory, identity, result, request
        # Missing ordering protects a receipt; file timestamps are not proof
        # of completion order and never provide an old-format adapter.
        order = result.get('completed_order')
        if order is None:
            observations.append(WorkResult(directory, 'retained', 'completion order could not be established'))
        elif type(order) is not int or not 0 <= order < 2**63 - 1:
            raise RuntimeError('update completion order is invalid')
        if _update_result_identity(home, directory) != identity:
            raise RuntimeError('update receipt changed during inspection')
        return order, directory, identity, result, request
    except _UnownedUpdateReceipt as exc:
        observations.append(WorkResult(directory, 'retained', str(exc)))
    except FileNotFoundError:
        observations.append(WorkResult(directory, 'retained', 'update has no complete terminal receipt'))
    except (OSError, ValueError, TypeError, AttributeError, RuntimeError) as exc:
        observations.append(WorkResult(directory, 'failed', str(exc)))


@dataclass(frozen=True, slots=True)
class UpdateArtifactCensus:
    artifacts: tuple[ArtifactObservation, ...]
    runtime_roles: tuple[tuple[str, str], ...]


def observe_update_artifacts(home: Path, budget: ObservationBudget) -> UpdateArtifactCensus:
    """Read current receipt metadata without executing recovery or hashing code."""
    artifacts = []
    roles: dict[str, set[str]] = {}
    for directory in budget.children(home / 'recovery' / 'updates'):
        if directory.name.startswith('.'):
            continue
        try:
            budget.check()
            notes = []
            # This owner checks bounded records, request/state/result bindings,
            # and physical identities. Its result proves recorded completion,
            # not that today's data still equals the old publication.
            budget.require_directory(directory)
            completed = _completed_result(home, directory, notes, checkpoint_only=True,
                                          read_metadata=lambda path: budget.read_bytes(path, max_bytes=131072))
            if completed is None:
                detail = '; '.join(item.reason for item in notes) or 'No verified terminal outcome is recorded.'
                artifacts.append(ArtifactObservation(
                    path=str(directory.absolute()), owner='updates', purpose='Update recovery and diagnostic evidence',
                    role='unfinished_update', identity=directory.name,
                    compatibility_reason='The update owner could not establish current terminal evidence.',
                    retention_reason=detail[:4096], cleanup='protected', blockers=(detail[:4096],),
                    next_action='Preserve until the update owner proves a terminal outcome.',
                ))
                continue
            request = budget.read_json(directory / 'request.json', max_bytes=131072)
            result = completed[3]
            if (_sha(request) != result['request_sha256']
                    or _update_result_identity(home, directory, checkpoint_only=True) != completed[2]):
                raise RuntimeError('update receipt changed during observation')
            status = result['status']
            for key, role in (('candidate', 'failed_candidate' if status != 'committed' else 'retained_runtime'),
                              ('old_runtime', 'predecessor_runtime')):
                value = request.get(key)
                if isinstance(value, str) and Path(value).is_absolute() and Path(value).parent == home / 'runtime':
                    roles.setdefault(value, set()).add(role)
            artifacts.append(ArtifactObservation(
                path=str(directory.absolute()), owner='updates', purpose='Update recovery and diagnostic evidence',
                role={'committed': 'completed_update', 'failed-restored': 'restored_update',
                      'failed': 'failed_update'}[status], identity=directory.name,
                version=str(PROTOCOL_VERSION), compatibility='supported',
                compatibility_reason='Current update receipt protocol; not a historical data restore point.',
                verification=ArtifactVerification.metadata('Bound request, state, result and process-exit records.'),
                retention_reason=f'Recorded outcome: {status}. Receipt retention is distinct from heavy snapshot release.',
                cleanup='retained', next_action='The update owner rechecks process use and snapshot release before cleanup.',
            ))
        except ObservationLimit:
            break
        except (OSError, ValueError, TypeError, RuntimeError) as exc:
            budget.note(f'{directory}: {exc}')
    return UpdateArtifactCensus(tuple(artifacts), tuple(
        (path, next(iter(values)) if len(values) == 1 else 'retained_runtime')
        for path, values in sorted(roles.items())
    ))


def _completed_results(home, *, checkpoint_only=False):
    """Inspect only this protocol's bounded, verified terminal receipts."""
    from daecore.work import WorkResult

    root = home / 'recovery' / 'updates'
    completed, observations = [], []
    try:
        for parent in (root.parent, root):
            info = parent.lstat()
            if not stat.S_ISDIR(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
                raise RuntimeError('update result storage was replaced or linked')
        children = os.scandir(root)
    except FileNotFoundError:
        return completed, observations
    except (OSError, RuntimeError) as exc:
        return completed, [WorkResult(root, 'failed', str(exc))]
    deadline = time.monotonic() + 2.0
    count = 0
    with children:
        while True:
            try:
                child = next(children)
            except StopIteration:
                break
            except OSError as exc:
                observations.append(WorkResult(root, 'failed', str(exc)))
                break
            if count >= 4096 or time.monotonic() >= deadline:
                observations.append(WorkResult(root, 'deferred', 'update receipt inspection remains incomplete'))
                break
            if not re.fullmatch('[0-9a-f]{32}', child.name):
                continue
            count += 1
            directory = root / child.name
            item = _completed_result(home, directory, observations, checkpoint_only=checkpoint_only)
            if item is not None:
                completed.append(item)
    return sorted(completed, key=lambda item: (item[0] if item[0] is not None else -1, item[1]), reverse=True), observations


def _last_committed_result(home):
    """The newest successful update's verified receipt. A small record names
    it, so ordinary updates never scan every historical update directory. The
    receipt counts only while its completion order is still the newest one
    recorded, so a record a later success could not replace is never trusted."""
    root = home / 'recovery' / 'updates'

    def small_record(name):
        path = root / name
        info = path.lstat()
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                or getattr(info, 'st_file_attributes', 0) & 0x400 or info.st_size > 64):
            raise ValueError(f'{name} was replaced or linked')
        return json.loads(path.read_bytes())

    try:
        update_id, newest = small_record('.last-committed'), small_record('.completed-order')
    except (OSError, ValueError):
        return None
    if not isinstance(update_id, str) or not re.fullmatch('[0-9a-f]{32}', update_id):
        return None
    item = _completed_result(home, root / update_id, [])
    return item[3] if item is not None and item[0] == newest and item[3]['status'] == 'committed' else None


def _verified_model_fingerprint(home) -> str | None:
    """What the newest successful update's model check proved, when every
    model passed it. A newer check that did not pass, or an update that
    skipped its models, leaves no evidence to reuse."""
    return (_last_committed_result(home) or {}).get('model_fingerprint')


def _update_read_measurement(home):
    """The newest successful update's own phase timings, kept in its receipt,
    so normal activity can never push them out of reach. Incomplete evidence
    stays offline."""
    from daecore.daemon.maintenance.events import measured_update_retry_seconds

    result = _last_committed_result(home)
    if result is None:
        return None
    events = [{'kind': 'update.phase_duration', 'update_id': result['id'], 'phase': phase, 'duration_ms': value}
              for phase, value in result.get('phase_durations_ms', {}).items()]
    return (events, result) if measured_update_retry_seconds(events, result) is not None else None


def _update_result_identity(home, directory, *, checkpoint_only=False):
    """Snapshot the exact records authorized by a terminal receipt inspection."""
    identities = [_update_directory_identity(home, directory)]
    if not checkpoint_only:
        with os.scandir(directory) as files:
            for count, member in enumerate(files):
                if count >= 6 or member.name not in {'request.json', 'state.json', 'result.json', 'child-exit.json', 'preimage', '.preimage-stage'}:
                    raise _UnownedUpdateReceipt('update receipt contains unowned files; preserved for its owner')
    for name in ('request.json', 'state.json', 'result.json', 'child-exit.json'):
        try:
            info = (directory / name).lstat()
        except FileNotFoundError:
            if name != 'child-exit.json':
                raise
            identities.append(None)
            continue
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                or getattr(info, 'st_file_attributes', 0) & 0x400 or info.st_size > 131072):
            raise RuntimeError('update receipt file is not a bounded owned record')
        identities.append((info.st_dev, info.st_ino, info.st_mtime_ns, info.st_size))
    return tuple(identities)


def _next_completed_order(home, directory):
    """Reserve an order under the existing updater locks, allowing crash gaps.

    One small high-water record avoids scanning all past updates on every
    success. Bootstrap from older receipts only when the record is absent.
    Failure protects the new receipt from pruning and cannot revoke success.
    """
    from daecore.work import WorkError

    try:
        identity = _update_directory_identity(home, directory)
        path = directory.parent / '.completed-order'
        try:
            info = path.lstat()
        except FileNotFoundError:
            completed, observations = _completed_results(home)
            if any(item.status in {'failed', 'deferred'} for item in observations):
                return None
            previous = max((item[0] for item in completed if item[0] is not None), default=0)
        else:
            if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                    or getattr(info, 'st_file_attributes', 0) & 0x400 or info.st_size > 64):
                raise WorkError('update completion order was replaced or linked')
            previous = json.loads(path.read_bytes())
            if type(previous) is not int or not 0 <= previous < 2**63 - 1:
                raise WorkError('update completion order is invalid')
        order = max(time.time_ns(), previous) + 1
        if _update_directory_identity(home, directory) != identity:
            raise WorkError('update directory changed during completion')
        _write(path, order)
        return order
    except (OSError, ValueError, RuntimeError):
        return None


def checkpoint_retention_blockers(home: Path):
    """Keep recovery snapshots while an update's release cannot be proved."""
    from daecore.work import WorkResult

    try:
        (home / 'runtime-update.json').lstat()
    except FileNotFoundError:
        pass
    except OSError as exc:
        return (WorkResult(home, 'failed', f'update recovery ownership unreadable: {exc}'),)
    else:
        return (WorkResult(home, 'retained', 'update recovery still owns the checkpoint ring'),)
    _completed, observations = _completed_results(home, checkpoint_only=True)
    return tuple(observations)


def collect_update_artifacts(home: Path):
    """Release completed recovery copies; keep five compact terminal receipts."""
    from daecore._exclusive_lock import LockHeldError
    from daecore.daemon.switching import update_lock_path
    from daecore.held_lock import acquire_held_lock
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect
    from daecore.work import WorkArea, WorkError, WorkResult

    require_operation_authority(Authority.RECOVERY_ARTIFACT, Effect.DESTROY)
    home = Path(home).absolute()
    root = home / 'recovery' / 'updates'
    if not file_probe.path_exists(root, follow_symlinks=False):
        return ()
    with contextlib.ExitStack() as locks:
        for path in (update_lock_path(home), home / 'runtime-update.lock'):
            lock = acquire_held_lock(path, purpose='completed-update-cleanup')
            if lock is None:
                return (WorkResult(root, 'deferred', 'an updater or result reader is still active'),)
            locks.enter_context(lock)
        if file_probe.path_exists(home / 'runtime-update.json', follow_symlinks=False):
            return (WorkResult(root, 'retained', 'update recovery still references its evidence'),)
        recoveries, results = _completed_results(home, checkpoint_only=True)
        completed, receipt_notes = _completed_results(home)
        seen = {(item.path, item.status, item.reason) for item in results}
        results.extend(item for item in receipt_notes if (item.path, item.status, item.reason) not in seen)
        # Five later completed results in even a partial census suffice to
        # retire an older result. Excess inventory must not prevent progress.
        deadline = time.monotonic() + 2.0
        released = set()
        for _order, directory, identity, _result, _request in recoveries:
            if time.monotonic() >= deadline:
                results.append(WorkResult(root, 'deferred', 'update cleanup budget exhausted'))
                break
            try:
                if _update_result_identity(home, directory, checkpoint_only=True) != identity:
                    raise WorkError('update receipt changed after inspection')
                cleanup = _release_preimages(home, directory, deadline=deadline)
                results.extend(cleanup)
                if all(item.status in {'removed', 'absent'} for item in cleanup):
                    released.add(directory)
            except (OSError, WorkError, LockHeldError) as exc:
                results.append(WorkResult(directory, 'deferred', str(exc)))
        for index, (order, directory, identity, _result, _request) in enumerate(completed):
            if time.monotonic() >= deadline:
                results.append(WorkResult(root, 'deferred', 'update cleanup budget exhausted'))
                break
            try:
                if _update_result_identity(home, directory) != identity:
                    raise WorkError('update receipt changed after inspection')
                if directory not in released:
                    continue
                if order is None or index < _COMPLETED_RESULTS_KEPT:
                    continue
                area = WorkArea.for_publication(home, directory)
                with area.allocate('update-result', reason='five newer terminal update receipts are retained',
                                   reference=directory.name, cleanup_on_exit=False, timeout=0) as work:
                    if _update_result_identity(home, directory) != identity:
                        raise WorkError('update receipt directory changed before removal')
                    directory.rename(work.payload)
                results.append(area.collect_released(work.path, seconds=deadline - time.monotonic()))
            except LockHeldError as exc:
                results.append(WorkResult(directory, 'deferred', str(exc)))
            except (OSError, RuntimeError) as exc:
                results.append(WorkResult(directory, 'failed', str(exc)))
        return tuple(results)


class _UpdateRecoveryAdapter:
    @staticmethod
    def inspect(config, request):
        from daecore.operations.recovery_contracts import OperationRecoveryPlan

        payload, directory = _read_request(request.journal_id, executing=True)
        state = _state(directory)
        rollback = state["decision"] == "rollback"
        return OperationRecoveryPlan(
            request=request,
            disposition="roll_back" if rollback else "roll_forward",
            resume_phase="rollback" if rollback else "cutover",
            expected_identity_sha256=request.frozen_identity_sha256 if rollback else None,
            artifact_sha256=_sha({"request": payload, "decision": state["decision"]}),
            reason="finish the pinned normal-update transaction before service reopens",
            verification_mode="preselected" if rollback else "post_commit_reobservation",
        )

    @staticmethod
    def apply(config, plan, *, operation_context, recovery_fence):
        request, directory = _read_request(plan.request.journal_id, executing=True)
        state = _state(directory)
        recovery_fence.restart_on_reopen = False
        if state["decision"] == "rollback":
            _rollback(config, request, directory, state, recovery_fence)
        else:
            # The recovery coordinator owns reopening after this adapter returns;
            # do not label its domain-convergence interval as a complete reopen.
            with measure_update_phases('recovery_convergence', update_id=request['id']):
                _converge(config, request, directory, state, recovery_fence, next_phase=lambda _: None)
        _finalize(directory, state)

    @staticmethod
    def verify(config, plan):
        from daecore.daemon.maintenance.identity import capture_installation_identity
        from daecore.daemon.maintenance.verification import (
            installation_identity_sha256,
            operation_evidence_sha256,
        )
        from daecore.operations.recovery_contracts import OperationRecoveryVerification

        request, directory = _read_request(plan.request.journal_id, executing=True)
        state = _state(directory)
        if state["decision"] == "forward":
            _verify_candidate(config, request, state)
        elif not state.get("rolled_back"):
            raise RuntimeError("predecessor restoration is incomplete")
        else:
            _verify_predecessor(request, state)
        identity = installation_identity_sha256(capture_installation_identity(config))
        return OperationRecoveryVerification(
            identity,
            operation_evidence_sha256(
                {"update": request["id"], "decision": state["decision"], "identity": identity}
            ),
        )

    @staticmethod
    def finalize(config, plan, *, operation_context):
        _, directory = _read_request(plan.request.journal_id, executing=True)
        _finalize(directory, _state(directory))


UPDATE_RECOVERY_ADAPTER = _UpdateRecoveryAdapter()


def _execute(request, directory, *, restart_service: bool = True):
    from daecore import term
    from daecore.config import ConfigError, resolve_daemon_authority
    from daecore.daemon.fence import enter_offline_maintenance
    from daecore.daemon.maintenance.status import read_maintenance_status
    from daecore.daemon.recovery import recover_offline_maintenance
    from daecore.inference.accelerator import ensure_runtime_provider, runtime_install_plan
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    state = _state(directory)
    status = read_maintenance_status()
    # Phase timings a committed receipt keeps for the next update's read window.
    timings: dict[str, float] = {}
    try:
        config, authority = resolve_daemon_authority('exact')
        from daecore.inference.memory_budget import pin_gpu_reserve_mb

        pin_gpu_reserve_mb(config.resources.gpu_reserve_mb)
        configuration_sha256 = authority.content_sha256 if authority.path is not None else None
        if not status.active and not state.get("decided"):
            _progress_stage("Preparing acceleration support")
            selected, _, _, _ = _select_profile(request)
            ensure_runtime_provider(
                runtime_install_plan(selected.mode), python_executable=sys.executable,
                allow_install=(
                    request['old_runtime'] is None
                    or Path(request['candidate']).resolve() != Path(request['old_runtime']).resolve()
                ),
            )
    except Exception as exc:
        if status.active or state != {"schema": PROTOCOL_VERSION, "decision": "forward"}:
            raise
        # No maintenance entry, predecessor capture or live mutation began.
        # Retrying an immutable failing accelerator/config request must not
        # prevent the next ordinary update from selecting a working request.
        _refuse_unstarted(directory, request, "update preparation failed before maintenance", exc)
        return
    if status.active:
        _progress_stage("Recovering the interrupted update")
        if not state.get("decided") and not state.get("preimage_sha256"):
            state.update(
                decision="rollback",
                failure=state.get("failure") or "update preparation was interrupted before mutation",
            )
            _write(directory / "state.json", state)
        if state.get("decision") == "rollback" and state.get("failure"):
            # The interrupted run's cause, told once on this run's screen.
            _show_failure(RuntimeError(state["failure"]))
        # Already inside the selected candidate: call the central adoption
        # owner directly; automatic dispatch must never recursively spawn us.
        try:
            recover_offline_maintenance(config, apply=True, restart_daemon=False)
        except Exception as exc:
            failed = _state(directory)
            if (
                failed.get("decided")
                or failed["decision"] == "rollback"
            ):
                raise
            # The first recovery fence has closed without reopening. Record
            # compensation, then obtain a NEW adjudication bound to rollback;
            # never change a disposition inside an already adjudicated plan.
            _show_failure(exc)
            failed.update(decision="rollback", failure=term.reason(exc))
            _write(directory / "state.json", failed)
            recover_offline_maintenance(config, apply=True, restart_daemon=False)
        if not _state(directory).get("decided"):
            # An interrupted entry may be safely aborted by the central owner
            # before a domain transaction existed. Start it normally now.
            state["decision"] = "forward"
            _write(directory / "state.json", state)
            return _execute(request, directory, restart_service=restart_service)
    elif not state.get("decided"):
        _progress_stage("Pausing Daecore and waiting for active work to finish")
        with (
            operation_scope(OPERATION, initiator=Initiator.INTERNAL) as operation,
            measure_update_phases('fence_entry', update_id=request['id'], record=timings) as next_phase,
        ):
            try:
                fence = enter_offline_maintenance(
                    config,
                    operation_context=operation,
                    operation_journal_kind=JOURNAL_KIND,
                    operation_journal_id=request["id"],
                    update_read_measurement=_update_read_measurement(paths.home()),
                )
            except Exception as exc:
                if read_maintenance_status().active or _state(directory) != {
                    "schema": PROTOCOL_VERSION, "decision": "forward",
                }:
                    raise
                # Daecore refused to pause and nothing began: like a failure
                # before maintenance, report it and leave no pending update.
                _refuse_unstarted(directory, request, "Daecore could not be paused safely", exc,
                                  repair="daecore disable, then daecore update")
                return
            fence.restart_on_reopen = False
            next_phase('checkpoint_revalidation' if state.get('preimage_sha256')
                       else 'fence_to_checkpoint_manifest')
            with fence:
                try:
                    if configuration_sha256 != fence.manifest.frozen_identity.config_sha256:
                        raise ConfigError('configuration changed during update preparation; retry the update')
                    _converge(config, request, directory, state, fence, next_phase=next_phase)
                except Exception as exc:  # noqa: BLE001 - any convergence failure rolls the update back
                    _show_failure(exc)
                    next_phase('rollback')
                    state = _state(directory)
                    state.update(decision="rollback", failure=term.reason(exc))
                    _write(directory / "state.json", state)
                    _rollback(config, request, directory, state, fence)
                # Persist the domain decision BEFORE selected identity can
                # authorize reopening. Recovery of VERIFYING may select that
                # identity without calling the domain adapter again.
                _finalize(directory, state)
                verify = (
                    fence.verify_frozen_and_reopen
                    if state["decision"] == "rollback"
                    else fence.verify_current_and_reopen
                )
                _progress_stage("Verifying that Daecore can reopen safely")
                with measure_update_step('reopen', update_id=request['id']):
                    verify(
                        evidence={"update": request["id"], "decision": state["decision"]},
                    )
    state = _state(directory)
    # A completed reopening can accept new writes. Nothing below may restore
    # the pre-update checkpoint, including a daemon startup or cleanup failure.
    from daecore.daemon.spawn_guard import user_disabled_spawn_refusal
    from daecore.daemon.switching import (
        candidate_exe,
        restart_runtime_daemon,
        verify_activated_daemon,
    )

    if state["decision"] == "forward":
        _verify_candidate(config, request, state, check_data=False)
    else:
        _verify_predecessor(request, state)

    restarted = False
    target = (
        Path(request["candidate"])
        if state["decision"] == "forward"
        else (
            Path(request["old_runtime"])
            if request["old_runtime"]
            else Path(request["predecessor_exe"]).parent.parent
        )
    )
    expected_profile = (
        state["new_profile"] if state["decision"] == "forward" else state["previous_profile"]
    )
    profile_id = expected_profile["active_profile"] if expected_profile else None
    service_error = None
    try:
        _progress_stage("Finishing recovery records and cleanup")
        _cleanup_committed(request, directory, state)
    except Exception as exc:  # noqa: BLE001 - data is decided; a cleanup failure is reported, never undone
        service_error = f"update data is decided, but cleanup failed: {term.reason(exc)}"
    if (
        restart_service
        and (request["restart_daemon"] or state["decision"] == "rollback")
        and state.get("daemon_was_running")
        and user_disabled_spawn_refusal() is None
    ):
        _progress_stage("Restarting Daecore and verifying readiness")
        exe = candidate_exe(target)
        with measure_update_phases('restart', update_id=request['id'], record=timings):
            restarted = restart_runtime_daemon(exe) and verify_activated_daemon(exe, profile_id)
        if not restarted:
            service_error = "data update is complete, but Daecore did not start; retry update to restore service"
    order = None
    if not service_error:
        order = _next_completed_order(paths.home(), directory)
        if order is None:
            # Without an order this receipt cannot prove it is the newest, so
            # the record naming an older receipt must go; recovery stays open
            # until it does.
            try:
                (directory.parent / '.last-committed').unlink(missing_ok=True)
            except OSError as exc:
                service_error = (f"data update is complete, but an older update record could not be removed "
                                 f"({term.reason(exc)}); retry update to finish")
    result = {
        "id": request["id"],
        "request_sha256": _sha(request),
        "status": (
            "committed-incomplete" if state["decision"] == "forward" else "restoration-failed"
        )
        if service_error
        else "committed"
        if state["decision"] == "forward"
        else "failed-restored",
        "detail": service_error
        or state.get("failure")
        or (
            "runtime, stored data, and projection verified; model preparation explicitly skipped"
            if request["skip_models"]
            else "runtime, stored data, and projection verified; models unchanged since the last verified update"
            if state.get("models_reused")
            else "runtime, models, stored data, and projection verified"
        ),
        "daemon_restarted": restarted,
    }
    if result['status'] in {'committed', 'failed-restored'}:
        result['completed_order'] = order
        if order is None:
            result['detail'] += '; cleanup could not establish the result order, so this receipt is retained'
        if state.get('cleanup_notes'):
            result['detail'] += '; cleanup is pending; automatic maintenance or a later update can retry eligible removals'
    if result['status'] == 'committed':
        result['phase_durations_ms'] = timings
        if state.get('model_fingerprint'):
            result['model_fingerprint'] = state['model_fingerprint']
    _write(directory / "result.json", result)
    if result['status'] == 'committed':
        from daecore.daemon.labeler import report_labeling

        report_labeling(config)
    if result['status'] == 'committed' and order is not None:
        # Without this record the next update only stays offline and tests
        # its models in full; it never revokes this success. A record left
        # naming an older receipt is never trusted: its order is older.
        with contextlib.suppress(OSError, RuntimeError):
            _write(directory.parent / '.last-committed', request['id'])
    if not service_error:
        active_path().unlink()
        (paths.home() / "runtime" / "current.rollback").unlink(missing_ok=True)


def main(argv=None) -> int:
    capture_handoffs()
    from daecore import term
    from daecore.daemon.update import update_owner_is_live
    from daecore.held_lock import acquire_held_lock

    args = list(sys.argv[1:] if argv is None else argv)
    if args == ["--protocol"]:
        print(json.dumps({"runtime_update_protocol": PROTOCOL_VERSION}))
        return 0
    restart_service = not (len(args) == 4 and args[-1] == "--defer-service-start")
    if not restart_service:
        args.pop()
    if len(args) != 3:
        raise RuntimeError("candidate continuation requires a request and live parent custody")
    journal_id, pid_text, start = args
    parent = int(pid_text)
    if not update_owner_is_live(parent, start):
        raise RuntimeError("update parent custody is no longer live or does not hold the OS update lock")
    executor = acquire_held_lock(executor_lock_path())
    if executor is None:
        raise RuntimeError("the update candidate is already executing")
    with executor:
        # Indexing writes to stderr, while model preparation writes to stdout.
        # This dedicated CLI worker has no stdout data protocol: its result is
        # journaled. Give both existing renderers one stream and one child row;
        # captured output uses the same child rail, so only problems print.
        flow = term.ChildFlow(stream=sys.stderr)
        with contextlib.redirect_stdout(sys.stderr), flow:
            _progress_stage("Checking the prepared update")
            try:
                request, directory = _read_request(journal_id, executing=True)
                _execute(request, directory, restart_service=restart_service)
            except Exception as exc:  # noqa: BLE001 - the journal keeps recovery; the screen gets one cause
                _show_failure(exc)
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
