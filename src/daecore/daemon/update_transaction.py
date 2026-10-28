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
import sys
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

from daecore import file_probe, paths, runtime_use
from daecore._exclusive_lock import lock_fault
from daecore.daemon import update_artifacts
from daecore.daemon.maintenance.events import measure_update_phases, measure_update_step
from daecore.daemon.update_protocol import PROTOCOL_VERSION as PROTOCOL_VERSION
from daecore.daemon.update_protocol import digest as _sha
from daecore.daemon.update_protocol import validate_request as _validate_request
from daecore.daemon.update_protocol import write_record as _write
from daecore.operations.rollback_snapshot import RollbackSnapshotFamily
from daecore.relay_support.environment import capture_handoffs, child_environment

OPERATION = "daecore.internal.runtime.update"
JOURNAL_KIND = "runtime-update-v1"
_FAMILY = RollbackSnapshotFamily("runtime-update", OPERATION, RuntimeError)


def active_path() -> Path:
    return paths.home() / "runtime-update.json"


def executor_lock_path() -> Path:
    return paths.home() / "runtime-update.lock"


def _directory(journal_id: str) -> Path:
    if len(journal_id) != 32 or any(c not in "0123456789abcdef" for c in journal_id):
        raise RuntimeError("update journal identity is invalid")
    return paths.home() / "recovery" / "updates" / journal_id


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
              "completed_order": update_artifacts.next_completed_order(paths.home(), directory)}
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


def _prepare_profile(request, directory, state):
    """Persist the selected profile before publishing its pending activation."""
    from daecore.inference import profile
    from daecore.inference.accelerator import runtime_install_plan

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
    return record, selected


def _prepare_models(config, request, directory, state, record, selected) -> None:
    """Reuse only proven model checks; persist the evidence of this attempt."""
    from daecore import term
    from daecore.daemon import runtime
    from daecore.inference.accelerator import model_runtime_notice
    from daecore.inference.hardware import detect_gpu_hardware
    from daecore.inference.model_preparation import PREPARE_READY, lease_prepared_models
    from daecore.inference.model_progress import prepare_or_refuse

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
                and fingerprint == update_artifacts.verified_model_fingerprint(paths.home())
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


def _converge(config, request, directory, state, fence, *, next_phase) -> None:
    from daecore.daemon import runtime, update_state
    from daecore.daemon.maintenance.records import MaintenancePhase
    from daecore.inference import profile
    from daecore.testing.crashpoints import crashpoint

    _capture_preimage(config, request, directory, state, fence, next_phase=next_phase)
    if fence.manifest.phase is MaintenancePhase.FENCED:
        fence.mark_cutover()
    next_phase('cutover_to_reopen')
    record, selected = _prepare_profile(request, directory, state)
    _prepare_models(config, request, directory, state, record, selected)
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
    from daecore.operation_files import WorkError
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect, Initiator
    from daecore.operations.runtime import operation_scope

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
            cleanup = update_artifacts.release_preimages(paths.home(), directory)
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


def _prepare_execution(request, directory, state, status):
    """Resolve configuration and provider support before any new maintenance entry."""
    from daecore.config import resolve_daemon_authority
    from daecore.inference.accelerator import ensure_runtime_provider, runtime_install_plan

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
    return config, configuration_sha256


def _recover_interrupted(config, request, directory, state) -> bool:
    """Resume the existing fence, returning whether an aborted entry needs a fresh attempt."""
    from daecore import term
    from daecore.daemon.recovery import recover_offline_maintenance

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
        return True
    return False


def _run_fenced_update(config, request, directory, state, configuration_sha256, timings) -> bool:
    """Keep convergence, compensation, decision persistence and reopening under one fence."""
    from daecore import term
    from daecore.config import ConfigError
    from daecore.daemon.fence import enter_offline_maintenance
    from daecore.daemon.maintenance.status import read_maintenance_status
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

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
                update_read_measurement=update_artifacts.update_read_measurement(paths.home()),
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
            return False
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
    return True


@dataclass
class _Completion:
    """Post-decision service and cleanup results; the data decision cannot change."""

    restarted: bool = False
    error: str | None = None
    order: int | None = None


def _complete_service(request, directory, state, timings, *, restart_service: bool) -> _Completion:
    """Finish eligible cleanup and restore the selected service, retaining failures."""
    from daecore import term
    from daecore.daemon.spawn_guard import user_disabled_spawn_refusal
    from daecore.daemon.switching import (
        candidate_exe,
        restart_runtime_daemon,
        verify_activated_daemon,
    )

    completion = _Completion()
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
    try:
        _progress_stage("Finishing recovery records and cleanup")
        _cleanup_committed(request, directory, state)
    except Exception as exc:  # noqa: BLE001 - data is decided; a cleanup failure is reported, never undone
        completion.error = f"update data is decided, but cleanup failed: {term.reason(exc)}"
    if (
        restart_service
        and (request["restart_daemon"] or state["decision"] == "rollback")
        and state.get("daemon_was_running")
        and user_disabled_spawn_refusal() is None
    ):
        _progress_stage("Restarting Daecore and verifying readiness")
        exe = candidate_exe(target)
        with measure_update_phases('restart', update_id=request['id'], record=timings):
            completion.restarted = restart_runtime_daemon(exe) and verify_activated_daemon(exe, profile_id)
        if not completion.restarted:
            completion.error = "data update is complete, but Daecore did not start; retry update to restore service"
    return completion


def _complete_order(directory, completion: _Completion) -> None:
    """Keep an older successful receipt from being trusted when ordering fails."""
    from daecore import term

    completion.order = None
    if not completion.error:
        completion.order = update_artifacts.next_completed_order(paths.home(), directory)
        if completion.order is None:
            # Without an order this receipt cannot prove it is the newest, so
            # the record naming an older receipt must go; recovery stays open
            # until it does.
            try:
                (directory.parent / '.last-committed').unlink(missing_ok=True)
            except OSError as exc:
                completion.error = (f"data update is complete, but an older update record could not be removed "
                                 f"({term.reason(exc)}); retry update to finish")


def _terminal_result(request, state, completion: _Completion, timings) -> dict:
    """Describe the existing data decision and this attempt's completion truthfully."""
    result = {
        "id": request["id"],
        "request_sha256": _sha(request),
        "status": (
            "committed-incomplete" if state["decision"] == "forward" else "restoration-failed"
        )
        if completion.error
        else "committed"
        if state["decision"] == "forward"
        else "failed-restored",
        "detail": completion.error
        or state.get("failure")
        or (
            "runtime, stored data, and projection verified; model preparation explicitly skipped"
            if request["skip_models"]
            else "runtime, stored data, and projection verified; models unchanged since the last verified update"
            if state.get("models_reused")
            else "runtime, models, stored data, and projection verified"
        ),
        "daemon_restarted": completion.restarted,
    }
    if result['status'] in {'committed', 'failed-restored'}:
        result['completed_order'] = completion.order
        if completion.order is None:
            result['detail'] += '; cleanup could not establish the result order, so this receipt is retained'
        if state.get('cleanup_notes'):
            result['detail'] += '; cleanup is pending; automatic maintenance or a later update can retry eligible removals'
    if result['status'] == 'committed':
        result['phase_durations_ms'] = timings
        if state.get('model_fingerprint'):
            result['model_fingerprint'] = state['model_fingerprint']
    return result


def _finish_execution(config, request, directory, state, timings, *, restart_service: bool) -> None:
    """Finish service and evidence after reopening, without replaying historical data work."""
    if state["decision"] == "forward":
        _verify_candidate(config, request, state, check_data=False)
    else:
        _verify_predecessor(request, state)
    completion = _complete_service(request, directory, state, timings, restart_service=restart_service)
    _complete_order(directory, completion)
    result = _terminal_result(request, state, completion, timings)
    _write(directory / "result.json", result)
    if result['status'] == 'committed':
        from daecore.daemon.labeler import report_labeling

        report_labeling(config)
    if result['status'] == 'committed' and completion.order is not None:
        # Without this record the next update only stays offline and tests
        # its models in full; it never revokes this success. A record left
        # naming an older receipt is never trusted: its order is older.
        with contextlib.suppress(OSError, RuntimeError):
            _write(directory.parent / '.last-committed', request['id'])
    if not completion.error:
        active_path().unlink()
        (paths.home() / "runtime" / "current.rollback").unlink(missing_ok=True)


def _execute(request, directory, *, restart_service: bool = True):
    """Run preparation, fenced work and post-decision completion in their ownership order."""
    from daecore.daemon.maintenance.status import read_maintenance_status

    state = _state(directory)
    status = read_maintenance_status()
    timings: dict[str, float] = {}
    prepared = _prepare_execution(request, directory, state, status)
    if prepared is None:
        return
    config, configuration_sha256 = prepared
    if status.active:
        if _recover_interrupted(config, request, directory, state):
            return _execute(request, directory, restart_service=restart_service)
    elif not state.get("decided"):
        if not _run_fenced_update(config, request, directory, state, configuration_sha256, timings):
            return
    state = _state(directory)
    _finish_execution(config, request, directory, state, timings, restart_service=restart_service)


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
