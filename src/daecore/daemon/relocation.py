"""Plan, move, verify and activate a home under the shared maintenance fence.

The fence owns daemon shutdown and admission. The payload mover preserves an
inert backup, verifies staging and publishes a sealed receipt. The coordinator
then verifies the destination, activates it, reopens and restores service.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from daecore import exception_text, file_probe, home_activation, runtime_use
from daecore.daemon import relocation_state
from daecore.daemon.relocation_state import (
    RelocationResidual,
    RelocationStateError,
    classify_relocation_residual,
    normalize_relocation_path,
    payload_tree_sha256,
    publish_final_receipt,
    publish_relocation_marker,
    read_final_receipt,
    read_relocation_marker,
    relocation_paths_equal,
    relocation_staging_path,
)
from daecore.home_activation import (
    ENV_VAR,
    ActivationError,
    ActivationPlan,
)
from daecore.paths import home as daecore_home
from daecore.private_files import control_directory, create_private_directory
from daecore.relay_support.environment import child_environment
from daecore.storage import database
from daecore.storage.database import invalidate_path
from daecore.tree_copy import copy_private_tree, remove_control_tree

RELOCATE_SCHEMA_VERSION = 1
"""Stable machine contract for `relocate`.

Bumped only when an existing field changes meaning, name, type, or
nullability; new fields are additive.
"""


@dataclass(frozen=True)
class RelocatePlan:
    source: Path
    target: Path
    allowed: bool
    reason: str
    action_hint: str
    residual: RelocationResidual | None = None
    activation: ActivationPlan | None = None

    def to_dict(self) -> dict[str, object]:
        """The one shape both the human preview and ``--json`` render from."""
        return {
            "source": str(self.source),
            "target": str(self.target),
            "allowed": self.allowed,
            "reason": self.reason,
            "action_hint": self.action_hint,
            "activation": (
                None
                if self.activation is None
                else {
                    "supported": self.activation.supported,
                    "writable": self.activation.writable,
                    "predecessor": self.activation.predecessor,
                    "intended": self.activation.intended,
                    "targets": list(self.activation.targets),
                    "detail": self.activation.detail,
                }
            ),
        }


@dataclass(frozen=True)
class RelocateResult:
    source: Path
    target: Path
    moved: bool
    dry_run: bool
    detail: str
    backup: Path | None = None
    marker: Path | None = None
    daemon_stopped: bool = False
    daemon_restarted: bool = False
    activated: bool = False
    recovery_required: bool = False
    superseded_journal_id: str | None = None
    plan: RelocatePlan | None = None

    @property
    def successful(self) -> bool:
        if self.dry_run:
            return self.plan is not None and self.plan.allowed
        return self.moved and self.activated and not self.recovery_required

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": RELOCATE_SCHEMA_VERSION,
            "ok": self.successful,
            "source": str(self.source),
            "target": str(self.target),
            "moved": self.moved,
            "dry_run": self.dry_run,
            "detail": self.detail,
            "backup": str(self.backup) if self.backup else None,
            "marker": str(self.marker) if self.marker else None,
            "daemon_stopped": self.daemon_stopped,
            "daemon_restarted": self.daemon_restarted,
            "activated": self.activated,
            "recovery_required": self.recovery_required,
            "superseded_journal_id": self.superseded_journal_id,
            "plan": None if self.plan is None else self.plan.to_dict(),
        }


def _work_refusal(source: Path, target: Path, error: Exception) -> RelocatePlan:
    return RelocatePlan(
        source, target, False, f'operation work prevents relocation: {error}',
        'Finish pending operations and allow automatic cleanup to complete, then retry. '
        'Preserve any unknown work that still requires review.',
    )


def plan_relocate_home(source: Path, target: Path) -> RelocatePlan:
    """Resolve the complete relocation plan, including destination activation.

    Moving data without repointing future processes is a stranded
    installation, so a home that cannot be activated is refused here — before
    anything is copied — rather than reported as a partial success.
    """
    source = normalize_relocation_path(source)
    target = normalize_relocation_path(target)
    source_final = source.resolve(strict=False)
    target_final = target.resolve(strict=False)
    if (
        source_final == target_final
        or target_final.is_relative_to(source_final)
        or source_final.is_relative_to(target_final)
    ):
        return RelocatePlan(
            source=source,
            target=target,
            allowed=False,
            reason="source and target paths overlap",
            action_hint="Choose a target outside the current Daecore home tree.",
        )
    if file_probe.path_is_symlink(source) or file_probe.path_is_junction(source) or not file_probe.path_is_dir(source):
        return RelocatePlan(
            source=source,
            target=target,
            allowed=False,
            reason="source home is missing or is not a real directory",
            action_hint=(
                "Preserve the target and retry the same relocation command; "
                "Daecore recovers only from its sealed journal."
            ),
        )
    try:
        source_marker = read_relocation_marker(source)
    except RelocationStateError as exc:
        return RelocatePlan(
            source=source,
            target=target,
            allowed=False,
            reason=f"source home has invalid relocation state: {exc}",
            action_hint="Retry the same relocation command after reviewing `daecore status`.",
        )
    if source_marker is not None:
        return RelocatePlan(
            source=source,
            target=target,
            allowed=False,
            reason="source home is inert under an interrupted relocation",
            action_hint="Retry the same relocation command after reviewing `daecore status`.",
        )
    # The work area is reached only on this path, as in every other
    # command module that touches it.
    from daecore.work import WorkArea, WorkError

    try:
        WorkArea(source).require_relocation_ready()
    except (OSError, WorkError) as exc:
        return _work_refusal(source, target, exc)
    try:
        residual = classify_relocation_residual(source, target)
    except RelocationStateError as exc:
        return RelocatePlan(
            source=source,
            target=target,
            allowed=False,
            reason=f"target cannot be safely restarted: {exc}",
            action_hint="Preserve the target and inspect its relocation state.",
        )
    probe_target = target.parent if residual and residual.location == "target" else target
    verdict = database.probe_path_safety(probe_target)
    if verdict.status != "safe":
        return RelocatePlan(
            source=source,
            target=target,
            allowed=False,
            reason=(
                f"target filesystem refused ({verdict.rule}): {verdict.detail}; "
                f"final path: {verdict.final_path}"
            ),
            action_hint=(
                "Choose a local-only target and rerun `daecore relocate "
                f"--to {target}` with the corrected path."
            ),
        )
    activation = home_activation.plan_activation(target)
    if activation.blocked:
        return RelocatePlan(
            source=source,
            target=target,
            allowed=False,
            reason=(
                "the destination cannot be activated for future processes: "
                f"{activation.detail}"
            ),
            action_hint=(
                "Daecore refuses to move a home it cannot repoint, because "
                "the next shell would resolve a home that no longer exists. "
                f"Make the persistent {ENV_VAR} setting writable and retry."
            ),
            activation=activation,
        )
    if residual is not None:
        return RelocatePlan(
            source=source,
            target=target,
            allowed=True,
            reason=(
                "target has an empty staging directory that can be "
                "removed under offline maintenance"
            ),
            action_hint="The owned residual will be discarded and recopied.",
            residual=residual,
            activation=activation,
        )
    return RelocatePlan(
        source=source,
        target=target,
        allowed=True,
        reason="target is local-only and available",
        action_hint=(
            f"{ENV_VAR} will be set to the target for future processes."
        ),
        activation=activation,
    )


def restart_daemon(target: Path) -> bool:
    """Spawn a detached MCP launcher with DAECORE_HOME pinned to ``target``.

    Best-effort: returns True when spawn succeeded, False otherwise.
    Tests monkeypatch this to avoid spawning a real process.
    """
    target = normalize_relocation_path(target)
    from daecore.daemon.spawn_guard import (
        daemon_spawn_refusal,
        render_daemon_spawn_refusal,
    )

    refusal = daemon_spawn_refusal()
    if refusal is not None:
        render_daemon_spawn_refusal(refusal)
        return False

    env = child_environment()
    env["DAECORE_HOME"] = str(target)
    from daecore.subprocesses import python_module_command

    cmd = python_module_command('daecore.scripts.mcp_launcher')
    kwargs: dict = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
        "env": env,
    }
    if os.name == "nt":
        # Console redirector failures go to stderr, never a GUI error dialog.
        if Path(sys.executable).name.lower() == 'pythonw.exe':
            cmd[0] = str(Path(sys.executable).with_name('python.exe'))
        kwargs["creationflags"] = (
            subprocess.CREATE_NO_WINDOW  # type: ignore[attr-defined]
            | subprocess.CREATE_NEW_PROCESS_GROUP
        )
    else:
        kwargs["start_new_session"] = True
    try:
        runtime_use.runtime_popen(cmd, **kwargs)
        return True
    except (OSError, subprocess.SubprocessError):
        return False


def _backup_path(source: Path) -> Path:
    """Return ``<source>.backup-<ts>`` next to ``source``."""
    ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    return source.parent / f"{source.name}.backup-{ts}"


def _same_filesystem(source: Path, target_parent: Path) -> bool:
    """Return whether a directory rename can stay on one filesystem."""
    try:
        return source.stat().st_dev == target_parent.stat().st_dev
    except OSError:
        return False


def _atomic_write_text(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` via temp-file + fsync + os.replace.

    A crash mid-write leaves only the (unreferenced) temp file behind —
    ``path`` itself is either absent or the fully-written content, never
    a torn partial write.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _write_retired_marker(
    backup: Path,
    source: Path,
    *,
    journal_id: str | None = None,
    target: Path | None = None,
    activation: ActivationPlan | None = None,
) -> Path:
    """Publish the inert-backup marker.

    Called against a freshly-created, still-empty ``backup`` directory —
    the marker is published atomically (temp file + fsync + os.replace)
    so a crash at any point during this write leaves ``backup`` either
    absent or already carrying a fully-formed marker. Combined with the
    retire-then-copy ordering in ``relocate_home``, the backup can never
    be observed as an active-looking duplicate store missing its marker.

    A fenced relocation records its maintenance journal id and target so
    a crashed move's backup is bindable to the exact operation that made
    it — the anchor for restoring the source home.
    """
    marker = backup / "daecore.retired.json"
    payload = {
        "retired": True,
        "reason": "relocate-backup",
        "source": str(normalize_relocation_path(source)),
        "retired_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
    }
    if journal_id is not None:
        payload["journal_id"] = journal_id
    if target is not None:
        payload["target"] = str(normalize_relocation_path(target))
    if activation is not None:
        payload['activation'] = home_activation.activation_plan_payload(activation)
    encoded = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if len(encoded.encode('utf-8')) > relocation_state.RELOCATION_BACKUP_METADATA_MAX_BYTES:
        raise RelocationStateError('relocation activation backup exceeds its metadata budget; source and profiles are unchanged')
    with control_directory(backup, private=True):
        _atomic_write_text(marker, encoded)
    invalidate_path(backup)
    return marker


def move_home_payload(
    plan: RelocatePlan,
    *,
    dry_run: bool = False,
    before_move: Callable[[], None] | None = None,
    journal_id: str | None = None,
) -> RelocateResult:
    """Move ``source`` (a populated DAECORE_HOME) to ``target``.

    Parameters
    ----------
    plan
        The exact resolved plan approved by the caller, revalidated before copying.
    dry_run
        Plan-only mode — no daemon ops, no filesystem mutation.
    before_move
        Optional coordinator callback invoked after the rollback backup is
        durable and immediately before the source or target is changed.
    journal_id
        Maintenance journal id of the owning fenced operation, recorded in
        the backup's retired marker so a crashed move's backup binds to
        the exact operation that made it.
    """
    source, target = plan.source, plan.target
    if not plan.allowed:
        return RelocateResult(
            plan.source, plan.target, False, dry_run, plan.reason, plan=plan,
        )
    if dry_run:
        return RelocateResult(
            plan.source, plan.target, False, True, plan.reason, plan=plan,
        )
    current = plan_relocate_home(source, target)
    if current != plan:
        refused = replace(
            plan, allowed=False,
            reason=(current.reason if not current.allowed else 'the approved relocation plan changed'),
            action_hint='Review the current relocation plan and approve it again.',
        )
        return RelocateResult(source, target, False, False, refused.reason, plan=refused)
    if plan.residual is not None and before_move is None:
        return RelocateResult(
            plan.source,
            plan.target,
            False,
            False,
            "sealed relocation residual cleanup requires offline maintenance",
            plan=plan,
        )
    source = plan.source
    target = plan.target

    # The coordinator already holds the offline fence. Recheck work before
    # creating the rollback backup or changing the source.
    from daecore.work import WorkArea, WorkError

    try:
        WorkArea(source).require_relocation_ready()
    except (OSError, WorkError) as exc:
        refusal = _work_refusal(source, target, exc)
        return RelocateResult(
            source, target, False, False, refusal.reason, plan=refusal,
        )

    with control_directory(source.parent, trusted=True), control_directory(target.parent, create=True, trusted=True):
        # Step 2: backup source. The backup dir is made inert from its FIRST
        # byte — create it and publish the retired marker BEFORE any source
        # content is copied in, so a crash mid-copy always leaves a
        # marker-present (inert) backup rather than an active-looking
        # duplicate store. Private, exclusive creation refuses collisions before
        # publication. Payload entries are copied without following destination
        # aliases; the rollback copy survives failure.
        backup: Path | None = None
        if plan.activation is not None or (file_probe.path_exists(source) and any(source.iterdir())):
            backup = _backup_path(source)
            create_private_directory(backup)
            _write_retired_marker(
                backup,
                source,
                journal_id=journal_id,
                target=plan.target,
                activation=plan.activation,
            )
            copy_private_tree(source, backup)

        # Step 3: enter the mutation boundary, then discard only a residual whose
        # exact sealed marker still matches the plan. Planning itself is read-only.
        if before_move is not None:
            before_move()
        target.parent.mkdir(parents=True, exist_ok=True)
        if plan.residual is not None:
            relocation_state.remove_relocation_residual(
                plan.residual,
                source=source,
                target=target,
            )
        if file_probe.path_exists(target):
            # Preflight permits only an empty existing target. Remove that shell so
            # the verified staging directory can be renamed atomically into place.
            target.rmdir()

        move_journal_id = journal_id or uuid.uuid4().hex
        staging = relocation_staging_path(target)
        same_filesystem = _same_filesystem(source, target.parent)
        if same_filesystem:
            publish_relocation_marker(
                source,
                source=source,
                target=target,
                journal_id=move_journal_id,
                state="copying",
                payload_sha256=None,
                reason="relocate-staging",
            )
            os.replace(source, staging)
            staged_payload_sha256 = payload_tree_sha256(staging)
        else:
            create_private_directory(staging)
            publish_relocation_marker(
                staging,
                source=source,
                target=target,
                journal_id=move_journal_id,
                state="copying",
                payload_sha256=None,
            )
            source_payload_sha256 = payload_tree_sha256(source)
            relocation_state.copy_relocation_payload(source, staging)
            staged_payload_sha256 = payload_tree_sha256(staging)
            if staged_payload_sha256 != source_payload_sha256:
                raise RelocationStateError("relocation staging payload does not match the source")
        publish_relocation_marker(
            staging,
            source=source,
            target=target,
            journal_id=move_journal_id,
            state="verified",
            payload_sha256=staged_payload_sha256,
        )
        os.replace(staging, target)

        # The promoted target remains inert while the source is removed. Only the
        # sealed receipt plus final marker removal activates the new home.
        if file_probe.path_exists(source):
            remove_control_tree(source)
        receipt = publish_final_receipt(
            target,
            source=source,
            target=target,
            journal_id=move_journal_id,
            payload_sha256=staged_payload_sha256,
            set_env=True,
        )
        (target / "daecore.retired.json").unlink()
        invalidate_path(target)
        marker = target / "relocation.json"
        if not file_probe.path_is_file(marker) or receipt != read_final_receipt(target):
            raise RelocationStateError("relocation receipt was not durably activated")

        # Persisting the home authority belongs to the fenced coordinator, after
        # the relocated identity verifies. This low-level primitive only records
        # the intent in the receipt.
        detail = f"moved {source} → {target}; backup at {backup}; DAECORE_HOME={target}"
        return RelocateResult(
            source=source,
            target=target,
            moved=True,
            dry_run=False,
            detail=detail,
            backup=backup,
            marker=marker,
            plan=plan,
        )


def maintenance_recovery_pending() -> bool:
    """Report whether durable maintenance barriers remain armed."""
    try:
        from daecore.daemon.spawn_guard import maintenance_artifact_spawn_refusal

        return maintenance_artifact_spawn_refusal() is not None
    except Exception:  # noqa: BLE001 -- an unreadable barrier is itself a refusal state
        return True


def _relocation_identity_config(root: Path):
    root = normalize_relocation_path(root)
    return SimpleNamespace(
        repo_root=root,
        memory_root=root / "memory",
        index_path=root / "index.db",
    )


def relocate_home(plan: RelocatePlan) -> RelocateResult:
    from daecore.daemon.fence import enter_offline_maintenance
    from daecore.daemon.maintenance.records import MaintenancePhase
    from daecore.operations.runtime import domain_operation_scope

    source, target = plan.source, plan.target
    current_home = normalize_relocation_path(daecore_home())
    if not relocation_paths_equal(source, current_home):
        raise RuntimeError(
            "live relocation source must match the active DAECORE_HOME; "
            "use --dry-run to inspect an inactive source"
        )
    operation_type = "daecore.cli.store.relocate.apply"
    journal_id = uuid.uuid4().hex
    with domain_operation_scope(operation_type) as operation:
        fence = enter_offline_maintenance(
            _relocation_identity_config(source),
            operation_context=operation,
            operation_journal_kind="home-relocation-v1",
            operation_journal_id=journal_id,
        )
        with fence:
            cutover_started = False

            def before_move() -> None:
                nonlocal cutover_started
                fence.mark_cutover()
                from daecore.operations.contract import Authority, Effect

                for authority, effect in (
                    (Authority.CONFIGURATION, Effect.REPLACE),
                    (Authority.CANONICAL_STORE, Effect.REPLACE),
                    (Authority.INDEX_GENERATION, Effect.REPLACE),
                    (Authority.HOST_INTEGRATION, Effect.MUTATE),
                    (Authority.RECOVERY_ARTIFACT, Effect.MUTATE),
                ):
                    fence.operation_context.require(authority, effect)
                fence.release_home_local_daemon_lock()
                cutover_started = True

            try:
                result = move_home_payload(
                    plan,
                    dry_run=False,
                    before_move=before_move,
                    journal_id=journal_id,
                )
            except BaseException as exc:
                if not cutover_started and fence.manifest.phase is MaintenancePhase.FENCED:
                    fence.verify_frozen_and_reopen(
                        evidence={
                            "schema_version": 1,
                            "operation_type": operation_type,
                            "journal_id": journal_id,
                            "outcome": "preflight-refused",
                            "error_type": exception_text.type_name(exc),
                        }
                    )
                raise
            if not result.moved:
                fence.verify_frozen_and_reopen(
                    evidence={
                        "schema_version": 1,
                        "operation_type": operation_type,
                        "journal_id": journal_id,
                        "outcome": "preflight-refused",
                    }
                )
                return result

            daemon_was_running = fence.daemon_was_running
            # Rebind this coordinator before verification or event emission.
            # Otherwise a post-move log write recreates the retired source home.
            os.environ["DAECORE_HOME"] = str(target)
            fence.daemon_was_running = False
            fence.config = _relocation_identity_config(target)
            # Activation is the second half of the same approved plan. It
            # revalidates its own predecessor immediately before writing, so an
            # authority someone else changed after approval refuses instead of
            # being overwritten.
            activation_plan = (
                result.plan.activation if result.plan is not None else None
            )
            evidence = {
                "schema_version": 1,
                "operation_type": operation_type,
                "journal_id": journal_id,
                "outcome": "home-relocated",
                "backup_created": result.backup is not None,
                "superseded_relocation_journal_id": result.superseded_journal_id,
                "activation_target": str(target),
            }
            from daecore.daemon.maintenance.verification import operation_evidence_sha256

            # The moved home is what relocation produced; verification selects
            # the identity it captures rather than reading every store twice.
            fence.begin_verification(
                select_captured=True,
                operation_verification_sha256=operation_evidence_sha256(evidence),
            )
            activated = activation_plan is None
            if activation_plan is not None:
                try:
                    home_activation.apply_activation(activation_plan)
                    activated = True
                except ActivationError as exc:
                    # Returning while still VERIFYING makes the fence arm its
                    # journal-bound rollback. No daemon serves an unactivated
                    # destination, and the result keeps the physical truth:
                    # the move did happen.
                    return replace(
                        result,
                        moved=True,
                        daemon_stopped=daemon_was_running,
                        daemon_restarted=False,
                        activated=False,
                        recovery_required=True,
                        detail=(
                            f"{result.detail}; the home moved but {ENV_VAR} "
                            f"could not be persisted ({exc}). Daecore remains "
                            "closed until the sealed relocation recovery runs."
                        ),
                    )
            try:
                fence.reopen()
            except BaseException as exc:
                if activation_plan is not None and activated:
                    try:
                        home_activation.restore_activation(activation_plan)
                    except ActivationError as rollback_exc:
                        raise ActivationError(
                            'relocation could not reopen, and its persistent '
                            f'activation could not be restored ({rollback_exc})'
                        ) from exc
                raise
            daemon_restarted = False
            if daemon_was_running and not file_probe.path_is_file(target / "disabled"):
                daemon_restarted = restart_daemon(target)
            return replace(
                result,
                daemon_stopped=daemon_was_running,
                daemon_restarted=daemon_restarted,
                activated=activated,
            )
