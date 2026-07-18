"""CLI support for moving DAECORE_HOME off virtualized filesystems.

The live move sequence is:

1.  Read the daemon pidfile at ``<source>/daemon.pid``. If a daemon is
    running, ask it to drain (SIGTERM on POSIX, ``taskkill /PID`` on
    Windows) and wait ``_DAEMON_STOP_TIMEOUT`` seconds for graceful exit.
    Force-kill (``SIGKILL`` / ``taskkill /F``) on timeout.
2.  Copy ``<source>`` to ``<source>.backup-<ts>`` so the operator has a
    rollback while the move is in flight. The backup directory is
    created and its ``daecore.retired.json`` marker is published
    atomically BEFORE any content is copied in, so a crash mid-copy
    always leaves an inert (marker-present) backup rather than an
    active-looking duplicate store. The default-safe path keeps the
    backup in place after the move so the operator chooses when to
    reclaim disk.
3.  Prepare an inert, sealed staging directory beside the target. On one
    filesystem, mark and rename the source into staging; across filesystems,
    copy and compare the complete tree identity. Atomically rename verified
    staging into place.
4.  Remove the source, write a sealed final relocation receipt, and remove
    the inert marker last.
5.  After the fenced coordinator verifies and reopens the relocated identity,
    ``--update-profile`` writes the operator's shell profile
    (Windows: ``setx DAECORE_HOME``; POSIX: append to ``~/.bashrc`` and
    ``~/.zshrc`` if present). Default is OFF — the marker file's
    ``set_env`` field is the operator-instruction surface.
6.  Restart the daemon at ``<target>`` with ``DAECORE_HOME`` pointed at
    the new path.

Each step is fenced behind a module-level helper so tests can
monkeypatch the daemon-stop / restart machinery without spinning up a
real process.
"""

from __future__ import annotations

import filecmp
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from daecore import term
from daecore.cli import data, exit_codes
from daecore.cli.relocation_state import (
    RelocationResidual,
    RelocationStateError,
    classify_relocation_residual,
    copy_relocation_payload,
    normalize_relocation_path,
    payload_tree_sha256,
    publish_final_receipt,
    publish_relocation_marker,
    read_final_receipt,
    read_relocation_marker,
    relocation_paths_equal,
    relocation_staging_path,
    remove_relocation_residual,
)
from daecore.paths import home as daecore_home
from daecore.storage.fs_safety import invalidate_path, probe_path_safety

_DAEMON_STOP_TIMEOUT = 5.0
_DAEMON_POLL_INTERVAL = 0.1


@dataclass(frozen=True)
class RelocatePlan:
    source: Path
    target: Path
    allowed: bool
    reason: str
    action_hint: str
    residual: RelocationResidual | None = None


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
    profile_updated: bool = False
    recovery_required: bool = False
    superseded_journal_id: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "source": str(self.source),
            "target": str(self.target),
            "moved": self.moved,
            "dry_run": self.dry_run,
            "detail": self.detail,
            "backup": str(self.backup) if self.backup else None,
            "marker": str(self.marker) if self.marker else None,
            "daemon_stopped": self.daemon_stopped,
            "daemon_restarted": self.daemon_restarted,
            "profile_updated": self.profile_updated,
            "recovery_required": self.recovery_required,
            "superseded_journal_id": self.superseded_journal_id,
        }


def plan_relocate_home(source: Path, target: Path) -> RelocatePlan:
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
    if source.is_symlink() or not source.is_dir():
        return RelocatePlan(
            source=source,
            target=target,
            allowed=False,
            reason="source home is missing or is not a real directory",
            action_hint=(
                "Preserve the target and use `daecore maintenance recover` "
                "if a relocation was interrupted."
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
            action_hint="Use `daecore maintenance recover` before relocating again.",
        )
    if source_marker is not None:
        return RelocatePlan(
            source=source,
            target=target,
            allowed=False,
            reason="source home is inert under an interrupted relocation",
            action_hint="Use `daecore maintenance recover` before relocating again.",
        )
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
    verdict = probe_path_safety(probe_target)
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
                "Choose a local-only target and rerun `daecore store relocate "
                f"--to {target}` with the corrected path."
            ),
        )
    if residual is not None:
        return RelocatePlan(
            source=source,
            target=target,
            allowed=True,
            reason=(
                "target has one exact sealed relocation residual and can be "
                "restarted under offline maintenance"
            ),
            action_hint="The owned residual will be discarded and recopied.",
            residual=residual,
        )
    return RelocatePlan(
        source=source,
        target=target,
        allowed=True,
        reason="target is local-only and available",
        action_hint="Set DAECORE_HOME to the target path for future shells.",
    )


def _read_daemon_pid(source: Path) -> int | None:
    """Return the live daemon PID under ``source`` or None.

    Reads ``<source>/daemon.pid`` directly rather than via the launcher's
    ``home()`` helper — by the time relocate-home runs, ``DAECORE_HOME``
    may already be pointed at the target.
    """
    pidfile = source / "daemon.pid"
    if not pidfile.exists():
        return None
    try:
        raw = pidfile.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        data = json.loads(raw)
        pid = int(data.get("pid", 0))
        return pid if pid > 0 else None
    except (json.JSONDecodeError, ValueError, TypeError):
        return None


def _process_alive(pid: int) -> bool:
    """Cross-platform liveness probe — no kill signal sent."""
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes
        except ImportError:
            return False
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        handle = kernel32.OpenProcess(0x1000, False, pid)
        if not handle:
            err = ctypes.get_last_error()
            return err == 5  # ERROR_ACCESS_DENIED → process still exists
        kernel32.CloseHandle(handle)
        return True
    try:
        os.kill(pid, 0)
        return True
    except PermissionError:
        return True
    except OSError:
        return False


def _send_terminate(pid: int) -> None:
    """Ask ``pid`` to drain. POSIX SIGTERM, Windows graceful taskkill."""
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(pid)],
            capture_output=True,
            check=False,
            timeout=5.0,
        )
        return
    try:
        os.kill(pid, signal.SIGTERM)
    except (OSError, ProcessLookupError):
        pass


def _send_force_kill(pid: int) -> None:
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(pid), "/F"],
            capture_output=True,
            check=False,
            timeout=5.0,
        )
        return
    try:
        os.kill(pid, signal.SIGKILL)
    except (OSError, ProcessLookupError):
        pass


def stop_daemon(source: Path, *, timeout: float = _DAEMON_STOP_TIMEOUT) -> bool:
    """Stop the daemon owning ``<source>/daemon.pid``. Returns True if a
    daemon was found + stopped (regardless of graceful vs forced)."""
    pid = _read_daemon_pid(source)
    if pid is None or not _process_alive(pid):
        return False
    _send_terminate(pid)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _process_alive(pid):
            return True
        time.sleep(_DAEMON_POLL_INTERVAL)
    _send_force_kill(pid)
    # One more bounded wait so the caller doesn't move files while the
    # OS is still tearing down handles.
    end = time.monotonic() + 1.0
    while time.monotonic() < end and _process_alive(pid):
        time.sleep(_DAEMON_POLL_INTERVAL)
    return True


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

    env = os.environ.copy()
    env["DAECORE_HOME"] = str(target)
    cmd = [sys.executable, "-m", "daecore.scripts.mcp_launcher"]
    kwargs: dict = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
        "env": env,
    }
    if os.name == "nt":
        kwargs["creationflags"] = (
            subprocess.DETACHED_PROCESS  # type: ignore[attr-defined]
            | subprocess.CREATE_NEW_PROCESS_GROUP
        )
    else:
        kwargs["start_new_session"] = True
    try:
        subprocess.Popen(cmd, **kwargs)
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
    _atomic_write_text(marker, json.dumps(payload, indent=2, sort_keys=True) + "\n")
    invalidate_path(backup)
    return marker


def _update_shell_profile(target: Path) -> bool:
    """Write DAECORE_HOME=<target> into the operator's shell profile.

    Returns True iff at least one profile was updated. Idempotent: a
    pre-existing ``export DAECORE_HOME`` line is replaced rather than
    duplicated. Best-effort; profile-write failures degrade silently.
    """
    if os.name == "nt":
        try:
            subprocess.run(
                ["setx", "DAECORE_HOME", str(target)],
                capture_output=True,
                check=False,
                timeout=5.0,
            )
            return True
        except (OSError, subprocess.SubprocessError):
            return False
    updated = False
    line = f'export DAECORE_HOME="{target}"\n'
    for profile_name in (".bashrc", ".zshrc"):
        profile = Path.home() / profile_name
        if not profile.exists():
            continue
        try:
            existing = profile.read_text(encoding="utf-8")
            kept = [
                ln
                for ln in existing.splitlines()
                if not ln.strip().startswith("export DAECORE_HOME=")
            ]
            kept.append(line.rstrip())
            profile.write_text("\n".join(kept) + "\n", encoding="utf-8")
            updated = True
        except OSError:
            continue
    return updated


def relocate_home(
    source: Path,
    target: Path,
    *,
    dry_run: bool = False,
    update_profile: bool = False,
    stop_daemon_fn: Callable[[Path], bool] = stop_daemon,
    restart_daemon_fn: Callable[[Path], bool] = restart_daemon,
    before_move: Callable[[], None] | None = None,
    journal_id: str | None = None,
) -> RelocateResult:
    """Move ``source`` (a populated DAECORE_HOME) to ``target``.

    Parameters
    ----------
    source, target
        Resolved Daecore home paths.
    dry_run
        Plan-only mode — no daemon ops, no filesystem mutation.
    update_profile
        Record that the fenced coordinator should append/replace
        ``DAECORE_HOME`` after relocated-identity verification (Windows:
        setx; POSIX: ~/.bashrc + ~/.zshrc). The low-level move does not
        persist the profile itself.
    stop_daemon_fn, restart_daemon_fn
        Test seams. Production calls use the module-level
        ``stop_daemon`` / ``restart_daemon`` helpers; tests inject mocks
        to avoid real process work.
    before_move
        Optional coordinator callback invoked after the rollback backup is
        durable and immediately before the source or target is changed.
    journal_id
        Maintenance journal id of the owning fenced operation, recorded in
        the backup's retired marker so a crashed move's backup binds to
        the exact operation that made it.
    """
    plan = plan_relocate_home(source, target)
    if not plan.allowed:
        return RelocateResult(plan.source, plan.target, False, dry_run, plan.reason)
    if dry_run:
        return RelocateResult(plan.source, plan.target, False, True, plan.reason)
    if plan.residual is not None and before_move is None:
        return RelocateResult(
            plan.source,
            plan.target,
            False,
            False,
            "sealed relocation residual cleanup requires offline maintenance",
        )
    source = plan.source
    target = plan.target

    # Step 1: stop the running daemon (if any) so it isn't holding files
    # in ``source`` when the directory moves.
    daemon_stopped = bool(stop_daemon_fn(source))

    # Step 2: backup source. The backup dir is made inert from its FIRST
    # byte — create it and publish the retired marker BEFORE any source
    # content is copied in, so a crash mid-copy always leaves a
    # marker-present (inert) backup rather than an active-looking
    # duplicate store. `mkdir` (exist_ok=False) preserves the prior
    # fail-loudly-on-name-collision behavior that `copytree(...,
    # dirs_exist_ok=False)` used to provide. shutil.copytree is the
    # default-safe choice for the content copy: disk peak doubles, but
    # the operator gets a rollback artefact for free. Skipped when source
    # has no payload.
    backup: Path | None = None
    if source.exists() and any(source.iterdir()):
        backup = _backup_path(source)
        backup.mkdir(parents=True)
        _write_retired_marker(
            backup,
            source,
            journal_id=journal_id,
            target=plan.target,
        )
        shutil.copytree(source, backup, symlinks=True, dirs_exist_ok=True)

    # Step 3: enter the mutation boundary, then discard only a residual whose
    # exact sealed marker still matches the plan. Planning itself is read-only.
    if before_move is not None:
        before_move()
    target.parent.mkdir(parents=True, exist_ok=True)
    if plan.residual is not None:
        remove_relocation_residual(
            plan.residual,
            source=source,
            target=target,
        )
    if target.exists():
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
        staging.mkdir(parents=False, exist_ok=False)
        publish_relocation_marker(
            staging,
            source=source,
            target=target,
            journal_id=move_journal_id,
            state="copying",
            payload_sha256=None,
        )
        source_payload_sha256 = payload_tree_sha256(source)
        copy_relocation_payload(source, staging)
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
    if source.exists():
        shutil.rmtree(source)
    receipt = publish_final_receipt(
        target,
        source=source,
        target=target,
        journal_id=move_journal_id,
        payload_sha256=staged_payload_sha256,
        set_env=update_profile,
    )
    (target / "daecore.retired.json").unlink()
    invalidate_path(target)
    marker = target / "relocation.json"
    if not marker.is_file() or receipt != read_final_receipt(target):
        raise RelocationStateError("relocation receipt was not durably activated")

    # Profile mutation belongs to the fenced coordinator after reopen
    # verification. This low-level filesystem primitive only records the
    # requested disposition in the receipt.
    profile_updated = False

    # Daemon restart at the new location. Best-effort — a failed
    # restart shouldn't undo the move that already succeeded.
    daemon_restarted = bool(restart_daemon_fn(target)) if daemon_stopped else False

    detail = f"moved {source} → {target}; backup at {backup}; DAECORE_HOME={target}"
    return RelocateResult(
        source=source,
        target=target,
        moved=True,
        dry_run=False,
        detail=detail,
        backup=backup,
        marker=marker,
        daemon_stopped=daemon_stopped,
        daemon_restarted=daemon_restarted,
        profile_updated=profile_updated,
        superseded_journal_id=(
            plan.residual.marker.journal_id
            if plan.residual is not None and plan.residual.marker is not None
            else None
        ),
    )


def _maintenance_recovery_pending() -> bool:
    """Report whether durable maintenance barriers remain armed."""
    try:
        from daecore.daemon.spawn_guard import maintenance_artifact_spawn_refusal

        return maintenance_artifact_spawn_refusal() is not None
    except Exception:  # noqa: BLE001 -- an unreadable barrier is itself a refusal state
        return True


def cmd_relocate_home(args) -> int:
    source = normalize_relocation_path(Path(args.from_path) if args.from_path else daecore_home())
    target = normalize_relocation_path(Path(args.to))
    update_profile = bool(getattr(args, "update_profile", False))
    dry_run = bool(args.dry_run)
    as_json = getattr(args, "format", "text") == "json"

    def execute() -> RelocateResult:
        if dry_run:
            return relocate_home(
                source,
                target,
                dry_run=True,
                update_profile=update_profile,
            )
        return _relocate_home_fenced(
            source,
            target,
            update_profile=update_profile,
        )

    if as_json:
        try:
            result = execute()
        except Exception as exc:  # noqa: BLE001 -- machine boundary
            # A failure after cutover leaves the installation fenced; the
            # machine-readable result must carry that state, or a consumer
            # reads a half-moved home as an ordinary "move did not happen".
            result = RelocateResult(
                source=source,
                target=target,
                moved=False,
                dry_run=False,
                detail=str(exc),
                recovery_required=_maintenance_recovery_pending(),
            )
        data.emit_json(result.to_dict())
        # getattr: test seams stub `execute()` with plain result objects
        # that predate this field; only real failure results carry it.
        if getattr(result, "recovery_required", False):
            term.fix_hint("daecore maintenance recover", stream=sys.stderr)
            term.step(
                "info",
                "if recovery refuses the interrupted relocation, restore the "
                "pre-move backup (<home>.backup-<timestamp>) and rerun",
                stream=sys.stderr,
            )
        return 0 if result.moved or result.dry_run else 1

    with term.lifecycle("daecore store relocate", stream=sys.stdout) as flow:
        plan = plan_relocate_home(source, target)
        flow.stage(
            "resolved",
            "Resolved relocation plan",
            detail=f"{plan.source} -> {plan.target}",
        )
        flow.stage(
            "preflight",
            "Target filesystem and ownership",
            detail=plan.reason,
        )
        if not plan.allowed:
            term.step(
                "fail",
                "relocation preflight refused",
                detail=plan.reason,
                stream=sys.stderr,
            )
            flow.finish("failed", detail=plan.reason)
            return exit_codes.FAILED

        flow.stage(
            "apply",
            "Apply relocation plan",
            detail="dry-run" if dry_run else "fence, back up, move, verify, restart",
        )
        try:
            if dry_run:
                result = execute()
            else:
                with term.task("moving DAECORE_HOME", stream=sys.stdout) as task:
                    result = execute()
                    task.stop(
                        "ok" if result.moved else "fail",
                        detail=str(target) if result.moved else result.detail,
                    )
        except Exception as exc:  # noqa: BLE001 -- CLI boundary
            term.step(
                "fail",
                "relocation failed",
                detail=str(exc),
                stream=sys.stderr,
            )
            pending = _maintenance_recovery_pending()
            term.fix_hint(
                "daecore maintenance recover" if pending else "daecore status",
                stream=sys.stderr,
            )
            if pending:
                # Mid-move states have no automatic recovery adapter; the
                # durable pre-move backup is the documented manual path.
                term.step(
                    "info",
                    "if recovery refuses the interrupted relocation, restore "
                    "the pre-move backup (<home>.backup-<timestamp>) and rerun",
                    stream=sys.stderr,
                )
            flow.finish(
                "failed",
                detail=("relocation requires recovery" if pending else "relocation failed"),
            )
            return exit_codes.FAILED

        payload = result.to_dict()
        succeeded = bool(result.moved or result.dry_run)
        term.step(
            "ok" if succeeded else "fail",
            "relocate",
            detail=payload["detail"],
            stream=sys.stdout,
        )
        term.step("info", "DAECORE_HOME", detail=str(result.target), stream=sys.stdout)
        if result.marker:
            term.step("info", "marker", detail=str(result.marker), stream=sys.stdout)
        if not update_profile and result.moved:
            term.step(
                "info",
                "profile not modified",
                detail=(
                    "use --update-profile to write DAECORE_HOME into "
                    "~/.bashrc, ~/.zshrc, or Windows user env"
                ),
                persistent=True,
                stream=sys.stdout,
            )
        flow.stage(
            "verify",
            "Verify relocated home",
            detail=(
                "dry-run remained write-free"
                if dry_run
                else f"moved={result.moved}; marker={bool(result.marker)}; "
                f"daemon_restarted={result.daemon_restarted}"
            ),
        )
        flow.finish(
            "complete" if succeeded else "partial",
            detail=result.detail,
        )
        return 0 if succeeded else 1


def _relocation_identity_config(root: Path):
    root = normalize_relocation_path(root)
    return SimpleNamespace(
        repo_root=root,
        memory_root=root / "memory",
        index_path=root / "index.db",
    )


def _relocate_home_fenced(
    source: Path,
    target: Path,
    *,
    update_profile: bool,
) -> RelocateResult:
    from daecore.daemon.maintenance.fence import enter_offline_maintenance
    from daecore.daemon.maintenance.manifest import MaintenancePhase
    from daecore.operations.runtime import domain_operation_scope

    source = normalize_relocation_path(source)
    target = normalize_relocation_path(target)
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
                result = relocate_home(
                    source,
                    target,
                    dry_run=False,
                    update_profile=update_profile,
                    stop_daemon_fn=lambda _source: False,
                    restart_daemon_fn=lambda _target: False,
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
                            "error_type": type(exc).__name__,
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
            fence.verify_current_and_reopen(
                evidence={
                    "schema_version": 1,
                    "operation_type": operation_type,
                    "journal_id": journal_id,
                    "outcome": "home-relocated",
                    "backup_created": result.backup is not None,
                    "profile_updated": result.profile_updated,
                    "superseded_relocation_journal_id": result.superseded_journal_id,
                }
            )
            profile_updated = _update_shell_profile(target) if update_profile else False
            daemon_restarted = False
            if daemon_was_running and not (target / "disabled").is_file():
                daemon_restarted = restart_daemon(target)
            return replace(
                result,
                daemon_stopped=daemon_was_running,
                daemon_restarted=daemon_restarted,
                profile_updated=profile_updated,
            )


def _journal_bound_backups(source: Path, journal_id: str) -> list[Path]:
    """Backups next to ``source`` whose retired marker binds this journal."""
    matches: list[Path] = []
    for candidate in sorted(source.parent.glob(f"{source.name}.backup-*")):
        marker = candidate / "daecore.retired.json"
        if not candidate.is_dir() or not marker.is_file():
            continue
        try:
            payload = json.loads(marker.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            continue
        if (
            isinstance(payload, dict)
            and payload.get("reason") == "relocate-backup"
            and payload.get("journal_id") == journal_id
            and isinstance(payload.get("source"), str)
            and relocation_paths_equal(payload["source"], source)
        ):
            matches.append(candidate)
    return matches


@dataclass(frozen=True)
class _RelocationRecoveryTarget:
    location: str
    path: Path | None
    payload_sha256: str | None
    needs_inert_marker: bool
    preserve: bool = False

    def evidence_dict(self) -> dict[str, object]:
        return {
            "location": self.location,
            "payload_sha256": self.payload_sha256,
            "disposition": (
                "absent" if self.path is None else "preserve" if self.preserve else "remove"
            ),
        }


def _relocation_preserved_path(target: Path, journal_id: str, location: str) -> Path:
    return target.parent / (f".{target.name}.daecore-relocate-preserved-{journal_id}-{location}")


def _backup_relocation_target(
    backup: Path,
    *,
    source: Path,
    journal_id: str,
) -> Path:
    from daecore.operations.recovery import OperationRecoveryError

    try:
        value = json.loads((backup / "daecore.retired.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise OperationRecoveryError("relocation recovery backup marker is unreadable") from exc
    target = value.get("target") if isinstance(value, dict) else None
    if (
        not isinstance(value, dict)
        or value.get("reason") != "relocate-backup"
        or not isinstance(value.get("source"), str)
        or not relocation_paths_equal(value["source"], source)
        or value.get("journal_id") != journal_id
        or not isinstance(target, str)
        or not target
    ):
        raise OperationRecoveryError("relocation recovery backup marker is invalid")
    return normalize_relocation_path(Path(target))


def _legacy_receipt_matches(target: Path, source: Path) -> bool:
    """Validate an older unsealed relocation receipt when one is present."""
    from daecore.operations.recovery import OperationRecoveryError

    path = target / "relocation.json"
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return False
    except OSError as exc:
        raise OperationRecoveryError("relocation target receipt is unreadable") from exc
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise OperationRecoveryError("relocation target receipt is corrupt") from exc
    if not isinstance(value, dict):
        raise OperationRecoveryError("relocation target receipt is invalid")
    if value.get("schema_version") == 1:
        return False
    if (
        not isinstance(value.get("source"), str)
        or not isinstance(value.get("target"), str)
        or not relocation_paths_equal(value["source"], source)
        or not relocation_paths_equal(value["target"], target)
    ):
        raise OperationRecoveryError("legacy relocation target receipt belongs to another move")
    return True


def _target_payload_is_subset_of_backup(
    backup: Path,
    target_path: Path,
    *,
    error,
) -> bool:
    from daecore.operations.rollback_snapshot import tree_snapshot_entries

    excluded = {"daecore.retired.json", "relocation.json"}
    backup_entries = {
        entry.relative_path: entry
        for entry in tree_snapshot_entries(
            backup,
            label="relocation backup payload",
            error=error,
            excluded_relative_paths=excluded,
            allow_empty=True,
        )
    }
    target_entries = tree_snapshot_entries(
        target_path,
        label="relocation target payload",
        error=error,
        excluded_relative_paths=excluded,
        allow_empty=True,
    )
    return all(backup_entries.get(entry.relative_path) == entry for entry in target_entries)


def _recovery_target_state(
    backup: Path,
    *,
    source: Path,
    journal_id: str,
) -> _RelocationRecoveryTarget:
    from daecore.operations.recovery import OperationRecoveryError

    target = _backup_relocation_target(
        backup,
        source=source,
        journal_id=journal_id,
    )
    staging = relocation_staging_path(target)
    present: list[tuple[str, Path, bool]] = []
    for location, path in (("staging", staging), ("target", target)):
        preserved = _relocation_preserved_path(target, journal_id, location)
        original_present = os.path.lexists(path)
        preserved_present = os.path.lexists(preserved)
        if original_present and preserved_present:
            raise OperationRecoveryError(
                f"relocation recovery found both live and preserved {location} state"
            )
        if original_present:
            present.append((location, path, False))
        elif preserved_present:
            present.append((location, preserved, True))
    if len(present) > 1:
        raise OperationRecoveryError("relocation recovery found multiple target-side copies")
    if not present:
        return _RelocationRecoveryTarget("absent", None, None, False)

    location, path, already_preserved = present[0]
    if already_preserved:
        return _RelocationRecoveryTarget(
            location,
            path,
            None,
            False,
            preserve=True,
        )
    if path.is_symlink() or not path.is_dir():
        return _RelocationRecoveryTarget(
            location,
            path,
            None,
            False,
            preserve=True,
        )

    try:
        marker = read_relocation_marker(path)
        payload_sha256 = payload_tree_sha256(path)
        payload_subset = _target_payload_is_subset_of_backup(
            backup,
            path,
            error=OperationRecoveryError,
        )
    except (OperationRecoveryError, RelocationStateError, OSError):
        return _RelocationRecoveryTarget(
            location,
            path,
            None,
            False,
            preserve=True,
        )

    if marker is not None:
        if (
            not relocation_paths_equal(marker.source, source)
            or not relocation_paths_equal(marker.target, target)
            or marker.journal_id != journal_id
        ):
            raise OperationRecoveryError("relocation target marker belongs to another operation")
        if marker.payload_sha256 is not None and marker.payload_sha256 != payload_sha256:
            return _RelocationRecoveryTarget(
                location,
                path,
                None,
                False,
                preserve=True,
            )
        receipt_path = path / "relocation.json"
        if receipt_path.exists():
            try:
                value = json.loads(receipt_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError):
                return _RelocationRecoveryTarget(
                    location,
                    path,
                    None,
                    False,
                    preserve=True,
                )
            if isinstance(value, dict) and value.get("schema_version") == 1:
                try:
                    receipt = read_final_receipt(path)
                except RelocationStateError:
                    return _RelocationRecoveryTarget(
                        location,
                        path,
                        None,
                        False,
                        preserve=True,
                    )
                if receipt is None or (
                    not relocation_paths_equal(receipt.source, source)
                    or not relocation_paths_equal(receipt.target, target)
                    or receipt.journal_id != journal_id
                    or receipt.payload_sha256 != payload_sha256
                ):
                    return _RelocationRecoveryTarget(
                        location,
                        path,
                        None,
                        False,
                        preserve=True,
                    )
            else:
                try:
                    _legacy_receipt_matches(path, source)
                except OperationRecoveryError:
                    return _RelocationRecoveryTarget(
                        location,
                        path,
                        None,
                        False,
                        preserve=True,
                    )
        return _RelocationRecoveryTarget(
            location,
            path,
            payload_sha256 if payload_subset else None,
            False,
            preserve=not payload_subset,
        )

    receipt = None
    receipt_path = path / "relocation.json"
    if receipt_path.exists():
        try:
            value = json.loads(receipt_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            return _RelocationRecoveryTarget(
                location,
                path,
                None,
                False,
                preserve=True,
            )
        if isinstance(value, dict) and value.get("schema_version") == 1:
            try:
                receipt = read_final_receipt(path)
            except RelocationStateError:
                return _RelocationRecoveryTarget(
                    location,
                    path,
                    None,
                    False,
                    preserve=True,
                )
        else:
            try:
                _legacy_receipt_matches(path, source)
            except OperationRecoveryError:
                return _RelocationRecoveryTarget(
                    location,
                    path,
                    None,
                    False,
                    preserve=True,
                )

    if receipt is not None:
        if (
            not relocation_paths_equal(receipt.source, source)
            or not relocation_paths_equal(receipt.target, target)
            or receipt.journal_id != journal_id
            or receipt.payload_sha256 != payload_sha256
        ):
            return _RelocationRecoveryTarget(
                location,
                path,
                None,
                False,
                preserve=True,
            )
    return _RelocationRecoveryTarget(
        location,
        path,
        payload_sha256 if payload_subset else None,
        payload_subset,
        preserve=not payload_subset,
    )


def _relocation_recovery_artifact(
    backup: Path,
    *,
    source: Path,
    journal_id: str,
    rollback_family,
) -> tuple[str, _RelocationRecoveryTarget]:
    backup_sha256 = rollback_family.snapshot_sha256(backup)
    target_state = _recovery_target_state(
        backup,
        source=source,
        journal_id=journal_id,
    )
    encoded = json.dumps(
        {
            "schema_version": 1,
            "backup_sha256": backup_sha256,
            "target": target_state.evidence_dict(),
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")
    return hashlib.sha256(encoded).hexdigest(), target_state


def _restore_backup_if_absent(backup: Path, source: Path) -> None:
    """Restore missing backup paths and refuse any divergent survivor.

    The fence barred writers between the identity freeze and the backup
    copy. A path present on both sides must therefore still match exactly;
    silently retaining anything else would reopen a state not represented by
    the sealed backup. The retired marker names the BACKUP as inert and must
    not travel into the restored live home.
    """
    for path in sorted(backup.rglob("*")):
        relative = path.relative_to(backup)
        if relative.parts[0] == "daecore.retired.json":
            continue
        destination = source / relative
        destination_present = os.path.lexists(destination)
        if path.is_symlink():
            target = os.readlink(path)
            if destination_present:
                if not destination.is_symlink() or os.readlink(destination) != target:
                    raise RuntimeError(
                        f"relocation recovery path conflicts with the sealed backup: {relative}"
                    )
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(target, destination, target_is_directory=path.is_dir())
            continue
        if path.is_dir():
            if destination_present:
                if destination.is_symlink() or not destination.is_dir():
                    raise RuntimeError(
                        f"relocation recovery path conflicts with the sealed backup: {relative}"
                    )
                continue
            destination.mkdir(parents=True, exist_ok=True)
            continue
        if not path.is_file():
            raise RuntimeError(
                f"relocation recovery snapshot contains an unsupported path: {relative}"
            )
        if destination_present:
            if (
                destination.is_symlink()
                or not destination.is_file()
                or not filecmp.cmp(path, destination, shallow=False)
            ):
                raise RuntimeError(
                    f"relocation recovery path conflicts with the sealed backup: {relative}"
                )
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)


def _reactivate_restored_source(
    source: Path,
    *,
    target: Path,
    journal_id: str,
) -> None:
    """Remove only the exact relocation marker owned by this rollback."""
    marker = source / "daecore.retired.json"
    if not marker.exists():
        return
    record = read_relocation_marker(source)
    if (
        record is None
        or record.journal_id != journal_id
        or not relocation_paths_equal(record.source, source)
        or not relocation_paths_equal(record.target, target)
    ):
        raise RuntimeError("relocation recovery source marker belongs to another operation")
    marker.unlink()
    invalidate_path(source)


class _HomeRelocationRecoveryAdapter:
    """Restore the journal-bound pre-move backup of an interrupted relocate.

    A crash mid-move leaves the current home matching neither the frozen
    pre-move nor the selected post-move identity. The pre-move backup and
    exact target-side payload are the durable evidence. Apply makes any
    surviving target inert before restoring the source; finalize rechecks
    both artifacts and removes the owned residual before reopening.
    """

    @staticmethod
    def _rollback_family():
        from daecore.operations.recovery import OperationRecoveryError
        from daecore.operations.rollback_snapshot import RollbackSnapshotFamily

        return RollbackSnapshotFamily(
            label="relocation",
            operation_type="daecore.cli.store.relocate.apply",
            error=OperationRecoveryError,
        )

    @staticmethod
    def _bound_backup(config, request) -> Path:
        from daecore.operations.recovery import OperationRecoveryError

        source_root = getattr(config, "repo_root", None)
        if source_root is None:
            raise OperationRecoveryError(
                "relocation recovery requires the relocation identity config"
            )
        source = Path(source_root)
        backups = _journal_bound_backups(source, request.journal_id)
        if len(backups) != 1:
            raise OperationRecoveryError(
                "relocation recovery requires exactly one journal-bound "
                f"pre-move backup next to {source}; found {len(backups)} — "
                "restore the pre-move backup manually if the marker was lost"
            )
        return backups[0]

    @classmethod
    def inspect(cls, config, request):
        from daecore.operations.recovery import (
            OperationRecoveryError,
            OperationRecoveryPlan,
        )

        if (
            request.operation_type != "daecore.cli.store.relocate.apply"
            or request.journal_kind != "home-relocation-v1"
        ):
            raise OperationRecoveryError("home relocation recovery lineage is invalid")
        backup = cls._bound_backup(config, request)
        source = Path(config.repo_root)
        artifact_sha256, target_state = _relocation_recovery_artifact(
            backup,
            source=source,
            journal_id=request.journal_id,
            rollback_family=cls._rollback_family(),
        )
        if target_state.preserve:
            target = _backup_relocation_target(
                backup,
                source=source,
                journal_id=request.journal_id,
            )
            preserved = _relocation_preserved_path(
                target,
                request.journal_id,
                target_state.location,
            )
            reason = (
                "target-side state not represented by the sealed backup will "
                f"be preserved at {preserved} before rollback"
            )
        else:
            reason = (
                "the journal-bound pre-move backup and target-side state prove "
                "one safe rollback to the sealed entry identity"
            )
        return OperationRecoveryPlan(
            request=request,
            disposition="roll_back",
            resume_phase="rollback",
            expected_identity_sha256=request.frozen_identity_sha256,
            artifact_sha256=artifact_sha256,
            reason=reason,
        )

    @classmethod
    def apply(cls, config, plan, *, operation_context) -> None:
        from daecore.operations.contract import Authority, Effect
        from daecore.operations.errors import OperationAuthorityError
        from daecore.operations.recovery import OperationRecoveryError

        if operation_context.descriptor.operation_type != plan.request.operation_type:
            raise OperationRecoveryError(
                "home relocation recovery context belongs to another operation"
            )
        try:
            operation_context.require(Authority.CONFIGURATION, Effect.REPLACE)
            operation_context.require(Authority.CANONICAL_STORE, Effect.REPLACE)
            operation_context.require(
                Authority.RECOVERY_ARTIFACT,
                Effect.MUTATE,
            )
            backup = cls._bound_backup(config, plan.request)
            source = Path(config.repo_root)
            target = _backup_relocation_target(
                backup,
                source=source,
                journal_id=plan.request.journal_id,
            )
            artifact_sha256, target_state = _relocation_recovery_artifact(
                backup,
                source=source,
                journal_id=plan.request.journal_id,
                rollback_family=cls._rollback_family(),
            )
            if artifact_sha256 != plan.artifact_sha256:
                raise OperationRecoveryError(
                    "the relocation recovery evidence changed after adjudication"
                )
            if target_state.preserve:
                if target_state.path is None:
                    raise OperationRecoveryError("relocation target evidence is incomplete")
                preserved = _relocation_preserved_path(
                    target,
                    plan.request.journal_id,
                    target_state.location,
                )
                if target_state.path != preserved:
                    if os.path.lexists(preserved):
                        raise OperationRecoveryError(
                            "relocation preserved-target path is already occupied"
                        )
                    os.replace(target_state.path, preserved)
            elif target_state.needs_inert_marker:
                if target_state.path is None or target_state.payload_sha256 is None:
                    raise OperationRecoveryError("relocation target evidence is incomplete")
                publish_relocation_marker(
                    target_state.path,
                    source=source,
                    target=target,
                    journal_id=plan.request.journal_id,
                    state="residual",
                    payload_sha256=target_state.payload_sha256,
                )
            source.mkdir(parents=True, exist_ok=True)
            from daecore.memory.access_lock import store_access

            with store_access(source, operation="store relocate recovery"):
                _restore_backup_if_absent(backup, source)
                _reactivate_restored_source(
                    source,
                    target=target,
                    journal_id=plan.request.journal_id,
                )
        except (OperationAuthorityError, OSError, RuntimeError) as exc:
            raise OperationRecoveryError(
                f"home relocation rollback could not be applied: {exc}"
            ) from exc

    @classmethod
    def finalize(cls, config, plan, *, operation_context) -> None:
        from daecore.operations.contract import Authority, Effect
        from daecore.operations.errors import OperationAuthorityError
        from daecore.operations.recovery import OperationRecoveryError

        try:
            operation_context.require(Authority.CANONICAL_STORE, Effect.REPLACE)
            backup = cls._bound_backup(config, plan.request)
            source = Path(config.repo_root)
            artifact_sha256, target_state = _relocation_recovery_artifact(
                backup,
                source=source,
                journal_id=plan.request.journal_id,
                rollback_family=cls._rollback_family(),
            )
            if artifact_sha256 != plan.artifact_sha256:
                raise OperationRecoveryError(
                    "the relocation recovery evidence changed before finalize"
                )
            if target_state.path is not None and not target_state.preserve:
                target = _backup_relocation_target(
                    backup,
                    source=source,
                    journal_id=plan.request.journal_id,
                )
                residual = classify_relocation_residual(source, target)
                if residual is None or residual.path != target_state.path:
                    raise OperationRecoveryError("relocation target is not inert at finalize")
                remove_relocation_residual(
                    residual,
                    source=source,
                    target=target,
                )
        except (OperationAuthorityError, OSError, RuntimeError) as exc:
            raise OperationRecoveryError(
                f"home relocation rollback could not be finalized: {exc}"
            ) from exc


HOME_RELOCATION_RECOVERY_ADAPTER = _HomeRelocationRecoveryAdapter()


__all__ = [
    "HOME_RELOCATION_RECOVERY_ADAPTER",
    "RelocatePlan",
    "RelocateResult",
    "cmd_relocate_home",
    "plan_relocate_home",
    "relocate_home",
    "restart_daemon",
    "stop_daemon",
]
