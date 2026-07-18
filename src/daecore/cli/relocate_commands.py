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
3.  ``shutil.move(source, target)`` — atomic on the same volume, copy +
    delete across volumes.
4.  Write a marker file ``<target>/relocation.json`` capturing source,
    target, ``set_env`` hint, and timestamp.
5.  When ``--update-profile`` is set, write the operator's shell profile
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
        }


def plan_relocate_home(source: Path, target: Path) -> RelocatePlan:
    source = source.expanduser()
    target = target.expanduser()
    verdict = probe_path_safety(target)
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
    if target.exists() and any(target.iterdir()):
        return RelocatePlan(
            source=source,
            target=target,
            allowed=False,
            reason=f"target is not empty: {target}",
            action_hint="Use an empty target directory or move the existing files first.",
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


def _write_marker(target: Path, source: Path, set_env: bool) -> Path:
    """Drop ``<target>/relocation.json`` so operators can spot the move."""
    marker = target / "relocation.json"
    payload = {
        "source": str(source),
        "target": str(target),
        "set_env": set_env,
        "timestamp": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "instruction": (
            f"Set DAECORE_HOME={target} in your shell profile (Windows: "
            f"`setx DAECORE_HOME \"{target}\"`; POSIX: append "
            f"`export DAECORE_HOME=\"{target}\"` to ~/.bashrc or ~/.zshrc) "
            "so future shells resolve the new home."
        ),
    }
    marker.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return marker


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
        "source": str(source),
        "retired_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
    }
    if journal_id is not None:
        payload["journal_id"] = journal_id
    if target is not None:
        payload["target"] = str(target)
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
                ln for ln in existing.splitlines()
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
        Append/replace ``DAECORE_HOME`` in the operator's shell profile
        (Windows: setx; POSIX: ~/.bashrc + ~/.zshrc). Default OFF —
        prefer the marker file's ``set_env`` field as the operator
        instruction surface.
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

    # Step 1: stop the running daemon (if any) so it isn't holding files
    # in ``source`` when the directory moves.
    daemon_stopped = bool(stop_daemon_fn(plan.source))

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
    if plan.source.exists() and any(plan.source.iterdir()):
        backup = _backup_path(plan.source)
        backup.mkdir(parents=True)
        _write_retired_marker(
            backup,
            plan.source,
            journal_id=journal_id,
            target=plan.target,
        )
        shutil.copytree(plan.source, backup, symlinks=True, dirs_exist_ok=True)

    # Step 3: move source → target. shutil.move handles cross-volume by
    # copying then deleting source; same-volume is an atomic rename.
    if before_move is not None:
        before_move()
    target.parent.mkdir(parents=True, exist_ok=True)
    if not plan.source.exists():
        # Empty / missing source: create the target directory so the
        # marker write below has somewhere to land.
        target.mkdir(parents=True, exist_ok=True)
    else:
        shutil.move(str(plan.source), str(target))

    # Step 4: marker file.
    marker = _write_marker(target, plan.source, set_env=update_profile)

    # Step 5: shell profile mutation (gated).
    profile_updated = False
    if update_profile:
        profile_updated = _update_shell_profile(target)

    # Step 6: daemon restart at the new location. Best-effort — a failed
    # restart shouldn't undo the move that already succeeded.
    daemon_restarted = bool(restart_daemon_fn(target)) if daemon_stopped else False

    detail = (
        f"moved {plan.source} → {target}; backup at {backup}; "
        f"DAECORE_HOME={target}"
    )
    return RelocateResult(
        source=plan.source,
        target=target,
        moved=True,
        dry_run=False,
        detail=detail,
        backup=backup,
        marker=marker,
        daemon_stopped=daemon_stopped,
        daemon_restarted=daemon_restarted,
        profile_updated=profile_updated,
    )


def _maintenance_recovery_pending() -> bool:
    """Report whether durable maintenance barriers remain armed."""
    try:
        from daecore.daemon.spawn_guard import maintenance_artifact_spawn_refusal

        return maintenance_artifact_spawn_refusal() is not None
    except Exception:  # noqa: BLE001 -- an unreadable barrier is itself a refusal state
        return True


def cmd_relocate_home(args) -> int:
    source = Path(args.from_path).expanduser() if args.from_path else daecore_home()
    target = Path(args.to).expanduser()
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
        if getattr(result, 'recovery_required', False):
            term.fix_hint('daecore maintenance recover', stream=sys.stderr)
            term.step(
                'info',
                'if recovery refuses the interrupted relocation, restore the '
                'pre-move backup (<home>.backup-<timestamp>) and rerun',
                stream=sys.stderr,
            )
        return 0 if result.moved or result.dry_run else 1

    with term.lifecycle('daecore store relocate', stream=sys.stdout) as flow:
        plan = plan_relocate_home(source, target)
        flow.stage(
            'resolved',
            'Resolved relocation plan',
            detail=f'{plan.source} -> {plan.target}',
        )
        flow.stage(
            'preflight',
            'Target filesystem and ownership',
            detail=plan.reason,
        )
        if not plan.allowed:
            term.step(
                'fail',
                'relocation preflight refused',
                detail=plan.reason,
                stream=sys.stderr,
            )
            flow.finish('failed', detail=plan.reason)
            return exit_codes.FAILED

        flow.stage(
            'apply',
            'Apply relocation plan',
            detail='dry-run' if dry_run else 'fence, back up, move, verify, restart',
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
                'fail',
                'relocation failed',
                detail=str(exc),
                stream=sys.stderr,
            )
            pending = _maintenance_recovery_pending()
            term.fix_hint(
                'daecore maintenance recover' if pending else 'daecore status',
                stream=sys.stderr,
            )
            if pending:
                # Mid-move states have no automatic recovery adapter; the
                # durable pre-move backup is the documented manual path.
                term.step(
                    'info',
                    'if recovery refuses the interrupted relocation, restore '
                    'the pre-move backup (<home>.backup-<timestamp>) and rerun',
                    stream=sys.stderr,
                )
            flow.finish(
                'failed',
                detail=(
                    'relocation requires recovery'
                    if pending
                    else 'relocation failed'
                ),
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
                'info',
                'profile not modified',
                detail=(
                    'use --update-profile to write DAECORE_HOME into '
                    '~/.bashrc, ~/.zshrc, or Windows user env'
                ),
                persistent=True,
                stream=sys.stdout,
            )
        flow.stage(
            'verify',
            'Verify relocated home',
            detail=(
                'dry-run remained write-free'
                if dry_run
                else f'moved={result.moved}; marker={bool(result.marker)}; '
                     f'daemon_restarted={result.daemon_restarted}'
            ),
        )
        flow.finish(
            'complete' if succeeded else 'partial',
            detail=result.detail,
        )
        return 0 if succeeded else 1


def _relocation_identity_config(root: Path):
    return SimpleNamespace(
        repo_root=root,
        memory_root=root / 'memory',
        index_path=root / 'index.db',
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

    current_home = daecore_home().resolve(strict=False)
    if source.resolve(strict=False) != current_home:
        raise RuntimeError(
            'live relocation source must match the active DAECORE_HOME; '
            'use --dry-run to inspect an inactive source'
        )
    operation_type = 'daecore.cli.store.relocate.apply'
    journal_id = uuid.uuid4().hex
    with domain_operation_scope(operation_type) as operation:
        fence = enter_offline_maintenance(
            _relocation_identity_config(source),
            operation_context=operation,
            operation_journal_kind='home-relocation-v1',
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
                    fence.verify_frozen_and_reopen(evidence={
                        'schema_version': 1,
                        'operation_type': operation_type,
                        'journal_id': journal_id,
                        'outcome': 'preflight-refused',
                        'error_type': type(exc).__name__,
                    })
                raise
            if not result.moved:
                fence.verify_frozen_and_reopen(evidence={
                    'schema_version': 1,
                    'operation_type': operation_type,
                    'journal_id': journal_id,
                    'outcome': 'preflight-refused',
                })
                return result

            daemon_was_running = fence.daemon_was_running
            # Rebind this coordinator before verification or event emission.
            # Otherwise a post-move log write recreates the retired source home.
            os.environ['DAECORE_HOME'] = str(target)
            fence.daemon_was_running = False
            fence.config = _relocation_identity_config(target)
            fence.verify_current_and_reopen(evidence={
                'schema_version': 1,
                'operation_type': operation_type,
                'journal_id': journal_id,
                'outcome': 'home-relocated',
                'backup_created': result.backup is not None,
                'profile_updated': result.profile_updated,
            })
            daemon_restarted = False
            if daemon_was_running and not (target / 'disabled').is_file():
                daemon_restarted = restart_daemon(target)
            return replace(
                result,
                daemon_stopped=daemon_was_running,
                daemon_restarted=daemon_restarted,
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
            and payload.get("source") == str(source)
        ):
            matches.append(candidate)
    return matches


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


class _HomeRelocationRecoveryAdapter:
    """Restore the journal-bound pre-move backup of an interrupted relocate.

    A crash mid-move leaves the current home matching neither the frozen
    (pre-move) nor a selected (post-move, never sealed before verification)
    identity. The pre-move backup — retired-marked with the exact
    maintenance journal id before its first content byte — is the durable
    evidence: restoring it recreates the sealed entry state. The target-side
    copy the interrupted move produced is left in place as inert residue;
    the rerun's preflight refuses a non-empty target, so the operator
    removes it deliberately.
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
            raise OperationRecoveryError(
                "home relocation recovery lineage is invalid"
            )
        backup = cls._bound_backup(config, request)
        artifact_sha256 = cls._rollback_family().snapshot_sha256(backup)
        return OperationRecoveryPlan(
            request=request,
            disposition="roll_back",
            resume_phase="rollback",
            expected_identity_sha256=request.frozen_identity_sha256,
            artifact_sha256=artifact_sha256,
            reason=(
                "the journal-bound pre-move backup is complete; restoring it "
                "recreates the sealed entry state — remove the interrupted "
                "target copy before rerunning `daecore store relocate`"
            ),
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
                Authority.RECOVERY_ARTIFACT, Effect.MUTATE,
            )
            backup = cls._bound_backup(config, plan.request)
            if (
                cls._rollback_family().snapshot_sha256(backup)
                != plan.artifact_sha256
            ):
                raise OperationRecoveryError(
                    "the pre-move backup changed after adjudication"
                )
            source = Path(config.repo_root)
            source.mkdir(parents=True, exist_ok=True)
            from daecore.memory.access_lock import store_access

            with store_access(source, operation="store relocate recovery"):
                _restore_backup_if_absent(backup, source)
        except (OperationAuthorityError, OSError, RuntimeError) as exc:
            raise OperationRecoveryError(
                f"home relocation rollback could not be applied: {exc}"
            ) from exc

    @staticmethod
    def finalize(config, plan, *, operation_context) -> None:
        # The backup deliberately survives: relocate holds recovery-artifact
        # MUTATE, not DESTROY, and the post-move contract already leaves the
        # backup for the operator to reclaim. Nothing operation-owned is
        # destroyed here.
        return None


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
