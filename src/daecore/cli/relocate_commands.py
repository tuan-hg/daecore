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

import json
import os
import shutil
import signal
import subprocess
import sys
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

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


def _write_retired_marker(backup: Path, source: Path) -> Path:
    """Publish the inert-backup marker.

    Called against a freshly-created, still-empty ``backup`` directory —
    the marker is published atomically (temp file + fsync + os.replace)
    so a crash at any point during this write leaves ``backup`` either
    absent or already carrying a fully-formed marker. Combined with the
    retire-then-copy ordering in ``relocate_home``, the backup can never
    be observed as an active-looking duplicate store missing its marker.
    """
    marker = backup / "daecore.retired.json"
    payload = {
        "retired": True,
        "reason": "relocate-backup",
        "source": str(source),
        "retired_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
    }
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
        _write_retired_marker(backup, plan.source)
        shutil.copytree(plan.source, backup, symlinks=True, dirs_exist_ok=True)

    # Step 3: move source → target. shutil.move handles cross-volume by
    # copying then deleting source; same-volume is an atomic rename.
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


def cmd_relocate_home(args) -> int:
    source = Path(args.from_path).expanduser() if args.from_path else daecore_home()
    target = Path(args.to).expanduser()
    update_profile = bool(getattr(args, "update_profile", False))
    dry_run = bool(args.dry_run)
    as_json = getattr(args, "format", "text") == "json"

    def _do_move():
        return relocate_home(
            source,
            target,
            dry_run=dry_run,
            update_profile=update_profile,
        )

    if as_json:
        # Machine-readable surface — no spinner, leave the JSON document untouched.
        result = _do_move()
        data.emit_json(result.to_dict())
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

        # A live move stops the daemon, copies the whole DAECORE_HOME to a
        # retired backup, moves it, and restarts the daemon. Dry-run keeps the
        # exact plan but applies no writes.
        flow.stage(
            'apply',
            'Apply relocation plan',
            detail='dry-run' if dry_run else 'stop, back up, move, mark, restart',
        )

        if dry_run:
            result = _do_move()
        else:
            with term.task("moving DAECORE_HOME", stream=sys.stdout) as t:
                result = _do_move()
                t.stop("ok" if result.moved else "fail",
                       detail=str(target) if result.moved else result.detail)

        payload = result.to_dict()
        succeeded = bool(result.moved or result.dry_run)
        term.step(
            "ok" if succeeded else "fail", "relocate",
            detail=payload["detail"], stream=sys.stdout,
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


__all__ = [
    "RelocatePlan",
    "RelocateResult",
    "cmd_relocate_home",
    "plan_relocate_home",
    "relocate_home",
    "restart_daemon",
    "stop_daemon",
]
