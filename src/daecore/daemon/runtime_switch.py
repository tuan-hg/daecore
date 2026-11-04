"""Switching the installation to a runtime: the update lock, candidate executables, restart and proof.

Shared by the update transaction and activation, which also report through :class:`ActivationOutcome`.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from daecore import paths, runtime_use
from daecore.daemon.maintenance.events import emit_maintenance_event
from daecore.relay_support.environment import child_environment


def update_lock_path(home: Path | None = None) -> Path:
    """The update lock every runtime transition serializes on.

    Host launchers and relays refuse to spawn daemons while a live process
    owns this lock, so a transition never races a demand start against a
    half-moved runtime. The lock is OS-held for the owner's lifetime, which
    also makes it the liveness authority for the update transaction's record:
    a record whose lock is free was left by a dead owner, regardless of
    whether its recorded pid has been recycled.
    """
    return (home if home is not None else paths.home()) / "update.lock"


def verify_activated_daemon(exe: str, expected_profile: str | None) -> bool:
    """Prove a freshly started daemon serves the activated pair.

    Bounded to a few internal-snapshot polls — the restart command already
    verified liveness; this confirms the REALIZED state: the reported
    execution profile matches what was activated and the health snapshot
    (which carries generation and per-role state) is being served. The public
    ``status --json`` contract deliberately omits runtime fingerprints and
    drain internals, so activation must never depend on that product surface.
    The snapshot is produced through the candidate interpreter, preserving
    the installed-runtime boundary without publishing activation internals.

    The window is generous relative to a normal boot (five polls over ~12s of
    sleep, each probe itself bounded at 30s) because a false negative here
    reports a finished update or restoration as incomplete.
    ``expected_profile=None`` accepts any served profile — used when the
    restored predecessor never recorded one.
    """
    from daecore.daemon.identity import runtime_fingerprint_for_install
    from daecore.subprocesses import no_window_kwargs

    try:
        candidate_root = Path(exe).resolve().parent.parent
    except OSError:
        return False
    expected_fingerprint = runtime_fingerprint_for_install(candidate_root)
    if expected_fingerprint is None:
        return False
    candidate_python = candidate_exe(candidate_root, "python")
    probe_code = (
        "import json\n"
        "from daecore.daemon.status import build_snapshot\n"
        "print(json.dumps(build_snapshot(), sort_keys=True))\n"
    )
    env = child_environment()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)

    for attempt in range(5):
        if attempt:
            time.sleep(3.0)
        try:
            probe = runtime_use.runtime_run(
                [candidate_python, "-c", probe_code],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                timeout=30.0,
                check=False,
                **no_window_kwargs(),
            )
            payload = json.loads(probe.stdout) if probe.returncode == 0 else None
        except (OSError, subprocess.SubprocessError, ValueError):
            payload = None
        if not isinstance(payload, dict) or not payload.get("alive"):
            continue
        if payload.get("health_error"):
            continue
        if payload.get("drain_state") in {"draining", "drained", "forced"}:
            continue
        if payload.get("runtime_fingerprint") != expected_fingerprint:
            continue
        if expected_profile is None:
            return True
        reported = payload.get("execution_profile")
        if (
            isinstance(reported, dict)
            and reported.get("active_profile") == expected_profile
        ):
            return True
    return False


def emit_flip_event(
    *,
    target_version: str,
    target_dir: Path,
    prior_dir: Path | None,
) -> None:
    """Record a runtime promotion to daemon_events.jsonl.

    Best-effort: a failed write does not roll back the flip — the on-disk
    pointer is the durable artifact. ``prior_dir`` surfaces the replaced
    target on the event record.
    """
    emit_maintenance_event(
        "update.installed",
        target_version=target_version,
        target_dir=str(target_dir),
        prior_dir=str(prior_dir) if prior_dir is not None else None,
    )


def emit_rollback_event(
    *,
    target_dir: object,
    prior_dir: object,
) -> None:
    """Record a verified predecessor restoration to daemon_events.jsonl.

    Best-effort diagnostic evidence, like :func:`emit_flip_event`: the
    restored pointer is the durable artifact, and a failed write never
    changes the restoration outcome. ``target_dir`` is the predecessor the
    installation returned to; ``prior_dir`` is the abandoned candidate.
    Nothing fires when no predecessor target is recorded (a first adoption
    has nothing to return to).
    """
    if target_dir is None:
        return
    emit_maintenance_event(
        "update.rollback",
        target_version=None,
        target_dir=str(target_dir),
        prior_dir=str(prior_dir) if prior_dir is not None else None,
    )


@dataclass(frozen=True)
class ActivationOutcome:
    """Typed result of one runtime update.

    ``status`` values and their guarantees:

    - ``committed`` — the new pair is active, verified, and durable; every
      transition-only artifact (the update record, the rollback marker) is
      cleared. Ordinary collection retires unused predecessors once their
      process-use and recovery dependencies have ended.
    - ``committed-incomplete`` — data is committed and admission reopened;
      startup or cleanup needs a forward retry. It cannot restore old data.
    - ``failed`` — the transition stopped before any authoritative change;
      the active pair never moved.
    - ``failed-restored`` — the transition failed after an authoritative
      change and the exact predecessor pair was restored (and, where a daemon
      had been running, restarted and verified).
    - ``restoration-failed`` — recovery is unresolved: automatic restoration
      could not complete, or the transaction stopped before reporting a
      result; the update record remains, and re-running ``daecore update``
      resumes recovery. This is never an ordinary failure and must never be
      rendered as one.
    - ``refused-downgrade`` — the candidate is older than the running daemon;
      nothing was stopped or moved.
    - ``refused-busy`` / ``refused-maintenance`` / ``refused-state`` — the
      transition could not begin (concurrent transition, lifecycle
      maintenance, or invalid current state); nothing changed.
    """

    status: str
    detail: str
    target_dir: Path | None = None
    reused_existing: bool = False
    daemon_restarted: bool = False
    maintenance_payload: dict | None = None
    notes: tuple[str, ...] = ()
    # The one command that clears a failure, shown as its fix: line.
    repair: str | None = None


def restart_runtime_daemon(exe: str) -> bool:
    """Start a verified daemon through ``exe restart``; True on success."""
    from daecore.subprocesses import no_window_kwargs

    env = child_environment()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    try:
        return (
            runtime_use.runtime_run(
                [exe, "restart"],
                capture_output=True,
                env=env,
                timeout=120.0,
                check=False,
                **no_window_kwargs(),
            ).returncode
            == 0
        )
    except (OSError, subprocess.SubprocessError):
        return False


def candidate_exe(candidate: Path, name: str = "daecore") -> str:
    sub = "Scripts" if os.name == "nt" else "bin"
    suffix = ".exe" if os.name == "nt" else ""
    return str(candidate / sub / f"{name}{suffix}")


__all__ = [
    'ActivationOutcome',
    'candidate_exe',
    'emit_flip_event',
    'emit_rollback_event',
    'restart_runtime_daemon',
    'update_lock_path',
    'verify_activated_daemon',
]
