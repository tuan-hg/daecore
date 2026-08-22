"""Runtime target lifecycle — ``runtime/current`` + rollback + state machine.

Owns the persisted state of which runtime venv is active. Three readers
(launcher, doctor, daemon) and two writer surfaces (explicit update,
drain) all go through this module instead of duplicating the
symlink-vs-text-marker, drain-sentinel, and current.rollback machinery.

``RuntimeState`` (6 values) is the discriminator every consumer branches
on. Adding a new state is a breaking change — every consumer's match arm
needs to handle it.

``RuntimeHealth`` is the composite snapshot. Orthogonal flags
(``has_rollback``, ``has_repair_target``, ``last_seen_ms_ago``) are read
independently by callers that need them.
"""
from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from daecore.paths import home


class RuntimeState(Enum):
    """Mutually-exclusive lifecycle states.

    | State    | Meaning                                                              |
    |----------|----------------------------------------------------------------------|
    | UP       | lock held + pid file live + matching pids                            |
    | DRAINING | daemon.pid carries ``{"state":"draining"}`` AND no successor has lock |
    | STARTING | lock held + pid file absent (boot window OR post-mortem cleanup)     |
    | DOWN     | no lock, no pid                                                      |
    | ORPHAN   | three sub-cases: broken pointer with pid; stale pid + fresh lock;    |
    |          | pid file present without lock                                        |
    | BROKEN   | ``runtime/current`` points to a non-existent target                  |

    Exhaustive — adding a new state requires updating every consumer's
    match arm. Locked by ``test_runtime_state_enum_exhaustive``.
    """

    UP = "up"
    DRAINING = "draining"
    STARTING = "starting"
    DOWN = "down"
    ORPHAN = "orphan"
    BROKEN = "broken"


@dataclass(frozen=True)
class RuntimeHealth:
    """Composite snapshot returned by :func:`health`.

    Not consistent — :func:`health` performs five separate IO reads;
    callers requiring cross-field coherence must call twice and verify
    the snapshot stabilized.
    """

    state: RuntimeState
    current_target: Path | None
    has_rollback: bool
    rollback_target: Path | None
    pid: int | None
    has_repair_target: bool
    last_seen_ms_ago: int | None


# === Read interface ===========================================================


def current_target() -> Path | None:
    """Resolve ``runtime/current`` to its target path; None if missing/broken."""
    return pointer_target(home() / "runtime")


def pointer_target(runtime_root: Path) -> Path | None:
    """Resolve a runtime root's ``current`` pointer to its target path.

    Generalizes :func:`current_target` (hardwired to the production
    ``home()/runtime``) to an arbitrary runtime root, so a caller operating on
    an explicit root — the side-by-side install primitive, tests — reads the
    same pointer the flip writes instead of the process-global one.
    """
    return _read_pointer(runtime_root / "current")


def find_repair_target() -> Path | None:
    """Return the newest-by-mtime ``runtime/daecore-*/`` with a working interpreter.

    Mtime (not version-string) ordering is intentional — mtime reflects
    install-completion time; a partial install with a high version lex
    but stale mtime would otherwise be picked over a successful older
    install.
    """
    runtime_dir = home() / "runtime"
    if not runtime_dir.exists():
        return None
    candidates = sorted(
        (
            p for p in runtime_dir.glob("daecore-*")
            if p.is_dir() and not p.name.endswith(".gc-tmp")
        ),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for cand in candidates:
        py = cand / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
        if py.exists():
            return cand
    return None


def health() -> RuntimeHealth:
    """Composite snapshot — best-effort, not consistent.

    Best-effort snapshot only — five separate IO reads, no cross-read
    locking. Callers needing coherence call twice and compare.

    State resolution order — earlier branches win. A missing pointer
    resolves to DOWN when no pid file is present or ORPHAN otherwise.
    A pointer that resolves to a non-existent target is BROKEN. DRAINING
    is checked next, gated by a successor-check: the drain sentinel
    only counts when no fresh lock holder has taken over. A stale pid
    file paired with a fresh lock owner reports ORPHAN. STARTING covers
    the lock-held-without-pid window. UP requires the lock holder and
    pid file to agree. A pid file without a lock holder is the
    crash-without-cleanup form of ORPHAN. Everything else is DOWN.
    """
    # Local import to avoid circular dep at module load — lock.py is a
    # peer module that imports daecore.paths, not daecore.daemon.runtime.
    from daecore.daemon.lock import read_lock_owner

    lock_owner = read_lock_owner(home() / "daemon.lock")
    pid_state = _read_pid_state()
    target = current_target()
    rollback_tgt = _read_rollback()
    repair_tgt = find_repair_target()

    if target is None:
        state = RuntimeState.DOWN if pid_state is None else RuntimeState.ORPHAN
    elif not target.exists():
        state = RuntimeState.BROKEN
    elif (
        pid_state is not None
        and pid_state[0] == "draining"
        and (lock_owner is None or lock_owner[0] == pid_state[1])
    ):
        # Drain is only valid when either no successor has acquired the
        # lock, or the lock holder IS the draining PID (drain in
        # progress, lock not yet released). Otherwise the drain sentinel
        # is stale from a completed hot-swap and the lock holder is UP.
        state = RuntimeState.DRAINING
    elif lock_owner is not None and pid_state is not None and pid_state[1] != lock_owner[0]:
        # Stale pid file from a dead daemon while the current lock
        # holder is a fresh daemon. The fresh daemon has not overwritten
        # daemon.pid yet, or never will if pid file is a pure diagnostic.
        state = RuntimeState.ORPHAN
    elif lock_owner is not None and pid_state is None:
        # Daemon holds lock but hasn't written pid yet (boot window) OR
        # daemon was hard-killed AFTER cleanup wiped pid file. Both are
        # STARTING; consumers don't need to distinguish.
        state = RuntimeState.STARTING
    elif lock_owner is not None and pid_state is not None and pid_state[1] == lock_owner[0]:
        state = RuntimeState.UP
    elif pid_state is not None and lock_owner is None:
        # pid file present, no lock — daemon crashed without cleanup.
        state = RuntimeState.ORPHAN
    else:
        state = RuntimeState.DOWN

    last_seen_ms_ago = _read_heartbeat_ms_ago()

    return RuntimeHealth(
        state=state,
        current_target=target,
        has_rollback=rollback_tgt is not None,
        rollback_target=rollback_tgt,
        pid=pid_state[1] if pid_state is not None else None,
        has_repair_target=repair_tgt is not None,
        last_seen_ms_ago=last_seen_ms_ago,
    )


# === Write interface ==========================================================


def flip_to(target: Path) -> None:
    """Atomically flip ``runtime/current`` to ``target``; write rollback first.

    Dual-mode contract:

    - POSIX (and Windows w/ Developer Mode): ``os.symlink`` produces a
      real symlink.
    - Windows fallback: text-marker file whose body is the target path.

    Callers MUST NOT read ``runtime/current`` directly — use
    :func:`current_target` which handles both modes.

    Sequence: the prior target is captured via ``_read_pointer``, then
    ``current.rollback`` is written with the prior path, then the
    ``current`` pointer is flipped. If the process dies between the
    rollback-file write and the pointer flip, the next ``rollback()``
    is a NOOP — rollback target equals current target, no flip happens.
    Harmless.

    Raises ``RuntimeError`` if ``target`` does not exist — fail-fast
    over silent BROKEN state.
    """
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect

    require_operation_authority(Authority.RUNTIME, Effect.REPLACE)
    if not target.exists():
        raise RuntimeError(f"flip_to: target {target} does not exist")

    runtime_dir = home() / "runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    current = runtime_dir / "current"
    rollback = runtime_dir / "current.rollback"

    prior = _read_pointer(current)
    if prior is not None:
        rollback.write_text(str(prior) + "\n")

    _flip_pointer(current, target)


def rollback() -> Path | None:
    """Consume ``current.rollback`` and re-flip ``current``; return prior target.

    Use case: launcher health probe failed after a fresh ``flip_to``;
    rollback file points at the previous (known-good) target. Re-flip
    back, unlink the rollback file to avoid looping, return the path so
    the launcher can emit ``update.rollback``.

    Returns None if no rollback file exists, the rollback target is
    missing, or the rollback target is outside the runtime sandbox —
    the rollback file is operator-writable, so without that check a
    crafted file could point ``current`` at an arbitrary path.
    """
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect

    require_operation_authority(Authority.RUNTIME, Effect.REPLACE)
    rollback_path = home() / "runtime" / "current.rollback"
    if not rollback_path.exists():
        return None
    try:
        prior = Path(rollback_path.read_text().strip())
    except OSError:
        return None

    # Sandbox check — the rollback target must live under runtime/.
    runtime_dir = (home() / "runtime").resolve()
    try:
        prior_resolved = prior.resolve()
        prior_resolved.relative_to(runtime_dir)
    except (OSError, ValueError):
        return None

    if not prior.exists():
        return None

    _flip_pointer(home() / "runtime" / "current", prior)
    rollback_path.unlink(missing_ok=True)
    return prior


def restore_current_target(target: Path | None) -> None:
    """Restore an exact runtime pointer during journal-led recovery.

    Unlike :func:`flip_to`, this does not create a new rollback candidate: it
    is the rollback. ``None`` restores the pre-managed-runtime state used by a
    first side-by-side migration. A concrete target must be an existing child
    of the managed runtime directory.
    """
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect

    require_operation_authority(Authority.RUNTIME, Effect.REPLACE)
    runtime_dir = (home() / "runtime").resolve()
    current = runtime_dir / "current"
    rollback_path = runtime_dir / "current.rollback"
    if target is None:
        current.unlink(missing_ok=True)
        rollback_path.unlink(missing_ok=True)
        return
    try:
        resolved = Path(target).resolve()
        resolved.relative_to(runtime_dir)
    except (OSError, ValueError) as exc:
        raise RuntimeError(
            f"restore_current_target: target is outside {runtime_dir}: {target}"
        ) from exc
    if not resolved.exists():
        raise RuntimeError(
            f"restore_current_target: target does not exist: {resolved}"
        )
    _flip_pointer(current, resolved)
    rollback_path.unlink(missing_ok=True)


def mark_draining(pid: int) -> None:
    """Write ``{"state":"draining","pid":N}`` to ``daemon.pid``.

    Idempotent. Caller MUST hold the singleton daemon lock when
    invoking — race-free with respect to other daemons because at most
    one daemon ever holds the lock.
    """
    (home() / "daemon.pid").write_text(json.dumps({"state": "draining", "pid": pid}))


def clear_draining(pid: int) -> None:
    """Restore integer-PID form on clean shutdown / drain abort."""
    (home() / "daemon.pid").write_text(str(pid))


# === Internal helpers =========================================================


def _read_pointer(link: Path) -> Path | None:
    """Read ``runtime/current`` — symlink (POSIX) or text-marker (Windows).

    Checks ``is_symlink()`` before ``exists()`` so a broken symlink (target
    deleted) is detected and returns the dead target path. Callers can then
    classify the install as BROKEN by checking whether the returned path
    exists, rather than seeing None and misreporting DOWN.

    ``Path.exists()`` follows symlinks; a broken symlink returns False there
    but ``is_symlink()`` returns True. Checking symlink-ness first avoids
    the silent-None trap.

    Tolerates concurrent deletion: OSError on any path op returns None.
    """
    try:
        is_link = link.is_symlink()
    except OSError:
        return None
    if is_link:
        try:
            return Path(os.readlink(link))
        except OSError:
            return None
    if not link.exists():
        return None
    try:
        return Path(link.read_text().strip())
    except OSError:
        return None


def _read_rollback() -> Path | None:
    rollback = home() / "runtime" / "current.rollback"
    if not rollback.exists():
        return None
    try:
        target = Path(rollback.read_text().strip())
    except OSError:
        return None
    return target if target.exists() else None


def _read_pid_state() -> tuple[str, int] | None:
    """Parse ``daemon.pid``. Supports legacy integer-PID and new JSON form.

    Returns ``(state, pid)`` where state is ``"alive"`` (legacy form) or
    whatever the JSON's ``"state"`` field carries (``"draining"`` or
    ``"alive"``). None on missing / unparseable / empty.
    """
    pid_path = home() / "daemon.pid"
    if not pid_path.exists():
        return None
    try:
        raw = pid_path.read_text().strip()
    except OSError:
        return None
    if not raw:
        return None
    # Legacy form: bare integer.
    try:
        return ("alive", int(raw))
    except ValueError:
        pass
    # JSON form: {"state": "...", "pid": N}.
    try:
        data = json.loads(raw)
        state = str(data.get("state", "alive"))
        pid = int(data.get("pid", 0))
        return (state, pid)
    except (json.JSONDecodeError, ValueError, TypeError):
        return None


def _read_heartbeat_ms_ago() -> int | None:
    """Compute ``daemon.last_seen`` staleness in ms; None if missing/unparseable.

    Surfaces the raw signal only — :class:`RuntimeState` does NOT fold
    heartbeat staleness into state resolution. The staleness threshold
    is owned elsewhere; consumers decide what counts as too old.
    """
    heartbeat_path = home() / "daemon.last_seen"
    if not heartbeat_path.exists():
        return None
    try:
        last_ts = float(heartbeat_path.read_text().strip())
    except (ValueError, OSError):
        return None
    return int((time.time() - last_ts) * 1000)


def _flip_pointer(link: Path, target: Path) -> None:
    """Atomic flip via tmp + ``os.replace``.

    POSIX: ``os.symlink`` produces a real symlink.
    Windows w/ Developer Mode: same.
    Windows w/o Developer Mode: text-marker file containing the target.

    ``os.replace`` is atomic across both representations — a text file
    replacing a symlink (or vice versa) works transparently.
    """
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect

    require_operation_authority(Authority.RUNTIME, Effect.REPLACE)
    tmp = link.with_suffix(link.suffix + ".tmp")
    if tmp.exists():
        tmp.unlink()
    if sys.platform == "win32":
        try:
            os.symlink(target, tmp)
        except OSError:
            tmp.write_text(str(target))
    else:
        os.symlink(target, tmp)
    os.replace(tmp, link)


__all__ = [
    "RuntimeState",
    "RuntimeHealth",
    "current_target",
    "pointer_target",
    "find_repair_target",
    "health",
    "flip_to",
    "rollback",
    "restore_current_target",
    "mark_draining",
    "clear_draining",
]
