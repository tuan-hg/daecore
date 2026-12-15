"""Runtime custody — ``runtime/current`` plus the artifacts that follow it.

Owns the persisted state of which runtime venv is active. Three readers
(launcher, doctor, daemon) and two writer surfaces (explicit update,
drain) all go through this module instead of duplicating the
symlink-vs-text-marker, drain-sentinel, and current.rollback machinery.

The package also custodies the two files outside the selected runtime that
must agree with it: the stable relay copy hosts launch (``_relay``) and the
tool seed launcher (``_seed_launcher``), with one report of whether both
still agree (``_currency``). Their publication, resolution, and currency
interface is re-exported here so every consumer imports one owner.

``RuntimeState`` (6 values) is the discriminator every consumer branches
on. Adding a new state is a breaking change — every consumer's match arm
needs to handle it.

``RuntimeHealth`` is the composite snapshot. Orthogonal flags
(``has_rollback``, ``has_repair_target``, ``last_seen_ms_ago``) are read
independently by callers that need them.
"""
from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from daecore import exception_text, file_probe
from daecore._atomic_file import atomic_write_bytes
from daecore.daemon.runtime._currency import ArtifactState, RuntimeArtifacts, artifact_currency
from daecore.daemon.runtime._custody import RuntimeCustodyError
from daecore.daemon.runtime._relay import (
    matches_native_relay,
    native_relay_command,
    publish_native_relay,
    publish_relay,
    publish_selected_relay,
    relay_source,
    running_relay_source,
    selected_native_relay,
    selected_relay_source,
)
from daecore.daemon.runtime._relocation import (
    relocation_runtimes,
    require_relocation_execution,
    runtime_copy_exclusions,
    runtime_relocation_changes,
)
from daecore.daemon.runtime._seed_launcher import (
    SEED_ENV_VAR,
    SeedDrift,
    SeedLauncherStatus,
    can_remove_command_in_process,
    detect_seed_drift,
    inspect_seed_launcher,
    launcher_conflict_hint,
    launcher_removal_command,
    publish_seed_launcher,
    recorded_seed_venv,
    refresh_seed_launcher,
    remove_launcher_package,
    seed_launcher_from_path,
)
from daecore.filesystem_walk import logical_path
from daecore.operation_files import replace_file, sync_parent
from daecore.paths import home
from daecore.relay_support import runtime_selection
from daecore.runtime_enrollment import (
    enroll_runtime,
    prepare_runtime_candidate,
    record_runtime_outcome,
)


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
    | BROKEN   | ``runtime/current`` points to a missing or incomplete runtime        |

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
    rollback_error: str | None
    pid: int | None
    has_repair_target: bool
    last_seen_ms_ago: int | None


# === Read interface ===========================================================


def current_target() -> Path | None:
    """Read ``runtime/current``; a broken target path is returned, not hidden."""
    return pointer_target(home() / "runtime")


def pointer_target(runtime_root: Path) -> Path | None:
    """Resolve a runtime root's ``current`` pointer to its target path.

    Generalizes :func:`current_target` (hardwired to the production
    ``home()/runtime``) to an arbitrary runtime root, so a caller operating on
    an explicit root — the side-by-side install primitive, tests — reads the
    same pointer the flip writes instead of the process-global one.
    """
    return _read_pointer(runtime_root / "current")


def lease_runtime_targets() -> tuple[Path, ...]:
    """The selected and rollback runtimes, whose model leases cache collection
    must honour. Unreadable runtime custody raises, so collection stays blocked."""
    state = health()
    if state.rollback_error is not None:
        raise RuntimeError(state.rollback_error)
    return tuple(
        target for target in (state.current_target, state.rollback_target) if target is not None
    )


def observe_runtime_artifacts(home_dir: Path, budget, *, recorded_roles=None):
    """Describe retained directories without executing them or proving recovery."""
    import stat
    from email.parser import Parser

    from daecore.artifact_observation import ArtifactObservation, ArtifactVerification

    root = home_dir / 'runtime'
    try:
        budget.require_directory(root)
    except FileNotFoundError:
        return
    except OSError as exc:
        budget.note(str(exc))
        return
    targets = {}
    for name, role in (('current', 'active_runtime'), ('current.rollback', 'rollback_runtime')):
        pointer = root / name
        target = runtime_selection.read_runtime_pointer(pointer, max_bytes=4096)
        if target is not None and target.absolute().parent == root.absolute():
            targets.setdefault(str(target.absolute()), role)
        elif target is not None or file_probe.path_exists(pointer):
            budget.note(f'{pointer}: runtime selection is unreadable or outside the managed root')
    for path in budget.children(root):
        if not path.name.startswith('daecore-'):
            continue
        budget.check()
        role = targets.get(str(path.absolute()), (recorded_roles or {}).get(str(path.absolute()), 'retained_runtime'))
        versions = []
        failure = None
        try:
            info = path.lstat()
            if not stat.S_ISDIR(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
                raise ValueError('runtime directory is linked or unavailable')
            sites = [path / 'Lib' / 'site-packages']
            for base in ('lib', 'lib64'):
                sites.extend(child / 'site-packages' for child in budget.children(path / base)
                             if child.name.startswith('python'))
            for site in sites:
                for metadata in budget.children(site):
                    if not (metadata.name.startswith('daecore-') and metadata.name.endswith('.dist-info')):
                        continue
                    metadata_info = metadata.lstat()
                    if not stat.S_ISDIR(metadata_info.st_mode) or getattr(metadata_info, 'st_file_attributes', 0) & 0x400:
                        raise ValueError('distribution metadata directory is linked')
                    text = budget.read_bytes(metadata / 'METADATA').decode('utf-8')
                    version = Parser().parsestr(text, headersonly=True).get('Version')
                    if not version or len(version) > 256:
                        raise ValueError('distribution version is missing or oversized')
                    versions.append(version)
            if len(versions) != 1:
                raise ValueError('exactly one package version could not be established')
        except (OSError, ValueError, UnicodeError) as exc:
            failure = str(exc)[:4096]
        selected = role in {'active_runtime', 'rollback_runtime'}
        from daecore import runtime_use

        use_blocker = None
        try:
            record = runtime_use.runtime_use_record(path, read_bytes=lambda name: budget.read_bytes(name, max_bytes=4096))
            if record is None:
                use_blocker = 'Active process use is unknown; automatic cleanup is blocked.'
            elif record['state'] == 'failed' and not selected:
                role = 'failed_candidate'
        except OSError as exc:
            use_blocker = str(exc)[:4096]
        yield ArtifactObservation(
            path=str(path.absolute()), owner='runtimes', purpose='Executable environment', role=role,
            identity=str(path.absolute()), version=versions[0] if not failure and len(versions) == 1 else None,
            compatibility_reason=failure or 'Package version metadata only; compatibility with current data is unverified.',
            verification=ArtifactVerification() if failure else ArtifactVerification.metadata(
                'Recorded selection and one declared package version; no code was executed.'),
            retention_reason='Selected by the active runtime or transaction rollback pointer.' if selected else
            use_blocker or 'Retained until its processes and recovery dependencies end; automatic maintenance retries retirement.',
            cleanup='protected' if selected or failure or use_blocker else 'retained',
            blockers=tuple(item for item in (failure, use_blocker) if item),
            next_action='Review this environment locally before removing it.' if use_blocker else
            'Keep selected and in-use environments; the runtime owner revalidates retirement.',
        )


def is_managed_runtime(target: Path, *, runtime_root: Path | None = None) -> bool:
    """The relay's intact predicate, anchored to this installation's runtime root."""
    root = home() / "runtime" if runtime_root is None else runtime_root
    return runtime_selection.runtime_target_problem(target, root) is None


def find_repair_target() -> Path | None:
    """Select the committed update target, then newest verified eligible ``daecore-*/``.

    Mtime (not version-string) ordering is intentional — mtime reflects
    install-completion time; a partial install with a high version lex
    but stale mtime would otherwise be picked over a successful older
    install.

    With no committed managed evidence, uncommitted candidates are ignored.
    """
    return runtime_selection.select_runtime(home(), skip_current=True).target


def health() -> RuntimeHealth:
    """Composite snapshot — best-effort, not consistent.

    Best-effort snapshot only — five separate IO reads, no cross-read
    locking. Callers needing coherence call twice and compare.

    State resolution order — earlier branches win. A missing pointer in a
    fresh installation resolves to DOWN without a pid file or ORPHAN with one.
    Committed managed evidence with a missing, escaping or incomplete current
    target is BROKEN, even when selection can find a usable fallback. DRAINING
    is checked next, gated by a successor-check: the drain sentinel
    only counts when no fresh lock holder has taken over. A stale pid
    file paired with a fresh lock owner reports ORPHAN. STARTING covers
    the lock-held-without-pid window. UP requires the lock holder and
    pid file to agree. A pid file without a lock holder is the
    crash-without-cleanup form of ORPHAN. Everything else is DOWN.
    """
    # Imported at call time so a patch on daecore.daemon_lock.read_lock_owner
    # takes effect here.
    from daecore.daemon_lock import read_lock_owner

    lock_owner = read_lock_owner(home() / "daemon.lock")
    pid_state = _read_pid_state()
    target = current_target()
    rollback_tgt, rollback_error = _read_rollback()
    repair_tgt = find_repair_target()
    selection = runtime_selection.select_runtime(home())

    if selection.managed and (target is None or not is_managed_runtime(target)):
        state = RuntimeState.BROKEN
    elif target is None:
        state = RuntimeState.DOWN if pid_state is None else RuntimeState.ORPHAN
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
        has_rollback=rollback_tgt is not None and rollback_error is None,
        rollback_target=rollback_tgt,
        rollback_error=rollback_error,
        pid=pid_state[1] if pid_state is not None else None,
        has_repair_target=repair_tgt is not None,
        last_seen_ms_ago=last_seen_ms_ago,
    )


# === Write interface ==========================================================


def flip_to(target: Path) -> None:
    """Atomically flip ``runtime/current`` to ``target``; write rollback first.

    Dual-mode contract:

    - POSIX: ``os.symlink`` produces a real symlink.
    - Windows: a text-marker file whose body is the target path.

    Callers MUST NOT read ``runtime/current`` directly — use
    :func:`current_target` which handles both modes.

    Sequence: the prior target is captured via ``_read_pointer``, then
    ``current.rollback`` is written with the prior path, then the
    ``current`` pointer is flipped. If the process dies between the
    rollback-file write and the pointer flip, the marker names the
    still-current target; recovery decides by pointer observation, and a
    rollback aimed at that marker converges as a no-op. Harmless.

    Raises ``RuntimeError`` if ``target`` does not exist — fail-fast
    over silent BROKEN state.
    """
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect

    require_operation_authority(Authority.RUNTIME, Effect.REPLACE)
    if not file_probe.path_exists(target):
        raise RuntimeError(f"flip_to: target {target} does not exist")

    runtime_dir = home() / "runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    current = runtime_dir / "current"
    rollback = runtime_dir / "current.rollback"

    prior = _read_pointer(current)
    if prior is not None:
        if not atomic_write_bytes(rollback, (str(prior) + "\n").encode("utf-8")):
            raise RuntimeError(
                f"flip_to: could not durably record predecessor {prior}"
            )

    _flip_pointer(current, target)


def restore_current_target(target: Path | None) -> None:
    """Restore an exact runtime pointer during journal-led recovery.

    Unlike :func:`flip_to`, this does not create a new rollback candidate: it
    is the rollback. ``None`` restores the pre-managed-runtime state used by a
    first side-by-side migration. A concrete target must be a child of the
    managed runtime directory, but need not still exist: a failed repair must
    be able to restore the exact broken pointer it found rather than turn an
    already-broken predecessor into a failed restoration.
    """
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect

    require_operation_authority(Authority.RUNTIME, Effect.REPLACE)
    # Both sides through one path identity, so an extended-length spelling of
    # a managed target is never mistaken for one outside the runtime directory.
    runtime_dir = logical_path((home() / "runtime").resolve())
    current = runtime_dir / "current"
    rollback_path = runtime_dir / "current.rollback"
    if target is None:
        _unlink_durably(current)
        _unlink_durably(rollback_path)
        return
    try:
        resolved = logical_path(Path(target).resolve())
        resolved.relative_to(runtime_dir)
    except (OSError, ValueError) as exc:
        raise RuntimeError(
            f"restore_current_target: target is outside {runtime_dir}: {target}"
        ) from exc
    _flip_pointer(current, resolved)
    _unlink_durably(rollback_path)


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

    Tolerates concurrent deletion: OSError on any path op returns None. The
    reader is the relay's, so the spawn ladder and this owner agree on what a
    pointer says.
    """
    return runtime_selection.read_runtime_pointer(link)


def _read_rollback() -> tuple[Path | None, str | None]:
    """An absent marker is normal; damaged custody must remain visible."""
    rollback = home() / "runtime" / "current.rollback"
    try:
        value = rollback.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        # A dangling marker link is damaged custody, not an absent marker.
        try:
            rollback.lstat()
        except FileNotFoundError:
            return None, None
        except OSError as exc:
            return None, f"rollback marker could not be inspected ({exception_text.error_kind(exc)})"
        return None, "rollback marker points to a missing file"
    except (OSError, UnicodeError) as exc:
        return None, f"rollback marker could not be read ({exception_text.error_kind(exc)})"
    if not value:
        return None, "rollback marker is empty"
    target = Path(value)
    if not target.is_absolute():
        return None, "rollback marker does not name an absolute runtime path"
    try:
        target.stat()
    except (OSError, ValueError) as exc:
        return target, f"rollback marker's runtime is unavailable ({exception_text.error_kind(exc)})"
    return target, None


def _read_pid_state() -> tuple[str, int] | None:
    """Classified ``daemon.pid`` read via the one schema-aware parser.

    Returns ``(state, pid)`` with the parser's state; ``pid`` is 0 when the
    record carries none. None on missing / unparseable / empty.
    """
    from daecore.daemon.pidfile import read_pidfile

    try:
        parsed = read_pidfile(home() / "daemon.pid")
    except OSError:
        return None
    if parsed is None:
        return None
    return (parsed.state, parsed.pid if parsed.pid is not None else 0)


def _read_heartbeat_ms_ago() -> int | None:
    """Compute ``daemon.last_seen`` staleness in ms; None if missing/unparseable.

    Surfaces the raw signal only — :class:`RuntimeState` does NOT fold
    heartbeat staleness into state resolution. The staleness threshold
    is owned elsewhere; consumers decide what counts as too old.
    """
    heartbeat_path = home() / "daemon.last_seen"
    if not file_probe.path_exists(heartbeat_path):
        return None
    try:
        last_ts = float(heartbeat_path.read_text().strip())
    except (ValueError, OSError):
        return None
    return int((time.time() - last_ts) * 1000)


def _flip_pointer(link: Path, target: Path) -> None:
    """Atomic flip via tmp + ``os.replace``.

    POSIX publishes a symlink. Windows always publishes a text marker holding
    the target, even where symlinks are allowed: ``os.replace`` cannot
    overwrite a directory symlink there, and reading one back spells its
    target with a ``\\\\?\\`` prefix that ordinary path comparisons reject.
    """
    from daecore.operation_files import WorkArea
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect

    require_operation_authority(Authority.RUNTIME, Effect.REPLACE)
    with WorkArea.for_publication(home(), link).allocate('runtime-pointer', reason='runtime pointer publication finished') as work:
        tmp = work.payload
        if sys.platform == "win32":
            with tmp.open("wb") as handle:
                handle.write(str(target).encode("utf-8"))
                handle.flush()
                os.fsync(handle.fileno())
        else:
            os.symlink(target, tmp)
        replace_file(tmp, link)
        sync_parent(link)


def _unlink_durably(path: Path) -> None:
    """Remove one pointer artifact and persist its directory entry."""
    try:
        path.unlink()
    except FileNotFoundError:
        return
    sync_parent(path)


__all__ = [
    "require_relocation_execution",
    "relocation_runtimes",
    "runtime_relocation_changes",
    "runtime_copy_exclusions",
    "RuntimeState",
    "RuntimeHealth",
    "enroll_runtime",
    "prepare_runtime_candidate",
    "record_runtime_outcome",
    "current_target",
    "pointer_target",
    "observe_runtime_artifacts",
    "is_managed_runtime",
    "find_repair_target",
    "health",
    "flip_to",
    "restore_current_target",
    "ArtifactState",
    "RuntimeArtifacts",
    "RuntimeCustodyError",
    "SEED_ENV_VAR",
    "SeedDrift",
    "SeedLauncherStatus",
    "artifact_currency",
    "can_remove_command_in_process",
    "detect_seed_drift",
    "inspect_seed_launcher",
    "launcher_conflict_hint",
    "launcher_removal_command",
    "matches_native_relay",
    "native_relay_command",
    "publish_native_relay",
    "publish_relay",
    "publish_seed_launcher",
    "publish_selected_relay",
    "refresh_seed_launcher",
    "recorded_seed_venv",
    "relay_source",
    "remove_launcher_package",
    "running_relay_source",
    "seed_launcher_from_path",
    "selected_native_relay",
    "selected_relay_source",
]
