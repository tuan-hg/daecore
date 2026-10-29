"""Runtime switch steps shared by the update transaction and activation.

The update lock's path, candidate executables, flip and rollback events, runtime retirement, restart,
the activated-daemon check, and the outcome they report.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import stat
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from packaging.version import InvalidVersion, Version

from daecore import file_probe, paths, runtime_use
from daecore.daemon.maintenance.events import emit_maintenance_event
from daecore.filesystem_walk import logical_path
from daecore.operations.contract import Authority, Effect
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


def profile_payload_matches(actual: dict, expected: dict) -> bool:
    """Compare profile authority while allowing recovery's write timestamp."""
    left = dict(actual)
    right = dict(expected)
    left.pop("updated_at", None)
    right.pop("updated_at", None)
    return left == right


def _same_public_version(actual: str, expected: str) -> bool:
    """Compare installed package releases while ignoring build-local labels."""
    try:
        return Version(Version(actual).public) == Version(Version(expected).public)
    except InvalidVersion:
        return False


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


_RUNTIME_RETIREMENT_SCHEMA_VERSION = 1


_RUNTIME_GROUP_SIZE = 16


# Bounded so a retained intent's record stays well inside the work control limit.
_RUNTIME_WAIT_REASON_CHARS = 1024


def gc_runtimes(runtime_root: Path, *, keep: set[Path]) -> list[str]:
    """Retire unselected ``runtime/daecore-*`` dirs right after an update commits.

    The update transaction holds the update lock, so this skips the lock and
    transition checks of :func:`collect_runtime_artifacts`; both run the same
    retirement pass. The old daemon is often still exiting at this point, so a
    busy runtime stays planned for scheduled maintenance. Returns the outcomes
    that did not remove a runtime, as notes for the update record."""
    runtime_root = Path(runtime_root).absolute()
    try:
        root_info = runtime_root.lstat()
    except FileNotFoundError:
        return []
    except OSError as exc:
        return [f'{runtime_root}: {exc}']
    try:
        if not stat.S_ISDIR(root_info.st_mode) or getattr(root_info, 'st_file_attributes', 0) & 0x400:
            return [str(runtime_root)]
        results = _retire_unselected_runtimes(runtime_root.parent, root_info, keep=keep)
        return [f'{result.path}: {result.reason}' for result in results if result.status not in {'removed', 'absent'}]
    except (OSError, RuntimeError) as exc:
        # Protection uncertainty prevents deletion, not the reporting of a
        # successfully committed activation. Scheduled collection retries saved
        # intents; a later successful update can authorize new retirements.
        return [f'{runtime_root}: {exc}']


def _retire_unselected_runtimes(home: Path, root_info: os.stat_result, *, keep=()) -> list:
    """Retry saved retirement intents, then plan every other unselected runtime.

    The selected and pending runtimes, and ``keep``, are protected. A runtime
    named by a saved intent is not planned again in the same pass, even when
    that intent was just cancelled because the selection changed: the next
    scheduled pass, at most five minutes later, plans it against the current
    selection. Unreadable protection raises, so nothing is planned."""
    from daecore.daemon.runtime import pointer_target
    from daecore.operation_files import WorkError, WorkResult

    root = home / 'runtime'
    selected = pointer_target(root)
    if selected is None and file_probe.path_exists(root / 'current', follow_symlinks=False):
        raise WorkError('runtime pointer is unreadable; retirement is deferred')
    # One path identity on both sides: an extended-length spelling of the
    # selected runtime must never leave it unprotected.
    protected = {logical_path(path.resolve()) for path in (*keep, selected, durable_pending_target(home))
                 if path is not None}
    deadline = time.monotonic() + 2.0
    results, pending_names, complete = _retry_runtime_retirements(home, deadline)
    if not complete:
        return results
    candidates = []
    with os.scandir(root) as children:
        for count, child in enumerate(children):
            if count >= 4096 or time.monotonic() >= deadline:
                results.append(WorkResult(root, 'deferred', 'runtime inventory budget exhausted'))
                break
            path = root / child.name
            if (child.name.startswith('daecore-') and child.name not in pending_names
                    and logical_path(path.resolve()) not in protected):
                candidates.append(path)
    results.extend(_release_runtime_trees(
        home, tuple(candidates), root_identity=(root_info.st_dev, root_info.st_ino), deadline=deadline,
    ))
    return results


def _release_runtime_trees(home: Path, paths: tuple[Path, ...], *, root_identity: tuple[int, int], deadline: float):
    from daecore._exclusive_lock import LockHeldError
    from daecore.inference.profile import ProfileStateError
    from daecore.operation_files import WorkArea, WorkError, WorkResult

    root = home / 'runtime'
    results = []
    if not paths:
        return ()
    jobs = []
    try:
        area = WorkArea.for_publication(home, root / 'current')
        for start in range(0, len(paths), _RUNTIME_GROUP_SIZE):
            if time.monotonic() >= deadline:
                results.append(WorkResult(root, 'deferred', 'runtime retirement budget reached'))
                break
            members = []
            for path in paths[start:start + _RUNTIME_GROUP_SIZE]:
                try:
                    info = path.lstat()
                    if (path.parent != root or not _runtime_retirement_name(path.name) or not stat.S_ISDIR(info.st_mode)
                            or getattr(info, 'st_file_attributes', 0) & 0x400):
                        results.append(WorkResult(path, 'retained', 'runtime entry is outside its physical owner boundary'))
                        continue
                    if runtime_use.runtime_use_record(path) is None:
                        results.append(WorkResult(path, 'retained', 'runtime has no tracked process-use protocol; automatic retirement is blocked'))
                        continue
                    members.append([path.name, info.st_dev, info.st_ino])
                except FileNotFoundError:
                    results.append(WorkResult(path, 'absent', 'runtime was already removed'))
                except OSError as exc:
                    results.append(WorkResult(path, 'failed', str(exc)))
            if not members:
                continue
            selected = _runtime_retirement_selection(root)
            reference = json.dumps({'schema': _RUNTIME_RETIREMENT_SCHEMA_VERSION, 'root': root_identity,
                                    'selected': selected, 'members': members})
            with area.allocate('runtime-prune', state='resumable', reason='runtime retirement is awaiting its final rename',
                               reference=reference, cleanup_on_exit=False, timeout=0) as work:
                jobs.append(work.path)
                results.extend(_retire_runtime_group(home, work, deadline=deadline))
        for path in jobs:
            if time.monotonic() >= deadline:
                results.append(WorkResult(path, 'deferred', 'runtime removal budget reached'))
                break
            results.append(area.collect_released(path, seconds=deadline - time.monotonic()))
    except (OSError, WorkError, LockHeldError, ProfileStateError) as exc:
        results.append(WorkResult(root, 'deferred' if isinstance(exc, LockHeldError) else 'failed', str(exc)))
    return tuple(results)


def _runtime_retirement_name(name):
    return isinstance(name, str) and len(name) <= 240 and re.fullmatch(r'daecore-[A-Za-z0-9](?:[A-Za-z0-9._+-]*[A-Za-z0-9])?', name) is not None


def _runtime_retirement_selection(root):
    """Distinguish an unchanged selection from leaving it and selecting it again."""
    from daecore.daemon.runtime import pointer_target
    from daecore.operation_files import WorkError

    pointer = root / 'current'
    try:
        before = pointer.lstat()
    except FileNotFoundError:
        if pointer_target(root) is None:
            return None
        raise WorkError('runtime selection changed during retirement') from None
    selected = pointer_target(root)
    after = pointer.lstat()
    identity = (before.st_dev, before.st_ino, before.st_mtime_ns, before.st_size)
    if selected is None or identity != (after.st_dev, after.st_ino, after.st_mtime_ns, after.st_size):
        raise WorkError('runtime selection is unreadable or changed during retirement')
    return [str(selected), *identity]


def _runtime_retirement_intent(group):
    from daecore.operation_files import WorkError

    try:
        intent = json.loads(group.reference)
    except (ValueError, TypeError) as exc:
        raise WorkError('runtime retirement reference is unreadable') from exc
    if (not isinstance(intent, dict) or set(intent) != {'schema', 'root', 'selected', 'members'}
            or type(intent['schema']) is not int or intent['schema'] != _RUNTIME_RETIREMENT_SCHEMA_VERSION
            or not isinstance(intent['root'], list) or len(intent['root']) != 2
            or any(type(value) is not int or value < 0 for value in intent['root'])
            or intent['selected'] is not None and (
                not isinstance(intent['selected'], list) or len(intent['selected']) != 5
                or not isinstance(intent['selected'][0], str) or not Path(intent['selected'][0]).is_absolute()
                or any(type(value) is not int or value < 0 for value in intent['selected'][1:]))
            or not isinstance(intent['members'], list) or not 0 < len(intent['members']) <= _RUNTIME_GROUP_SIZE):
        raise WorkError('runtime retirement reference has an invalid format')
    names = set()
    for member in intent['members']:
        if (not isinstance(member, list) or len(member) != 3 or not _runtime_retirement_name(member[0])
                or member[0] in names or any(type(value) is not int or value < 0 for value in member[1:])):
            raise WorkError('runtime retirement contains an invalid file identity')
        names.add(member[0])
    return intent


def _retire_runtime_group(home, group, *, deadline):
    """Retry exact directory identities recorded before the first rename."""
    from daecore.inference.model.cache import release_retired_runtime_lease
    from daecore.operation_files import WorkError, WorkResult
    from daecore.testing.crashpoints import crashpoint

    intent = _runtime_retirement_intent(group)
    group.payload.mkdir(exist_ok=True)
    payload_info = group.payload.lstat()
    if not stat.S_ISDIR(payload_info.st_mode) or getattr(payload_info, 'st_file_attributes', 0) & 0x400:
        raise WorkError('runtime retirement payload was replaced or linked')
    root = home / 'runtime'
    results = []
    remaining = []
    blockers = []
    detached = False
    for name, device, inode in intent['members']:
        path, destination = root / name, group.payload / name
        try:
            # Detachment already proved this member disposable. A later
            # selection may cancel attached members, but cannot erase the
            # retry input needed to finish its model lease and gate release.
            if file_probe.path_exists(destination, follow_symlinks=False):
                info = destination.lstat()
                if (not stat.S_ISDIR(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400
                        or (info.st_dev, info.st_ino) != (device, inode)):
                    raise WorkError('staged runtime identity changed')
                with runtime_use.RuntimeUsePin(destination, exclusive=True, home=home) as pin:
                    release_retired_runtime_lease(path, detached=destination, pin=pin)
                    pin.retire_gate(destination)
                detached = True
                continue
            selected = _runtime_retirement_selection(root)
            if selected != intent['selected']:
                results.append(WorkResult(path, 'deferred', 'the runtime selection changed after this retirement '
                                                            'was planned; the next maintenance pass plans it again'))
                continue
            pending = durable_pending_target(home)
            if (selected is not None and path.resolve() == Path(selected[0]).resolve()
                    or pending is not None and path.resolve() == pending.resolve()):
                results.append(WorkResult(path, 'retained', 'the current or pending activation cancelled this retirement'))
                continue
            try:
                parent = root.lstat()
            except FileNotFoundError:
                results.append(WorkResult(path, 'absent', 'the released runtime directory is already absent'))
                continue
            if (not stat.S_ISDIR(parent.st_mode) or getattr(parent, 'st_file_attributes', 0) & 0x400
                    or (parent.st_dev, parent.st_ino) != tuple(intent['root'])):
                raise WorkError('runtime directory changed during retirement')
            try:
                info = path.lstat()
            except FileNotFoundError:
                results.append(WorkResult(path, 'absent', 'the released runtime is already absent'))
                continue
            if (not stat.S_ISDIR(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400
                    or (info.st_dev, info.st_ino) != (device, inode)):
                results.append(WorkResult(path, 'changed', 'the retired directory was replaced; its successor is preserved'))
                continue
            if time.monotonic() >= deadline:
                remaining.append([name, device, inode])
                blockers.append(f'{name}: this pass reached its time budget')
                results.append(WorkResult(path, 'deferred', 'runtime retirement budget reached'))
                continue
            # The exclusive pin closes admission before the final dependency
            # check. A pointer check or process-list snapshot alone cannot.
            with runtime_use.RuntimeUsePin(path, exclusive=True) as pin:
                if (_runtime_retirement_selection(root) != intent['selected']
                        or durable_pending_target(home) is not None
                        or file_probe.path_exists(root / 'current.rollback', follow_symlinks=False)
                        or runtime_use.runtime_directory_identity(path) != (device, inode)):
                    raise WorkError('runtime selection or recovery dependencies changed before retirement')
                path.rename(destination)
                detached = True
                crashpoint('runtime-prune-detached')
                release_retired_runtime_lease(path, detached=destination, pin=pin)
                pin.retire_gate(destination)
        except (OSError, WorkError) as exc:
            remaining.append([name, device, inode])
            blockers.append(f'{name}: {exc}')
            results.append(WorkResult(path, 'retained', f'runtime retirement is blocked: {exc}'))
    if remaining:
        # Status shows this reason, so the operator sees what still holds
        # each runtime, such as a process that has not exited yet.
        reason = 'runtime retirement retries every maintenance pass; waiting for ' + '; '.join(blockers)
        group.retain('resumable', reason=reason[:_RUNTIME_WAIT_REASON_CHARS],
                     reference=json.dumps({**intent, 'members': remaining}))
    elif detached:
        group.release(reason='runtime retirement finished; the detached installations are disposable')
    else:
        group.release(reason='runtime retirement was cancelled before any installation was detached')
    return tuple(results)


def _retry_runtime_retirements(home, deadline):
    """Retry existing intents before allocating more work for the same files."""
    from daecore._exclusive_lock import LockHeldError
    from daecore.inference.profile import ProfileStateError
    from daecore.operation_files import WorkArea, WorkError, WorkResult

    primary = WorkArea(home)
    results, pending_names = [], set()
    complete = True
    try:
        for area in (primary, *primary.publication_areas()):
            if not file_probe.path_exists(area.root):
                continue
            with os.scandir(area.root) as groups:
                for entry in groups:
                    if time.monotonic() >= deadline:
                        results.append(WorkResult(area.root, 'deferred', 'runtime retirement retry budget reached'))
                        return results, pending_names, False
                    if not re.fullmatch(r'runtime-prune-[0-9a-f]{32}', entry.name):
                        continue
                    path = area.root / entry.name
                    try:
                        if area.retention(path) == 'ready':
                            results.append(area.collect_released(path, seconds=deadline - time.monotonic()))
                            continue
                        with area.open(path, timeout=0) as group:
                            intent = _runtime_retirement_intent(group)
                            results.extend(_retire_runtime_group(home, group, deadline=deadline))
                            # A partially detached batch may still name files
                            # at the source. Never allocate duplicate intents.
                            pending_names.update(member[0] for member in intent['members'])
                        if group.cleanup is not None:
                            results.append(group.cleanup)
                    except FileNotFoundError:
                        continue
                    except (OSError, WorkError, LockHeldError, ProfileStateError) as exc:
                        complete = False
                        results.append(WorkResult(path, 'deferred' if isinstance(exc, LockHeldError) else 'failed', str(exc)))
    except (OSError, WorkError) as exc:
        complete = False
        results.append(WorkResult(primary.root, 'failed', f'runtime retirement inspection: {exc}'))
    return results, pending_names, complete


def collect_runtime_artifacts(home: Path):
    """Retire unselected environments once their admitted processes have exited.

    Scheduled maintenance runs this every five minutes, so an old runtime the
    update could not retire while its daemon was still exiting goes soon after
    its last process ends. Runs the same pass as :func:`gc_runtimes` after
    taking the transition locks the update already holds."""
    from daecore.held_lock import acquire_held_lock
    from daecore.operation_files import WorkResult
    from daecore.operations.context import require_operation_authority

    require_operation_authority(Authority.RECOVERY_ARTIFACT, Effect.DESTROY)
    home = Path(home).absolute()
    root = home / 'runtime'
    try:
        root_info = root.lstat()
    except FileNotFoundError:
        root_info = None
        if not file_probe.path_exists(home / 'work'):
            return ()
    except OSError as exc:
        return (WorkResult(root, 'failed', str(exc)),)
    if root_info is not None and (not stat.S_ISDIR(root_info.st_mode) or getattr(root_info, 'st_file_attributes', 0) & 0x400):
        return (WorkResult(root, 'failed', 'runtime directory was replaced or linked'),)
    with contextlib.ExitStack() as locks:
        for path in (update_lock_path(home), home / 'runtime-update.lock'):
            lock = acquire_held_lock(path, purpose='retired-runtime-cleanup')
            if lock is None:
                return (WorkResult(root, 'deferred', 'a runtime transition is active'),)
            locks.enter_context(lock)
        if any(file_probe.path_exists(path, follow_symlinks=False) for path in (home / 'runtime-update.json', root / 'current.rollback')):
            return (WorkResult(root, 'retained', 'a runtime transition still has recovery references'),)
        try:
            if root_info is None:
                # Detached installations can outlive their source directory.
                return tuple(_retry_runtime_retirements(home, time.monotonic() + 2.0)[0])
            return tuple(_retire_unselected_runtimes(home, root_info))
        except (OSError, RuntimeError) as exc:
            return (WorkResult(root, 'failed', str(exc)),)


def retire_candidate_runtime(path: Path) -> bool:
    """Use the retirement owner even for a failed or abandoned candidate."""
    try:
        if not file_probe.path_exists(path, follow_symlinks=False):
            return True
        root = Path(path).absolute().parent
        identity = runtime_use.runtime_directory_identity(root)
        results = _release_runtime_trees(root.parent, (Path(path).absolute(),),
                                         root_identity=identity, deadline=time.monotonic() + 2.0)
        return not file_probe.path_exists(path, follow_symlinks=False) and all(
            result.status in {'removed', 'absent'} for result in results)
    except (OSError, RuntimeError):
        return False


def _emit_flip_event(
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


def _emit_rollback_event(
    *,
    target_dir: object,
    prior_dir: object,
) -> None:
    """Record a verified predecessor restoration to daemon_events.jsonl.

    Best-effort diagnostic evidence, like :func:`_emit_flip_event`: the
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


def durable_pending_target(home: Path | None = None) -> Path | None:
    """The staged pending candidate's runtime dir, protected from collection.

    Raises when the pending state cannot be read: collection is the one
    destructive step of a commit, so an unreadable protection list must skip
    collection rather than proceed without it.
    """
    from daecore.inference import profile as execution_profile

    record = execution_profile.load_state(home).record
    if record is None or record.pending is None:
        return None
    target = record.pending.get("runtime_target")
    return Path(str(target)) if target else None


__all__ = [
    "ActivationOutcome",
    "candidate_exe",
    "durable_pending_target",
    "gc_runtimes",
    "profile_payload_matches",
    "restart_runtime_daemon",
    "update_lock_path",
    "verify_activated_daemon",
]
