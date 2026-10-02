"""Runtime staging for updates, and the daemon and runtime steps around it.

Normal update stages an inert candidate here, then synchronously dispatches its
versioned request to ``update_transaction``. The candidate owns the maintenance
fence, canonical checkpoint, data convergence, decision, and reopening.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import stat
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from packaging.version import InvalidVersion, Version

from daecore import paths
from daecore.operations.contract import Authority, Effect

#: Every authority a runtime/index pair move exercises: the runtime pointer
#: and the index generation are replaced, and the relay and launcher seed the
#: activation republishes are host integration.
TRANSITION_AUTHORITY_CLAIMS: tuple[tuple[Authority, Effect], ...] = (
    (Authority.RUNTIME, Effect.REPLACE),
    (Authority.INDEX_GENERATION, Effect.REPLACE),
    (Authority.HOST_INTEGRATION, Effect.MUTATE),
)


def _transition_authority():
    """Require the caller's operation to permit every transition claim.

    Only the update command moves the runtime/index pair, and its operation
    permits every claim in :data:`TRANSITION_AUTHORITY_CLAIMS`.
    """
    from daecore.operations.context import require_operation_authority

    for authority, effect in TRANSITION_AUTHORITY_CLAIMS:
        require_operation_authority(authority, effect)
    return contextlib.nullcontext()


class DowngradeRefusedError(RuntimeError):
    """The running daemon refused replacement by an older candidate runtime."""


def update_lock_path(home: Path | None = None) -> Path:
    """The update lock every runtime transition serializes on.

    Host launchers and relays refuse to spawn daemons while a live process
    owns this lock, so a transition never races a demand start against a
    half-moved runtime. The lock is OS-held for the owner's lifetime, which
    also makes it the liveness authority for the transition journal: a
    journal whose lock is free was left by a dead owner, regardless of
    whether its recorded pid has been recycled.
    """
    return (home if home is not None else paths.home()) / "update.lock"


def _paths_match(candidate: str | None, target: Path | None) -> bool:
    if not candidate or target is None:
        return False
    try:
        return Path(candidate).resolve() == Path(target).resolve()
    except OSError:
        return False


# === Profile records ==========================================================


def _profile_payload_matches(actual: dict, expected: dict) -> bool:
    """Compare profile authority while allowing recovery's write timestamp."""
    left = dict(actual)
    right = dict(expected)
    left.pop("updated_at", None)
    right.pop("updated_at", None)
    return left == right


# === Daemon control ==========================================================


def request_daemon_stop(*, replacement_version: str | None = None) -> bool:
    """Stop the daemon only after pidfile and live health prove one identity.

    A pidfile PID alone is not process ownership: after a crash the operating
    system may reuse it for an unrelated process. The current and
    promotion-handoff pidfile shapes therefore have to agree with a live
    Daecore health response, including the PID, before a signal is sent.

    ``replacement_version`` is the validated identity of the runtime this
    stop clears the way for. When supplied, it rides the versioned admin
    replacement request and is checked twice: against the pidfile's recorded
    daemon version before any drain, and by the daemon itself before it
    honors the drain. A strictly older candidate raises
    :class:`DowngradeRefusedError` with the daemon untouched. A restoration
    stop passes ``None`` — recovering the journaled predecessor is transaction
    recovery under this owner's authority, not a candidate replacement claim.
    """
    from daecore import relay
    from daecore.daemon import process_control as control
    from daecore.daemon.pidfile import read_pidfile, remove_pidfile

    pidfile = paths.home() / "daemon.pid"
    record = read_pidfile(pidfile)
    if (
        record is None
        or record.kind != "current"
        or record.pid is None
        or record.pid <= 0
    ):
        # Missing metadata is harmless only when the managed endpoint is also
        # absent. A live listener that cannot be tied to a process must block
        # activation; status intentionally hides untrusted listeners, so the
        # caller's later `alive` check cannot make this distinction here.
        try:
            _url, host, port, explicit = control.resolve_endpoint()
        except (TypeError, ValueError, OSError):
            return False
        if not explicit and relay.tcp_alive(host, port):
            # No verb of this runtime terminates a process it cannot tie to
            # the pidfile, so the remedy is the runtime that started it.
            raise RuntimeError(
                f"{host}:{port} is live but daemon ownership cannot be proven "
                "from the installation pidfile; stop that daemon with the "
                "runtime that started it, then update again"
            )
        return False
    try:
        host = str(record.fields["host"])
        raw_port = record.fields["port"]
        if isinstance(raw_port, bool):
            raise ValueError("boolean port")
        port = int(raw_port)
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(
            "daemon pidfile does not carry a valid endpoint; run "
            "`daecore restart` before updating"
        ) from exc
    if not host or not (0 < port <= 65535):
        raise RuntimeError(
            "daemon pidfile does not carry a valid endpoint; run "
            "`daecore restart` before updating"
        )
    recorded_version = record.fields.get("version")
    if replacement_version:
        try:
            candidate_version = Version(replacement_version)
        except InvalidVersion as exc:
            raise RuntimeError(
                f"candidate runtime version is invalid: {replacement_version!r}"
            ) from exc
        if isinstance(recorded_version, str) and recorded_version:
            try:
                running_version = Version(recorded_version)
            except InvalidVersion:
                # A partially imported daemon can publish ``unknown`` in its
                # diagnostic pidfile.  Defer that case to the authenticated
                # replacement endpoint instead of making repair impossible.
                running_version = None
            if running_version is not None and candidate_version < running_version:
                raise DowngradeRefusedError(
                    f"the running daemon is {recorded_version} and the candidate "
                    f"runtime is {replacement_version}; a replacement never selects "
                    "an older release. Publish and update to a newer release instead"
                )
    if not relay.tcp_alive(host, port):
        if control.process_alive(record.pid):
            raise RuntimeError(
                f"daemon pid {record.pid} is still alive without its listener; "
                "stop it before updating"
            )
        if not remove_pidfile(pidfile, expected_pid=record.pid):
            raise RuntimeError(
                "stale daemon pidfile changed ownership during cleanup; "
                "run `daecore restart` before updating"
            )
        return False
    health = control.daemon_health(host, port)
    if not relay.health_identifies_daecore(health):
        raise RuntimeError(
            f"{host}:{port} is live but does not prove Daecore identity; no "
            "process was stopped and the runtime was not activated"
        )
    try:
        raw_health_pid = health["pid"]
        if isinstance(raw_health_pid, bool) or int(raw_health_pid) != record.pid:
            raise ValueError("pid mismatch")
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(
            "daemon health and pidfile identify different processes; no "
            "process was stopped and the runtime was not activated"
        ) from exc
    drain = control.request_replacement(
        host, port, expected_pid=record.pid, target_version=replacement_version,
    )
    if drain == "unproven":
        raise RuntimeError(
            "daemon identity could not be authenticated; no process was "
            "stopped and the runtime was not activated"
        )
    if drain == "refused":
        claimed = (
            f"the older candidate runtime {replacement_version}"
            if replacement_version
            else "a replacement carrying no version claim"
        )
        raise DowngradeRefusedError(
            f"the running daemon refused replacement by {claimed}; no "
            "process was stopped and the runtime was not activated"
        )
    if not control.terminate(record.pid):
        raise RuntimeError(f"daemon pid {record.pid} did not terminate")
    if not control.wait_for_endpoint_down(host, port):
        raise RuntimeError(f"{host}:{port} remained live after daemon shutdown")
    # A forced process exit cannot run the daemon's own finally block. Remove
    # only the record still owned by that stopped PID; a concurrent successor
    # must never lose its publication.
    if not remove_pidfile(pidfile, expected_pid=record.pid):
        raise RuntimeError("daemon pidfile changed ownership during shutdown")
    return True


def _same_public_version(actual: str, expected: str) -> bool:
    """Compare installed package releases while ignoring build-local labels."""
    try:
        return Version(Version(actual).public) == Version(Version(expected).public)
    except InvalidVersion:
        return False


def _current_runtime_version(seams: ActivationSeams, target: Path) -> str | None:
    """Read package metadata, then the exact-target committed update receipt."""
    observed = seams.runtime_version(target)
    if observed is not None:
        return observed
    from daecore.daemon import update as daemon_update

    try:
        receipt = daemon_update.read_update_state()
    except (OSError, daemon_update.UpdateStateError, ValueError):
        return None
    if receipt is None or not _paths_match(receipt.runtime_target, target):
        return None
    return receipt.installed_version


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
    triggers a full automatic restoration of a runtime that installed
    successfully.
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
    candidate_python = _candidate_exe(candidate_root, "python")
    probe_code = (
        "import json\n"
        "from daecore.daemon.status import build_snapshot\n"
        "print(json.dumps(build_snapshot(), sort_keys=True))\n"
    )
    env = {**os.environ}
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)

    for attempt in range(5):
        if attempt:
            time.sleep(3.0)
        try:
            probe = subprocess.run(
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


def gc_runtimes(runtime_root: Path, *, keep: set[Path]) -> list[str]:
    """Remove stale ``runtime/daecore-*`` dirs, keeping ``keep``.

    Retired directories share one leased work group, so deletion has one
    bounded pass even when several old installations remain. Windows may refuse a rename while a
    process still imports from that runtime; POSIX permits it, so the
    transaction separately retains its immediate predecessor for one later
    successful commit. Residue from a prior rename-then-crash is retried on
    every collection. Returns paths that could not be reclaimed."""
    from daecore.daemon.runtime import pointer_target
    from daecore.work import WorkError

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
        keep_resolved = {p.resolve() for p in keep if p is not None}
        selected = pointer_target(runtime_root)
        if selected is None and os.path.lexists(runtime_root / 'current'):
            raise WorkError('runtime pointer is unreadable; retirement is deferred')
        pending = durable_pending_target(runtime_root.parent)
        keep_resolved.update(path.resolve() for path in (selected, pending) if path is not None)
        deadline = time.monotonic() + 2.0
        results, pending_names, complete = _retry_runtime_retirements(runtime_root.parent, deadline)
        candidates = []
        if complete:
            with os.scandir(runtime_root) as children:
                for count, child in enumerate(children):
                    if count >= 4096 or time.monotonic() >= deadline:
                        from daecore.work import WorkResult

                        results.append(WorkResult(runtime_root, 'deferred', 'runtime inventory budget exhausted'))
                        break
                    path = runtime_root / child.name
                    if (child.name.startswith('daecore-') and child.name not in pending_names
                            and path.resolve() not in keep_resolved):
                        candidates.append(path)
        results.extend(_release_runtime_trees(
            runtime_root.parent, tuple(candidates), root_identity=(root_info.st_dev, root_info.st_ino),
            deadline=deadline,
        ))
        return [str(result.path) for result in results if result.status not in {'removed', 'absent'}]
    except (OSError, RuntimeError) as exc:
        # Protection uncertainty prevents deletion, not the reporting of a
        # successfully committed activation. Scheduled collection retries saved
        # intents; a later successful update can authorize new retirements.
        return [f'{runtime_root}: {exc}']


def _release_runtime_trees(home: Path, paths: tuple[Path, ...], *, root_identity: tuple[int, int], deadline: float):
    from daecore._exclusive_lock import LockHeldError
    from daecore.inference.profile import ProfileStateError
    from daecore.work import WorkArea, WorkError, WorkResult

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
    from daecore.work import WorkError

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
    from daecore.work import WorkError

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
    from daecore.testing.crashpoints import crashpoint
    from daecore.work import WorkError, WorkResult

    intent = _runtime_retirement_intent(group)
    group.payload.mkdir(exist_ok=True)
    payload_info = group.payload.lstat()
    if not stat.S_ISDIR(payload_info.st_mode) or getattr(payload_info, 'st_file_attributes', 0) & 0x400:
        raise WorkError('runtime retirement payload was replaced or linked')
    root = home / 'runtime'
    results = []
    remaining = []
    for name, device, inode in intent['members']:
        path, destination = root / name, group.payload / name
        try:
            selected = _runtime_retirement_selection(root)
            if selected != intent['selected']:
                group.release(reason='a later runtime selection cancelled the remaining retirements')
                return (*results, WorkResult(root, 'retained', 'a later runtime selection owns the remaining directories'))
            pending = durable_pending_target(home)
            if (selected is not None and path.resolve() == Path(selected[0]).resolve()
                    or pending is not None and path.resolve() == pending.resolve()):
                results.append(WorkResult(path, 'retained', 'the current or pending activation cancelled this retirement'))
                continue
            if os.path.lexists(destination):
                info = destination.lstat()
                if (not stat.S_ISDIR(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400
                        or (info.st_dev, info.st_ino) != (device, inode)):
                    raise WorkError('staged runtime identity changed')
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
                results.append(WorkResult(path, 'deferred', 'runtime retirement budget reached'))
                continue
            path.rename(destination)
            crashpoint('runtime-prune-detached')
        except (OSError, WorkError) as exc:
            remaining.append([name, device, inode])
            results.append(WorkResult(path, 'failed', str(exc)))
    if remaining:
        group.retain('resumable', reason='runtime retirement is awaiting its final rename',
                     reference=json.dumps({**intent, 'members': remaining}))
    else:
        group.release(reason='runtime retirement finished; the detached installations are disposable')
    return tuple(results)


def _retry_runtime_retirements(home, deadline):
    """Retry existing intents before allocating more work for the same files."""
    from daecore._exclusive_lock import LockHeldError
    from daecore.inference.profile import ProfileStateError
    from daecore.work import WorkArea, WorkError, WorkResult

    primary = WorkArea(home)
    results, pending_names = [], set()
    complete = True
    try:
        for area in (primary, *primary.publication_areas()):
            if not area.root.exists():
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
    """Retry retired runtime removal; selecting live predecessors stays in update."""
    from daecore.held_lock import acquire_held_lock
    from daecore.operations.context import require_operation_authority
    from daecore.work import WorkResult

    require_operation_authority(Authority.RECOVERY_ARTIFACT, Effect.DESTROY)
    home = Path(home).absolute()
    root = home / 'runtime'
    try:
        root_info = root.lstat()
    except FileNotFoundError:
        root_info = None
        if not (home / 'work').exists():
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
        if any(os.path.lexists(path) for path in (home / 'runtime-update.json', root / 'current.rollback')):
            return (WorkResult(root, 'retained', 'a runtime transition still has recovery references'),)
        from daecore.daemon.runtime import pointer_target

        selected = pointer_target(root)
        if selected is None and os.path.lexists(root / 'current'):
            return (WorkResult(root, 'failed', 'runtime pointer is unreadable'),)
        deadline = time.monotonic() + 2.0
        results, pending_names, complete = _retry_runtime_retirements(home, deadline)
        if not complete or root_info is None:
            return tuple(results)
        candidates = []
        try:
            with os.scandir(root) as children:
                for count, child in enumerate(children):
                    if count >= 4096 or time.monotonic() >= deadline:
                        results.append(WorkResult(root, 'deferred', 'runtime inventory budget exhausted'))
                        break
                    if (child.name.startswith('daecore-') and child.name.endswith('.gc-tmp')
                            and child.name not in pending_names):
                        path = root / child.name
                        if selected is not None and path.resolve() == selected.resolve():
                            results.append(WorkResult(path, 'retained', 'the current pointer still selects this runtime'))
                            continue
                        candidates.append(path)
        except OSError as exc:
            results.append(WorkResult(root, 'failed', str(exc)))
        results.extend(_release_runtime_trees(home, tuple(candidates), root_identity=(root_info.st_dev, root_info.st_ino), deadline=deadline))
        return tuple(results)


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
    try:
        from daecore.observability.event_log import append_daemon_event

        append_daemon_event(
            "update.installed",
            "info",
            target_version=target_version,
            target_dir=str(target_dir),
            prior_dir=str(prior_dir) if prior_dir is not None else None,
        )
    except Exception:  # noqa: BLE001 untriaged
        pass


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
    try:
        from daecore.observability.event_log import append_daemon_event

        append_daemon_event(
            "update.rollback",
            "info",
            target_version=None,
            target_dir=str(target_dir),
            prior_dir=str(prior_dir) if prior_dir is not None else None,
        )
    except Exception:  # noqa: BLE001 untriaged
        pass


# === Transactions =============================================================


@dataclass(frozen=True)
class UpdateActivationRequest:
    """One resolved update transition, as planned by the CLI adapter.

    The CLI selects artifact, version, and operator options. The candidate
    resolves its own registered profile and data migrations.
    """

    target_version: str
    candidate_version: str
    requirement_version: str
    runtime_root: Path
    requested_mode: str
    requested_source: str
    skip_models: bool
    restart_daemon: bool
    predecessor_exe: str | None
    new_update_state: dict
    pip_install: Callable[[Path, str], None] | None = None
    explicit_accelerator: bool = False


@dataclass(frozen=True)
class ActivationOutcome:
    """Typed result of one runtime-activation transaction.

    ``status`` values and their guarantees:

    - ``committed`` — the new pair is active, verified, and durable; every
      transition-only artifact (the update record, the rollback marker) is
      cleared. Ordinary collection runs afterward while retaining the
      immediate predecessor for one later successful commit.
    - ``committed-incomplete`` — data is committed and admission reopened;
      startup or cleanup needs a forward retry. It cannot restore old data.
    - ``failed`` — the transition stopped before any authoritative change;
      the active pair never moved.
    - ``failed-restored`` — the transition failed after an authoritative
      change and the exact predecessor pair was restored (and, where a daemon
      had been running, restarted and verified).
    - ``restoration-failed`` — the transition failed AND automatic
      restoration could not complete; the update record remains, and
      re-running ``daecore update`` resumes recovery. This is never an
      ordinary failure and must never be rendered as one.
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


@dataclass(frozen=True)
class ActivationSeams:
    """Injection points for staging's process boundaries.

    Production defaults install and probe real runtimes; tests inject these
    to drive every failure class without a live system.
    """

    install: Callable | None = None
    validate_candidate: Callable | None = None
    runtime_version: Callable | None = None


def _noop_notify(kind: str, label: str, detail: str | None = None) -> None:
    return None


def _guarded_notify(notify):
    """Progress reporting must never abort a transaction mid-move.

    A notifier writes to a stream the transaction does not control; a closed
    pipe raising between a pointer flip and its verification would abandon
    authoritative state over a cosmetic failure. Interrupts still propagate —
    only ordinary exceptions are swallowed.
    """
    def _notify(kind: str, label: str, detail: str | None = None) -> None:
        try:
            notify(kind, label, detail)
        except Exception:  # noqa: BLE001 - reporting must not abort the move
            return None

    return _notify


def restart_runtime_daemon(exe: str) -> bool:
    """Start a verified daemon through ``exe restart``; True on success."""
    from daecore.subprocesses import no_window_kwargs

    env = {**os.environ}
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    try:
        return (
            subprocess.run(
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


def _resolved_seams(seams: ActivationSeams | None) -> ActivationSeams:
    from daecore.daemon import update as daemon_update
    from daecore.daemon.identity import runtime_version_for_install

    seams = seams or ActivationSeams()
    return ActivationSeams(
        install=seams.install or daemon_update.install_side_by_side,
        validate_candidate=(
            seams.validate_candidate or daemon_update.validate_runtime_candidate
        ),
        runtime_version=seams.runtime_version or runtime_version_for_install,
    )


def _candidate_exe(candidate: Path, name: str = "daecore") -> str:
    sub = "Scripts" if os.name == "nt" else "bin"
    suffix = ".exe" if os.name == "nt" else ""
    return str(candidate / sub / f"{name}{suffix}")


def _classify_current_pointer(runtime_root: Path) -> tuple[Path | None, str | None]:
    """Read and classify the current runtime pointer before any staging.

    Returns ``(target, refusal)``. A missing pointer is a valid first
    adoption. A pointer whose target escapes the runtime root is foreign; a
    pointer that resolves to itself is self-targeting; both refuse with the
    exact repair. A pointer whose target no longer exists is a repairable
    BROKEN state and proceeds — activation repairs it, and restoration
    restores the exact prior pointer bytes.
    """
    from daecore.daemon import runtime as runtime_mod

    pointer = runtime_root / "current"
    target = runtime_mod.pointer_target(runtime_root)
    if target is None:
        if pointer.exists() or pointer.is_symlink():
            return None, (
                "the runtime pointer exists but cannot be read; run "
                "`daecore doctor` before updating"
            )
        return None, None
    try:
        resolved = Path(target).resolve()
        if resolved == pointer.resolve():
            return target, (
                "the runtime pointer targets itself; run `daecore doctor` "
                "before updating"
            )
        resolved.relative_to(runtime_root.resolve())
    except ValueError:
        return target, (
            f"the runtime pointer targets {target}, outside the managed "
            "runtime directory; run `daecore doctor` before updating"
        )
    except OSError:
        return target, (
            "the runtime pointer could not be resolved; run `daecore doctor` "
            "before updating"
        )
    return target, None


def run_update_transition(
    request: UpdateActivationRequest,
    *,
    notify: Callable[[str, str, str | None], None] | None = None,
    seams: ActivationSeams | None = None,
    update_lock=None,
) -> ActivationOutcome:
    """Stage only, then let the exact candidate own fenced activation and data."""
    from daecore.daemon import update as daemon_update
    from daecore.daemon import update_transaction

    notify = _guarded_notify(notify or _noop_notify)
    resolved = _resolved_seams(seams)
    owns_lock = update_lock is None
    lock = update_lock or daemon_update.acquire_update_lock(update_lock_path())
    if lock is None:
        return ActivationOutcome('refused-busy', 'another update holds update.lock')
    try:
        if not lock.is_held or not _paths_match(str(lock.path), update_lock_path()):
            return ActivationOutcome('refused-state', 'the supplied update lock is not held')
        if update_transaction.active_path().exists():
            return update_transaction.recover_pending(update_lock=lock)
        with _transition_authority():
            from daecore.inference.profile import load_state_strict

            load_state_strict()
            if request.runtime_root.resolve() != (paths.home() / 'runtime').resolve():
                return ActivationOutcome('refused-state', 'candidate runtime root is outside this installation')
            current, refusal = _classify_current_pointer(request.runtime_root)
            if refusal:
                return ActivationOutcome('refused-state', refusal)
            if current is not None and current.exists():
                from daecore.daemon.version_policy import is_downgrade
                version = _current_runtime_version(resolved, current)
                if version is None:
                    return ActivationOutcome('refused-state', 'active package identity is unreadable')
                if is_downgrade(request.candidate_version, version):
                    return ActivationOutcome('refused-downgrade', f'the active runtime is {version}; candidate {request.candidate_version} is older')

            def validate(candidate):
                resolved.validate_candidate(candidate)
                version = resolved.runtime_version(candidate)
                if version is None or not _same_public_version(version, request.candidate_version):
                    raise RuntimeError('candidate package version does not match the selected artifact')
                provenance = daemon_update.update_state_from_payload(request.new_update_state)
                if not _paths_match(provenance.runtime_target, candidate) or not _same_public_version(provenance.installed_version, version):
                    raise RuntimeError('candidate provenance does not match its installed payload')
                update_transaction.verify_protocol(candidate)

            notify('stage', 'Installing the updated runtime', 'the current installation stays available')
            staged = resolved.install(
                target_version=request.target_version, requirement_version=request.requirement_version,
                runtime_root=request.runtime_root, pip_install=request.pip_install, validate=validate,
            )
            if staged.status == 'error' or staged.target_dir is None:
                return ActivationOutcome('failed', staged.detail)
            journal_id = update_transaction.prepare_request(
                request, staged.target_dir, explicit_accelerator=request.explicit_accelerator,
            )
        notify('stage', 'Starting the update', 'progress follows below')
        outcome = update_transaction.dispatch(update_lock=lock, journal_id=journal_id)
        return replace(outcome, reused_existing=staged.reused_existing)
    except Exception as exc:  # noqa: BLE001 untriaged
        return ActivationOutcome(
            'restoration-failed' if update_transaction.active_path().exists() else 'failed',
            f'{type(exc).__name__}: {exc}',
        )
    finally:
        if owns_lock:
            lock.release()


# === Pending runtime protection ===============================================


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
    "ActivationSeams",
    "DowngradeRefusedError",
    "UpdateActivationRequest",
    "durable_pending_target",
    "gc_runtimes",
    "request_daemon_stop",
    "restart_runtime_daemon",
    "run_update_transition",
    "update_lock_path",
    "verify_activated_daemon",
]
