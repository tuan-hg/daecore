"""The update flow before the candidate takes over: staging and the daemon stop.

Normal update stages an inert candidate here, then synchronously dispatches its
versioned request to ``update.transaction``. The candidate owns the maintenance
fence, canonical checkpoint, data convergence, decision, and reopening.
"""
from __future__ import annotations

import contextlib
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from daecore import file_probe, paths
from daecore.daemon import runtime_switch
from daecore.operations.contract import Authority, Effect
from daecore.relay_support import processes

#: Every authority a runtime/index pair move exercises: the runtime pointer
#: and the index generation are replaced, and the relay and launcher seed the
#: update republishes are host integration.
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


def _paths_match(candidate: str | None, target: Path | None) -> bool:
    if not candidate or target is None:
        return False
    try:
        return Path(candidate).resolve() == Path(target).resolve()
    except OSError:
        return False


# === Daemon control ==========================================================


def request_daemon_stop() -> bool:
    """Stop the daemon only after pidfile and live health prove one identity.

    A pidfile PID alone is not process ownership: after a crash the operating
    system may reuse it for an unrelated process. The current and
    promotion-handoff pidfile shapes therefore have to agree with a live
    Daecore health response, including the PID, before a signal is sent.
    """
    from daecore.daemon import replacement, trust
    from daecore.daemon.pidfile import read_pidfile, remove_pidfile
    from daecore.relay_support import identity

    pidfile = paths.home() / "daemon.pid"
    record = read_pidfile(pidfile)
    if (
        record is None
        or record.kind != "current"
        or record.pid is None
        or record.pid <= 0
    ):
        # Missing metadata is harmless only when the managed endpoint is also
        # absent. A live listener that cannot be tied to a process must refuse
        # the stop; status intentionally hides untrusted listeners, so the
        # caller's later `alive` check cannot make this distinction here.
        try:
            _url, host, port, explicit = trust.resolve_endpoint()
        except (TypeError, ValueError, OSError):
            return False
        if not explicit and identity.tcp_alive(host, port):
            # No verb of this runtime terminates a process it cannot tie to
            # the pidfile, so the remedy is the runtime that started it.
            raise RuntimeError(
                f"{host}:{port} is live but Daecore ownership cannot be proven "
                "from the installation pidfile; stop that process with the "
                "runtime that started it, then try again"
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
            "the Daecore pidfile does not carry a valid endpoint; run "
            "`daecore restart` and try again"
        ) from exc
    if not host or not (0 < port <= 65535):
        raise RuntimeError(
            "the Daecore pidfile does not carry a valid endpoint; run "
            "`daecore restart` and try again"
        )
    if not identity.tcp_alive(host, port):
        if processes.pid_is_alive(record.pid):
            raise RuntimeError(
                f"Daecore pid {record.pid} is still alive without its listener; "
                "stop it and try again"
            )
        if not remove_pidfile(pidfile, expected_pid=record.pid):
            raise RuntimeError(
                "a stale Daecore pidfile changed ownership during cleanup; "
                "run `daecore restart` and try again"
            )
        return False
    health = trust.proof_health(host, port)
    if not identity.health_identifies_daecore(health):
        raise RuntimeError(
            f"{host}:{port} is live but does not prove Daecore identity; no "
            "process was stopped"
        )
    try:
        raw_health_pid = health["pid"]
        if isinstance(raw_health_pid, bool) or int(raw_health_pid) != record.pid:
            raise ValueError("pid mismatch")
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(
            "Daecore health and its pidfile identify different processes; no "
            "process was stopped"
        ) from exc
    start = trust.published_start_token(record.pid)
    drain = replacement.request_replacement(host, port, expected_pid=record.pid)
    if drain == "unproven":
        raise RuntimeError(
            "Daecore identity could not be authenticated; no process was "
            "stopped"
        )
    if drain == "refused":
        raise RuntimeError(
            "the running Daecore refused replacement; no process was stopped"
        )
    if not replacement.stop_drained_daemon(host, port, record.pid, start):
        raise RuntimeError(f"Daecore pid {record.pid} did not exit")
    if not replacement.wait_for_endpoint_down(host, port):
        raise RuntimeError(f"{host}:{port} remained live after Daecore shut down")
    # A forced process exit cannot run the daemon's own finally block. Remove
    # only the record still owned by that stopped PID; a concurrent successor
    # must never lose its publication.
    if not remove_pidfile(pidfile, expected_pid=record.pid):
        raise RuntimeError("the Daecore pidfile changed ownership during shutdown")
    return True


def _current_runtime_version(seams: ActivationSeams, target: Path) -> str | None:
    """Read package metadata, then the exact-target committed update receipt."""
    observed = seams.runtime_version(target)
    if observed is not None:
        return observed
    from daecore.daemon.update import state as update_state

    try:
        receipt = update_state.read_update_state()
    except (OSError, update_state.UpdateStateError, ValueError):
        return None
    if receipt is None or not _paths_match(receipt.runtime_target, target):
        return None
    return receipt.installed_version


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
    restart_daemon: bool
    predecessor_exe: str | None
    new_update_state: dict
    pip_install: Callable[[Path, str], None] | None = None
    explicit_accelerator: bool = False
    wheels: tuple[str, ...] = ()
    # Setup and update can decline a staged GPU trial before any update record exists.
    before_journal: Callable[[Path], None] | None = None


class CandidateDeclined(Exception):
    """The staged candidate should not be activated; its runtime is removed and no update begins."""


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


def _resolved_seams(seams: ActivationSeams | None) -> ActivationSeams:
    from daecore.daemon import candidate_checks, runtime_install
    from daecore.daemon.identity import runtime_version_for_install

    seams = seams or ActivationSeams()
    return ActivationSeams(
        install=seams.install or runtime_install.install_side_by_side,
        validate_candidate=(
            seams.validate_candidate or candidate_checks.validate_runtime_candidate
        ),
        runtime_version=seams.runtime_version or runtime_version_for_install,
    )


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
        if file_probe.path_exists(pointer) or file_probe.path_is_symlink(pointer):
            return None, (
                "the runtime pointer exists but cannot be read; run "
                "`daecore doctor` before updating"
            )
        return None, None
    from daecore.filesystem_walk import logical_path

    try:
        # Both sides through one path identity: a Windows symbolic link reads
        # back with an extended-length prefix that a plain path never carries.
        resolved = logical_path(Path(target).resolve())
        # Resolve the containing directory, never the pointer itself: a valid
        # POSIX symlink necessarily resolves to its selected runtime.
        if resolved == logical_path(pointer.parent.resolve()) / pointer.name:
            return target, (
                "the runtime pointer targets itself; run `daecore doctor` "
                "before updating"
            )
        resolved.relative_to(logical_path(runtime_root.resolve()))
    except ValueError:
        return target, (
            f"the runtime pointer targets {target}, outside the managed "
            "runtime directory; run `daecore doctor` before updating"
        )
    except (OSError, RuntimeError):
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
) -> runtime_switch.ActivationOutcome:
    """Stage only, then let the exact candidate own fenced activation and data."""
    from daecore.daemon.update import dispatch as update_dispatch
    from daecore.daemon.update import journal as update_journal
    from daecore.daemon.update import ownership as update_ownership
    from daecore.daemon.update import state as update_state
    from daecore.daemon.version_policy import is_downgrade, same_public_version

    notify = _guarded_notify(notify or _noop_notify)
    resolved = _resolved_seams(seams)
    owns_lock = update_lock is None
    lock = update_lock or update_ownership.acquire_update_lock(update_ownership.update_lock_path())
    if lock is None:
        return runtime_switch.ActivationOutcome('refused-busy', 'another update holds update.lock')
    try:
        if not lock.is_held or not _paths_match(str(lock.path), update_ownership.update_lock_path()):
            return runtime_switch.ActivationOutcome('refused-state', 'the supplied update lock is not held')
        if file_probe.path_exists(update_journal.active_path()):
            return update_dispatch.recover_pending(update_lock=lock)
        with _transition_authority():
            from daecore.inference.profile import load_state_strict

            load_state_strict()
            if request.runtime_root.resolve() != (paths.home() / 'runtime').resolve():
                return runtime_switch.ActivationOutcome('refused-state', 'candidate runtime root is outside this installation')
            current, refusal = _classify_current_pointer(request.runtime_root)
            if refusal:
                return runtime_switch.ActivationOutcome('refused-state', refusal)
            if current is not None and file_probe.path_exists(current):
                version = _current_runtime_version(resolved, current)
                if version is None:
                    return runtime_switch.ActivationOutcome('refused-state', 'active package identity is unreadable')
                if is_downgrade(request.candidate_version, version):
                    return runtime_switch.ActivationOutcome('refused-downgrade', f'the active runtime is {version}; candidate {request.candidate_version} is older')

            def validate(candidate):
                resolved.validate_candidate(candidate)
                version = resolved.runtime_version(candidate)
                if version is None or not same_public_version(version, request.candidate_version):
                    raise RuntimeError('candidate package version does not match the selected artifact')
                provenance = update_state.update_state_from_payload(request.new_update_state)
                if not _paths_match(provenance.runtime_target, candidate) or not same_public_version(provenance.installed_version, version):
                    raise RuntimeError('candidate provenance does not match its installed payload')
                update_dispatch.verify_protocol(candidate)

            notify('install', 'Installing the updated runtime', 'the current installation stays available')
            staged = resolved.install(
                target_version=request.target_version, requirement_version=request.requirement_version,
                runtime_root=request.runtime_root, pip_install=request.pip_install, validate=validate,
            )
            if staged.status == 'error' or staged.target_dir is None:
                if staged.status == 'error' and request.before_journal is not None and not staged.blocked:
                    return runtime_switch.ActivationOutcome('trial-unavailable', staged.detail)
                return runtime_switch.ActivationOutcome('failed', staged.detail)
            if request.before_journal is not None:
                try:
                    request.before_journal(staged.target_dir)
                except Exception as exc:
                    declined = isinstance(exc, CandidateDeclined)
                    if (declined or not staged.reused_existing) and not _remove_declined(staged, request.runtime_root):
                        notify('warn', 'The timed runtime could not be removed yet', str(staged.target_dir))
                    if declined:
                        return runtime_switch.ActivationOutcome('declined', str(exc))
                    raise
            journal_id = update_journal.prepare_request(
                request, staged.target_dir, explicit_accelerator=request.explicit_accelerator,
                wheels=request.wheels,
            )
        notify('switch', 'Starting the update', 'progress follows below')
        outcome = update_dispatch.dispatch(update_lock=lock, journal_id=journal_id)
        return replace(outcome, reused_existing=staged.reused_existing)
    except Exception as exc:  # noqa: BLE001 - every failure becomes the update's reported outcome
        from daecore.term import reason

        return runtime_switch.ActivationOutcome(
            'restoration-failed' if file_probe.path_exists(update_journal.active_path()) else 'failed',
            reason(exc),
        )
    finally:
        if owns_lock:
            lock.release()


def _remove_declined(staged, runtime_root: Path) -> bool:
    """Remove a declined candidate's runtime, never the one ``current`` names; False when it stays on disk."""
    from daecore.daemon.runtime_install import remove_runtime_tree

    current, _refusal = _classify_current_pointer(runtime_root)
    if staged.status == 'staged' and not _paths_match(str(staged.target_dir), current):
        return remove_runtime_tree(staged.target_dir)
    return True


__all__ = [
    "ActivationSeams",
    "CandidateDeclined",
    "UpdateActivationRequest",
    "request_daemon_stop",
    "run_update_transition",
]
