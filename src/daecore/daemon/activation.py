"""The update flow before the candidate takes over: staging and the daemon stop.

Normal update stages an inert candidate here, then synchronously dispatches its
versioned request to ``update.transaction``. The candidate owns the maintenance
fence, canonical checkpoint, data convergence, decision, and reopening.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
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


def _require_transition_authority() -> None:
    """Require the caller's operation to permit every transition claim. Only the update command's does."""
    from daecore.operations.context import require_operation_authority

    for authority, effect in TRANSITION_AUTHORITY_CLAIMS:
        require_operation_authority(authority, effect)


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
    from daecore.daemon.pidfile import read_pidfile, remove_pidfile
    from daecore.relay_support import identity

    pidfile = paths.home() / "daemon.pid"
    record = read_pidfile(pidfile)
    if not _names_a_process(record):
        _refuse_unowned_listener()
        return False
    host, port = _recorded_endpoint(record)
    if not identity.tcp_alive(host, port):
        _clear_dead_record(pidfile, record.pid)
        return False
    _prove_daemon(host, port, record.pid)
    _drain_daemon(host, port, record.pid)
    # A forced process exit cannot run the daemon's own finally block. Remove
    # only the record still owned by that stopped PID; a concurrent successor
    # must never lose its publication.
    if not remove_pidfile(pidfile, expected_pid=record.pid):
        raise RuntimeError("the Daecore pidfile changed ownership during shutdown")
    return True


def _names_a_process(record) -> bool:
    return record is not None and record.kind == "current" and (record.pid or 0) > 0


def _refuse_unowned_listener() -> None:
    """Refuse to go on while something listens at the managed endpoint that no pidfile ties to a process. Status hides
    untrusted listeners, so the caller's later check whether Daecore runs cannot tell them apart."""
    from daecore.daemon import trust
    from daecore.relay_support import identity

    try:
        _url, host, port, explicit = trust.resolve_endpoint()
    except (TypeError, ValueError, OSError):
        return
    if not explicit and identity.tcp_alive(host, port):
        # No verb of this runtime terminates a process it cannot tie to
        # the pidfile, so the remedy is the runtime that started it.
        raise RuntimeError(
            f"{host}:{port} is live but Daecore ownership cannot be proven "
            "from the installation pidfile; stop that process with the "
            "runtime that started it, then try again"
        )


def _recorded_endpoint(record) -> tuple[str, int]:
    invalid = "the Daecore pidfile does not carry a valid endpoint; run `daecore restart` and try again"
    try:
        host, port = str(record.fields["host"]), record.fields["port"]
        port = 0 if isinstance(port, bool) else int(port)
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(invalid) from exc
    if not host or not 0 < port <= 65535:
        raise RuntimeError(invalid)
    return host, port


def _clear_dead_record(pidfile: Path, pid: int) -> None:
    """Remove the record of a daemon that is gone. A process without its listener is not gone."""
    from daecore.daemon.pidfile import remove_pidfile

    if processes.pid_is_alive(pid):
        raise RuntimeError(f"Daecore pid {pid} is still alive without its listener; stop it and try again")
    if not remove_pidfile(pidfile, expected_pid=pid):
        raise RuntimeError(
            "a stale Daecore pidfile changed ownership during cleanup; run `daecore restart` and try again")


def _prove_daemon(host: str, port: int, pid: int) -> None:
    """Prove that the listener is Daecore and the process that the pidfile names."""
    from daecore.daemon import trust
    from daecore.relay_support import identity

    health = trust.proof_health(host, port)
    if not identity.health_identifies_daecore(health):
        raise RuntimeError(f"{host}:{port} is live but does not prove Daecore identity; no process was stopped")
    try:
        claimed = health["pid"]
        if isinstance(claimed, bool) or int(claimed) != pid:
            raise ValueError("pid mismatch")
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(
            "Daecore health and its pidfile identify different processes; no process was stopped") from exc


_NOT_DRAINED = {
    "unproven": "Daecore identity could not be authenticated; no process was stopped",
    "refused": "the running Daecore refused replacement; no process was stopped",
}


def _drain_daemon(host: str, port: int, pid: int) -> None:
    """Ask the proven daemon to finish its work and end, and wait until it has."""
    from daecore.daemon import replacement, trust

    start = trust.published_start_token(pid)
    drain = replacement.request_replacement(host, port, expected_pid=pid)
    if drain in _NOT_DRAINED:
        raise RuntimeError(_NOT_DRAINED[drain])
    if not replacement.stop_drained_daemon(host, port, pid, start):
        raise RuntimeError(f"Daecore pid {pid} did not exit")
    if not replacement.wait_for_endpoint_down(host, port):
        raise RuntimeError(f"{host}:{port} remained live after Daecore shut down")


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


def _install(**options):
    from daecore.daemon import runtime_install

    return runtime_install.install_side_by_side(**options)


def _check_candidate(candidate: Path) -> None:
    from daecore.daemon import candidate_checks

    candidate_checks.validate_runtime_candidate(candidate)


def _installed_version(runtime: Path) -> str | None:
    from daecore.daemon.identity import runtime_version_for_install

    return runtime_version_for_install(runtime)


@dataclass(frozen=True)
class ActivationSeams:
    """Injection points for staging's process boundaries.

    Production defaults install and probe real runtimes; tests inject these
    to drive every failure class without a live system.
    """

    install: Callable = _install
    validate_candidate: Callable = _check_candidate
    runtime_version: Callable = _installed_version


_PRODUCTION = ActivationSeams()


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


class _Ended(Exception):
    """The transition ends before its update began."""

    def __init__(self, status: str, detail: str) -> None:
        super().__init__(detail)
        self.outcome = runtime_switch.ActivationOutcome(status, detail)


def run_update_transition(
    request: UpdateActivationRequest,
    *,
    update_lock,
    notify: Callable[[str, str, str | None], None] = _noop_notify,
    seams: ActivationSeams = _PRODUCTION,
) -> runtime_switch.ActivationOutcome:
    """Stage only, then let the exact candidate own fenced activation and data. The caller holds ``update_lock``."""
    from daecore.daemon.update import dispatch as update_dispatch
    from daecore.daemon.update import journal as update_journal
    from daecore.daemon.update import ownership as update_ownership

    notify = _guarded_notify(notify)
    try:
        if not update_lock.is_held or not _paths_match(str(update_lock.path), update_ownership.update_lock_path()):
            raise _Ended('refused-state', 'the supplied update lock is not held')
        if file_probe.path_exists(update_journal.active_path()):
            return update_dispatch.recover_pending(update_lock=update_lock)
        _require_transition_authority()
        _require_replaceable(request, seams)
        notify('install', 'Installing the updated runtime', 'the current installation stays available')
        staged = _stage(request, seams)
        if request.before_journal is not None:
            _try_candidate(request, staged, notify)
        journal_id = update_journal.prepare_request(
            request, staged.target_dir, explicit_accelerator=request.explicit_accelerator, wheels=request.wheels,
        )
        notify('switch', 'Starting the update', 'progress follows below')
        return update_dispatch.dispatch(update_lock=update_lock, journal_id=journal_id)
    except _Ended as ended:
        return ended.outcome
    except Exception as exc:  # noqa: BLE001 - every failure becomes the update's reported outcome
        from daecore.term import reason

        return runtime_switch.ActivationOutcome(
            'restoration-failed' if file_probe.path_exists(update_journal.active_path()) else 'failed',
            reason(exc),
        )


def _require_replaceable(request: UpdateActivationRequest, seams: ActivationSeams) -> None:
    """End a transition that leaves this installation, or whose current runtime is newer or cannot be read."""
    from daecore.inference.profile import load_state_strict

    load_state_strict()
    if request.runtime_root.resolve() != (paths.home() / 'runtime').resolve():
        raise _Ended('refused-state', 'candidate runtime root is outside this installation')
    current, refusal = _classify_current_pointer(request.runtime_root)
    if refusal:
        raise _Ended('refused-state', refusal)
    if current is not None and file_probe.path_exists(current):
        _refuse_older(request.candidate_version, _current_runtime_version(seams, current))


def _refuse_older(candidate: str, current: str | None) -> None:
    from daecore.daemon.version_policy import is_downgrade

    if current is None:
        raise _Ended('refused-state', 'active package identity is unreadable')
    if is_downgrade(candidate, current):
        raise _Ended('refused-downgrade', f'the active runtime is {current}; candidate {candidate} is older')


def _stage(request: UpdateActivationRequest, seams: ActivationSeams):
    """Install the candidate beside the current runtime and check it. Nothing uses it yet."""
    staged = seams.install(
        target_version=request.target_version, requirement_version=request.requirement_version,
        runtime_root=request.runtime_root, pip_install=request.pip_install,
        validate=lambda candidate: _validate_candidate(request, seams, candidate),
    )
    if staged.status != 'error' and staged.target_dir is not None:
        return staged
    trial = staged.status == 'error' and request.before_journal is not None and not staged.blocked
    raise _Ended('trial-unavailable' if trial else 'failed', staged.detail)


def _validate_candidate(request: UpdateActivationRequest, seams: ActivationSeams, candidate: Path) -> None:
    from daecore.daemon.update import dispatch as update_dispatch
    from daecore.daemon.update import state as update_state
    from daecore.daemon.version_policy import same_public_version

    seams.validate_candidate(candidate)
    version = seams.runtime_version(candidate)
    if version is None or not same_public_version(version, request.candidate_version):
        raise RuntimeError('candidate package version does not match the selected artifact')
    provenance = update_state.update_state_from_payload(request.new_update_state)
    if not _paths_match(provenance.runtime_target, candidate) or not same_public_version(provenance.installed_version, version):
        raise RuntimeError('candidate provenance does not match its installed payload')
    update_dispatch.verify_protocol(candidate)


def _try_candidate(request: UpdateActivationRequest, staged, notify) -> None:
    """Let the caller check the staged candidate before an update record exists. A declined one is removed, and so is
    a fresh one whose check failed."""
    def remove() -> None:
        if not _remove_declined(staged, request.runtime_root):
            notify('warn', 'The timed runtime could not be removed yet', str(staged.target_dir))

    try:
        request.before_journal(staged.target_dir)
    except CandidateDeclined as declined:
        remove()
        raise _Ended('declined', str(declined)) from declined
    except Exception:
        if not staged.reused_existing:
            remove()
        raise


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
