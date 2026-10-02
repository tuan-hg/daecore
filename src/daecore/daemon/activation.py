"""The update flow before the candidate takes over: staging and the daemon stop.

Normal update stages an inert candidate here, then synchronously dispatches its
versioned request to ``update_transaction``. The candidate owns the maintenance
fence, canonical checkpoint, data convergence, decision, and reopening.
"""
from __future__ import annotations

import contextlib
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from packaging.version import InvalidVersion, Version

from daecore import paths
from daecore.daemon import switching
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


def _paths_match(candidate: str | None, target: Path | None) -> bool:
    if not candidate or target is None:
        return False
    try:
        return Path(candidate).resolve() == Path(target).resolve()
    except OSError:
        return False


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


def _current_runtime_version(seams: ActivationSeams, target: Path) -> str | None:
    """Read package metadata, then the exact-target committed update receipt."""
    observed = seams.runtime_version(target)
    if observed is not None:
        return observed
    from daecore.daemon import update_state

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
    skip_models: bool
    restart_daemon: bool
    predecessor_exe: str | None
    new_update_state: dict
    pip_install: Callable[[Path, str], None] | None = None
    explicit_accelerator: bool = False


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
) -> switching.ActivationOutcome:
    """Stage only, then let the exact candidate own fenced activation and data."""
    from daecore.daemon import update as daemon_update
    from daecore.daemon import update_state, update_transaction

    notify = _guarded_notify(notify or _noop_notify)
    resolved = _resolved_seams(seams)
    owns_lock = update_lock is None
    lock = update_lock or daemon_update.acquire_update_lock(switching.update_lock_path())
    if lock is None:
        return switching.ActivationOutcome('refused-busy', 'another update holds update.lock')
    try:
        if not lock.is_held or not _paths_match(str(lock.path), switching.update_lock_path()):
            return switching.ActivationOutcome('refused-state', 'the supplied update lock is not held')
        if update_transaction.active_path().exists():
            return update_transaction.recover_pending(update_lock=lock)
        with _transition_authority():
            from daecore.inference.profile import load_state_strict

            load_state_strict()
            if request.runtime_root.resolve() != (paths.home() / 'runtime').resolve():
                return switching.ActivationOutcome('refused-state', 'candidate runtime root is outside this installation')
            current, refusal = _classify_current_pointer(request.runtime_root)
            if refusal:
                return switching.ActivationOutcome('refused-state', refusal)
            if current is not None and current.exists():
                from daecore.daemon.version_policy import is_downgrade
                version = _current_runtime_version(resolved, current)
                if version is None:
                    return switching.ActivationOutcome('refused-state', 'active package identity is unreadable')
                if is_downgrade(request.candidate_version, version):
                    return switching.ActivationOutcome('refused-downgrade', f'the active runtime is {version}; candidate {request.candidate_version} is older')

            def validate(candidate):
                resolved.validate_candidate(candidate)
                version = resolved.runtime_version(candidate)
                if version is None or not switching._same_public_version(version, request.candidate_version):
                    raise RuntimeError('candidate package version does not match the selected artifact')
                provenance = update_state.update_state_from_payload(request.new_update_state)
                if not _paths_match(provenance.runtime_target, candidate) or not switching._same_public_version(provenance.installed_version, version):
                    raise RuntimeError('candidate provenance does not match its installed payload')
                update_transaction.verify_protocol(candidate)

            notify('stage', 'Installing the updated runtime', 'the current installation stays available')
            staged = resolved.install(
                target_version=request.target_version, requirement_version=request.requirement_version,
                runtime_root=request.runtime_root, pip_install=request.pip_install, validate=validate,
            )
            if staged.status == 'error' or staged.target_dir is None:
                return switching.ActivationOutcome('failed', staged.detail)
            journal_id = update_transaction.prepare_request(
                request, staged.target_dir, explicit_accelerator=request.explicit_accelerator,
            )
        notify('stage', 'Starting the update', 'progress follows below')
        outcome = update_transaction.dispatch(update_lock=lock, journal_id=journal_id)
        return replace(outcome, reused_existing=staged.reused_existing)
    except Exception as exc:  # noqa: BLE001 untriaged
        return switching.ActivationOutcome(
            'restoration-failed' if update_transaction.active_path().exists() else 'failed',
            f'{type(exc).__name__}: {exc}',
        )
    finally:
        if owns_lock:
            lock.release()


__all__ = [
    "ActivationSeams",
    "DowngradeRefusedError",
    "UpdateActivationRequest",
    "request_daemon_stop",
    "run_update_transition",
]
