"""Shared advisory check for daemon-spawn callers.

The authoritative exclusion is the STARTUP lease acquired by ``daecore
serve``. Callers run this check immediately before creating a child process so
maintenance produces a structured refusal without even launching that child;
the serve-side lease closes the check-to-spawn race.
"""
from __future__ import annotations

import json
import sys
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

from daecore.daemon.uninstall_barrier import (
    UninstallBarrier,
    completed_uninstall_allows_install_start,
    inspect_uninstall_transaction,
)
from daecore.lifecycle_gate import (
    LifecycleGateError,
    LifecycleMode,
    MaintenanceDecision,
    read_lifecycle_decision,
)
from daecore.relay_support.protocol import STAYS_OFF_NOTICE, TURNED_OFF_NOTICE, maintenance_refusal


@dataclass(frozen=True)
class OutdatedRuntimeDivergence:
    """This process is a managed install that is not the promoted runtime."""

    current_target: Path
    running_fingerprint: str
    current_fingerprint: str


def outdated_runtime_spawn_divergence(
    package_file: str | None = None,
) -> OutdatedRuntimeDivergence | None:
    """Detect a serve attempt by a managed-but-not-promoted installation.

    The permanent stale-daemon gate. Promotions replace ``runtime/current``,
    but every OTHER installed copy of daecore on the machine keeps whatever
    code it was installed with — and anything that spawns ``serve`` from one
    of those copies (an old relay's remembered command, an abandoned
    pre-promotion venv, operator muscle memory) puts retired code on the
    port. Observed 2026-08-12: a daemon spawned from an abandoned pipx venv
    resurrected the retired plaintext write-queue and stranded memory writes.
    Detecting the drift after the fact (the pidfile fingerprint) leaves a
    serving window; this gate closes it at the only reliable moment — before
    the outdated process binds.

    Selection is the same authority as the relay: broken current may select
    an intact fallback, and committed state with no intact runtime refuses.
    A source checkout or an installation without managed evidence is exempt
    from fingerprint divergence. Unprovable fingerprints also remain exempt;
    they cannot override a structural refusal. Identical wheel content (a
    flavor twin of the same build) is not divergence.
    """
    from daecore.paths import home
    from daecore.relay_support.runtime_selection import select_runtime

    current = select_runtime(home()).require_target()
    if current is None:
        return None

    if package_file is None:
        import daecore

        package_file = daecore.__file__
    try:
        package_path = Path(package_file).resolve()
    except OSError:
        return None
    if 'site-packages' not in package_path.parts:
        return None
    try:
        current_resolved = Path(current).resolve()
    except OSError:
        return None
    if current_resolved in package_path.parents:
        return None
    from daecore.daemon.identity import (
        runtime_fingerprint,
        runtime_fingerprint_for_install,
    )

    current_fingerprint = runtime_fingerprint_for_install(current_resolved)
    if current_fingerprint is None:
        return None
    try:
        running_fingerprint = runtime_fingerprint()
    except Exception:  # noqa: BLE001 - unprovable own identity fails open
        return None
    if running_fingerprint == current_fingerprint:
        return None
    return OutdatedRuntimeDivergence(
        current_target=current_resolved,
        running_fingerprint=running_fingerprint,
        current_fingerprint=current_fingerprint,
    )


# How long a handoff waits for its successor to answer the port before
# reporting failure. Matches the daemon's own bind window (the pidfile
# writer polls the same 30s), so a successor slow only because of a cold
# keystore or model path still counts as handed off.
_HANDOFF_BIND_WAIT_SEC = 30.0


def hand_off_serve_to_current(
    divergence: OutdatedRuntimeDivergence,
    *,
    host: str,
    port: int,
    pidfile: str | None = None,
    allow_remote: bool = False,
    install_transaction_id: str | None = None,
) -> bool:
    """Spawn the promoted runtime's serve in this process's place.

    The original spawner (a relay, a launcher) is already waiting for the
    port to answer, so the successor simply binds it; this process exits
    without competing for the startup lease. stderr is inherited so the
    successor's boot output lands in whatever boot log the spawner attached.
    The child carries ``DAECORE_SERVE_HANDOFF=1``: a successor that somehow
    still diverges refuses instead of hopping again (the caller checks the
    marker), so two mutually-stale installs can never ping-pong.

    The successor serves under the SAME contract the operator asked of this
    process — the pidfile location and the explicit remote-bind consent
    cross the hop. Dropping them silently reverted a custom pidfile
    (blinding the launcher's liveness probe) and stripped the
    ``--allow-remote`` consent the successor's safety gate then refused.
    Lifetime policy does not cross the hop: the successor reads
    ``[daemon] keep_running`` from the installation authority itself.

    ``True`` means the port ANSWERS, not merely that a process launched: a
    successor that dies during startup must not convert into a clean exit
    code and a ``handed_off: true`` receipt with nothing listening.
    """
    import os
    import subprocess

    from daecore.paths import home
    from daecore.relay_support.runtime_selection import select_runtime
    from daecore.relay_support.spawn_tracking import (
        SPAWN_OUTCOME_ENV,
        DaemonSpawnAttempt,
        publish_spawn_outcome,
        relinquish_spawn_outcome,
        spawn_outcome_channel,
        tracked_daemon_popen,
    )

    # A pointer change after the divergence observation cannot authorize the
    # old destination. A retry must make a fresh selection before dispatch.
    selected = select_runtime(home())
    if selected.target is None or selected.target != divergence.current_target:
        publish_spawn_outcome('failed')
        return False

    if os.name == 'nt':
        candidates = (
            selected.target / 'Scripts' / 'python.exe',
        )
    else:
        candidates = (selected.target / 'bin' / 'python',)
    exe = next((path for path in candidates if path.is_file()), None)
    if exe is None:
        publish_spawn_outcome('failed')
        return False
    from daecore.relay_support.environment import child_environment

    env = child_environment()
    from daecore.daemon.runtime import recorded_seed_venv

    if (seed := recorded_seed_venv()) is not None:
        env['DAECORE_SEED_VENV'] = str(seed)
    if install_transaction_id is not None and completed_uninstall_allows_install_start(
        install_transaction_id, require_home=home(),
    ):
        from daecore.daemon.uninstall_barrier import INSTALL_TRANSACTION_ENV_VAR

        env[INSTALL_TRANSACTION_ENV_VAR] = install_transaction_id
    env.pop('__PYVENV_LAUNCHER__', None)
    env.pop('PYTHONPATH', None)
    env['DAECORE_SERVE_HANDOFF'] = '1'
    kwargs: dict = {
        'stdin': subprocess.DEVNULL,
        'stdout': subprocess.DEVNULL,
        'close_fds': True,
        'env': env,
    }
    if os.name == 'nt':
        # Keep the successor windowless and independent of the caller's
        # console group and host Job Object.
        kwargs['creationflags'] = (
            subprocess.CREATE_NO_WINDOW  # type: ignore[attr-defined]
            | subprocess.CREATE_NEW_PROCESS_GROUP
            | subprocess.CREATE_BREAKAWAY_FROM_JOB
        )
    else:
        kwargs['start_new_session'] = True
    argv = [
        str(exe), '-I', '-m', 'daecore.cli', 'serve',
        '--host', str(host), '--port', str(port),
    ]
    if pidfile:
        argv += ['--pidfile', str(pidfile)]
    if allow_remote:
        argv.append('--allow-remote')
    # Transfer the result channel before dispatch. Once a successor can
    # exist, only it may classify admission; even a failed bind wait here
    # must not overwrite its refusal or turn an uncertain start into failure.
    owned = None
    if channel := spawn_outcome_channel():
        env[SPAWN_OUTCOME_ENV] = channel
        publish_spawn_outcome('handed-off')
    else:
        # A manual serve has no election reservation or cancellation owner.
        # Record the handoff without introducing launcher settlement (which
        # assumes the default pidfile, unlike manual --pidfile invocations).
        owned = DaemonSpawnAttempt(env, handoff=True)
    try:
        try:
            proc = tracked_daemon_popen(argv, **kwargs)
        except OSError:
            publish_spawn_outcome('failed')
            return False
        relinquish_spawn_outcome()
        if owned is not None:
            owned.process = proc
        return _wait_for_successor_bind(proc, host, port)
    finally:
        if owned is not None:
            owned.close()


def _wait_for_successor_bind(proc, host: str, port: int) -> bool:
    """True only once ``host:port`` actually answers.

    A successor that exits early gets one final probe before failing: its
    clean exit may mean a daemon already owned the port (the singleton
    check), which satisfies the handoff — the port answering is the
    contract, not which process answers it.
    """
    import socket
    import time

    # A wildcard bind address is not a connectable address on Windows;
    # probe the loopback the daemon's listener also serves.
    probe_host = '127.0.0.1' if host in ('0.0.0.0', '::') else host
    deadline = time.monotonic() + _HANDOFF_BIND_WAIT_SEC
    while True:
        try:
            with socket.create_connection((probe_host, port), timeout=1.0):
                return True
        except OSError:
            pass
        if proc.poll() is not None:
            try:
                with socket.create_connection((probe_host, port), timeout=1.0):
                    return True
            except OSError:
                return False
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.2)


def is_peer_startup(decision: object) -> bool:
    """Only a verified live STARTUP owner authorizes waiting for a peer.

    The lifecycle reader strips mode and owner identity from unverified
    records. Retryable alone also describes maintenance and unreadable state.
    """
    return (
        isinstance(decision, MaintenanceDecision)
        and decision.active
        and decision.mode is LifecycleMode.STARTUP
        and decision.retryable
        and decision.owner_pid is not None
        and decision.owner_start_identity is not None
    )


def daemon_spawn_refusal(
    *,
    install_transaction_id: str | None = None,
) -> MaintenanceDecision | UninstallBarrier | None:
    """Return a durable-recovery or live-lease refusal before spawning."""
    from daecore.home_pointer import set_aside_home

    # First, and before the checks below can touch the folder: nothing starts in an old copy.
    set_aside = set_aside_home()
    if set_aside is not None:
        return MaintenanceDecision(active=True, retryable=False, reason=f'{set_aside.problem}. {set_aside.remedy}')
    recovery = uninstall_spawn_refusal(
        install_transaction_id=install_transaction_id,
    )
    if recovery is not None:
        return recovery
    maintenance = maintenance_artifact_spawn_refusal()
    if maintenance is not None:
        return maintenance
    disabled = user_disabled_spawn_refusal()
    if disabled is not None:
        return disabled
    try:
        decision = read_lifecycle_decision()
    except (LifecycleGateError, OSError) as exc:
        from daecore.term import reason as _reason
        return MaintenanceDecision(
            active=True,
            retryable=True,
            reason=f'lifecycle control unavailable: {_reason(exc)}',
        )
    return decision if decision.active else None


def maintenance_artifact_spawn_refusal() -> MaintenanceDecision | None:
    """Return the durable barrier represented by either maintenance artifact."""
    from daecore.daemon.maintenance.intent import (
        MaintenanceIntentError,
        read_maintenance_intent,
    )
    from daecore.daemon.maintenance.manifest import (
        MaintenanceManifestError,
        read_maintenance_manifest,
    )
    from daecore.private_files import custody_cause

    try:
        intent = read_maintenance_intent()
    except (MaintenanceIntentError, OSError) as exc:
        from daecore.term import reason as _reason
        return MaintenanceDecision(
            active=True,
            mode=LifecycleMode.MAINTENANCE,
            retryable=True,
            reason=(
                "maintenance intent unavailable: "
                f"{_reason(exc)}"
            ),
            cause=custody_cause(exc),
        )
    try:
        manifest = read_maintenance_manifest()
    except (MaintenanceManifestError, OSError) as exc:
        from daecore.term import reason as _reason
        return MaintenanceDecision(
            active=True,
            mode=LifecycleMode.MAINTENANCE,
            retryable=True,
            reason=(
                "maintenance manifest unavailable: "
                f"{_reason(exc)}"
            ),
            cause=custody_cause(exc),
        )
    if intent is None and manifest is None:
        return None
    if intent is None:
        assert manifest is not None
        return MaintenanceDecision(
            active=True,
            mode=LifecycleMode.MAINTENANCE,
            operation=manifest.operation,
            retryable=True,
            owner_pid=manifest.original_owner_pid,
            owner_start_identity=manifest.original_owner_start_identity,
            correlation_id=manifest.intent_correlation_id,
            reason="durable maintenance manifest is orphaned from its intent",
        )
    if manifest is not None and (
        manifest.operation != intent.operation
        or manifest.intent_hash != intent.intent_hash
        or manifest.intent_correlation_id != intent.correlation_id
        or manifest.original_owner_pid != intent.owner_pid
        or manifest.original_owner_start_identity != intent.owner_start_identity
    ):
        return MaintenanceDecision(
            active=True,
            mode=LifecycleMode.MAINTENANCE,
            operation=intent.operation,
            retryable=True,
            owner_pid=intent.owner_pid,
            owner_start_identity=intent.owner_start_identity,
            correlation_id=intent.correlation_id,
            reason="durable maintenance intent and manifest conflict",
        )
    return MaintenanceDecision(
        active=True,
        mode=LifecycleMode.MAINTENANCE,
        operation=intent.operation,
        retryable=True,
        owner_pid=intent.owner_pid,
        owner_start_identity=intent.owner_start_identity,
        correlation_id=intent.correlation_id,
        reason="durable maintenance intent is active",
    )


def user_disabled_spawn_refusal() -> MaintenanceDecision | None:
    """Return the durable user-scope kill-switch as a spawn refusal.

    Indeterminate fails CLOSED, retryable: the daemon this guard admits
    serves mutation tools and runs entry-path forget sweeps, so a fence
    that cannot be ruled out refuses the spawn the same way an unreadable
    lifecycle control file does in :func:`daemon_spawn_refusal`. A transient
    I/O fault clears on retry; a durable one is an operator problem
    `daecore status` names.
    """
    from daecore.enablement import sentinel_state

    state = sentinel_state(scope='user')
    if state == 'enabled':
        return None
    if state == 'disabled':
        return MaintenanceDecision(
            active=True,
            operation='disable',
            retryable=False,
            reason=TURNED_OFF_NOTICE,
        )
    return MaintenanceDecision(
        active=True,
        operation='disable',
        retryable=True,
        reason=STAYS_OFF_NOTICE,
    )


def uninstall_spawn_refusal(
    *,
    install_transaction_id: str | None = None,
) -> UninstallBarrier | None:
    """Return only the durable uninstall barrier, ignoring transient leases.

    Initial launcher dispatch uses this before any in-process mode or spawn
    lock. Keeping it separate from the live lifecycle decision preserves the
    normal peer-startup wait path while making completed purge an immediate,
    write-free refusal.
    """
    if install_transaction_id is not None:
        from daecore.paths import home

        if completed_uninstall_allows_install_start(
            install_transaction_id,
            require_home=home(),
        ):
            return None
    recovery = inspect_uninstall_transaction()
    return recovery if not recovery.spawn_allowed else None


def _refusal_payload(decision: MaintenanceDecision | UninstallBarrier) -> dict:
    payload = decision.as_dict()
    return maintenance_refusal(**payload) if isinstance(decision, MaintenanceDecision) else payload


def describe_spawn_refusal(decision: MaintenanceDecision | UninstallBarrier) -> str:
    """The plain sentence a person reads for a refusal: its cause and the step that clears it."""
    from daecore.relay_support.refusals import refusal_sentence

    return refusal_sentence(_refusal_payload(decision))


def render_daemon_spawn_refusal(
    decision: MaintenanceDecision | UninstallBarrier,
    *,
    stream: TextIO | None = None,
    bounded: bool = False,
) -> None:
    """Best-effort emission of the stable machine-readable maintenance result."""
    target = sys.stderr if stream is None else stream
    if target is None:
        return
    payload = _refusal_payload(decision)
    if isinstance(decision, MaintenanceDecision):
        if decision.mode is LifecycleMode.MAINTENANCE:
            try:
                from daecore.daemon.maintenance.status import read_maintenance_status

                action = read_maintenance_status().action
            except Exception:  # noqa: BLE001 - diagnostics must not hide the original refusal
                action = None
            if action is not None:
                payload['action'] = action
    from daecore import term

    message = json.dumps(payload, sort_keys=True)
    if bounded:
        from daecore.relay_support.diagnostics import stderr_note

        stderr_note(message, bounded=True, stream=target)
        return
    # Suspending or resuming a live terminal can write too; contain the whole
    # diagnostic, so a closed stream never replaces the spawn refusal.
    with suppress(OSError, ValueError), term.suspend_live_output(stream=target):
        print(message, file=target)


__all__ = [
    'OutdatedRuntimeDivergence',
    'daemon_spawn_refusal',
    'hand_off_serve_to_current',
    'is_peer_startup',
    'maintenance_artifact_spawn_refusal',
    'outdated_runtime_spawn_divergence',
    'render_daemon_spawn_refusal',
    'uninstall_spawn_refusal',
    'user_disabled_spawn_refusal',
]
