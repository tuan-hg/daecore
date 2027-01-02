"""The serve command: decide whether this process may become the daemon.

A start is refused while an uninstall or maintenance owns the installation,
while the user has disabled Daecore, when a newer runtime should serve
instead, and when another daemon already serves this home. A process that may
start is handed to `daecore.daemon_process.start`, which owns it until it exits.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

from daecore import exit_codes, term
from daecore.daemon_process.notes import daemon_note
from daecore.daemon_process.start import DaemonStartup
from daecore.daemon_process.watch import effective_config_identity
from daecore.relay_support.diagnostics import stderr_note
from daecore.relay_support.protocol import maintenance_refusal
from daecore.relay_support.spawn_tracking import (
    publish_spawn_outcome,
    report_spawn_failure,
)
from daecore.term import diagnostic_text


def _settings_port_or_refuse() -> int | None:
    """The settings file's daemon port, or None once the refusal is reported."""
    from daecore.daemon.trust import settings_daemon_port

    try:
        return settings_daemon_port()
    except Exception as exc:  # noqa: BLE001 - unresolved settings refuse startup
        daemon_note('fail', 'could not load the configuration authority', detail=diagnostic_text(exc))
        return None


@report_spawn_failure
def run_daemon(*, host: str, port: int | None, pidfile: str | None, allow_remote: bool):
    """Start the daemon unless another owner of this installation must act first.

    Each check returns the exit code of its refusal, or None to go on. Their
    order is the contract: an unfinished uninstall, then maintenance, then the
    user's disable switch, then a runtime that is no longer the promoted one,
    and only then the startup lease.
    """
    exit_code, install_transaction_id = _refuse_behind_uninstall()
    if exit_code is None:
        exit_code = _refuse_during_maintenance()
    if exit_code is None:
        exit_code = _refuse_while_disabled()
    if exit_code is None:
        exit_code = _leave_startup_to_the_promoted_runtime(
            host=host, port=port, pidfile=pidfile, allow_remote=allow_remote,
            install_transaction_id=install_transaction_id,
        )
    if exit_code is not None:
        return exit_code
    return _take_startup_lease_and_serve(host=host, port=port, pidfile=pidfile, allow_remote=allow_remote)


def _refuse_behind_uninstall() -> tuple[int | None, str | None]:
    """Refuse to start while an uninstall owns the installation, whether it runs, stopped or finished.

    Only ``daecore uninstall`` finishes one that stopped, because it asks first.

    Returns the refusal's exit code, or None with the install transaction
    this start may complete after a finished uninstall.
    """
    import json

    from daecore.daemon.uninstall_barrier import (
        INSTALL_TRANSACTION_ENV_VAR,
        UninstallState,
        completed_uninstall_allows_install_start,
        inspect_uninstall_transaction,
    )
    from daecore.paths import home
    from daecore.relay_support.environment import handoff_value
    from daecore.relay_support.refusals import refusal_sentence

    install_transaction_id = handoff_value(INSTALL_TRANSACTION_ENV_VAR, consume=True)
    barrier = inspect_uninstall_transaction()
    install_start_allowed = completed_uninstall_allows_install_start(
        install_transaction_id,
        require_home=home(),
    )
    if barrier.spawn_allowed or install_start_allowed:
        return None, install_transaction_id if install_start_allowed else None
    refusal = barrier.as_dict()
    stderr_note(f'{refusal_sentence(refusal)}\n{json.dumps(refusal, sort_keys=True)}', bounded=True)
    uninstalled = barrier.status is UninstallState.UNINSTALLED
    publish_spawn_outcome('uninstalled' if uninstalled else 'maintenance')
    return (exit_codes.OK if uninstalled else exit_codes.FAILED), None


def _refuse_during_maintenance() -> int | None:
    """Try once to recover interrupted maintenance, and refuse while its durable record still stands."""
    from dataclasses import replace

    from daecore.daemon.automatic_recovery import (
        AutomaticRecoveryState,
        attempt_automatic_maintenance_recovery,
    )
    from daecore.daemon.spawn_guard import maintenance_artifact_spawn_refusal

    # This process owns startup (or handoff to the recovered runtime) below.
    # Recovery must not spawn a competing daemon while this boot is waiting.
    maintenance_recovery = attempt_automatic_maintenance_recovery(restart_daemon=False)
    durable_maintenance = maintenance_artifact_spawn_refusal()
    if durable_maintenance is None:
        return None
    if (
        maintenance_recovery.state is AutomaticRecoveryState.BLOCKED
        and maintenance_recovery.reason
    ):
        durable_maintenance = replace(
            durable_maintenance,
            reason=(
                f"{durable_maintenance.reason}; "
                f"automatic recovery failed: {maintenance_recovery.reason}"
            ),
        )
    return _report_maintenance_refusal(durable_maintenance)


def _report_maintenance_refusal(refusal) -> int:
    from daecore.daemon.spawn_guard import render_daemon_spawn_refusal

    render_daemon_spawn_refusal(refusal, bounded=True)
    publish_spawn_outcome('maintenance')
    return exit_codes.FAILED


def _refuse_while_disabled() -> int | None:
    """Exit cleanly while the user's disable switch is on."""
    from daecore.daemon.spawn_guard import render_daemon_spawn_refusal, user_disabled_spawn_refusal

    disabled = user_disabled_spawn_refusal()
    if disabled is None:
        return None
    render_daemon_spawn_refusal(disabled, bounded=True)
    publish_spawn_outcome('disabled')
    return exit_codes.OK


def _leave_startup_to_the_promoted_runtime(
    *, host, port, pidfile, allow_remote, install_transaction_id,
) -> int | None:
    """Hand the port to the promoted runtime when this process is not it.

    A managed installation that is not the promoted runtime must never
    become the daemon: it hands the port to the current runtime and exits,
    before competing for the startup lease. Whoever spawned this process is
    already waiting on the port, so the successor satisfies them. A process
    that IS a handoff successor and still diverges refuses instead of
    hopping again.
    """
    import json

    from daecore.daemon.spawn_guard import (
        hand_off_serve_to_current,
        outdated_runtime_spawn_divergence,
    )
    from daecore.relay_support.runtime_selection import DaemonRuntimeError

    try:
        divergence = outdated_runtime_spawn_divergence()
    except DaemonRuntimeError as exc:
        stderr_note(str(exc), bounded=True)
        publish_spawn_outcome('failed')
        return exit_codes.FAILED
    if divergence is None:
        return None
    from daecore.relay_support.spawn_tracking import serve_handoff_received

    already_handed_off = serve_handoff_received()
    handed_off = False
    if already_handed_off:
        publish_spawn_outcome('failed')
    else:
        if port is None:
            # The predecessor waits on a concrete successor endpoint.
            # Refuse unresolved settings rather than handing off a guess.
            port = _settings_port_or_refuse()
            if port is None:
                return exit_codes.FAILED
        handed_off = hand_off_serve_to_current(
            divergence,
            host=host,
            port=port,
            pidfile=pidfile,
            allow_remote=allow_remote,
            install_transaction_id=install_transaction_id,
        )
    stderr_note(json.dumps({
        'kind': 'daecore.serve.outdated_runtime',
        'running_fingerprint': divergence.running_fingerprint,
        'current_fingerprint': divergence.current_fingerprint,
        'current_target': str(divergence.current_target),
        'handed_off': handed_off,
    }, sort_keys=True), bounded=True)
    return exit_codes.OK if handed_off else exit_codes.FAILED


def _take_startup_lease_and_serve(*, host, port, pidfile, allow_remote):
    """Serve under the external startup lease, or report who holds it."""
    import json

    from daecore.daemon.spawn_guard import maintenance_artifact_spawn_refusal
    from daecore.lifecycle_gate import (
        LifecycleGateError,
        LifecycleMode,
        acquire_lifecycle_lease,
    )

    try:
        attempt = acquire_lifecycle_lease(
            LifecycleMode.STARTUP,
            operation='serve',
        )
    except (LifecycleGateError, OSError) as exc:
        stderr_note(json.dumps(maintenance_refusal(
            operation='serve',
            reason=f'lifecycle control unavailable: {term.reason(exc)}',
        ), sort_keys=True), bounded=True)
        return exit_codes.FAILED
    if attempt.lease is None:
        payload = maintenance_refusal(**attempt.decision.as_dict())
        stderr_note(json.dumps(payload, sort_keys=True), bounded=True)
        publish_spawn_outcome(
            'peer-startup' if attempt.decision.mode is LifecycleMode.STARTUP else 'lifecycle-busy',
        )
        # A peer startup is equivalent to the existing daemon.lock race: the
        # launcher waits for that peer's pidfile. Destructive maintenance is a
        # real refusal and must stay non-zero.
        return (
            exit_codes.OK
            if attempt.decision.mode is LifecycleMode.STARTUP
            else exit_codes.FAILED
        )
    try:
        # The startup lease closes the check-to-start race. A durable intent
        # left by a dead coordinator has no live lease, so it must be checked
        # again after startup ownership is acquired and before daemon state is
        # touched.
        durable_maintenance = maintenance_artifact_spawn_refusal()
        if durable_maintenance is not None:
            return _report_maintenance_refusal(durable_maintenance)
        return _serve_with_lifecycle_lease(
            host=host, port=port, pidfile=pidfile, allow_remote=allow_remote,
            startup_lease=attempt.lease,
        )
    finally:
        # The pidfile writer normally releases this immediately after
        # publication. This idempotent fallback covers every earlier return,
        # SystemExit, bind failure, and server-start exception.
        attempt.lease.release()


def _serve_with_lifecycle_lease(*, host, port, pidfile, allow_remote, startup_lease):
    """`daecore serve` — run the MCP server as a singleton HTTP daemon.

    Localhost-bind is enforced unless `--allow-remote` is explicit:
    installation tickets grant local-user access to the full write surface.
    They do not provide encrypted transport or multi-user isolation, so
    remote binding is limited to trusted development networks.

    Demand lifetime: the daemon lives while attachments or in-flight
    requests hold it and stops a fixed 30 seconds after the final
    attachment ends (`[daemon] keep_running = true` keeps one resident).
    The auto-spawn launcher resurrects it on the next client call.

    Transport is `streamable-http`; clients reach the same MCP tool
    surface via pinned `https://<host>:<port>/mcp` (see MCPServer's
    `streamable_http_path`).
    """
    from daecore.inference.model.assets import enforce_read_only_model_opens
    from daecore.server import boot_profile

    boot_profile.process_start()
    # No scheduler or transport may stage models during daemon startup.
    enforce_read_only_model_opens()
    with boot_profile.timed('workspace_authority_recovery'):
        recovered = _recover_workspace_authority()
    if not recovered:
        return exit_codes.FAILED

    if port is None:
        # Recovery may repair the authority needed to choose the listener.
        port = _settings_port_or_refuse()
        if port is None:
            return exit_codes.FAILED

    pidfile = Path(pidfile).expanduser() if pidfile else _default_pidfile_path()

    # Singleton guard — must run before the bind probe so that a pre-existing
    # daemon owning the port produces a clean exit rather than an OSError.
    with boot_profile.timed('singleton_check'):
        rc = _check_singleton(host, port, pidfile)
    if rc is not None:
        publish_spawn_outcome('peer-startup' if rc == exit_codes.OK else 'failed')
        return rc

    from daecore.daemon_lock import LockHeldError, acquire_exclusive
    from daecore.paths import home

    lock_path = home() / 'daemon.lock'
    startup = DaemonStartup(host, port, pidfile, startup_lease)
    try:
        # This lock precedes binding and is held through transport cleanup.
        with acquire_exclusive(lock_path):
            with boot_profile.timed('configuration_pin'):
                pinned = startup.pin_configuration()
            if not pinned:
                return exit_codes.FAILED
            return startup.serve(allow_remote)
    except LockHeldError:
        daemon_note('info', 'another daemon instance owns startup',
                     detail=f'{lock_path} is held; exiting')
        publish_spawn_outcome('peer-startup')
        return exit_codes.OK
    finally:
        startup.unpin_configuration()


def _recover_workspace_authority():
    """Serving requires a converged configuration and workspace registry."""
    try:
        from daecore.workspace.config_transaction import (
            recover_config_transaction,
        )
        from daecore.workspace.reattach import recover_reattach

        for label, recover in (
            ('configuration transaction', recover_config_transaction),
            ('workspace reattachment', recover_reattach),
        ):
            outcome = recover()
            if outcome.status == 'corrupt':
                daemon_note('fail', f'{label} needs repair', detail=outcome.detail)
                return False
            if outcome.status != 'none':
                daemon_note(
                    'warn' if outcome.status == 'pending' else 'ok',
                    f'{label} recovery: {outcome.status}', detail=outcome.detail or None,
                )
    except Exception as exc:  # noqa: BLE001 - render one fail-closed boundary
        daemon_note(
            'fail', 'configuration transaction recovery failed',
            detail=diagnostic_text(exc),
        )
        return False

    return True


def _default_pidfile_path():
    """Default daemon pidfile: $DAECORE_HOME/daemon.pid or ~/.daecore/daemon.pid.

    Co-locates with the queries.jsonl / memory store written by the
    server, so a `cat ~/.daecore/daemon.pid` doctor check just works.
    """
    from daecore.paths import home
    return home() / 'daemon.pid'


def _check_singleton(host: str, port: int, pidfile: Path) -> int | None:
    """Check whether a daemon is already running on host:port.

    Reads the pidfile and validates the running daemon's ownership.
    Returns an exit code to short-circuit `cmd_serve`, or None to continue.

    Exit codes:
      0 — daemon already running with matching interpreter + config; nothing to do.
      2 — pidfile claims a different interpreter or config; manual intervention needed.
      None — no valid daemon found; proceed with clean start.
    """
    from daecore.relay_support import identity, processes

    claim = _pidfile_claim(pidfile)
    # Process liveness is process control's verdict, so this gate and the
    # launcher agree on whether an exited-but-still-referenced pid is dead.
    if claim is None or not processes.pid_is_alive(claim.pid):
        return None  # absent, unreadable or stale — clean start
    if not (_runs_in_this_environment(claim.python) and _runs_on_this_config(claim.config)):
        daemon_note(
            'fail', 'pidfile claims a different interpreter or config',
            detail=f'refusing to start; manually clear {pidfile} to override',
        )
        return 2
    # Is the daemon actually serving? The relay owns the TCP probe.
    tcp_alive = identity.tcp_alive(claim.host, claim.port, timeout=2.0)
    if not tcp_alive or (claim.host, claim.port) != (host, port):
        return None  # Pidfile present but TCP dead — stale; proceed
    return _adopt_running_daemon(claim)


@dataclass(frozen=True)
class _Claim:
    """The daemon that a pidfile names."""

    pid: int
    host: str
    port: int
    python: str | None
    config: str | None


def _pidfile_claim(pidfile: Path) -> _Claim | None:
    from daecore.daemon.pidfile import read_pidfile

    try:
        record = read_pidfile(pidfile)
    except OSError:
        return None
    if record is None:
        return None
    data = record.fields
    try:
        return _Claim(int(data['pid']), str(data['host']), int(data['port']), data.get('python_executable'),
                      data.get('config'))
    except (KeyError, TypeError, ValueError):
        return None


def _runs_in_this_environment(claimed_python: str | None) -> bool:
    """Against THIS process: a serve that reached here already runs under the interpreter the spawn selected."""
    if not claimed_python:
        return True
    from functools import partial

    from daecore.daemon import trust
    from daecore.paths import paths_equal

    return trust.python_environment_matches(
        Path(claimed_python).expanduser(), Path(sys.executable).expanduser(),
        paths_match=partial(paths_equal, strict=True),
    )


def _runs_on_this_config(claimed_config: str | None) -> bool:
    """By the installation-authority path, not its revision: the running observer
    owns live saves, so an edit must not make the same home look foreign."""
    from daecore.paths import paths_equal

    expected_config = effective_config_identity()
    if not (expected_config and claimed_config):
        return True  # one or both absent — no conflict to declare
    return paths_equal(Path(claimed_config).expanduser(), Path(expected_config).expanduser())


def _adopt_running_daemon(claim: _Claim) -> int:
    """Leave the port to the daemon that the pidfile names, once its own health proves it is that process.

    A live PID plus a bound port is not one identity: either can be reused independently after a crash.
    """
    from daecore.daemon import trust
    from daecore.relay_support import identity

    health = trust.daemon_health(claim.host, claim.port)
    try:
        health_pid = int(health['pid']) if isinstance(health, dict) else None
    except (KeyError, TypeError, ValueError):
        health_pid = None
    if not identity.health_identifies_daecore(health) or health_pid != claim.pid:
        daemon_note(
            'fail', 'pidfile and daemon listener do not prove one process',
            detail=(
                f'{claim.host}:{claim.port} is bound, but /health did '
                f'not identify pid {claim.pid}; refusing singleton adoption'
            ),
        )
        return 2
    term.step(
        'info', 'Daecore is already running',
        detail=f'{claim.host}:{claim.port} (pid {claim.pid}); exiting',
        stream=sys.stdout,
    )
    return 0
