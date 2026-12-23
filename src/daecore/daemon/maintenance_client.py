"""Ask the running daemon to pause, reopen, stop or restart for offline maintenance.

Nothing here decides whether maintenance may go on. Each call proves it is
talking to the daemon it means to, and reports what that daemon did, so an
unconfirmed pause can never read as a clean one.
"""

from __future__ import annotations

from dataclasses import dataclass

from daecore.daemon.maintenance.intent import MaintenanceIntent

# How long a daemon that is already shutting down gets to close its endpoint.
_EXIT_SETTLE_SEC = 1.0


class MaintenanceFenceError(RuntimeError):
    """Offline maintenance could not enter, advance, or reopen safely."""


class SafeMaintenanceEntryError(MaintenanceFenceError):
    """Entry failed while a clean provisional unwind is still proven safe."""


class UnprovenDaemonError(SafeMaintenanceEntryError):
    """Something holds the endpoint without proving it is Daecore. Its text names the repair."""


@dataclass(frozen=True)
class DaemonStopResult:
    was_running: bool
    detail: str


@dataclass(frozen=True)
class QuiescedDaemon:
    host: str
    port: int
    pid: int
    start_identity: str | None
    supports_reads: bool


def daemon_lock_context():
    from daecore.daemon_lock import acquire_exclusive
    from daecore.paths import home

    return acquire_exclusive(home() / "daemon.lock")


def daemon_service_was_running() -> bool:
    """Observe service posture after intent publication blocks new spawns."""
    from daecore.daemon import trust
    from daecore.relay_support import identity

    _url, host, port, _explicit_url = trust.resolve_endpoint()
    return bool(identity.tcp_alive(host, port))


def _named(intent: MaintenanceIntent) -> dict:
    """The fields by which the daemon matches a request to the maintenance records on disk."""
    return {"intent_hash": intent.intent_hash, "correlation_id": intent.correlation_id}


def _request_daemon_quiescence(
    host: str,
    port: int,
    pid: int,
    intent: MaintenanceIntent,
    *,
    timeout_sec: float,
) -> dict:
    from daecore.daemon import admin_request, replacement

    reply = admin_request.send(
        host, port, '/admin/maintenance/quiesce', {**_named(intent), "timeout_sec": timeout_sec},
        expected_pid=pid, timeout=timeout_sec + min(5.0, max(1.0, timeout_sec * 0.1)),
    )
    if reply.confirms("quiesced"):
        return reply.body
    if reply.unproven:
        # Nothing was sent, so there is no pause to cancel. A daemon in its last moments has already
        # removed its record: once its endpoint closes too, the entry can count it as stopped.
        replacement.wait_for_endpoint_down(host, port, _EXIT_SETTLE_SEC)
        raise SafeMaintenanceEntryError(
            "Daecore did not prove its identity, so it was not asked to pause"
        )
    if request_daemon_reopen(host, port, intent):
        raise SafeMaintenanceEntryError(
            "Daecore did not confirm the pause and is accepting work again"
        )
    raise MaintenanceFenceError(
        "Daecore may still be pausing, and the pause could not be cancelled"
    )


def request_daemon_reopen(
    host: str,
    port: int,
    intent: MaintenanceIntent,
) -> bool:
    """Ask the daemon to undo only this operation's provisional quiescence.

    Any proven Daecore there may be asked: the request names this operation's
    records, so it changes nothing on a daemon that this operation never paused.
    """
    from daecore.daemon import admin_request

    return admin_request.send(
        host, port, '/admin/maintenance/reopen', _named(intent), timeout=5.0,
    ).confirms("reopened")


def reopen_abandoned_daemon(intent: MaintenanceIntent) -> bool:
    """Resume a daemon that a dead owner may have left paused, or refuse while it may still be.

    True means that this installation's daemon confirmed that it is taking work.
    Only the maintenance records authorize the resume, so the caller must keep them when this
    refuses: without them the daemon would turn work away until somebody restarts it.
    """
    from daecore.daemon import trust
    from daecore.relay_support import identity

    _url, host, port, _explicit_url = trust.resolve_endpoint()
    if not identity.tcp_alive(host, port):
        return False
    health = trust.proof_health(host, port)
    pid = trust.owned_daemon_pid(host, port, health=health)
    silent = _is_silent_daemon(pid, health)
    if not silent and (pid is None or health is None):
        return False
    if silent or not request_daemon_reopen(host, port, intent):
        raise MaintenanceFenceError(
            f"Daecore (process {pid}) may still be paused by the interrupted operation and did not "
            f"confirm that it resumed; run the command again, and if this repeats, end process {pid} first"
        )
    return True


def _is_silent_daemon(pid: int | None, health: dict | None) -> bool:
    """Whether the daemon itself is up but gave no answer, and ``pid`` is not a later process with its number."""
    from daecore.daemon import trust
    from daecore.relay_support import processes

    if pid is None or health is not None:
        return False
    start = trust.published_start_token(pid)
    return start is not None and processes.process_start_token(pid) == start


def _raise_quiescence_abort(
    message: str,
    *,
    host: str,
    port: int,
    intent: MaintenanceIntent,
) -> None:
    from daecore.relay_support import identity

    if not identity.tcp_alive(host, port):
        raise SafeMaintenanceEntryError(f"{message}; Daecore is no longer serving")
    if request_daemon_reopen(host, port, intent):
        raise SafeMaintenanceEntryError(
            f"{message}; Daecore is accepting work again"
        )
    raise MaintenanceFenceError(f"{message}; the pause could not be cancelled")


def quiesce_daemon(
    intent: MaintenanceIntent,
    *,
    timeout_sec: float,
) -> QuiescedDaemon | None:
    from daecore.daemon import trust
    from daecore.relay_support import identity

    _url, host, port, _explicit_url = trust.resolve_endpoint()
    if not identity.tcp_alive(host, port):
        return None
    health = trust.proof_health(host, port)
    pid = trust.owned_daemon_pid(host, port, health=health)
    if _is_silent_daemon(pid, health):
        raise UnprovenDaemonError(
            f"Daecore is running as process {pid} but did not answer; try again, and if this repeats, "
            "end that process first"
        )
    if not identity.health_identifies_daecore(health):
        raise UnprovenDaemonError(
            f"{host}:{port} answers, but not as a proven Daecore; stop the program that uses it, then try again"
        )
    if pid is None:
        raise SafeMaintenanceEntryError(
            "Daecore answered, but its process could not be identified"
        )
    from daecore.lifecycle_gate import process_start_identity

    expected_start_identity = process_start_identity(pid)
    answer = _request_daemon_quiescence(host, port, pid, intent, timeout_sec=timeout_sec)
    from daecore.relay_support.protocol import supports_update_window

    return QuiescedDaemon(host, port, pid, expected_start_identity,
                           supports_update_window(answer.get('capabilities')))


def verify_quiesced_daemon(daemon, intent):
    from daecore.daemon import trust
    from daecore.lifecycle_gate import process_start_identity

    host, port, pid = daemon.host, daemon.port, daemon.pid
    if (
        trust.owned_daemon_pid(
            host,
            port,
            health=trust.daemon_health(host, port),
        ) != pid
    ):
        _raise_quiescence_abort(
            "Daecore changed while pausing, so it was not stopped",
            host=host,
            port=port,
            intent=intent,
        )
    # PID equality alone cannot prove continuity on Windows, where pids
    # recycle aggressively: re-check the start-identity token captured
    # before quiescence so a reused pid is never signalled.
    if (
        daemon.start_identity is not None
        and process_start_identity(pid) != daemon.start_identity
    ):
        _raise_quiescence_abort(
            "Daecore restarted while pausing, so it was not stopped",
            host=host,
            port=port,
            intent=intent,
        )


def stop_quiesced_daemon(daemon, intent):
    from daecore.daemon import replacement, trust

    verify_quiesced_daemon(daemon, intent)
    host, port, pid = daemon.host, daemon.port, daemon.pid
    if not replacement.stop_drained_daemon(host, port, pid, trust.published_start_token(pid)):
        _raise_quiescence_abort(
            f"Daecore pid {pid} did not exit",
            host=host,
            port=port,
            intent=intent,
        )
    if not replacement.wait_for_endpoint_down(host, port):
        _raise_quiescence_abort(
            f"{host}:{port} still answered after Daecore stopped",
            host=host,
            port=port,
            intent=intent,
        )
    try:
        from daecore.daemon.pidfile import remove_pidfile

        if not remove_pidfile(
            trust.pidfile_path(), expected_pid=pid,
        ):
            _raise_quiescence_abort(
                'the Daecore pidfile changed ownership during shutdown cleanup',
                host=host,
                port=port,
                intent=intent,
            )
    except OSError as exc:
        _raise_quiescence_abort(
            f'Daecore pidfile cleanup failed: {exc}',
            host=host,
            port=port,
            intent=intent,
        )
    return DaemonStopResult(True, f"Daecore paused and stopped on {host}:{port}")


def quiesce_and_stop_daemon(intent: MaintenanceIntent, *, timeout_sec: float) -> DaemonStopResult:
    daemon = quiesce_daemon(intent, timeout_sec=timeout_sec)
    if daemon is None:
        return DaemonStopResult(False, 'Daecore was not running')
    return stop_quiesced_daemon(daemon, intent)


def restart_daemon() -> bool:
    from daecore.daemon import spawning, trust
    from daecore.daemon.spawn_guard import daemon_spawn_refusal, is_peer_startup
    from daecore.relay_support import identity

    refusal = daemon_spawn_refusal()
    if refusal is not None and not is_peer_startup(refusal):
        return False
    _url, host, port, explicit_url = trust.resolve_endpoint()
    if is_peer_startup(refusal):
        return spawning.wait_for_peer_daemon(host, port, explicit_url=explicit_url)
    if trust.daemon_trusted(
        host,
        port,
        explicit_url=explicit_url,
    ):
        return True
    if identity.tcp_alive(host, port):
        return False
    return bool(
        spawning.spawn_and_wait(host, port, explicit_url)
    )
