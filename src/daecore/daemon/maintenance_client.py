"""Ask the running daemon to pause, reopen, stop or restart for offline maintenance.

Nothing here decides whether maintenance may go on. Each call proves it is
talking to the daemon it means to, and reports what that daemon did, so an
unconfirmed pause can never read as a clean one.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from daecore.daemon.maintenance.intent import MaintenanceIntent


class MaintenanceFenceError(RuntimeError):
    """Offline maintenance could not enter, advance, or reopen safely."""


class SafeMaintenanceEntryError(MaintenanceFenceError):
    """Entry failed while a clean provisional unwind is still proven safe."""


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


def admin_credential(
    host: str, port: int, *, timeout: float, attempts: int = 1,
) -> dict[str, str] | None:
    """One per-request ticket for the daemon's admin routes, or ``None``.

    The daemon must prove this run's secret through the challenge before any
    credential leaves. The whole proof is retried ``attempts`` times, the
    pidfile-to-health identity read included: a daemon that is still loading
    its models answers ``/health`` late, and one late answer must not read
    as a listener that never proves itself. Nothing is sent to one that
    never does.
    """
    import time

    from daecore.relay_support.identity import credential_header, daemon_secret_for

    for attempt in range(max(1, attempts)):
        if attempt:
            time.sleep(0.2)
        secret = daemon_secret_for(host, port)
        if secret is None:
            continue
        credential = credential_header(host, port, secret, timeout=timeout)
        if credential is not None:
            return credential
    return None


def _request_daemon_quiescence(
    host: str,
    port: int,
    intent: MaintenanceIntent,
    *,
    timeout_sec: float,
) -> dict:
    from urllib.error import HTTPError, URLError
    from urllib.request import Request

    from daecore.relay_support.identity import urlopen

    payload = json.dumps(
        {
            "intent_hash": intent.intent_hash,
            "correlation_id": intent.correlation_id,
            "timeout_sec": timeout_sec,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    from daecore.relay_support.protocol import http_url

    # Admin routes sit behind the authentication gate: the ticket is minted
    # from the secret the daemon published only after it proved that secret.
    # Nothing was sent when the proof fails, so there is nothing to reopen and
    # the provisional entry unwinds cleanly instead of leaving the installation
    # awaiting recovery. A listener that answers TCP but cannot be proven is
    # typically a daemon in its last shutdown moments, whose pidfile is already
    # gone, so the challenge is retried briefly before the entry aborts.
    credential = admin_credential(host, port, timeout=5.0, attempts=3)
    if credential is None:
        raise SafeMaintenanceEntryError(
            "Daecore did not prove its identity, so it was not asked to pause"
        )
    request = Request(
        http_url(host, port, '/admin/maintenance/quiesce'),
        data=payload,
        headers={"Content-Type": "application/json", **credential},
        method="POST",
    )
    response_grace = min(5.0, max(1.0, timeout_sec * 0.1))
    try:
        with urlopen(request, timeout=timeout_sec + response_grace) as response:  # noqa: S310
            body = json.loads(response.read(65536).decode("utf-8"))
            status = int(response.status)
    except (HTTPError, OSError, TimeoutError, URLError, ValueError) as exc:
        if request_daemon_reopen(host, port, intent):
            raise SafeMaintenanceEntryError(
                "Daecore did not confirm the pause and is accepting work again"
            ) from exc
        raise MaintenanceFenceError(
            "Daecore may still be pausing, and the pause could not be cancelled"
        ) from exc
    if not 200 <= status < 300 or not isinstance(body, dict) or body.get(
        "quiesced"
    ) is not True:
        if request_daemon_reopen(host, port, intent):
            raise SafeMaintenanceEntryError(
                "Daecore gave an invalid answer to the pause request and is accepting work again"
            )
        raise MaintenanceFenceError(
            "Daecore gave an invalid answer to the pause request, and the pause could not be cancelled"
        )
    return body


def request_daemon_reopen(
    host: str,
    port: int,
    intent: MaintenanceIntent,
) -> bool:
    """Ask the daemon to undo only this operation's provisional quiescence."""
    from urllib.error import HTTPError, URLError
    from urllib.request import Request

    from daecore.relay_support.identity import urlopen

    payload = json.dumps(
        {
            "intent_hash": intent.intent_hash,
            "correlation_id": intent.correlation_id,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    from daecore.relay_support.protocol import http_url

    # Reopening is the safety valve after a failed quiescence: give the
    # challenge a few attempts before declaring the daemon unreachable.
    credential = admin_credential(host, port, timeout=5.0, attempts=3)
    if credential is None:
        return False
    request = Request(
        http_url(host, port, '/admin/maintenance/reopen'),
        data=payload,
        headers={"Content-Type": "application/json", **credential},
        method="POST",
    )
    try:
        with urlopen(request, timeout=5.0) as response:  # noqa: S310
            body = json.loads(response.read(65536).decode("utf-8"))
            return 200 <= int(response.status) < 300 and body.get("reopened") is True
    except (HTTPError, OSError, TimeoutError, URLError, ValueError):
        return False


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
    health = trust.daemon_health(host, port)
    if not identity.health_identifies_daecore(health):
        raise SafeMaintenanceEntryError(
            f"{host}:{port} answers, but not as a proven Daecore"
        )
    pid = trust.owned_daemon_pid(host, port, health=health)
    if pid is None:
        raise SafeMaintenanceEntryError(
            "Daecore answered, but its process could not be identified"
        )
    from daecore.lifecycle_gate import process_start_identity

    expected_start_identity = process_start_identity(pid)
    answer = _request_daemon_quiescence(
        host,
        port,
        intent,
        timeout_sec=timeout_sec,
    )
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
