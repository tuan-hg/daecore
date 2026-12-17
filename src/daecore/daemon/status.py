"""Bounded daemon identity and health snapshot with on-disk fallback."""
from __future__ import annotations

import ipaddress
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from daecore import exception_text

if TYPE_CHECKING:
    from daecore.daemon.pidfile import PidfileRead

HEALTH_PROBE_TIMEOUT_SEC = 1.0


def build_snapshot(
    *,
    daecore_home: Path | None = None,
    now: float | None = None,
) -> dict[str, Any]:
    """Read daemon state once; never start it or scan retained event history."""
    from daecore.paths import home as default_home

    home = daecore_home if daecore_home is not None else default_home()
    current_time = now if now is not None else time.time()
    pid_record = _read_pidfile(home)
    pid_data = dict(pid_record.fields) if pid_record is not None else None
    pid = pid_data.get("pid") if pid_data else None
    host = pid_data.get("host") if pid_data else None
    port = pid_data.get("port") if pid_data else None
    started_at = _coerce_float(pid_data.get("started_at")) if pid_data else None
    version = pid_data.get("version") if pid_data else None
    fingerprint = pid_data.get("runtime_fingerprint") if pid_data else None
    from daecore.relay_support.processes import pid_is_alive

    process_alive = bool(
        isinstance(pid, int)
        and not isinstance(pid, bool)
        and pid_is_alive(pid)
    )
    identity_complete = bool(
        pid_record is not None
        and pid_record.complete_current_identity
        and pid_record.state in {"running", "draining"}
    )
    alive = bool(identity_complete and process_alive)
    health = None
    if process_alive and not identity_complete:
        health_error = "daemon_identity_unavailable"
    elif pid_record is None and _pidfile_present(home):
        # A daemon.pid this runtime cannot read (a pre-schema shape, or
        # damage): its endpoint is never adopted, but a status that said
        # "no daemon" would hide the process that may still be serving.
        health_error = "daemon_pidfile_unreadable"
    else:
        health_error = None
    if alive and host is not None and port is not None:
        probe_host = _loopback_host(str(host))
        if probe_host is None:
            health_error = "daemon_endpoint_not_loopback"
        else:
            try:
                health = _fetch_health(
                    probe_host, int(port), pid_data.get("attach_token"),
                )
            except ValueError:
                health_error = "daemon_health_invalid"
                alive = False
            except DaemonCredentialUnprovenError:
                # A listener that cannot prove this run's secret is not the
                # daemon the pidfile describes, whatever answers the port.
                health_error = "daemon_credential_unproven"
                alive = False
            except Exception as exc:  # noqa: BLE001 - a stopped daemon is normal status; the error names its type
                health_error = exception_text.type_name(exc)
            else:
                if health is None:
                    health_error = "daemon_health_invalid"
                    alive = False
    if isinstance(health, dict):
        from daecore.relay_support.identity import health_identifies_daecore

        expected_pid = pid if isinstance(pid, int) and not isinstance(pid, bool) else None
        if not health_identifies_daecore(health) or (
            expected_pid is not None and health.get("pid") != expected_pid
        ):
            health_error = "daemon_identity_mismatch"
            health = None
            alive = False

    drain_state = None
    models_warm = None
    accelerator = None
    execution_profile = None
    models = None
    attachments = None
    readiness = None
    locked = None
    live_updates = None
    transport = None
    posture = None
    uptime = (
        max(0.0, current_time - started_at) if started_at is not None else None
    )
    if isinstance(health, dict):
        alive = True
        version = health.get("version") or version
        fingerprint = health.get("runtime_fingerprint") or fingerprint
        started_at = _coerce_float(health.get("started_at")) or started_at
        uptime = _coerce_float(health.get("uptime_sec"))
        if uptime is None and started_at is not None:
            uptime = max(0.0, current_time - started_at)
        drain = health.get("drain")
        drain_state = drain.get("state") if isinstance(drain, dict) else None
        if health.get("models_warm") is not None:
            models_warm = bool(health.get("models_warm"))
        accelerator = _mapping(health.get("accelerator"))
        execution_profile = _mapping(health.get("execution_profile"))
        models = _mapping(health.get("models"))
        attachments = _mapping(health.get("attachments"))
        readiness = _mapping(health.get("readiness"))
        locked = _mapping(health.get("locked"))
        live_updates = _mapping(health.get("live_updates"))
        transport = _mapping(health.get("transport"))
        posture = _mapping(health.get("posture"))
    if execution_profile is None:
        try:
            from daecore.inference.profile import status_snapshot

            execution_profile = status_snapshot(home, include_live=False)
        except Exception:  # noqa: BLE001 - status leaves out a profile it cannot read
            execution_profile = None
    from daecore.daemon.maintenance.status import read_maintenance_status

    return {
        "version": version,
        "runtime_fingerprint": fingerprint,
        "pid": pid,
        "host": host,
        "port": port,
        "alive": alive,
        "starting": not alive and _starting(home),
        "started_at": started_at,
        "uptime_sec": uptime,
        "drain_state": drain_state,
        "health_error": health_error,
        "daecore_home": str(home),
        "models_warm": models_warm,
        "accelerator": accelerator,
        "execution_profile": execution_profile,
        # Live per-model state exists only in a running daemon.
        "models": models,
        "document_review": _mapping(health.get('document_review')) if isinstance(health, dict) else None,
        "search_timeouts": _mapping(health.get('search_timeouts')) if isinstance(health, dict) else None,
        # Why memory and document tools refuse now; None from a service that does not say.
        "read_refusals": _refusals(health.get('read_refusals')) if isinstance(health, dict) else None,
        **({'labeling': health['labeling']} if isinstance(health, dict) and 'labeling' in health else {}),
        "attachments": attachments,
        "readiness": readiness,
        "locked": locked,
        "live_updates": live_updates,
        "transport": transport,
        "posture": posture,
        "maintenance": read_maintenance_status().as_dict(),
    }


def _starting(home: Path) -> bool:
    """Startup custody is advisory; it never grants endpoint or attach identity."""
    from daecore.lifecycle_gate import LifecycleGateError, LifecycleMode, read_lifecycle_decision
    from daecore.relay_support.spawn_tracking import pending_spawn_active
    from daecore.relay_support.startup_files import UnsafeControlPathError

    try:
        decision = read_lifecycle_decision()
        if decision.active and decision.mode is LifecycleMode.STARTUP:
            return True
        return pending_spawn_active(home)
    except (LifecycleGateError, UnsafeControlPathError, OSError):
        # Unobservable custody cannot prove a start, much less a serving daemon.
        return False


def _loopback_host(host: str) -> str | None:
    candidate = str(host).strip()
    if candidate.startswith("[") and candidate.endswith("]"):
        candidate = candidate[1:-1]
    try:
        address = ipaddress.ip_address(candidate)
    except ValueError:
        return "localhost" if candidate.casefold() == "localhost" else None
    return candidate if address.is_loopback else None


class DaemonCredentialUnprovenError(RuntimeError):
    """The listener did not prove the attach secret its pidfile publishes."""


def _fetch_health(host: str, port: int, token: str | None = None) -> dict[str, Any] | None:
    """Read ``/health``; ``token`` (the pidfile attach secret) unlocks the full tier.

    The ticket is minted through the relay-owned challenge. A listener that
    does not prove the secret its own pidfile publishes is reported as such
    (``DaemonCredentialUnprovenError``) rather than read on the public tier:
    a snapshot with every authenticated field absent must never look like a
    healthy daemon.
    """
    from urllib.request import Request

    from daecore.relay_support.identity import credential_header_detail, urlopen
    from daecore.relay_support.protocol import HEALTH_ROUTE, TICKET_TIMED_OUT, http_url

    headers: dict[str, str] = {}
    if isinstance(token, str) and token:
        headers, reason = credential_header_detail(
            host, port, token, timeout=HEALTH_PROBE_TIMEOUT_SEC,
        )
        if headers is None:
            if reason == TICKET_TIMED_OUT:
                # The same answer as a health read that timed out: busy, and
                # nothing about it says this is not the daemon.
                raise TimeoutError('daemon did not answer its ticket challenge in time')
            raise DaemonCredentialUnprovenError(reason)
    request = Request(http_url(host, port, HEALTH_ROUTE), headers=headers, method="GET")
    with urlopen(
        request,
        timeout=HEALTH_PROBE_TIMEOUT_SEC,
    ) as response:  # noqa: S310 - loopback only
        payload = json.loads(response.read(65536).decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("daemon health response is not an object")
    return payload


def _read_pidfile(home: Path) -> PidfileRead | None:
    from daecore.daemon.pidfile import read_pidfile

    try:
        record = read_pidfile(home / "daemon.pid")
    except OSError:
        return None
    return record


def _pidfile_present(home: Path) -> bool:
    try:
        return (home / "daemon.pid").is_file()
    except OSError:
        return False


def _coerce_float(value: Any) -> float | None:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def _mapping(value: Any) -> dict[str, Any] | None:
    return dict(value) if isinstance(value, dict) else None


def _refusals(value: Any) -> list[dict[str, str]] | None:
    """Each refusal health names, or None when the list is missing or malformed."""
    fields = ('code', 'refuses', 'reason', 'fix')
    if not isinstance(value, list) or not all(
            isinstance(item, dict) and all(isinstance(item.get(name), str) for name in fields) for item in value):
        return None
    return [{name: item[name] for name in fields} for item in value]


def not_serving_models(models: Any) -> tuple[str, ...]:
    """Each model a running daemon's health reports not serving, with the fault it waits on.

    Every reported state but ready or warming is one, such as
    degraded or recovering, named like ``reranker degraded (gpu_provider_failed)``.
    A malformed block, or an entry without a state, reports none.
    """
    if not isinstance(models, dict):
        return ()
    rows = []
    for name, entry in models.items():
        if not isinstance(entry, dict) or not isinstance(entry.get('state'), str) or entry['state'] in {
                'ready', 'warming'}:
            continue
        failure, recovery = entry.get('failure'), entry.get('recovery')
        code = ((failure.get('code') if isinstance(failure, dict) else None)
                or (recovery.get('failure_code') if isinstance(recovery, dict) else None))
        rows.append(f"{name} {entry['state']}" + (f' ({code})' if isinstance(code, str) and code else ''))
    return tuple(rows)


def rebuild_outlook(snapshot: dict[str, Any]) -> tuple[str, dict[str, Any] | None] | None:
    """What becomes of the rebuild the served index needs for the current policy.

    Health compares the served index with the policy. Automatic sync rebuilds
    it in the background (``("background", None)``) unless a durable corpus
    pause holds it until the operator acts (``("paused", pause)``). None when
    no rebuild is due, a geometry change waits for an explicit refresh, or a
    locked store defers it until content access returns.
    """
    live = snapshot.get("live_updates") or {}
    corpus, configuration = live.get("corpus") or {}, live.get("configuration") or {}
    locked = (snapshot.get("locked") or {}).get("active")
    if (not corpus.get("enabled") or not configuration.get("corpus_pending")
            or configuration.get("hard_refresh_required") or locked):
        return None
    pause = corpus.get("pause")
    return ("paused", pause) if isinstance(pause, dict) else ("background", None)


__all__ = [
    "HEALTH_PROBE_TIMEOUT_SEC",
    "build_snapshot",
    "not_serving_models",
    "rebuild_outlook",
]
