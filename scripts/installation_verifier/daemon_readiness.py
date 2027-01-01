"""Wait for a daemon to serve, then prove the first recall and its unauthenticated routes."""
from __future__ import annotations

import functools
import json
import time
from datetime import datetime
from pathlib import Path

from installation_verifier import (
    host_registrations,
    profiles,
    runner,
    sandbox,
)
from installation_verifier.receipt import STATUS_FAILED, STATUS_NOT_RUN

#: These steps stop, restart or replace the daemon, which can take longer to
#: settle than one lifecycle verb.
port_settles = functools.partial(sandbox.port_settles, timeout=75.0)


def stable_relay_readback(
    drive: runner.Runner, active_python: Path,
) -> tuple[bool, dict[str, object]]:
    """Whether the connection program hosts launch is the promoted runtime's own, kept outside every runtime.

    Collection keeps only the active runtime and one predecessor, so a program published under
    ``runtime/`` would dangle after two promotions, and a stale one would speak an older contract
    to the daemon the pointer just selected.
    """
    try:
        managed = drive.managed_relay
        if managed is None or drive.active_runtime_python() != active_python:
            raise ValueError('the runtime selection changed')
        return True, managed.verify(drive.box, active_python)
    except (OSError, RuntimeError, ValueError) as exc:
        return False, {'transport': 'managed', 'matches_promoted_runtime': False, 'failure': type(exc).__name__}


def _daemon_ready_readback(
    outcome: runner.Outcome,
    *,
    require_resident: bool,
) -> tuple[bool, dict]:
    """Read the public status contract for a healthy sandbox daemon."""
    payload = runner.json_object(outcome)
    daemon = payload.get("daemon") if payload is not None else None
    attachments = daemon.get("attachments") if isinstance(daemon, dict) else None
    running = bool(
        outcome.ok
        and isinstance(daemon, dict)
        and daemon.get("state") == "running"
        and daemon.get("recall_ready") is True
    )
    resident = bool(
        isinstance(attachments, dict)
        and attachments.get("keep_running") is True
    )
    return running and (resident or not require_resident), {
        **outcome.receipt_evidence(operation="status"),
        "daemon_state": daemon.get("state") if isinstance(daemon, dict) else None,
        "recall_ready": (
            daemon.get("recall_ready") if isinstance(daemon, dict) else None
        ),
        "keep_running": (
            attachments.get("keep_running")
            if isinstance(attachments, dict)
            else None
        ),
    }


def wait_for_daemon_readiness(
    drive: runner.Runner,
    *,
    require_resident: bool,
    timeout: float = 75.0,
) -> tuple[runner.Outcome, bool, dict]:
    """Poll the public status contract until recall is actually ready."""
    deadline = time.monotonic() + timeout
    while True:
        outcome = drive.run("status", "--json", timeout=120)
        ready, evidence = _daemon_ready_readback(
            outcome,
            require_resident=require_resident,
        )
        if ready or time.monotonic() >= deadline:
            return outcome, ready, evidence
        time.sleep(0.25)


_STARTUP_PASS_EVENT = 'daecore.background.daemon_scheduler'


def wait_for_startup_maintenance(drive: runner.Runner, *, timeout: float = 60.0) -> dict:
    """Wait for a resident daemon to finish its startup maintenance pass.

    An installed predecessor proves the daemon's identity with a one-second
    health read before restarting it, which a daemon still running that pass
    can miss. An operator restarts a settled daemon, so this waits for
    readiness and then for the pass, sharing one ``timeout``. A daemon with
    nothing due logs no pass, so the wait is bounded and its evidence names
    what ended it.
    """
    started = time.monotonic()
    deadline = started + timeout
    status, ready, _readiness = wait_for_daemon_readiness(drive, require_resident=True, timeout=timeout)
    try:
        since = datetime.fromisoformat(json.loads(status.stdout)['daemon']['started_at'])
    except (ValueError, KeyError, TypeError):
        since = None
    completed = False
    while ready and since is not None and time.monotonic() < deadline:
        completed = _startup_pass_completed(drive.box.home / 'daemon_events.jsonl', since=since)
        if completed:
            break
        time.sleep(0.5)
    return {'ready': ready, 'startup_pass_completed': completed,
            'waited_ms': round((time.monotonic() - started) * 1000, 1)}


def _startup_pass_completed(events: Path, *, since: datetime) -> bool:
    """Whether the daemon event log records a completed scheduler pass at or after ``since``."""
    try:
        lines = events.read_text(encoding='utf-8', errors='replace').splitlines()
    except OSError:
        return False
    for line in reversed(lines):
        try:
            event = json.loads(line)
            if (event.get('kind') == 'operation.completed'
                    and event.get('operation_type') == _STARTUP_PASS_EVENT
                    and datetime.fromisoformat(event['timestamp']) >= since):
                return True
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
    return False


def _bank_recall_cold(drive, *, exact: bool, payload: dict | None) -> dict:
    """Record the cold recall: the probe's first tools/call through the real relay.

    The sample is the probe's own measurement of that one call, so daemon
    spawn and MCP session setup are excluded and a failed probe banks no
    sample. No limit is approved for it yet; the row stays ``open`` and feeds
    the cold-start optimization admission rule rather than judging the run.
    """
    first_call_ms = (payload or {}).get("first_call_ms")
    samples = (
        [float(first_call_ms)]
        if exact and isinstance(first_call_ms, int | float) and not isinstance(first_call_ms, bool)
        else []
    )
    first_call = (payload or {}).get("first_call") or "recent_context"
    threshold, source = profiles.measurement_limit("recall_cold")
    return drive.receipt.measure(
        name="recall_cold",
        unit="ms",
        samples=samples,
        threshold=threshold,
        threshold_source=source,
        cost_class="cold-start",
        notes=(
            f"first tools/call ({first_call}) through the installed stdio relay on a "
            "cold launcher, timed inside the probe after session setup"
        ),
    )


def mcp_probe_passed(outcome: runner.Outcome, payload: dict | None) -> bool:
    """Whether one cold/reattaching MCP probe completed without a retry."""
    return bool(
        outcome.ok
        and payload is not None
        and payload.get("first_call_started") == 1
        and payload.get("first_call_completed") == 1
        and all(
            payload.get(name) is True
            for name in (
                "initialized",
                "required_tools_present",
                "first_call_ok",
                "health_ok",
            )
        )
    )


# Probe payload keys that belong to the route sweep step, not the recall step.
_ROUTE_SWEEP_KEYS = frozenset({
    "unauthenticated_routes", "public_health_keys", "mcp_refusal_kind",
})


def probe_evidence(outcome: runner.Outcome, payload: dict | None) -> dict:
    """One probe for the receipt, without the route sweep that has a step of its own."""
    return {
        **outcome.receipt_evidence(operation="mcp_probe"),
        **{key: value for key, value in (payload or {}).items() if key not in _ROUTE_SWEEP_KEYS},
    }


def record_cold_mcp_recall(
    drive: runner.Runner,
    *,
    bank_cold: bool,
    first_call: str = "recent_context",
    query: str = "",
) -> tuple[bool, dict | None]:
    """Prove a cold launcher's first recall once; optionally bank ``recall_cold``.

    The claim is cold only when nothing listens on the run port first, so the
    probe demand-starts the daemon itself. Quick checks the recent-context
    read as a behavioral proof; release drives a real
    ``recall`` over the seeded query with the required models resident and
    banks the measurement the optimization admission rule compares with the
    warm recall of the same run.
    """
    down = not port_settles(drive.box.port, expected=False)
    runner.check(
        drive, "daemon_absent_before_first_mcp_call", down,
        passed="the prior daemon exited through normal demand lifetime",
        failed="a daemon remained resident, so cold MCP startup was not proven",
    )
    if not down:
        return False, None

    outcome, payload = drive.probe_mcp(first_call=first_call, query=query)
    exact = mcp_probe_passed(outcome, payload)
    if not exact:
        drive.retain_for_diagnosis(outcome)
    if bank_cold:
        _bank_recall_cold(drive, exact=exact, payload=payload)
    failure = "the cold launcher or its single first recall call did not pass"
    code = (payload or {}).get("first_call_error_code")
    if type(code) is int:
        failure = f"the first {first_call} call returned MCP error {code}"
        if payload.get("models_warming") is True:
            failure += " while the models were still warming"
            if component := payload.get("cold_component"):
                failure += f" ({component} cold)"
    runner.check(
        drive, "first_mcp_recall", exact,
        passed="the cold launcher initialized and its first recall tool call passed once",
        failed=failure,
        data=probe_evidence(outcome, payload),
        duration_ms=outcome.duration_ms,
    )
    return exact, payload


def record_program_connection(drive: runner.Runner) -> None:
    """While the service is down, a program gets its tools from setup's connection file alone.

    ``tools_ms`` in the evidence is how long it waited, to compare with the time limits of agent frameworks.
    """
    down = not port_settles(drive.box.port, expected=False)
    try:
        server, environment = host_registrations.registration(drive.box, host_registrations.PROGRAMS)
    except (OSError, ValueError) as exc:
        drive.record(profiles.PROGRAM_SCENARIO, status=STATUS_FAILED,
                     detail=f'the connection file for programs is missing or wrong ({type(exc).__name__})')
        return
    outcome, payload = drive.probe_mcp(first_call='health', server=server, server_env=environment)
    served = mcp_probe_passed(outcome, payload)
    if not served:
        drive.retain_for_diagnosis(outcome)
    runner.check(
        drive, profiles.PROGRAM_SCENARIO, down and served,
        passed='a program started the stopped service through the connection file and got its tools',
        failed='a program did not start the stopped service through the connection file',
        data={**probe_evidence(outcome, payload), 'service_was_down': down},
        duration_ms=outcome.duration_ms,
    )


def _compare_public_health(declared: object, published: object) -> tuple[bool, list[str], list[str]]:
    """Whether the public tier published exactly its declared fields, then the leaked and the absent ones.

    They are different failures: a leaked field is the gate letting authenticated detail through, an absent
    one is a public tier that does not publish what the relay reads.
    """
    if not isinstance(declared, list) or not isinstance(published, list):
        return False, [], []
    leaked, absent = sorted(set(published) - set(declared)), sorted(set(declared) - set(published))
    return not leaked and not absent, leaked, absent


def _sweep_evidence(contract: dict, payload: dict) -> dict:
    """How the credential-free sweep compares with the installed contract, as the receipt keeps it."""
    observed = payload.get("unauthenticated_routes") or {}
    mismatched = sorted(
        f"{method} {path}"
        for method, path, expected in runner.UNAUTHENTICATED_ROUTE_SWEEP
        if observed.get(f"{method} {path}") != expected
    )
    keys_match, leaked, absent = _compare_public_health(
        contract.get("public_health_fields"), payload.get("public_health_keys"),
    )
    expected_kind = contract.get("unauthenticated_kind")
    return {
        "route_count": len(runner.UNAUTHENTICATED_ROUTE_SWEEP),
        "mismatched": mismatched,
        # The status or error each mismatched route gave, so a failed run says whether
        # the gate let a request through or the answer was lost.
        "answered": {route: observed.get(route) for route in mismatched},
        "public_health_keys_match": keys_match,
        "public_health_leaked": leaked,
        "public_health_absent": absent,
        "mcp_refusal_kind_matches": isinstance(expected_kind, str) and payload.get("mcp_refusal_kind") == expected_kind,
        "contract_readable": bool(contract),
    }


def record_unauthenticated_route_sweep(
    drive: runner.Runner, payload: dict | None,
) -> bool:
    """Judge the probe's credential-free route sweep against the installed contract.

    Every gated route must answer 401, the public challenge route 400 for an
    empty body, and the public health tier 200 with exactly the key set the
    installed relay declares; the MCP refusal must carry the installed
    reconnect kind. Statuses and key names are the only evidence kept.
    """
    if payload and payload.get("first_call_completed") == 0 and "unauthenticated_routes" not in payload:
        drive.record(
            "unauthenticated_routes_refused", status=STATUS_NOT_RUN,
            detail="the probe stopped before it could check the routes without a credential",
        )
        return False
    evidence = _sweep_evidence(drive.installed_transport_contract() or {}, payload or {})
    passed = (not evidence["mismatched"] and evidence["public_health_keys_match"]
              and evidence["mcp_refusal_kind_matches"])
    runner.check(
        drive, "unauthenticated_routes_refused", passed,
        passed="every route without a credential answered as the installed contract "
            "requires and the public health tier published exactly its declared fields",
        failed="a route without a credential did not answer as the installed "
                 f"contract requires; mismatched={evidence['answered'] or 'none'}, "
                 f"public_health_leaked={evidence['public_health_leaked'] or 'none'}, "
                 f"public_health_absent={evidence['public_health_absent'] or 'none'}, "
                 f"mcp_refusal_kind_matches={evidence['mcp_refusal_kind_matches']}",
        data=evidence,
    )
    return passed
