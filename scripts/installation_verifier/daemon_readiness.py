"""Wait for a daemon to serve, then prove the first recall and its unauthenticated routes."""
from __future__ import annotations

import functools
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

from installation_verifier import (
    profiles,
    runner,
    sandbox,
)
from installation_verifier.receipt import STATUS_NOT_RUN

#: These steps stop, restart or replace the daemon, which can take longer to
#: settle than one lifecycle verb.
port_settles = functools.partial(sandbox.port_settles, timeout=75.0)


def stable_relay_readback(
    drive: runner.Runner, active_python: Path,
) -> tuple[bool, dict[str, object]]:
    """Compare the host-facing stable relay with the promoted runtime's copy.

    Hosts spawn the stable copy (``sandbox.stable_relay``); runtime collection keeps only
    the active runtime and one predecessor, so a relay published anywhere
    under ``runtime/`` would dangle after two promotions. Publication must
    also track the promotion: a stale copy would speak an older contract to
    the daemon the pointer just selected.
    """
    try:
        managed = getattr(drive, 'managed_relay', None)
        if managed is not None:
            if drive.active_runtime_python() != active_python:
                raise ValueError('the runtime selection changed')
            return True, managed.verify(drive.box, active_python)
    except (OSError, RuntimeError, ValueError) as exc:
        return False, {'transport': 'managed', 'matches_promoted_runtime': False, 'failure': type(exc).__name__}
    home = drive.box.home
    stable = sandbox.stable_relay(drive.box)
    runtime_root = active_python.parent.parent
    sites = [runtime_root / "Lib" / "site-packages"]
    for base in ("lib", "lib64"):
        sites.extend(sorted((runtime_root / base).glob("python*/site-packages")))
    promoted = next(
        (site / "daecore" / "relay.py" for site in sites
         if (site / "daecore" / "relay.py").is_file()),
        None,
    )
    try:
        stable_bytes = stable.read_bytes() if stable.is_file() else None
        promoted_bytes = promoted.read_bytes() if promoted is not None else None
        outside_runtime = not stable.resolve().is_relative_to(
            (home / "runtime").resolve(),
        )
    except OSError:
        stable_bytes = promoted_bytes = None
        outside_runtime = False
    matches = stable_bytes is not None and stable_bytes == promoted_bytes
    evidence: dict[str, object] = {
        "stable_relay": str(stable),
        "stable_relay_present": stable_bytes is not None,
        "promoted_relay_present": promoted_bytes is not None,
        "matches_promoted_runtime": matches,
        "outside_runtime_dir": outside_runtime,
    }
    if stable_bytes is not None:
        evidence["stable_relay_sha256"] = hashlib.sha256(stable_bytes).hexdigest()
    return bool(matches and outside_runtime), evidence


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
        data={
            **outcome.receipt_evidence(operation="mcp_probe"),
            **{
                key: value for key, value in (payload or {}).items()
                if key not in _ROUTE_SWEEP_KEYS
            },
        },
        duration_ms=outcome.duration_ms,
    )
    return exact, payload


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
    contract = drive.installed_transport_contract() or {}
    expected_keys = contract.get("public_health_fields")
    expected_kind = contract.get("unauthenticated_kind")
    observed = (payload or {}).get("unauthenticated_routes") or {}
    mismatched = sorted(
        f"{method} {path}"
        for method, path, expected in runner.UNAUTHENTICATED_ROUTE_SWEEP
        if observed.get(f"{method} {path}") != expected
    )
    # The status or error each mismatched route gave, so a failed run says whether
    # the gate let a request through or the answer was lost.
    answered = {route: observed.get(route) for route in mismatched}
    observed_keys = (payload or {}).get("public_health_keys")
    declared = set(expected_keys) if isinstance(expected_keys, list) else None
    published = set(observed_keys) if isinstance(observed_keys, list) else None
    # A leaked field and an absent field are different failures: the first is
    # the gate letting authenticated detail through, the second is a public
    # tier that did not publish what the relay reads. Name each.
    leaked = sorted(published - declared) if declared is not None and published is not None else []
    absent = sorted(declared - published) if declared is not None and published is not None else []
    keys_match = declared is not None and published is not None and not leaked and not absent
    kind_matches = (
        isinstance(expected_kind, str)
        and (payload or {}).get("mcp_refusal_kind") == expected_kind
    )
    passed = not mismatched and keys_match and kind_matches
    runner.check(
        drive, "unauthenticated_routes_refused", passed,
        passed="every route without a credential answered as the installed contract "
            "requires and the public health tier published exactly its declared fields",
        failed="a route without a credential did not answer as the installed "
                 f"contract requires; mismatched={answered or 'none'}, "
                 f"public_health_leaked={leaked or 'none'}, "
                 f"public_health_absent={absent or 'none'}, "
                 f"mcp_refusal_kind_matches={kind_matches}",
        data={
            "route_count": len(runner.UNAUTHENTICATED_ROUTE_SWEEP),
            "mismatched": mismatched,
            "answered": answered,
            "public_health_keys_match": keys_match,
            "public_health_leaked": leaked,
            "public_health_absent": absent,
            "mcp_refusal_kind_matches": kind_matches,
            "contract_readable": bool(contract),
        },
    )
    return passed
