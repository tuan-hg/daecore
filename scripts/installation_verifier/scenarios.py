"""Installed-system scenarios shared by verifier profiles."""
from __future__ import annotations

import hashlib
import json
import re
import time
import tomllib
from pathlib import Path

from installation_verifier import equivalence, runner, sandbox
from installation_verifier.receipt import (
    STATUS_FAILED,
    STATUS_NOT_RUN,
    STATUS_PASSED,
)

_DOCTOR_AREA_NAMES = (
    "Runtime & configuration",
    "Models & acceleration",
    "Storage & encryption",
    "Memory lifecycle",
    "Index & retrieval",
    "Background services",
    "Monitoring & repair",
    "Host integrations",
    "Recovery",
)
_DOCTOR_SCHEMA_VERSION = 4
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_UPDATE_PROBE = Path(__file__).with_name('update_probe.py')
UPDATE_CRASH_BOUNDARIES = (
    'update-checkpoint-sealed', 'update-projection-converged',
    'update-runtime-selected', 'update-data-verified',
    'maintenance-selected-before-reopen', 'maintenance-reopened',
)
_UPDATE_ALLOWED_ATTENTION = {
    "models.acceleration.health": {"acceleration_not_active"},
    "models.inference.health": {"reranker_provider_unavailable"},
    "background.services.health": {"transport_legacy_relay_refused"},
}
# The daemon counts every credential-less frame on its MCP route as a
# legacy-relay refusal and Doctor reports the count as service-continuity
# attention. This run sends exactly the MCP-route entries of the sweep with
# no credential, on purpose, so that attention is accepted only at exactly
# that count: one refusal more would be a relay the update left behind.
_SWEEP_MCP_REFUSALS = sum(
    1 for _method, path, _status in runner.UNAUTHENTICATED_ROUTE_SWEEP
    if path == "/mcp" or path.startswith("/mcp/")
)


# A memory write commits the canonical record and its projection obligation;
# the daemon's outbox drainer projects it into the served index afterwards,
# which costs one embedding. When no daemon is running, the first search
# also spawns the demand-lived daemon (16 to 19 seconds on the reference
# host) and is answered while that drainer is still working: the record then
# sits in the answer's ``pending`` sidecar, not in its items. A search issued
# in that window is not a lost record, so a readback polls until a delivered
# item names the marker and reports what it waited.
PROJECTION_POLL_DEADLINE_SEC = 60.0
PROJECTION_POLL_INTERVAL_SEC = 0.5


def poll_until(
    run,
    found,
    *,
    retryable=None,
    deadline_sec: float = PROJECTION_POLL_DEADLINE_SEC,
    interval_sec: float = PROJECTION_POLL_INTERVAL_SEC,
    clock=time.monotonic,
    sleep=time.sleep,
) -> tuple[runner.Outcome, dict[str, object]]:
    """Repeat ``run()`` until ``found(outcome)`` holds or the deadline passes.

    Returns the last outcome with ``{attempts, waited_ms}``; the caller
    decides the step from that outcome, so a marker that never appears still
    fails with the last output retained. ``found`` must read the structured
    answer rather than the raw text: a search echoes its own query and lists
    an acknowledged but unprojected write in its ``pending`` sidecar, so the
    marker's presence somewhere in the output proves nothing.
    """
    started = clock()
    attempts = 0
    while True:
        attempts += 1
        outcome = run()
        if not outcome.accepted and (retryable is None or not retryable(outcome)):
            break
        if found(outcome):
            break
        if clock() - started >= deadline_sec:
            break
        sleep(interval_sec)
    waited_ms = round((clock() - started) * 1000.0, 3)
    return outcome, {"attempts": attempts, "waited_ms": waited_ms}


def published_index_chunks(outcome: runner.Outcome) -> int | None:
    """Return a positive public chunk count, never infer from exit zero."""
    if not outcome.ok:
        return None
    try:
        payload = json.loads(outcome.stdout)
    except (TypeError, ValueError):
        return None
    totals = payload.get("totals") if isinstance(payload, dict) else None
    chunks = totals.get("chunks") if isinstance(totals, dict) else None
    if (
        isinstance(payload, dict)
        and payload.get("schema_version") == 1
        and payload.get("ok") is True
        and type(chunks) is int
        and chunks > 0
    ):
        return chunks
    return None


def _port_settles(port: int, *, expected: bool, timeout: float = 75.0) -> bool:
    deadline = time.monotonic() + timeout
    while True:
        observed = sandbox.port_in_use(port)
        if observed == expected or time.monotonic() >= deadline:
            return observed
        time.sleep(0.25)


def _codex_host_readback(drive: runner.Runner) -> tuple[bool, dict[str, bool]]:
    """Read the isolated host files the install claims it converged."""
    config_path = drive.box.profile / "codex" / "config.toml"
    agents_path = drive.box.profile / "codex" / "AGENTS.md"
    parsed = None
    try:
        parsed = tomllib.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        pass
    server = (
        parsed.get("mcp_servers", {}).get("daecore", {})
        if isinstance(parsed, dict)
        else {}
    )
    env = server.get("env", {}) if isinstance(server, dict) else {}
    command = server.get("command") if isinstance(server, dict) else None
    args = server.get("args") if isinstance(server, dict) else None
    try:
        agents = agents_path.read_text(encoding="utf-8")
    except OSError:
        agents = ""
    try:
        cli_path_matches = (
            Path(str(env.get("DAECORE_CLI"))).resolve(strict=False)
            == drive.box.seed_daecore_exe.resolve(strict=False)
        )
    except (OSError, ValueError):
        cli_path_matches = False
    relay = drive.box.home / "relay" / "mcp_relay.py"
    try:
        relay_transport_matches = bool(
            Path(str(command)).is_file()
            and isinstance(args, list)
            and len(args) == 1
            and Path(str(args[0])).resolve(strict=False)
            == relay.resolve(strict=False)
            and relay.is_file()
        )
    except (OSError, ValueError):
        relay_transport_matches = False
    evidence = {
        "config_present": config_path.is_file(),
        "mcp_command_present": bool(server.get("command")),
        "mcp_args_present": isinstance(server.get("args"), list),
        "relay_transport_matches": relay_transport_matches,
        "daemon_port_matches": (
            str(env.get("DAECORE_DAEMON_PORT")) == str(drive.box.port)
        ),
        "cli_path_matches": cli_path_matches,
        "constitution_present": (
            "Continuity constitution" in agents and "digest" in agents
        ),
    }
    return all(evidence.values()), evidence


def _record_host_setup(
    drive: runner.Runner,
    *,
    name: str,
    installed: runner.Outcome,
    proof: str,
) -> bool:
    host_ok, host_evidence = _codex_host_readback(drive)
    passed = installed.accepted and host_ok
    if not passed:
        drive.retain_for_diagnosis(installed)
    drive.record(
        name,
        status=STATUS_PASSED if passed else STATUS_FAILED,
        detail=(
            proof
            if passed
            else "install did not leave a parseable, correctly targeted Codex host"
        ),
        data={**installed.receipt_evidence(), **host_evidence},
        duration_ms=installed.duration_ms,
    )
    return passed


def _search_payload(outcome: runner.Outcome) -> dict | None:
    """The parsed ``search --json`` answer, or None when there is none."""
    try:
        payload = json.loads(outcome.stdout)
    except (TypeError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _names_memory(outcome: runner.Outcome, token: str) -> bool:
    """Whether a delivered memory item of the answer carries the marker."""
    payload = _search_payload(outcome)
    items = payload.get("items") if payload is not None else None
    return bool(
        outcome.accepted
        and payload is not None
        and payload.get("ok") is True
        and isinstance(items, list)
        and any(
            item.get("channel") == "memory"
            and token.casefold() in str(item.get("excerpt") or "").casefold()
            for item in items
            if isinstance(item, dict)
        )
    )


def _search_is_warming(outcome: runner.Outcome) -> bool:
    """Retry the documented cold response without accepting it as a read."""
    payload = _search_payload(outcome)
    return bool(
        outcome.returncode == 1
        and payload is not None
        and payload.get('ok') is False
        and payload.get('code') == 'models_warming'
        and payload.get('retryable') is True
    )


def memory_search_readback(
    drive: runner.Runner,
    *,
    token: str,
    deadline_sec: float = PROJECTION_POLL_DEADLINE_SEC,
    interval_sec: float = PROJECTION_POLL_INTERVAL_SEC,
    clock=time.monotonic,
    sleep=time.sleep,
) -> tuple[runner.Outcome, bool, dict[str, object]]:
    """Read one exact memory body through the retained public search surface.

    The read polls until a delivered memory item names the marker, so an
    answer given while the daemon's outbox drainer is still projecting the
    write, or while the demand-lived daemon the search spawned is still
    booting, keeps asking instead of failing on the ``pending`` sidecar.
    """
    outcome, waited = poll_until(
        lambda: drive.run(
            "search", token, "--type", "memory", "--json", timeout=120,
        ),
        lambda answer: _names_memory(answer, token),
        retryable=_search_is_warming,
        deadline_sec=deadline_sec,
        interval_sec=interval_sec,
        clock=clock,
        sleep=sleep,
    )
    payload = _search_payload(outcome)
    items = payload.get("items") if payload is not None else None
    return outcome, _names_memory(outcome, token), {
        **outcome.receipt_evidence(operation="search"),
        "response_ok": payload.get("ok") if payload is not None else None,
        "returned_items": len(items) if isinstance(items, list) else None,
        **waited,
    }


def _doctor_checks(
    payload: object,
    *,
    tier: str,
) -> tuple[dict[str, object], ...] | None:
    """Validate the closed public Doctor envelope and return its checks."""
    if not isinstance(payload, dict) or any((
        payload.get("schema_version") != _DOCTOR_SCHEMA_VERSION,
        payload.get("command") != "doctor",
        payload.get("tier") != tier,
    )):
        return None
    areas = payload.get("areas")
    if not isinstance(areas, list) or tuple(
        area.get("name") if isinstance(area, dict) else None
        for area in areas
    ) != _DOCTOR_AREA_NAMES:
        return None
    checks: list[dict[str, object]] = []
    for area in areas:
        area_checks = area.get("checks")
        if not isinstance(area_checks, list) or not area_checks:
            return None
        for check in area_checks:
            if (
                not isinstance(check, dict)
                or not str(check.get("id") or "").strip()
                or check.get("verdict") not in {
                    "pass", "attention", "failed", "not_applicable",
                }
            ):
                return None
            checks.append(check)
    return tuple(checks)


def _valid_digest(value: object) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _attention_supported(row: dict) -> bool:
    """Whether one attention row is a limitation this sandbox run itself causes."""
    reason = row.get("reason_code")
    health_id = str(row.get("id") or row.get("health_id") or "")
    if reason not in _UPDATE_ALLOWED_ATTENTION.get(health_id, set()):
        return False
    if reason == "transport_legacy_relay_refused":
        counts = row.get("counts")
        refusals = counts.get("legacy_relay_refusals") if isinstance(counts, dict) else None
        return refusals == _SWEEP_MCP_REFUSALS
    return True


def _supported_update_attention(rows: object) -> bool:
    """Accept only the sandbox limitations this run is known to cause.

    Two model limitations of a processor-only sandbox on accelerator
    hardware, and the credential-less sweep's own refusals at exactly the
    swept count.
    """
    if not isinstance(rows, list | tuple):
        return False
    return all(
        row.get("verdict") != "attention" or _attention_supported(row)
        for row in rows
        if isinstance(row, dict)
    )


def _deep_doctor_readback(
    drive: runner.Runner,
    *,
    require_no_failures: bool = False,
) -> tuple[runner.Outcome, bool, dict[str, object]]:
    """Run and parse one complete installed Deep Doctor campaign."""
    outcome = drive.run(
        "doctor", "--deep", "--json", timeout=2400, accept=(0, 1),
    )
    try:
        payload = json.loads(outcome.stdout)
    except (TypeError, ValueError):
        payload = None
    scan = payload.get("scan") if isinstance(payload, dict) else None
    providers = scan.get("providers") if isinstance(scan, dict) else None
    checks = _doctor_checks(payload, tier="deep")
    provider_evidence: dict[str, str] = {}
    allowed_provider_verdicts = (
        {"pass", "warn", "not_applicable"}
        if require_no_failures
        else {"pass", "warn", "fail", "not_applicable"}
    )
    providers_valid = isinstance(providers, list) and bool(providers)
    if providers_valid:
        for provider in providers:
            health_id = provider.get("health_id") if isinstance(provider, dict) else None
            evidence_digest = (
                provider.get("evidence_digest") if isinstance(provider, dict) else None
            )
            valid = bool(
                isinstance(health_id, str)
                and health_id.strip()
                and isinstance(provider.get("provider_id"), str)
                and str(provider["provider_id"]).strip()
                and provider.get("terminal") in {"observed", "not_applicable"}
                and provider.get("verdict") in allowed_provider_verdicts
                and _valid_digest(provider.get("identity_digest"))
                and _valid_digest(evidence_digest)
                and health_id not in provider_evidence
            ) if isinstance(provider, dict) else False
            if not valid:
                providers_valid = False
                break
            provider_evidence[health_id] = evidence_digest
    supported_attention = bool(
        checks is not None
        and _supported_update_attention(checks)
        and isinstance(providers, list)
        and all(
            provider.get("verdict") != "warn"
            or provider.get("reason_code") in _UPDATE_ALLOWED_ATTENTION.get(
                str(provider.get("health_id") or ""),
                set(),
            )
            for provider in providers
            if isinstance(provider, dict)
        )
    )
    completed = bool(
        outcome.accepted
        and isinstance(payload, dict)
        and payload.get("completed") is True
        and payload.get("evidence_persisted") is True
        and isinstance(scan, dict)
        and scan.get("completeness") == "complete"
        and checks is not None
        and providers_valid
        and isinstance(scan.get("scan_id"), str)
        and bool(str(scan["scan_id"]).strip())
        and _valid_digest(scan.get("baseline_digest"))
        and _valid_digest(scan.get("seal_digest"))
        and (
            not require_no_failures
            or (
                outcome.ok
                and payload.get("verdict") in {"pass", "attention"}
                and all(
                    check.get("verdict") in {
                        "pass", "attention", "not_applicable",
                    }
                    for check in checks
                )
                and supported_attention
            )
        )
    )
    return outcome, completed, {
        **outcome.receipt_evidence(operation="doctor_deep"),
        "completed": payload.get("completed") if isinstance(payload, dict) else None,
        "verdict": payload.get("verdict") if isinstance(payload, dict) else None,
        "completeness": scan.get("completeness") if isinstance(scan, dict) else None,
        "evidence_persisted": (
            payload.get("evidence_persisted") if isinstance(payload, dict) else None
        ),
        "provider_count": len(providers) if isinstance(providers, list) else None,
        "provider_evidence": provider_evidence,
        "attention_checks": sorted(
            str(check["id"])
            for check in checks or ()
            if check.get("verdict") == "attention"
        ),
        "failed_checks": sorted(
            str(check["id"])
            for check in checks or ()
            if check.get("verdict") == "failed"
        ),
    }


def _standard_doctor_has_current_evidence(
    drive: runner.Runner,
    *,
    expected_evidence: dict[str, str],
) -> tuple[runner.Outcome, bool, dict[str, object]]:
    """Prove the bounded Doctor view did not fall back to missing or old proof."""
    outcome = drive.run("doctor", "--json", timeout=120, accept=(0, 1))
    try:
        payload = json.loads(outcome.stdout)
    except (TypeError, ValueError):
        payload = None
    areas = payload.get("areas") if isinstance(payload, dict) else None
    checks = _doctor_checks(payload, tier="standard")
    checks_by_id = {
        str(check["id"]): check
        for check in checks or ()
    }
    stale = sorted({
        str(check.get("id") or "unknown")
        for check in checks or ()
        if check.get("reason_code") in {"evidence_missing", "evidence_stale"}
    })
    failed = sorted({
        str(check.get("id") or "unknown")
        for check in checks or ()
        if check.get("verdict") == "failed"
    })
    current = bool(
        bool(expected_evidence)
        and outcome.ok
        and isinstance(payload, dict)
        and payload.get("completed") is True
        and payload.get("verdict") in {"pass", "attention"}
        and checks is not None
        and all(
            check.get("verdict") in {
                "pass", "attention", "not_applicable",
            }
            for check in checks
        )
        and _supported_update_attention(checks)
        and not stale
        and all(
            health_id in checks_by_id
            and checks_by_id[health_id].get("evidence_digest") == evidence_digest
            for health_id, evidence_digest in expected_evidence.items()
        )
    )
    return outcome, current, {
        **outcome.receipt_evidence(operation="doctor"),
        "completed": payload.get("completed") if isinstance(payload, dict) else None,
        "area_count": len(areas) if isinstance(areas, list) else None,
        "verdict": payload.get("verdict") if isinstance(payload, dict) else None,
        "missing_or_stale_checks": stale,
        "failed_checks": failed,
        "attention_checks": sorted(
            str(check["id"])
            for check in checks or ()
            if check.get("verdict") == "attention"
        ),
        "deep_evidence_matches": sum(
            health_id in checks_by_id
            and checks_by_id[health_id].get("evidence_digest") == evidence_digest
            for health_id, evidence_digest in expected_evidence.items()
        ),
    }


def _payload_identity(members: dict[str, str]) -> str:
    encoded = json.dumps(
        members, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
    ).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def _installed_payload_identity(python: Path | None) -> str | None:
    """Digest the active runtime bytes for a truthful no-op comparison."""
    if python is None:
        return None
    try:
        members = equivalence.installed_payload(
            equivalence.site_packages_of(Path(python)),
        )
    except (FileNotFoundError, OSError):
        return None
    return _payload_identity(members)


def _manifest_payload_identity(manifest: Path) -> str | None:
    try:
        return _payload_identity(equivalence.manifest_payload(manifest, "wheel"))
    except (KeyError, OSError, ValueError):
        return None


def _runtime_fingerprint_readback(
    drive: runner.Runner,
    python: Path,
) -> tuple[runner.Outcome, str | None]:
    outcome = drive.probe_python(
        "from daecore.daemon.identity import runtime_fingerprint; "
        "print(runtime_fingerprint())",
        python=python,
    )
    value = outcome.stdout.strip()
    fingerprint = (
        value
        if outcome.ok and re.fullmatch(r"[0-9a-f]{32}", value)
        else None
    )
    return outcome, fingerprint


def _stable_relay_readback(
    drive: runner.Runner, active_python: Path,
) -> tuple[bool, dict[str, object]]:
    """Compare the host-facing stable relay with the promoted runtime's copy.

    Hosts spawn ``<home>/relay/mcp_relay.py``; runtime collection keeps only
    the active runtime and one predecessor, so a relay published anywhere
    under ``runtime/`` would dangle after two promotions. Publication must
    also track the promotion: a stale copy would speak an older contract to
    the daemon the pointer just selected.
    """
    home = drive.box.home
    stable = home / "relay" / "mcp_relay.py"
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
    try:
        payload = json.loads(outcome.stdout)
    except (TypeError, ValueError):
        payload = None
    daemon = payload.get("daemon") if isinstance(payload, dict) else None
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


def _wait_for_daemon_readiness(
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
    return drive.receipt.measure(
        name="recall_cold",
        unit="ms",
        samples=samples,
        threshold=None,
        threshold_source="no approved limit; measurement is open",
        cost_class="cold-start",
        notes=(
            f"first tools/call ({first_call}) through the installed stdio relay on a "
            "cold launcher, timed inside the probe after session setup"
        ),
    )


def _mcp_probe_passed(outcome: runner.Outcome, payload: dict | None) -> bool:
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
    probe demand-starts the daemon itself. Quick drives it model-free as a
    behavioral proof with the model-free recent-context read; release drives a real
    ``recall`` over the seeded query with the required models resident and
    banks the measurement the optimization admission rule compares with the
    warm recall of the same run.
    """
    down = not _port_settles(drive.box.port, expected=False)
    drive.record(
        "daemon_absent_before_first_mcp_call",
        status=STATUS_PASSED if down else STATUS_FAILED,
        detail=(
            "the prior daemon exited through normal demand lifetime"
            if down
            else "a daemon remained resident, so cold MCP startup was not proven"
        ),
    )
    if not down:
        return False, None

    outcome, payload = drive.probe_mcp(first_call=first_call, query=query)
    exact = _mcp_probe_passed(outcome, payload)
    if not exact:
        drive.retain_for_diagnosis(outcome)
    if bank_cold:
        _bank_recall_cold(drive, exact=exact, payload=payload)
    drive.record(
        "first_mcp_recall",
        status=STATUS_PASSED if exact else STATUS_FAILED,
        detail=(
            "the cold launcher initialized and its first recall tool call passed once"
            if exact
            else "the cold launcher or its single first recall call did not pass"
        ),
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
    contract = drive.installed_transport_contract() or {}
    expected_keys = contract.get("public_health_fields")
    expected_kind = contract.get("unauthenticated_kind")
    observed = (payload or {}).get("unauthenticated_routes") or {}
    mismatched = sorted(
        f"{method} {path}"
        for method, path, expected in runner.UNAUTHENTICATED_ROUTE_SWEEP
        if observed.get(f"{method} {path}") != expected
    )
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
    drive.record(
        "unauthenticated_routes_refused",
        status=STATUS_PASSED if passed else STATUS_FAILED,
        detail=(
            "every route without a credential answered as the installed contract "
            "requires and the public health tier published exactly its declared fields"
            if passed
            else "a route without a credential did not answer as the installed "
                 f"contract requires; mismatched={mismatched or 'none'}, "
                 f"public_health_leaked={leaked or 'none'}, "
                 f"public_health_absent={absent or 'none'}, "
                 f"mcp_refusal_kind_matches={kind_matches}"
        ),
        data={
            "route_count": len(runner.UNAUTHENTICATED_ROUTE_SWEEP),
            "mismatched": mismatched,
            "public_health_keys_match": keys_match,
            "public_health_leaked": leaked,
            "public_health_absent": absent,
            "mcp_refusal_kind_matches": kind_matches,
            "contract_readable": bool(contract),
        },
    )
    return passed


def _seed_update_baseline(
    drive: runner.Runner, *, token: str, baseline_manifest: Path,
    accelerator: str = 'cpu',
) -> bool:
    """Create one complete predecessor installation with durable state."""
    runner.workspace_seed(drive.box.workspace)
    installed = drive.run(
        "install",
        '--accelerator', 'cpu',
        "--yes",
        "--host",
        "codex",
        "--skip",
        "absorb",
        "--skip",
        "refresh",
        "--skip",
        "doctor",
        timeout=2400,
        accept=(0, 4),
    )
    host_ready = _record_host_setup(
        drive,
        name="baseline_host_setup",
        installed=installed,
        proof=(
            "baseline install converged models and the isolated Codex host"
        ),
    )
    if not host_ready:
        return False

    # A locally installed wheel cannot rebuild its provider overlay without
    # source. Use that same release's sealed archive through normal update.
    if accelerator != 'cpu':
        source = equivalence.freeze_source_archive(
            baseline_manifest.resolve(), drive.box.root / 'baseline-source',
        )
        activated = drive.run(
            'update', '--source', str(source), '--accelerator', accelerator,
            timeout=3600,
        )
        drive.step(
            'baseline_provider_activation', activated,
            proof='the predecessor activated the requested provider from its exact source archive',
        )
        if not activated.ok:
            return False

    absorbed = drive.run(
        "absorb",
        str(drive.box.workspace),
        "--yes",
        timeout=2400,
        accept=(0, 4),
    )
    repair_required = absorbed.returncode == 4
    intake_accepted = absorbed.returncode in {0, 4}
    if not intake_accepted:
        drive.retain_for_diagnosis(absorbed)
    drive.record(
        "baseline_workspace_absorbed",
        status=STATUS_PASSED if intake_accepted else STATUS_FAILED,
        detail=(
            "the predecessor registered and indexed its synthetic workspace"
            if absorbed.returncode == 0
            else "the predecessor accepted workspace intake and requested repair"
            if repair_required
            else "the predecessor did not accept workspace intake"
        ),
        data={
            **absorbed.receipt_evidence(operation="absorb"),
            "repair_required": repair_required,
        },
        duration_ms=absorbed.duration_ms,
    )
    if not intake_accepted:
        return False

    # Seed the continuity record before a repair refresh. Supported
    # predecessors provision their encrypted memory store on the first public
    # write; older offline refresh implementations expect that store to exist
    # when they project memory into the first corpus generation.
    remembered = drive.run(
        "remember",
        f"The {token} marker must survive installed-runtime promotion.",
    )
    drive.step(
        "baseline_memory_write",
        remembered,
        proof="synthetic memory was accepted by the baseline runtime",
    )
    if not remembered.ok:
        return False
    repaired = None
    if repair_required:
        repaired = drive.run("refresh", timeout=2400)
        if not repaired.ok:
            drive.retain_for_diagnosis(repaired)
    stats = drive.run("reports", "stats", "--json", timeout=120)
    chunk_count = published_index_chunks(stats)
    index_ready = chunk_count is not None and (
        repaired is None or repaired.ok
    )
    if not index_ready:
        drive.retain_for_diagnosis(stats)
    drive.record(
        "baseline_index_ready",
        status=STATUS_PASSED if index_ready else STATUS_FAILED,
        detail=(
            f"the predecessor serves {chunk_count} indexed chunks"
            if index_ready
            else "the predecessor repair refresh failed"
            if repaired is not None and not repaired.ok
            else "the predecessor did not publish a readable served index"
        ),
        data={
            **stats.receipt_evidence(operation="reports_stats"),
            "published_chunks": chunk_count,
            "maintenance_refresh": (
                repaired.receipt_evidence(operation="refresh")
                if repaired is not None
                else None
            ),
        },
        duration_ms=stats.duration_ms,
    )
    if not index_ready:
        return False

    # A partial absorb can leave daemon demand-start behind an offline-
    # maintenance barrier. The direct remember write above does not need the
    # daemon; this daemon-backed read waits until refresh converges the barrier.
    memory, memory_ok, memory_evidence = memory_search_readback(
        drive, token=token,
    )
    if not memory_ok:
        drive.retain_for_diagnosis(memory)
    drive.record(
        "baseline_memory_readback",
        status=STATUS_PASSED if memory_ok else STATUS_FAILED,
        detail=(
            "the baseline returned the exact synthetic memory through search"
            if memory_ok
            else "the synthetic memory was not readable from the baseline"
        ),
        data=memory_evidence,
        duration_ms=memory_evidence["waited_ms"],
    )
    if not memory_ok:
        return False

    # The update profile's isolated authority sets keep_running=true. Start and
    # read back that predecessor immediately before promotion so candidate
    # staging, daemon replacement, and relay continuity are exercised instead
    # of bypassed with --no-restart.
    restarted = drive.run('restart', timeout=900)
    port_bound = _port_settles(drive.box.port, expected=True)
    status, ready, readiness = _wait_for_daemon_readiness(
        drive,
        require_resident=True,
    )
    daemon_running = restarted.ok and ready and port_bound
    drive.record(
        'baseline_daemon_running_for_update',
        status=STATUS_PASSED if daemon_running else STATUS_FAILED,
        detail=(
            'the isolated predecessor is resident and ready for an ordinary live update'
            if daemon_running
            else 'the isolated predecessor was not resident and ready before update'
        ),
        data={
            'restart': restarted.receipt_evidence(),
            'status': readiness,
            'port_bound': port_bound,
        },
    )
    return daemon_running


def exercise_quick(drive: runner.Runner) -> bool:
    """Prove the fast installed boundary without downloading or loading models."""
    runner.workspace_seed(drive.box.workspace)
    setup = drive.run(
        "install",
        "--yes",
        "--host",
        "codex",
        "--skip",
        "models",
        "--skip",
        "absorb",
        "--skip",
        "refresh",
        "--skip",
        "doctor",
        timeout=600,
        accept=(0, 4),
    )
    host_ready = _record_host_setup(
        drive,
        name="host_setup",
        installed=setup,
        proof="normal setup converged the isolated Codex host",
    )
    if not host_ready:
        drive.receipt.open_claim(
            name="first-mcp-recall",
            status=STATUS_NOT_RUN,
            reason="isolated host setup did not pass",
        )
        return False

    # `install` may demand-start a daemon.  The first-call proof is meaningful
    # only after the ordinary no-attachment grace has stopped it; otherwise the
    # probe would test a warm daemon while claiming a cold launcher path. This
    # lane is model-free, so it proves the boundary without banking a number.
    exact, payload = record_cold_mcp_recall(drive, bank_cold=False)
    if payload is None:
        return False
    routes_refused = record_unauthenticated_route_sweep(drive, payload)

    content = "The quoralis marker proves durable installed-runtime readback."
    remembered = drive.run("remember", content, "--json")
    drive.step(
        "durable_memory_write",
        remembered,
        proof="synthetic memory was accepted by the installed runtime",
    )
    written = _search_payload(remembered) or {}
    reference = written.get('memory_id')
    # Quick deliberately has no models or index. Exact inspection proves
    # canonical durability through the daemon; release/update still prove
    # indexed retrieval through memory_search_readback after projection.
    memory = (drive.run('search', '--inspect', reference, '--json')
              if isinstance(reference, str) and reference else remembered)
    payload = _search_payload(memory) or {}
    inspection = payload.get('inspection') or {}
    record = inspection.get('record') or {}
    memory_found = (payload.get('ok') is True and inspection.get('id') == reference
                    and record.get('id') == reference and record.get('content') == content)
    memory_evidence = {**memory.receipt_evidence(operation='search --inspect'),
                       'response_ok': payload.get('ok'), 'exact_body_returned': memory_found}
    memory_ok = remembered.ok and memory_found
    if not memory_ok:
        drive.retain_for_diagnosis(memory)
    drive.record(
        "durable_memory_readback",
        status=STATUS_PASSED if memory_ok else STATUS_FAILED,
        detail=(
            "daemon-backed inspection returned the exact synthetic body"
            if memory_ok
            else "the synthetic memory was not returned by daemon-backed inspection"
        ),
        data=memory_evidence,
        duration_ms=memory.duration_ms,
    )

    deep, deep_completed, deep_evidence = _deep_doctor_readback(drive)
    if not deep_completed:
        drive.retain_for_diagnosis(deep)
    drive.record(
        "deep_doctor",
        status=STATUS_PASSED if deep_completed else STATUS_FAILED,
        detail=(
            "deep diagnostics sealed a complete evidence campaign"
            if deep_completed
            else "deep diagnostics did not seal a complete evidence campaign"
        ),
        data=deep_evidence,
        duration_ms=deep.duration_ms,
    )
    return exact and routes_refused and memory_ok and deep_completed


def _update_pipeline_readback(drive, *, python=None, probe_models=False, verify_vectors=True):
    script = _UPDATE_PROBE.read_text(encoding='utf-8') + (
        f'\nprint(json.dumps(snapshot(probe_models={probe_models!r}, '
        f'verify_vectors={verify_vectors!r}), sort_keys=True))\n'
    )
    outcome = drive.probe_python(script, python=python, timeout=300)
    try:
        payload = json.loads(outcome.stdout) if outcome.ok else None
    except (TypeError, ValueError):
        payload = None
    if not isinstance(payload, dict) or payload.get('schema') != 1:
        payload = None
    return outcome, payload


def _update_pipelines_match(before, after):
    if not isinstance(before, dict) or not isinstance(after, dict):
        return False
    required = ('memory_records', 'corpus_chunks', 'corpus_atoms', 'canonical_sha256', 'embedding_identity', 'corpus_atoms_sha256', 'corpus_content_sha256', 'corpus_vectors_sha256', 'memory_vectors_sha256')
    if any(key not in before or key not in after for key in required):
        return False
    if before['canonical_sha256'] != after['canonical_sha256'] or before['memory_records'] != after['memory_records']:
        return False
    if before['corpus_atoms'] <= 0 or after['corpus_atoms'] != before['corpus_atoms']:
        return False
    if after['corpus_chunks'] <= 0 or before['corpus_atoms_sha256'] != after['corpus_atoms_sha256']:
        return False
    if after.get('valid_corpus_vectors') != after['corpus_chunks']:
        return False
    if not after.get('classifier_current') or not after.get('projection_matches') or after.get('maintenance_active') is not False or after.get('drift') != []:
        return False
    if after.get('pending_projection') != 0 or after.get('pending_withdrawals') != 0:
        return False
    if before['embedding_identity'] == after['embedding_identity'] and any(before[key] != after[key] for key in ('corpus_content_sha256', 'corpus_vectors_sha256', 'memory_vectors_sha256')):
        return False
    placements = after.get('classifier_placements')
    return bool(
        isinstance(placements, list) and len(placements) == 2
        and {row.get('role') for row in placements} == {'write_classification', 'bulk_classification'}
        and all(row.get('expected_provider') == row.get('actual_provider') and row.get('actual_provider') for row in placements)
    )


def exercise_update(
    drive: runner.Runner,
    *,
    candidate_manifest: Path,
    baseline_manifest: Path,
    candidate_version: str,
    candidate_source: Path,
    crash_at: str | None = None,
    accelerator: str = 'cpu',
    baseline_accelerator: str | None = None,
    candidate_dependency_wheels: list[Path] | None = None,
) -> bool:
    """Promote one explicit supported baseline and prove state continuity."""
    baseline_mode = baseline_accelerator or accelerator
    capability = drive.run("update", "--help", timeout=120)
    source_update = capability.ok and "--source" in (
        capability.stdout + capability.stderr
    )
    handoff = (
        drive.probe_python(
            "from daecore.daemon.update_transaction import PROTOCOL_VERSION; "
            "print('UPDATE-HANDOFF-OK' if PROTOCOL_VERSION == 1 else 'UNSUPPORTED')",
        )
        if source_update
        else None
    )
    supported = bool(
        source_update
        and handoff is not None
        and handoff.ok
        and handoff.stdout.strip() == 'UPDATE-HANDOFF-OK'
    )
    drive.record(
        "baseline_update_capability",
        status=STATUS_PASSED if supported else STATUS_FAILED,
        detail=(
            "the explicit baseline supports the candidate-owned update protocol"
            if supported
            else "the explicit baseline lacks the required update handoff protocol"
        ),
        data={
            'source_update': capability.receipt_evidence(),
            'admission_handoff': (
                handoff.receipt_evidence() if handoff is not None else None
            ),
        },
        duration_ms=(
            capability.duration_ms
            + (handoff.duration_ms if handoff is not None else 0.0)
        ),
    )
    if not supported:
        return False
    if not _seed_update_baseline(
        drive, token="promotaris", baseline_manifest=baseline_manifest,
        accelerator=baseline_mode,
    ):
        drive.receipt.open_claim(
            name="candidate_source_update",
            status=STATUS_NOT_RUN,
            reason="the explicit baseline did not establish readable state",
        )
        return False

    before_probe, before_state = _update_pipeline_readback(drive, verify_vectors=False)
    baseline_complete = bool(
        before_state
        and before_state['memory_records'] > 0
        and before_state['corpus_chunks'] > 0
        and before_state['corpus_atoms'] > 0
        and before_state['projection_matches']
        and before_state['pending_projection'] == 0
        and before_state.get('profile_mode') == baseline_mode
    )
    drive.record(
        'baseline_pipeline_snapshot', status=STATUS_PASSED if baseline_complete else STATUS_FAILED,
        detail=(
            'baseline content, projection, and requested profile were verified before update'
            if baseline_complete
            else 'baseline content, projection, or requested profile did not match'
        ),
        data={**before_probe.receipt_evidence(), **(before_state or {})},
    )
    if not baseline_complete:
        return False

    if candidate_dependency_wheels is not None:
        drive.bind_dependency_wheels(candidate_dependency_wheels)

    try:
        source = equivalence.freeze_candidate_source(
            Path(candidate_source).resolve(), candidate_manifest.resolve(),
            drive.box.root / 'candidate-source',
        )
    except (OSError, ValueError, KeyError) as exc:
        drive.record(
            'candidate_source_frozen',
            status=STATUS_FAILED,
            detail=f'candidate source could not be frozen: {type(exc).__name__}',
        )
        return False
    drive.record(
        'candidate_source_frozen', status=STATUS_PASSED,
        detail='normal update and repeat use one immutable source-archive extraction',
        data={'payload_sha256': _manifest_payload_identity(candidate_manifest)},
    )

    if crash_at is not None:
        crashed = drive.run('update', '--source', str(source), timeout=3600, crash_at=crash_at, accept=(1,))
        probe = drive.probe_python(
            "import json; from daecore.daemon.update_transaction import _read_request, _state; "
            "from daecore.daemon.maintenance.status import read_maintenance_status; "
            "request,directory=_read_request(); state=_state(directory); "
            "observed=json.loads((directory/'child-exit.json').read_text()); "
            "print(json.dumps({'child_exit':observed['returncode'], 'maintenance_active':read_maintenance_status().active, 'decided':state.get('decided',False), 'request_sha256':observed['request_sha256']}))"
        )
        try:
            crash_state = json.loads(probe.stdout) if probe.ok else {}
        except ValueError:
            crash_state = {}
        proven_crash = bool(crashed.returncode == 1 and crash_state.get('child_exit') == 97 and crash_state.get('maintenance_active') is (crash_at != 'maintenance-reopened'))
        drive.record(
            'candidate_update_interrupted', status=STATUS_PASSED if proven_crash else STATUS_FAILED,
            detail='the exact candidate process died at the selected durable boundary',
            data={'boundary': crash_at, **crashed.receipt_evidence(), **crash_state},
        )
        if not proven_crash:
            return False
    promoted = drive.run("update", "--source", str(source), timeout=3600)
    drive.step(
        "candidate_source_update",
        promoted,
        proof="the baseline promoted the exact candidate source through normal update",
    )
    if not promoted.ok:
        return False

    active_python = drive.active_runtime_python()
    expected_payload = _manifest_payload_identity(candidate_manifest)
    active_payload = _installed_payload_identity(active_python)
    payload_matches = bool(
        expected_payload is not None and active_payload == expected_payload
    )
    drive.record(
        "candidate_runtime_resolved",
        status=(
            STATUS_PASSED
            if active_python is not None and payload_matches
            else STATUS_FAILED
        ),
        detail=(
            "the managed runtime pointer resolves to the exact candidate payload"
            if active_python is not None and payload_matches
            else "the promoted runtime does not resolve to the exact candidate payload"
        ),
        data={
            "expected_payload_sha256": expected_payload,
            "active_payload_sha256": active_payload,
        },
    )
    if active_python is None or not payload_matches:
        return False

    after_probe, after_state = _update_pipeline_readback(drive, python=active_python, probe_models=True)
    pipelines_match = _update_pipelines_match(before_state, after_state) and after_state.get('profile_mode') == accelerator
    drive.record(
        'candidate_pipeline_convergence', status=STATUS_PASSED if pipelines_match else STATUS_FAILED,
        detail=('the candidate preserved canonical content and verified classifier, projection, and vector identity'
                if pipelines_match else 'candidate content, provider, or projection readback did not match'),
        data={**after_probe.receipt_evidence(), **(after_state or {})},
    )
    if not pipelines_match:
        return False

    relay_current, relay_evidence = _stable_relay_readback(drive, active_python)
    drive.record(
        "candidate_relay_stable_path",
        status=STATUS_PASSED if relay_current else STATUS_FAILED,
        detail=(
            "the stable relay outside the runtime directory is the promoted runtime's copy"
            if relay_current
            else "the stable relay is missing, stale, or lives inside a collectable runtime"
        ),
        data=relay_evidence,
    )
    if not relay_current:
        return False

    candidate_port_bound = _port_settles(drive.box.port, expected=True)
    fingerprint_outcome, expected_fingerprint = _runtime_fingerprint_readback(
        drive,
        active_python,
    )
    status_before, ready_before, readiness_before = (
        _wait_for_daemon_readiness(
            drive,
            require_resident=True,
        )
    )
    identity_before = sandbox.wait_for_owned_daemon(drive.box)
    bound_before = bool(
        expected_fingerprint is not None
        and identity_before is not None
        and identity_before.get("runtime_fingerprint") == expected_fingerprint
    )
    mcp_outcome, mcp_payload = drive.probe_mcp(first_call='recall', query='promotaris marker')
    mcp_ready = _mcp_probe_passed(mcp_outcome, mcp_payload)
    if not mcp_ready:
        drive.retain_for_diagnosis(mcp_outcome)
    status_after, ready_after, readiness_after = _wait_for_daemon_readiness(
        drive,
        require_resident=True,
    )
    identity_after = sandbox.wait_for_owned_daemon(drive.box)
    same_candidate_daemon = bool(
        bound_before
        and identity_after is not None
        and identity_after.get("runtime_fingerprint") == expected_fingerprint
        and identity_after.get("pid") == identity_before.get("pid")
    )
    candidate_continuity = (
        candidate_port_bound
        and mcp_ready
        and ready_before
        and ready_after
        and same_candidate_daemon
    )
    if not candidate_continuity:
        drive.retain_for_diagnosis(status_before)
        drive.retain_for_diagnosis(status_after)
        if not same_candidate_daemon:
            drive.retain_for_diagnosis(fingerprint_outcome)
    drive.record(
        "candidate_daemon_continuity",
        status=STATUS_PASSED if candidate_continuity else STATUS_FAILED,
        detail=(
            "the first post-update MCP call reached a ready candidate daemon"
            if candidate_continuity
            else "the post-update MCP path did not reach a ready candidate daemon"
        ),
        data={
            "mcp": {
                **mcp_outcome.receipt_evidence(operation="mcp_probe"),
                **(mcp_payload or {}),
            },
            "status_before_mcp": readiness_before,
            "status_after_mcp": readiness_after,
            "identity_before_mcp": identity_before,
            "identity_after_mcp": identity_after,
            "port_bound": candidate_port_bound,
            "candidate_runtime_fingerprint": expected_fingerprint,
            "daemon_matches_candidate": same_candidate_daemon,
        },
        duration_ms=(
            mcp_outcome.duration_ms
            + status_before.duration_ms
            + status_after.duration_ms
            + fingerprint_outcome.duration_ms
        ),
    )
    if not candidate_continuity:
        return False

    drive.verify_installed_distribution(
        artifact_role="candidate",
        expected_version=candidate_version,
        python=active_python,
    )
    drive.prove_not_shadowed(
        artifact_role="candidate", python=active_python,
    )
    drive.prove_payload_equivalence(
        candidate_manifest, artifact_role="candidate",
        python=active_python,
        source_root=source,
    )

    before = drive.active_runtime_python()
    before_payload = _installed_payload_identity(before)
    repeated = drive.run("update", "--source", str(source), timeout=1800)
    after = drive.active_runtime_python()
    after_payload = _installed_payload_identity(after)
    no_op = bool(
        repeated.ok
        and "already up to date" in (repeated.stdout + repeated.stderr).casefold()
        and before is not None
        and after == before
        and before_payload is not None
        and after_payload == before_payload
    )
    if not no_op:
        drive.retain_for_diagnosis(repeated)
    drive.record(
        "candidate_update_noop",
        status=STATUS_PASSED if no_op else STATUS_FAILED,
        detail=(
            "the identical candidate update was a truthful no-op"
            if no_op
            else "the identical candidate update changed state or did not report a no-op"
        ),
        data={
            **repeated.receipt_evidence(),
            "runtime_payload_before": before_payload,
            "runtime_payload_after": after_payload,
        },
        duration_ms=repeated.duration_ms,
    )
    if not no_op:
        return False

    memory, memory_ok, memory_evidence = memory_search_readback(
        drive, token="promotaris",
    )
    if not memory_ok:
        drive.retain_for_diagnosis(memory)
    drive.record(
        "post_update_memory_readback",
        status=STATUS_PASSED if memory_ok else STATUS_FAILED,
        detail=(
            "the candidate returned the baseline memory through search"
            if memory_ok
            else "candidate promotion lost the baseline memory"
        ),
        data=memory_evidence,
        duration_ms=memory_evidence["waited_ms"],
    )

    deep, deep_completed, deep_evidence = _deep_doctor_readback(
        drive, require_no_failures=True,
    )
    if not deep_completed:
        drive.retain_for_diagnosis(deep)
    drive.record(
        "candidate_deep_doctor",
        status=STATUS_PASSED if deep_completed else STATUS_FAILED,
        detail=(
            "the candidate sealed complete Deep Doctor evidence without a failed check"
            if deep_completed
            else "the candidate did not seal complete Deep Doctor evidence without failures"
        ),
        data=deep_evidence,
        duration_ms=deep.duration_ms,
    )

    standard, evidence_current, standard_evidence = (
        _standard_doctor_has_current_evidence(
            drive,
            expected_evidence=dict(deep_evidence["provider_evidence"]),
        )
    )
    if not evidence_current:
        drive.retain_for_diagnosis(standard)
    drive.record(
        "candidate_doctor_evidence_current",
        status=STATUS_PASSED if evidence_current else STATUS_FAILED,
        detail=(
            "ordinary Doctor reads current candidate evidence"
            if evidence_current
            else "ordinary Doctor did not prove current evidence without a failed check"
        ),
        data=standard_evidence,
        duration_ms=standard.duration_ms,
    )
    return bool(
        memory_ok
        and deep_completed
        and evidence_current
    )


__all__ = [
    "exercise_quick",
    "exercise_update",
    "published_index_chunks",
]
