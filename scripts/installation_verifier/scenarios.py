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


def _memory_search_readback(
    drive: runner.Runner,
    *,
    token: str,
) -> tuple[runner.Outcome, bool, dict[str, object]]:
    """Read one exact memory body through the retained public search surface."""
    outcome = drive.run(
        "search", token, "--type", "memory", "--json", timeout=120,
    )
    try:
        payload = json.loads(outcome.stdout)
    except (TypeError, ValueError):
        payload = None
    items = payload.get("items") if isinstance(payload, dict) else None
    matched = bool(
        outcome.accepted
        and isinstance(payload, dict)
        and payload.get("ok") is True
        and isinstance(items, list)
        and any(
            item.get("channel") == "memory"
            and token.casefold() in str(item.get("excerpt") or "").casefold()
            for item in items
            if isinstance(item, dict)
        )
    )
    return outcome, matched, {
        **outcome.receipt_evidence(operation="search"),
        "response_ok": payload.get("ok") if isinstance(payload, dict) else None,
        "returned_items": len(items) if isinstance(items, list) else None,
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


def _deep_doctor_readback(
    drive: runner.Runner,
    *,
    require_healthy: bool = False,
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
        {"pass", "not_applicable"}
        if require_healthy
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
            not require_healthy
            or (outcome.ok and payload.get("verdict") == "pass")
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
    current = bool(
        bool(expected_evidence)
        and outcome.ok
        and isinstance(payload, dict)
        and payload.get("completed") is True
        and payload.get("verdict") == "pass"
        and checks is not None
        and all(
            check.get("verdict") in {"pass", "not_applicable"}
            for check in checks
        )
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
        "deep_evidence_matches": sum(
            health_id in checks_by_id
            and checks_by_id[health_id].get("evidence_digest") == evidence_digest
            for health_id, evidence_digest in expected_evidence.items()
        ),
    }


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
    encoded = json.dumps(
        members, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
    ).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def _seed_update_baseline(drive: runner.Runner, *, token: str) -> bool:
    """Create one complete predecessor installation with durable state."""
    runner.workspace_seed(drive.box.workspace)
    installed = drive.run(
        "install",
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

    absorbed = drive.run(
        "absorb", str(drive.box.workspace), "--yes", timeout=2400,
    )
    drive.step(
        "baseline_workspace_absorbed",
        absorbed,
        proof="the predecessor registered and indexed its synthetic workspace",
    )
    if not absorbed.ok:
        return False


    stats = drive.run("reports", "stats", "--json", timeout=120)
    chunk_count = published_index_chunks(stats)
    if chunk_count is None:
        drive.retain_for_diagnosis(stats)
    drive.record(
        "baseline_index_ready",
        status=STATUS_PASSED if chunk_count is not None else STATUS_FAILED,
        detail=(
            f"the predecessor serves {chunk_count} indexed chunks"
            if chunk_count is not None
            else "the predecessor did not publish a readable served index"
        ),
        data={
            **stats.receipt_evidence(operation="reports_stats"),
            "published_chunks": chunk_count,
        },
        duration_ms=stats.duration_ms,
    )
    if chunk_count is None:
        return False

    remembered = drive.run(
        "remember",
        f"The {token} marker must survive installed-runtime promotion.",
    )
    drive.step(
        "baseline_memory_write",
        remembered,
        proof="synthetic memory was accepted by the baseline runtime",
    )
    memory, memory_ok, memory_evidence = _memory_search_readback(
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
        duration_ms=memory.duration_ms,
    )
    # Setup may have demand-started the sandbox daemon. Keep the installation
    # enabled but take that process out of the host-memory measurement before
    # update stages and rebuilds the candidate. This touches only the sandbox
    # lifecycle and makes the residency gate judge candidate work, not an idle
    # predecessor process the scenario does not need.
    disabled = drive.run('disable', timeout=300)
    enabled = drive.run('enable', timeout=300)
    daemon_down = not _port_settles(drive.box.port, expected=False)
    quiesced = disabled.ok and enabled.ok and daemon_down
    drive.record(
        'baseline_daemon_quiesced',
        status=STATUS_PASSED if quiesced else STATUS_FAILED,
        detail=(
            'the baseline remains enabled with no sandbox daemon consuming build memory'
            if quiesced
            else 'the baseline daemon could not be stopped and left enabled for update'
        ),
        data={
            'disable': disabled.receipt_evidence(),
            'enable': enabled.receipt_evidence(),
            'port_free': daemon_down,
        },
    )
    return bool(
        remembered.ok
        and absorbed.ok
        and chunk_count is not None
        and memory_ok
        and quiesced
    )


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
    # probe would test a warm daemon while claiming a cold launcher path.
    down = not _port_settles(drive.box.port, expected=False)
    drive.record(
        "daemon_absent_before_first_mcp_call",
        status=STATUS_PASSED if down else STATUS_FAILED,
        detail=(
            "the prior setup daemon exited through normal demand lifetime"
            if down
            else "the setup daemon remained resident, so cold MCP startup was not proven"
        ),
    )
    if not down:
        return False

    outcome, payload = drive.probe_mcp()
    exact = bool(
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
    if not exact:
        drive.retain_for_diagnosis(outcome)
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
            **(payload or {}),
        },
        duration_ms=outcome.duration_ms,
    )

    remembered = drive.run(
        "remember",
        "The quoralis marker proves durable installed-runtime readback.",
    )
    drive.step(
        "durable_memory_write",
        remembered,
        proof="synthetic memory was accepted by the installed runtime",
    )
    memory, memory_found, memory_evidence = _memory_search_readback(
        drive, token="quoralis",
    )
    memory_ok = remembered.ok and memory_found
    if not memory_ok:
        drive.retain_for_diagnosis(memory)
    drive.record(
        "durable_memory_readback",
        status=STATUS_PASSED if memory_ok else STATUS_FAILED,
        detail=(
            "the daemon-backed memory search returned the exact synthetic body"
            if memory_ok
            else "the synthetic memory was not returned by daemon-backed search"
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
    return exact and memory_ok and deep_completed


def exercise_update(
    drive: runner.Runner,
    *,
    candidate_manifest: Path,
    candidate_version: str,
    candidate_source: Path,
) -> bool:
    """Promote one explicit supported baseline and prove state continuity."""
    capability = drive.run("update", "--help", timeout=120)
    source_update = capability.ok and "--source" in (
        capability.stdout + capability.stderr
    )
    handoff = (
        drive.probe_python(
            "from daecore.operations.runtime import "
            "yield_operation_admission; print('UPDATE-HANDOFF-OK')",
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
            "the explicit baseline supports source update and safe offline-child handoff"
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
    if not _seed_update_baseline(drive, token="promotaris"):
        drive.receipt.open_claim(
            name="candidate_source_update",
            status=STATUS_NOT_RUN,
            reason="the explicit baseline did not establish readable state",
        )
        return False

    source = Path(candidate_source).resolve()
    if not (source / "pyproject.toml").is_file():
        drive.record(
            "candidate_source_precondition",
            status=STATUS_FAILED,
            detail="candidate source has no pyproject.toml",
        )
        return False

    promoted = drive.run(
        "update", "--source", str(source), "--no-restart", timeout=3600,
    )
    drive.step(
        "candidate_source_update",
        promoted,
        proof="the baseline promoted the exact candidate source through normal update",
    )
    if not promoted.ok:
        return False

    active_python = drive.active_runtime_python()
    drive.record(
        "candidate_runtime_resolved",
        status=STATUS_PASSED if active_python is not None else STATUS_FAILED,
        detail=(
            "the managed runtime pointer resolves to an installed candidate interpreter"
            if active_python is not None
            else "the promoted runtime has no readable active interpreter"
        ),
    )
    if active_python is None:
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
    repeated = drive.run(
        "update", "--source", str(source), "--no-restart", timeout=1800,
    )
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

    # Forward-only data convergence is part of update but happens after the
    # runtime commit. Keeping the daemon absent prevents its automatic build
    # from racing that migration for the generation lease and host memory.
    # Restart remains mandatory evidence; it follows migration and no-op proof
    # as a separate public lifecycle boundary.
    restarted = drive.run('restart', timeout=900)
    drive.step(
        'candidate_daemon_restart',
        restarted,
        proof='the promoted candidate started and verified through the public lifecycle',
    )
    if not restarted.ok:
        return False

    memory, memory_ok, memory_evidence = _memory_search_readback(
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
        duration_ms=memory.duration_ms,
    )

    deep, deep_completed, deep_evidence = _deep_doctor_readback(
        drive, require_healthy=True,
    )
    if not deep_completed:
        drive.retain_for_diagnosis(deep)
    drive.record(
        "candidate_deep_doctor",
        status=STATUS_PASSED if deep_completed else STATUS_FAILED,
        detail=(
            "the candidate sealed a complete and healthy Deep Doctor campaign"
            if deep_completed
            else "the candidate did not seal a complete and healthy Deep Doctor campaign"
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
            else "ordinary Doctor still reports missing or stale evidence after Deep Doctor"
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
