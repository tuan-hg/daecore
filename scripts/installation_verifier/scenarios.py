"""Installed-system scenarios shared by verifier profiles."""
from __future__ import annotations

import json
import time
import tomllib
from pathlib import Path

from installation_verifier import runner, sandbox
from installation_verifier.receipt import (
    STATUS_FAILED,
    STATUS_NOT_RUN,
    STATUS_PASSED,
)


def published_index_chunks(outcome: runner.Outcome) -> int | None:
    """Return a positive public chunk count, never infer from exit zero."""
    if not outcome.ok:
        return None
    try:
        payload = json.loads(outcome.stdout)
    except (TypeError, ValueError):
        return None
    index = payload.get("index") if isinstance(payload, dict) else None
    chunks = index.get("chunks") if isinstance(index, dict) else None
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


def _seed_update_baseline(drive: runner.Runner, *, token: str) -> bool:
    """Create model-ready durable state without claiming a corpus build."""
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
            "baseline install converged models and the isolated Codex host "
            "without claiming a corpus"
        ),
    )
    if not host_ready:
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
    memory = drive.run("memory", "map", "--all")
    drive.assert_names(
        "baseline_memory_readback",
        memory,
        token,
        why="the synthetic memory was not readable from the baseline",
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
        and token.casefold() in (memory.stdout + memory.stderr).casefold()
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
    memory = drive.run("search", "quoralis", "--json", timeout=120)
    try:
        memory_payload = json.loads(memory.stdout)
    except (TypeError, ValueError):
        memory_payload = None
    memory_items = (
        memory_payload.get("items")
        if isinstance(memory_payload, dict)
        else None
    )
    memory_ok = bool(
        remembered.ok
        and memory.accepted
        and isinstance(memory_payload, dict)
        and memory_payload.get("ok") is True
        and isinstance(memory_items, list)
        and any(
            item.get("channel") == "memory"
            and "quoralis" in str(item.get("excerpt") or "").casefold()
            for item in memory_items
            if isinstance(item, dict)
        )
    )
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
        data={
            **memory.receipt_evidence(operation="search"),
            "response_ok": (
                memory_payload.get("ok")
                if isinstance(memory_payload, dict)
                else None
            ),
            "returned_items": (
                len(memory_items) if isinstance(memory_items, list) else None
            ),
        },
        duration_ms=memory.duration_ms,
    )

    deep = drive.run(
        "doctor", "--deep", "--json", "--no-repair",
        timeout=2400,
        accept=(0, 1),
    )
    try:
        deep_payload = json.loads(deep.stdout)
    except (TypeError, ValueError):
        deep_payload = None
    scan = deep_payload.get("scan") if isinstance(deep_payload, dict) else None
    providers = scan.get("providers") if isinstance(scan, dict) else None
    deep_completed = bool(
        deep.accepted
        and isinstance(deep_payload, dict)
        and deep_payload.get("completed") is True
        and deep_payload.get("evidence_persisted") is True
        and isinstance(scan, dict)
        and scan.get("completeness") == "complete"
        and isinstance(providers, list)
    )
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
        data={
            **deep.receipt_evidence(),
            "completed": (
                deep_payload.get("completed")
                if isinstance(deep_payload, dict)
                else None
            ),
            "completeness": (
                scan.get("completeness") if isinstance(scan, dict) else None
            ),
            "evidence_persisted": (
                deep_payload.get("evidence_persisted")
                if isinstance(deep_payload, dict)
                else None
            ),
            "provider_count": len(providers) if isinstance(providers, list) else None,
        },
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
            name="candidate-source-update",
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

    memory = drive.run("memory", "map", "--all")
    drive.assert_names(
        "post_update_memory_readback",
        memory,
        "promotaris",
        why="candidate promotion lost the baseline memory",
    )
    before = drive.active_runtime_python()
    repeated = drive.run(
        "update", "--source", str(source), "--no-restart", timeout=1800,
    )
    after = drive.active_runtime_python()
    no_op = bool(
        repeated.ok
        and "already up to date" in (repeated.stdout + repeated.stderr).casefold()
        and before is not None
        and after == before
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
        data=repeated.receipt_evidence(),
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
    return bool(
        restarted.ok
        and "promotaris" in (memory.stdout + memory.stderr).casefold()
    )


__all__ = [
    "exercise_quick",
    "exercise_update",
    "published_index_chunks",
]
