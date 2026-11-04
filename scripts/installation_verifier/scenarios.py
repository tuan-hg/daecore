"""Installed-system scenarios shared by verifier profiles."""
from __future__ import annotations

import functools
import hashlib
import json
import os
import re
import time
import tomllib
from datetime import datetime
from pathlib import Path

from installation_verifier import equivalence, profiles, runner, sandbox, storage_rehearsal
from installation_verifier.receipt import (
    STATUS_FAILED,
    STATUS_NOT_RUN,
    STATUS_PASSED,
)

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_LOWER_HEX_32 = re.compile(r"[0-9a-f]{32}")
_UPDATE_PROBE = Path(__file__).with_name('update_probe.py')
_PROBE_SCHEMA = 4
UPDATE_CRASH_BOUNDARIES = (
    'update-checkpoint-sealed', 'update-projection-converged',
    'update-runtime-selected', 'update-data-verified',
    'maintenance-selected-before-reopen', 'maintenance-reopened',
)
# Boundaries before the update's durable decision, where a failed candidate
# check still restores the predecessor.
ROLLBACK_BOUNDARIES = UPDATE_CRASH_BOUNDARIES[:4]
_UPDATE_ALLOWED_ATTENTION = {
    "models.acceleration.health": {"acceleration_not_active"},
    "models.inference.health": {"reranker_provider_unavailable"},
}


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
    """Verify the served index count reported by `status --json`."""
    if not outcome.ok:
        return None
    try:
        payload = json.loads(outcome.stdout)
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    inventory = payload.get('inventory')
    corpus = inventory.get('corpus') if isinstance(inventory, dict) else None
    if not isinstance(corpus, dict) or corpus.get('state') != 'available' or corpus.get('error') is not None:
        return None
    data = corpus.get('data')
    if not isinstance(data, dict) or type(data.get('generation')) is not int or data['generation'] <= 0:
        return None
    chunks = data.get('chunks')
    from daecore.status.snapshot import STATUS_SCHEMA_VERSION

    if (
        type(payload.get("schema_version")) is int
        and payload["schema_version"] == STATUS_SCHEMA_VERSION
        and payload.get("ok") is True
        and type(chunks) is int
        and chunks > 0
    ):
        return chunks
    return None


#: These steps stop, restart or replace the daemon, which can take longer to
#: settle than one lifecycle verb.
_port_settles = functools.partial(sandbox.port_settles, timeout=75.0)


def _codex_mcp_server(drive) -> dict:
    """The isolated Codex host's ``daecore`` MCP server entry, or ``{}``."""
    config_path = drive.box.profile / "codex" / "config.toml"
    try:
        parsed = tomllib.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return {}
    server = parsed.get("mcp_servers", {}).get("daecore", {}) if isinstance(parsed, dict) else {}
    return server if isinstance(server, dict) else {}


def _host_mcp_command(drive) -> tuple[tuple[str, ...], dict[str, str]] | None:
    """``(command line, environment)`` a host launches for Daecore's MCP server.

    That is the stable relay under the base interpreter wherever a relay
    ships, not the ``daecore-mcp`` launcher, so a request through it takes
    the path hosts take: relay demand start, serve startup recovery, and a
    handoff to the runtime that should serve. ``None`` when unreadable.
    """
    server = _codex_mcp_server(drive)
    command, args, env = server.get("command"), server.get("args", []), server.get("env", {})
    if not (
        isinstance(command, str) and isinstance(args, list) and isinstance(env, dict)
        and all(isinstance(argument, str) for argument in args)
    ):
        return None
    return (command, *args), {str(key): str(value) for key, value in env.items()}


def _codex_host_readback(drive: runner.Runner) -> tuple[bool, dict[str, bool]]:
    """Read the isolated host files the install claims it converged."""
    config_path = drive.box.profile / "codex" / "config.toml"
    agents_path = drive.box.profile / "codex" / "AGENTS.md"
    server = _codex_mcp_server(drive)
    env = server.get("env", {})
    command = server.get("command")
    args = server.get("args")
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


# Temporary answers from a daemon that is starting: models still warming, or a
# daemon that could not prove itself in time, as when warm-up delays its health
# answer past the client's two-second check.
_TRANSIENT_SEARCH_CODES = frozenset({'models_warming', 'daemon_unavailable'})


def _search_is_transient(outcome: runner.Outcome) -> bool:
    """Retry a documented temporary answer without accepting it as a read."""
    payload = _search_payload(outcome)
    return bool(
        outcome.returncode == 1
        and payload is not None
        and payload.get('ok') is False
        and payload.get('code') in _TRANSIENT_SEARCH_CODES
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
        retryable=_search_is_transient,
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


def record_memory_readback(drive: runner.Runner, *, name: str, token: str, failure_detail: str) -> bool:
    """Record delivered memory, including the bounded startup/projection wait."""
    outcome, found, evidence = memory_search_readback(drive, token=token)
    if not found:
        drive.retain_for_diagnosis(outcome)
    drive.record(name, status=STATUS_PASSED if found else STATUS_FAILED,
                 detail='indexed search delivered the committed memory marker' if found else failure_detail,
                 data=evidence, duration_ms=evidence['waited_ms'])
    return found


def record_relevance_mapping(
    drive: runner.Runner, *, mode: str, token: str,
    deadline_sec: float = PROJECTION_POLL_DEADLINE_SEC,
) -> bool:
    """Require a real search to consume its installed runtime's measured mapping."""
    active = drive.active_runtime_python()
    probe = drive.probe_python(
        f'mode = {mode!r}\n'
        'import json\n'
        'from importlib.resources import files\n'
        'from daecore.model_ids import RERANKER_MODEL_ID\n'
        'from daecore.inference.roles.lora_reranker import RERANK_BUNDLE_SPECS\n'
        'from daecore.retrieval.prefix_selection import CalibrationCatalog\n'
        'spec = RERANK_BUNDLE_SPECS[RERANKER_MODEL_ID]\n'
        'realization = next(r for r in spec.realizations if r.realization.startswith(mode + "-"))\n'
        'runtime_sha = spec.serving_identity(realization)["sha256"]\n'
        'catalog = CalibrationCatalog.from_payload(json.loads(files("daecore").joinpath("data/rerank_calibration.json").read_text()))\n'
        'matches = [c for c in catalog.calibrations if c.binding.runtime_sha256 == runtime_sha\n'
        '           and c.binding.model_sha256 == spec.managed_bundle().manifest_sha256]\n'
        'assert len(matches) == 1, "the installed runtime has no unique measured relevance mapping"\n'
        'print(json.dumps({"calibration_id": matches[0].identity, "runtime_sha256": runtime_sha}))\n',
        python=active,
    ) if active is not None else None
    expected = _search_payload(probe) if probe is not None and probe.ok else None
    identifier = expected.get('calibration_id') if isinstance(expected, dict) else None
    if not isinstance(identifier, str) or _SHA256.fullmatch(identifier) is None:
        if probe is not None:
            drive.retain_for_diagnosis(probe)
        drive.record('qualified_relevance_mapping', status=STATUS_FAILED,
                     detail='the active installed runtime could not identify its measured relevance mapping')
        return False

    def mapped(outcome):
        payload = _search_payload(outcome) or {}
        selection = payload.get('selection') or {}
        return (_names_memory(outcome, token)
                and selection.get('calibration_id') == identifier
                and selection.get('status') in ('confident', 'low_confidence_best_available'))

    outcome, waited = poll_until(
        lambda: drive.run('search', token, '--type', 'memory', '--json', timeout=120),
        mapped, retryable=_search_is_transient, deadline_sec=deadline_sec,
    )
    passed = mapped(outcome)
    if not passed:
        drive.retain_for_diagnosis(outcome)
    payload = _search_payload(outcome) or {}
    drive.record('qualified_relevance_mapping', status=STATUS_PASSED if passed else STATUS_FAILED,
                 detail='indexed search consumed the installed runtime-specific relevance mapping' if passed
                 else 'indexed search did not consume its installed measured mapping',
                 data={**expected, 'selection': payload.get('selection'), **waited,
                       **outcome.receipt_evidence()}, duration_ms=waited['waited_ms'])
    return passed


def _doctor_checks(payload: object) -> tuple[dict[str, object], ...] | None:
    """Validate the closed public Doctor envelope and return its checks."""
    # The supervisor has admitted its source support before driving commands.
    # Keep the candidate's schema and area order with their production owners.
    from daecore.assurance.contracts import AssuranceArea
    from daecore.doctor.contracts import DOCTOR_JSON_SCHEMA_VERSION

    if not isinstance(payload, dict) or any((
        type(payload.get('schema_version')) is not int,
        payload.get("schema_version") != DOCTOR_JSON_SCHEMA_VERSION,
        payload.get("command") != "doctor",
    )):
        return None
    areas = payload.get("areas")
    if not isinstance(areas, list) or tuple(
        area.get("name") if isinstance(area, dict) else None
        for area in areas
    ) != tuple(area.value for area in AssuranceArea):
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
                or check.get("available") is not True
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
    return reason in _UPDATE_ALLOWED_ATTENTION.get(health_id, set())


def _supported_update_attention(rows: object) -> bool:
    """Accept only the sandbox limitations this run is known to cause.

    Two model limitations of a processor-only sandbox on accelerator
    hardware.
    """
    if not isinstance(rows, list | tuple):
        return False
    return all(
        row.get("verdict") != "attention" or _attention_supported(row)
        for row in rows
        if isinstance(row, dict)
    )


#: A scheduled task retries 300 seconds after a failure, and the daemon then has to reach it.
PLANNED_RETRY_SECONDS = 360.0


def _await_planned_retries(drive: runner.Runner, *, seconds: float = PLANNED_RETRY_SECONDS) -> None:
    """Let a failed background task's planned retry run before Doctor judges it.

    A failure stays on record until its retry, which can fall just after a fast
    update. A task that fails again is still reported, so no verdict changes.
    """
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        outcome = drive.run("status", "--json", timeout=60, accept=(0, 1, 4))
        try:
            failed = json.loads(outcome.stdout)["background_tasks"]["failed_tasks"]
        except (TypeError, ValueError, KeyError):
            return
        if not failed:
            return
        time.sleep(2)


def _doctor_campaign_readback(
    drive: runner.Runner,
    *,
    require_no_failures: bool = False,
) -> tuple[runner.Outcome, bool, dict[str, object]]:
    """Run and parse one complete installed Doctor campaign."""
    outcome = drive.run(
        "doctor", "--json", timeout=2400, accept=(0, 1),
    )
    try:
        payload = json.loads(outcome.stdout)
    except (TypeError, ValueError):
        payload = None
    scan = payload.get("scan") if isinstance(payload, dict) else None
    providers = scan.get("providers") if isinstance(scan, dict) else None
    checks = _doctor_checks(payload)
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
        **outcome.receipt_evidence(operation="doctor"),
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


_STARTUP_PASS_EVENT = 'daecore.background.daemon_scheduler'


def _wait_for_startup_maintenance(drive: runner.Runner, *, timeout: float = 60.0) -> dict:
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
    status, ready, _readiness = _wait_for_daemon_readiness(drive, require_resident=True, timeout=timeout)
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


def setup_installed(
    drive: runner.Runner, *options: str, timeout: float = 2400,
    accept: tuple[int, ...] = (0,),
) -> runner.Outcome:
    """Run setup against the already verified installed dependency bytes."""
    # Initial installation took the pinned dependency bytes. Setup reconstructs
    # and checks the installed wheels, then reinstalls them by path. Repeating
    # the external pin would name a second URL for the same package.
    return drive.run('setup', *options, timeout=timeout, accept=accept, pin_dependencies=False)


def restore_checkpoint(
    drive: runner.Runner, checkpoint: Path, *, crash_at: str | None = None,
) -> runner.Outcome:
    """Plan a restore after the demand-lived daemon has finished its writes."""
    import psutil

    # Restore binds approval to the exact canonical state. The release profile
    # permits ordinary idle shutdown, so wait for that exit before planning;
    # never disable the home or bypass the changed-state refusal.
    identity = sandbox.owned_daemon_health(drive.box)
    if identity is not None:
        try:
            psutil.Process(identity['pid']).wait(timeout=75)
        except psutil.NoSuchProcess:
            pass
        except psutil.TimeoutExpired as exc:
            raise RuntimeError('sandbox daemon did not become idle before restore planning') from exc
    if _port_settles(drive.box.port, expected=False):
        raise RuntimeError('sandbox daemon port did not become idle before restore planning')
    return drive.run('memory', 'restore', str(checkpoint), '--yes', timeout=1200,
                     crash_at=crash_at, accept=(97,) if crash_at else (0,))


def _seed_update_baseline(
    drive: runner.Runner, *, token: str, baseline_manifest: Path,
    accelerator: str = 'cpu',
) -> Path | None:
    """Create the supported predecessor with durable state.

    Returns the predecessor's managed runtime interpreter, or ``None`` when
    the predecessor could not be established. Its setup takes an accelerator
    or hosts in one call, not both, so prepare the requested execution profile
    before connecting the host. Update preserves that profile.
    """
    runner.workspace_seed(drive.box.workspace)
    # Reconstruct an initialized predecessor before a profile transaction can
    # seal a checkpoint. Resolving the test-only fallback first, then letting
    # setup provision a real key, leaves those early checkpoints unverifiable.
    custody = drive.probe_python(
        "from daecore.operations.contract import Initiator\n"
        "from daecore.operations.registry import INTERNAL_OPERATION_TYPES\n"
        "from daecore.operations.runtime import operation_scope\n"
        "from daecore.security.key_material import bootstrap_master, resolve_master\n"
        "with operation_scope(INTERNAL_OPERATION_TYPES['key-material-provision'], initiator=Initiator.INTERNAL):\n"
        "    master = bootstrap_master()\n"
        "assert resolve_master().key == master.key\n"
        "print(master.provider.value)\n",
        python=drive.box.venv_python,
    )
    drive.step('baseline_key_custody', custody, proof='the predecessor initialized and resolved its key before checkpoints')
    if not custody.ok:
        return None
    profiled = setup_installed(drive, '--accelerator', accelerator)
    drive.step('baseline_execution_profile', profiled,
               proof=f'the predecessor prepared and verified its {accelerator} runtime')
    if not profiled.ok:
        return None
    installed = setup_installed(
        drive, '--yes', '--host', 'codex', '--skip', 'refresh', '--skip', 'doctor',
        timeout=2400,
        accept=(0, 4),
    )
    host_ready = _record_host_setup(
        drive,
        name="baseline_host_setup",
        installed=installed,
        proof=(
            "baseline setup converged models and the isolated Codex host"
        ),
    )
    if not host_ready:
        return None

    # An installed runtime is a managed one that ``runtime/current`` selects,
    # and an update's rollback restores that selection. A locally installed
    # wheel is only the pipx seed, and it cannot rebuild a provider overlay
    # without source, so the predecessor updates itself from the same
    # release's sealed archive before its workspace is added.
    expected_payload = _manifest_payload_identity(baseline_manifest)
    try:
        source = equivalence.freeze_source_archive(
            baseline_manifest.resolve(), drive.box.root / 'baseline-source',
        )
    except (OSError, ValueError, KeyError) as exc:
        drive.record(
            'baseline_managed_runtime', status=STATUS_FAILED,
            detail=f'the baseline source could not be frozen: {type(exc).__name__}',
        )
        return None
    activated = drive.run('update', '--source', str(source), timeout=3600)
    managed = drive.active_runtime_python() if activated.ok else None
    managed_payload = _installed_payload_identity(managed)
    # The seed's files, compiled core included, were compared with the
    # installed runtime; the managed copy must hold the same ones.
    managed_files = installed_package_digests(managed.parent.parent) if managed is not None else {}
    same_files = bool(managed_files) and managed_files == installed_package_digests(
        drive.box.venv_python.parent.parent,
    )
    selected = bool(
        managed is not None and expected_payload is not None and managed_payload == expected_payload
        and same_files
    )
    if not selected:
        drive.retain_for_diagnosis(activated)
    drive.record(
        'baseline_managed_runtime', status=STATUS_PASSED if selected else STATUS_FAILED,
        detail=(
            'the predecessor updated itself into a managed runtime holding its exact payload'
            if selected else 'the predecessor did not select a managed runtime holding its exact payload'
        ),
        data={
            **activated.receipt_evidence(operation='update'),
            'accelerator': accelerator,
            'managed_runtime': managed.parent.parent.name if managed is not None else None,
            'expected_payload_sha256': expected_payload,
            'managed_payload_sha256': managed_payload,
            'files': len(managed_files),
            'same_files_as_seed': same_files,
        },
        duration_ms=activated.duration_ms,
    )
    if not selected:
        return None

    absorbed = drive.run(
        'add',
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
            **absorbed.receipt_evidence(operation='add'),
            "repair_required": repair_required,
        },
        duration_ms=absorbed.duration_ms,
    )
    if not intake_accepted:
        return None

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
        return None
    repaired = None
    if repair_required:
        repaired = drive.run("refresh", timeout=2400)
        if not repaired.ok:
            drive.retain_for_diagnosis(repaired)
    stats = drive.run('status', '--json', timeout=120)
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
            **stats.receipt_evidence(operation='status'),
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
        return None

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
        return None

    # The update profile's isolated authority sets keep_running=true. Start and
    # read back that predecessor immediately before promotion so candidate
    # staging, daemon replacement, and relay continuity are exercised instead
    # of bypassed with --no-restart. The daemon must run from the managed
    # runtime, as the operator's does.
    settled = _wait_for_startup_maintenance(drive)
    restarted = drive.run('restart', timeout=900)
    port_bound = _port_settles(drive.box.port, expected=True)
    status, ready, readiness = _wait_for_daemon_readiness(
        drive,
        require_resident=True,
    )
    _fingerprint_outcome, fingerprint = _runtime_fingerprint_readback(drive, managed)
    identity = sandbox.wait_for_owned_daemon(drive.box)
    daemon_is_managed = bool(
        fingerprint and identity and identity.get('runtime_fingerprint') == fingerprint
    )
    daemon_running = restarted.ok and ready and port_bound and daemon_is_managed
    drive.record(
        'baseline_daemon_running_for_update',
        status=STATUS_PASSED if daemon_running else STATUS_FAILED,
        detail=(
            'the isolated predecessor is resident and ready for an ordinary live update'
            if daemon_running
            else 'the isolated predecessor was not resident and ready before update'
        ),
        data={
            'settled_before_restart': settled,
            'restart': restarted.receipt_evidence(),
            'status': readiness,
            'port_bound': port_bound,
            'daemon_identity': identity,
            'managed_runtime_fingerprint': fingerprint,
        },
    )
    return managed if daemon_running else None


def _exact_memory_matches(payload: dict, reference: object, content: str) -> bool:
    inspection = payload.get('inspection') or {}
    record = inspection.get('record') or {}
    return bool(isinstance(reference, str) and reference and payload.get('ok') is True
                and inspection.get('id') == reference and record.get('id') == reference
                and record.get('content') == content)


#: Synthetic user content in the isolated Codex host files. Every removal, and
#: any later managed-template refresh, must keep it.
_FOREIGN_CONFIG_KEY = 'daecore_verifier_foreign'
_FOREIGN_NOTE = 'Verifier sample user instruction: retain this paragraph.'


def _codex_host_files(drive) -> tuple[Path, Path]:
    codex = drive.box.profile / 'codex'
    return codex / 'config.toml', codex / 'AGENTS.md'


def _foreign_config_present(text: str) -> bool:
    try:
        return tomllib.loads(text).get(_FOREIGN_CONFIG_KEY) == 'retained'
    except tomllib.TOMLDecodeError:
        return False


def _plant_foreign_host_content(drive) -> None:
    """Add the synthetic user content once; a later removal finds it already there."""
    config, agents = _codex_host_files(drive)
    text = config.read_text(encoding='utf-8')
    if not _foreign_config_present(text):
        config.write_text(f'{_FOREIGN_CONFIG_KEY} = "retained"\n' + text, encoding='utf-8')
    text = agents.read_text(encoding='utf-8')
    if _FOREIGN_NOTE not in text:
        agents.write_text(_FOREIGN_NOTE + '\n\n' + text, encoding='utf-8')


def _foreign_host_content_survived(drive) -> bool:
    config, agents = _codex_host_files(drive)
    try:
        return (_foreign_config_present(config.read_text(encoding='utf-8'))
                and _FOREIGN_NOTE in agents.read_text(encoding='utf-8'))
    except OSError:
        return False


def _codex_instructions_unwired(drive) -> bool:
    _config, agents = _codex_host_files(drive)
    return not agents.exists() or 'daecore-setup:begin' not in agents.read_text(encoding='utf-8')


def _codex_mcp_unwired(drive) -> bool:
    """Whether the isolated Codex config provably names no ``daecore`` MCP server.

    Any ``daecore`` entry counts, even an empty one; a config that cannot be
    read or parsed proves nothing.
    """
    config, _agents = _codex_host_files(drive)
    try:
        parsed = tomllib.loads(config.read_text(encoding='utf-8'))
    except FileNotFoundError:
        return True
    except (OSError, tomllib.TOMLDecodeError):
        return False
    servers = parsed.get('mcp_servers')
    return not (isinstance(servers, dict) and 'daecore' in servers)


def exercise_removal(drive: runner.Runner) -> bool:
    """Remove an installed system, then adopt its retained memory through setup."""
    content = 'The archivellis marker survives uninstall and later setup.'
    written = drive.run('remember', content, '--json')
    reference = (_search_payload(written) or {}).get('memory_id')
    drive.step('removal_memory_seed', written, proof='a synthetic memory was committed before removal')
    if not written.ok or not isinstance(reference, str) or not reference:
        drive.record('uninstall_retains_memory_bundle', status=STATUS_FAILED,
                     detail='no committed memory identity was available for the retention proof')
        return False

    _plant_foreign_host_content(drive)
    removed = drive.run('uninstall', '--yes', timeout=300)
    manifest = drive.box.home / 'orphaned.json'
    evidence = {
        'manifest_retained': manifest.is_file(),
        'encrypted_store_retained': any((drive.box.home / 'projects').glob('*/store.enc')),
        'key_identity_retained': (drive.box.home / '.keystore' / 'home-id.json').is_file(),
        'runtime_removed': not (drive.box.home / 'runtime').exists(),
        'authority_removed': not (drive.box.home / 'daecore.toml').exists(),
        'mcp_unwired': _codex_mcp_unwired(drive),
        'instructions_unwired': _codex_instructions_unwired(drive),
        'foreign_host_content_retained': _foreign_host_content_survived(drive),
        'daemon_stopped': not _port_settles(drive.box.port, expected=False),
    }
    retained = removed.ok and all(evidence.values())
    if not retained:
        drive.retain_for_diagnosis(removed)
    drive.record('uninstall_retains_memory_bundle', status=STATUS_PASSED if retained else STATUS_FAILED,
                 detail='uninstall left the encrypted bundle and unrelated host content' if retained
                 else 'uninstall did not establish the required retained bundle and removal state',
                 data={**evidence, **removed.receipt_evidence()}, duration_ms=removed.duration_ms)
    if not retained:
        return False

    # Uninstall correctly removed the old authority. Re-establish only this
    # verifier's isolated port before the fresh setup; retain no old runtime,
    # workspace configuration or readiness evidence.
    sandbox.write_product_authority(drive.box)
    # Skipped steps deliberately retain the orphan marker and uninstall fence.
    # Completed adoption therefore requires the complete public setup path.
    adopted = setup_installed(drive, '--yes', '--host', 'codex')
    host_ready = _record_host_setup(drive, name='adopted_host_setup', installed=adopted,
                                    proof='normal setup rewired the retained home')
    inspected = drive.run('search', '--inspect', reference, '--json') if host_ready else adopted
    body_matches = inspected.ok and _exact_memory_matches(_search_payload(inspected) or {}, reference, content)
    adopted_ok = (host_ready and body_matches and not manifest.exists() and _foreign_host_content_survived(drive))
    if not adopted_ok:
        drive.retain_for_diagnosis(inspected)
    drive.record('setup_adopts_retained_memory', status=STATUS_PASSED if adopted_ok else STATUS_FAILED,
                 detail='setup adopted the bundle and exact inspection decrypted the original memory' if adopted_ok
                 else 'the retained memory or host content did not survive normal re-setup',
                 data={'exact_body_returned': body_matches, 'orphan_manifest_consumed': not manifest.exists(),
                       'foreign_host_content_retained': _foreign_host_content_survived(drive),
                       **inspected.receipt_evidence()}, duration_ms=inspected.duration_ms)
    return adopted_ok


#: Text that marks content setup installed: markdown sections, whole-file
#: ownership lines and JSON stamps. A removed installation leaves none of it.
_SETUP_OWNERSHIP_MARKERS = ('daecore-setup:', '_daecore_owned', '_daecore_setup_')
#: The model queue's lock files, which a purge keeps: a process that loaded a model holds them open
#: for its whole life, so removing one could split the queue.
_MODEL_QUEUE_LOCKS = frozenset({'model-execution-state.lock', 'model-execution.lock'})
#: The purge has already proved the daemon stopped; this only waits out exits.
_REMOVAL_QUIET_SEC = 120
# Asked of the installed product before the purge, so the record's location
# comes from the code that writes it rather than from a copy of its rules.
_UNINSTALL_RECORD_PATH = (
    'import json\n'
    'from daecore.daemon.uninstall_transaction import uninstall_journal_path\n'
    'print(json.dumps({"path": str(uninstall_journal_path())}))\n'
)


def _uninstall_record_path(drive) -> Path | None:
    # The active runtime is the code the uninstall command hands off to.
    probe = drive.probe_python(_UNINSTALL_RECORD_PATH, python=drive.active_runtime_python())
    try:
        path = json.loads(probe.stdout).get('path') if probe.ok else None
    except (ValueError, AttributeError):
        path = None
    if not isinstance(path, str) or not path:
        drive.retain_for_diagnosis(probe)
        return None
    return Path(path)


def _read_record(path: Path | None) -> dict:
    try:
        record = json.loads(path.read_text(encoding='utf-8')) if path is not None else {}
    except (OSError, ValueError):
        return {}
    return record if isinstance(record, dict) else {}


def _files_with_setup_markers(root: Path, *, skip: Path | None) -> tuple[list[str], list[str]]:
    """``(marked, unreadable)`` paths under ``root``, relative to it.

    A file or directory that cannot be read cannot be shown free of setup
    content, so it counts against the removal as well. ``os.walk`` reports a
    directory it cannot list, where ``Path.rglob`` would pass over it silently.
    """
    marked, unreadable = [], []
    if not root.is_dir():
        return marked, unreadable
    for directory, subdirectories, files in os.walk(root, onerror=lambda error: unreadable.append(
            _relative(root, error.filename))):
        here = Path(directory)
        subdirectories[:] = [name for name in subdirectories
                             if skip is None or not (here / name).is_relative_to(skip)]
        for name in files:
            path = here / name
            try:
                text = path.read_bytes().decode('utf-8', 'ignore')
            except OSError:
                unreadable.append(_relative(root, path))
                continue
            if any(marker in text for marker in _SETUP_OWNERSHIP_MARKERS):
                marked.append(_relative(root, path))
    return sorted(marked), sorted(unreadable)


def _control_entries(control: Path) -> tuple[list[str], list[str]]:
    """``(entries, unreadable)`` under the control directory, relative to it.

    A directory that cannot be listed could hide a lock file, so it counts
    against the removal; ``Path.rglob`` would pass over it silently.
    """
    entries, unreadable = [], []
    for directory, subdirectories, files in os.walk(control, onerror=lambda error: unreadable.append(
            _relative(control, error.filename))):
        entries.extend(_relative(control, Path(directory) / name) for name in (*subdirectories, *files))
    return sorted(entries), sorted(unreadable)


def _relative(root: Path, path) -> str:
    return Path(path).relative_to(root).as_posix() if path else '<unnamed>'


def exercise_full_removal(drive: runner.Runner, *, installer_python: Path) -> bool:
    """Remove everything as a user does, then prove nothing setup installed remains.

    ``uninstall --purge`` deletes the home with its memory, keys and models,
    unwires the hosts and stops the daemon, leaving only its per-user record of
    the purge, which keeps a stale launcher from starting a daemon again. The
    installer then removes the package, which product uninstall cannot do for
    itself. Synthetic user content in the host files must survive both.
    """
    purge_scenario, package_scenario, residue_scenario = profiles.FULL_REMOVAL_SCENARIOS
    box = drive.box
    _plant_foreign_host_content(drive)
    record_path = _uninstall_record_path(drive)
    purged = drive.run('uninstall', '--purge', '--yes', '--confirm-purge', 'PURGE', timeout=600)
    record = _read_record(record_path)
    # The product's own interpreter, which the purge leaves for the installer.
    quiet = _await_quiet(drive, box.venv_python, seconds=_REMOVAL_QUIET_SEC)
    evidence = {
        'home_removed': not os.path.lexists(box.home),
        'mcp_unwired': _codex_mcp_unwired(drive),
        'instructions_unwired': _codex_instructions_unwired(drive),
        'foreign_host_content_retained': _foreign_host_content_survived(drive),
        'purge_recorded': record.get('phase') == 'complete' and record.get('disposition') == 'purged',
        'daemon_stopped': not _port_settles(box.port, expected=False),
        'sandbox_quiet': quiet['quiet'],
    }
    purge_ok = purged.ok and all(evidence.values())
    if not purge_ok:
        drive.retain_for_diagnosis(purged)
    drive.record(purge_scenario, status=STATUS_PASSED if purge_ok else STATUS_FAILED,
                 detail='the purge removed the home, the host wiring and every process, and recorded itself'
                 if purge_ok else 'the purge did not remove the installation completely',
                 data={**evidence, 'processes': quiet['processes'], **purged.receipt_evidence()},
                 duration_ms=purged.duration_ms)
    if not purge_ok:
        for scenario in (package_scenario, residue_scenario):
            drive.receipt.open_claim(name=scenario, status=STATUS_NOT_RUN,
                                     reason='the purge did not remove the installation')
        return False

    removed = drive.uninstall_package(installer_python)
    # A POSIX launcher is a link into the tool environment: once that is gone,
    # following the link would report a leftover launcher as removed.
    package_evidence = {
        'launcher_removed': not os.path.lexists(box.daecore_exe),
        'mcp_launcher_removed': not os.path.lexists(box.mcp_exe),
        'tool_environment_removed': not os.path.lexists(box.venv_python.parent.parent),
    }
    package_ok = removed.ok and all(package_evidence.values())
    if not package_ok:
        drive.retain_for_diagnosis(removed)
    drive.record(package_scenario, status=STATUS_PASSED if package_ok else STATUS_FAILED,
                 detail=f'{box.installer} removed both launchers and the tool environment' if package_ok
                 else f'{box.installer} did not remove the package completely',
                 data={**package_evidence, **removed.receipt_evidence()}, duration_ms=removed.duration_ms)

    control = record_path.parent if record_path is not None else None
    marked, unreadable = _files_with_setup_markers(box.profile, skip=control)
    entries, unreadable_control = _control_entries(control) if control else ([], [])
    # The purge removes the control directory's lock files, apart from the model queue's, and keeps its record.
    lock_files = [entry for entry in entries
                  if '/' not in entry and entry.endswith('.lock') and entry not in _MODEL_QUEUE_LOCKS]
    # Checked again because the installer ran after the purge's own check.
    user_content_kept = _foreign_host_content_survived(drive)
    clean = (control is not None and not marked and not unreadable and not unreadable_control
             and not lock_files and user_content_kept and not os.path.lexists(box.home))
    drive.record(residue_scenario, status=STATUS_PASSED if clean else STATUS_FAILED,
                 detail='no host file carries setup content, user content is kept, the home and the released '
                 'lock files are gone; the control directory keeps the purge record' if clean
                 else 'setup content, a lock file or the home outlived the removal, a path could not be read, '
                 'or user content did not',
                 data={'host_files_with_setup_content': marked, 'unreadable_host_paths': unreadable,
                       'lock_files_left': lock_files, 'foreign_host_content_retained': user_content_kept,
                       'control_directory_located': control is not None, 'control_entries': entries,
                       'unreadable_control_paths': unreadable_control})
    return package_ok and clean


def exercise_quick(drive: runner.Runner) -> bool:
    """Prove the fast installed boundary without downloading or loading models."""
    runner.workspace_seed(drive.box.workspace)
    setup = setup_installed(
        drive,
        "--yes",
        "--host",
        "codex",
        "--skip",
        "models",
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
    memory_found = _exact_memory_matches(payload, reference, content)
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

    doctor, doctor_completed, doctor_evidence = _doctor_campaign_readback(drive)
    if not doctor_completed:
        drive.retain_for_diagnosis(doctor)
    drive.record(
        "doctor_campaign",
        status=STATUS_PASSED if doctor_completed else STATUS_FAILED,
        detail=(
            "Doctor sealed a complete evidence campaign"
            if doctor_completed
            else "Doctor did not seal a complete evidence campaign"
        ),
        data=doctor_evidence,
        duration_ms=doctor.duration_ms,
    )
    return exact and routes_refused and memory_ok and doctor_completed


def _update_pipeline_readback(
    drive, *, python=None, probe_models=False, verify_vectors=True,
):
    script = _UPDATE_PROBE.read_text(encoding='utf-8') + (
        f'\nprint(json.dumps(snapshot(probe_models={probe_models!r}, '
        f'verify_vectors={verify_vectors!r}), sort_keys=True))\n'
    )
    outcome = drive.probe_python(script, python=python, timeout=300)
    try:
        payload = json.loads(outcome.stdout) if outcome.ok else None
    except (TypeError, ValueError):
        payload = None
    if not isinstance(payload, dict) or payload.get('schema') != _PROBE_SCHEMA:
        payload = None
    return outcome, payload


_FIELD_MAPS = frozenset({'records', 'events', 'stored_records', 'stored_events'})


def _pipeline_evidence(state):
    """A readback for the receipt: counts, identities, and digests, never field maps."""
    if not isinstance(state, dict):
        return {}
    return {key: value for key, value in state.items() if key not in _FIELD_MAPS}


def _entry_differences(label, before, after):
    """Field-level differences between two ``{id: {field: digest}}`` maps."""
    problems = [f'{label} {key} is missing afterwards' for key in sorted(before.keys() - after.keys())]
    problems += [f'{label} {key} appeared' for key in sorted(after.keys() - before.keys())]
    for key in sorted(before.keys() & after.keys()):
        changed = sorted(
            field for field in before[key].keys() | after[key].keys()
            if before[key].get(field) != after[key].get(field)
        )
        if changed:
            problems.append(f'{label} {key} changed {changed}')
    return problems


_PRESERVED_COUNTS = (
    'memory_records', 'memory_events', 'memory_chunks',
    'corpus_chunks', 'corpus_parents', 'corpus_atoms',
)
_DERIVED_DIGESTS = ('corpus_content_sha256', 'corpus_vectors_sha256', 'memory_vectors_sha256')
# What a rollback restores exactly, beyond the canonical memory: a forward
# update may legitimately change each of these.
_RESTORED_IDENTITIES = (
    'record_holds_sha256', 'corpus_rows_sha256', 'corpus_parent_rows_sha256', 'generation_pointer',
    'update_state_sha256', 'pending_update_state_sha256', 'profile_record_sha256',
)


def _pipeline_problems(before, after, *, candidate):
    """Why *after* does not preserve *before*, as named problems; empty when it does.

    Canonical records and their events are compared field by field, event
    history in order, every stored record by id, every count exactly, and the
    corpus source atoms by digest. Content and vector digests must also hold
    while the embedding identity is unchanged. After a candidate update the
    state must be fully current; after a restored predecessor it must equal
    the state before: stored bytes, stamps, profile, and every restorable
    identity included.
    """
    if not isinstance(before, dict) or not isinstance(after, dict):
        return ['a pipeline readback is missing']
    required = (
        'records', 'events', 'event_order_sha256', 'stored_records', 'stored_events',
        *_PRESERVED_COUNTS, 'corpus_atoms_sha256', 'embedding_identity', *_DERIVED_DIGESTS,
        *_RESTORED_IDENTITIES,
    )
    missing = [key for key in required if key not in before or key not in after]
    if missing:
        return [f'a pipeline readback lacks {missing}']
    problems = _entry_differences('record', before['records'], after['records'])
    problems += _entry_differences('event', before['events'], after['events'])
    if (
        before['events'].keys() == after['events'].keys()
        and before['event_order_sha256'] != after['event_order_sha256']
    ):
        problems.append('the event history order changed')
    stored_before, stored_after = before['stored_records'], after['stored_records']
    problems += [f'stored record {key} is missing afterwards' for key in sorted(stored_before.keys() - stored_after.keys())]
    problems += [f'stored record {key} appeared' for key in sorted(stored_after.keys() - stored_before.keys())]
    problems += [
        f'{key} {before[key]} -> {after[key]}'
        for key in _PRESERVED_COUNTS if before[key] != after[key]
    ]
    if before['corpus_atoms'] <= 0:
        problems.append('the baseline holds no corpus atoms')
    if before['corpus_atoms_sha256'] != after['corpus_atoms_sha256']:
        problems.append('corpus source atoms changed')
    if before['embedding_identity'] == after['embedding_identity']:
        problems += [
            f'{key} changed under the same embedding identity'
            for key in _DERIVED_DIGESTS if before[key] != after[key]
        ]
    if after.get('maintenance_active') is not False:
        problems.append('maintenance is still active')
    if not after.get('projection_matches'):
        problems.append('the memory projection does not match its records')
    if after.get('pending_projection') != 0 or after.get('pending_withdrawals') != 0:
        problems.append('projection work is still pending')
    if not candidate:
        # A rollback restores bytes; loading could hide a normalized change.
        problems += [
            f'stored record {key} changed its bytes'
            for key in sorted(stored_before.keys() & stored_after.keys())
            if stored_before[key] != stored_after[key]
        ]
        if before['stored_events'] != after['stored_events']:
            problems.append('stored events changed their bytes or order')
        problems += [
            f'{key} differs from the predecessor before the update'
            for key in (
                'embedding_identity', 'fingerprints', 'drift',
                'active_profile', 'profile_mode', *_RESTORED_IDENTITIES,
            )
            if before.get(key) != after.get(key)
        ]
        return problems
    if after.get('drift') != []:
        problems.append(f"drift remains: {after.get('drift')}")
    if after.get('valid_corpus_vectors') != after['corpus_chunks']:
        problems.append('some corpus vectors are missing or invalid')
    placements = after.get('classifier_placements')
    if not (
        isinstance(placements, list) and len(placements) == 1
        and {row.get('role') for row in placements} == {'bulk_classification'}
        and all(
            row.get('expected_provider') == row.get('actual_provider') and row.get('actual_provider')
            for row in placements
        )
    ):
        problems.append('classifier placements do not match the selected profile')
    return problems


def _unchanged_pipeline_problems(before, after):
    """Cleanup owes exact preservation and a still-valid serving candidate."""
    return (_pipeline_problems(before, after, candidate=False)
            + _pipeline_problems(after, after, candidate=True))


# Installed files compared between the rebuilt baseline and the operator's
# runtime: the package, its compiled core, and the launcher stub every
# console script routes through. Text is compared with line endings
# normalized, since a checkout's endings reach the built wheel; anything
# else, the compiled core included, byte for byte.
_COMPARED_PACKAGES = ('daecore', 'daecore_core')
_COMPARED_MODULES = ('_daecore_entry.py',)


def _is_text(data: bytes) -> bool:
    if b'\0' in data:
        return False
    try:
        data.decode('utf-8')
    except UnicodeDecodeError:
        return False
    return True


def _site_packages(runtime_root: Path) -> Path | None:
    sites = [runtime_root / 'Lib' / 'site-packages']
    sites.extend(sorted(runtime_root.glob('lib/python*/site-packages')))
    return next((site for site in sites if site.is_dir()), None)


def installed_package_digests(runtime_root: Path) -> dict[str, str]:
    """``{site-relative path: digest}`` for the package, compiled core, and launcher stub."""
    site = _site_packages(runtime_root)
    if site is None:
        return {}
    paths = [site / module for module in _COMPARED_MODULES]
    for package in _COMPARED_PACKAGES:
        paths.extend(sorted((site / package).rglob('*')))
    digests = {}
    for path in paths:
        if not path.is_file() or '__pycache__' in path.parts or path.suffix == '.pyc':
            continue
        data = path.read_bytes()
        if _is_text(data):
            data = data.replace(b'\r\n', b'\n')
        digests[path.relative_to(site).as_posix()] = hashlib.sha256(data).hexdigest()
    return digests


def record_baseline_matches_installed_runtime(drive, installed_runtime: Path) -> bool:
    """The rebuilt baseline must reproduce the operator's installed runtime.

    Read only: the installed runtime is compared file by file, never started.
    Its compiled core must be the same bytes, which is what ties the rebuilt
    wheel to the core the operator's runtime actually loads.
    """
    name = 'baseline_matches_installed_runtime'
    baseline = installed_package_digests(drive.box.venv_python.parent.parent)
    installed = installed_package_digests(Path(installed_runtime))
    only_baseline = sorted(baseline.keys() - installed.keys())
    only_installed = sorted(installed.keys() - baseline.keys())
    differing = sorted(key for key in baseline.keys() & installed.keys() if baseline[key] != installed[key])
    core = [key for key in baseline if key.startswith('daecore_core/')]
    matches = bool(
        baseline and core and not only_baseline and not only_installed and not differing
    )
    drive.record(
        name, status=STATUS_PASSED if matches else STATUS_FAILED,
        detail=(
            'the rebuilt baseline and the installed runtime hold the same files and compiled core'
            if matches else 'the rebuilt baseline differs from the installed runtime'
        ),
        data={
            'installed_runtime': Path(installed_runtime).name,
            'files': len(baseline),
            'compiled_core_files': len(core),
            'only_in_baseline': only_baseline[:50],
            'only_in_installed_runtime': only_installed[:50],
            'differing': differing[:50],
        },
    )
    return matches


def _interrupt_update(drive, source: Path, boundary: str, *, predecessor: Path):
    """Kill the candidate at one durable boundary: ``(outcome, evidence, proven)``.

    The readback runs in the predecessor's interpreter, which wrote the request.
    """
    crashed = drive.run('update', '--source', str(source), timeout=3600, crash_at=boundary, accept=(1,))
    probe = drive.probe_python(
        "import json; from daecore.daemon.update_transaction import _read_request, _state; "
        "from daecore.daemon.maintenance.status import read_maintenance_status; "
        "request,directory=_read_request(); state=_state(directory); "
        "observed=json.loads((directory/'child-exit.json').read_text()); "
        "print(json.dumps({'id':request['id'], 'child_exit':observed['returncode'], 'maintenance_active':read_maintenance_status().active, 'decided':state.get('decided',False), 'request_sha256':observed['request_sha256']}))",
        python=predecessor,
    )
    try:
        crash_state = json.loads(probe.stdout) if probe.ok else {}
    except ValueError:
        crash_state = {}
    proven = bool(
        crashed.returncode == 1
        and crash_state.get('child_exit') == 97
        and crash_state.get('maintenance_active') is (boundary != 'maintenance-reopened')
    )
    return crashed, crash_state, proven


def _update_journal(drive, journal_id: object, name: str) -> dict | None:
    """One record (``state`` or ``result``) an update transaction wrote for a request."""
    if not isinstance(journal_id, str) or not _LOWER_HEX_32.fullmatch(journal_id):
        return None
    path = drive.box.home / 'recovery' / 'updates' / journal_id / f'{name}.json'
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _runtime_python_with_payload(drive, manifest: Path) -> Path | None:
    """The managed runtime whose installed bytes are the manifest's payload."""
    expected = _manifest_payload_identity(manifest)
    for root in sorted((drive.box.home / 'runtime').glob('daecore-*')):
        python = root / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
        if python.is_file() and _installed_payload_identity(python) == expected:
            return python
    return None


# The locks an update and its peers take besides the daemon's own: each one
# acquired in the running interpreter's layout, ``None`` when another holds it.
# The supported predecessor and candidate use the same published lock paths.
_LOCK_IMPORTS = (
    'from daecore import paths\n'
    'from daecore.daemon.switching import update_lock_path\n'
    'from daecore.held_lock import acquire_held_lock\n'
    'from daecore.lifecycle_gate import (\n'
    '    LifecycleMode, acquire_host_config_lease, acquire_lifecycle_lease)\n'
    'from daecore.path_lock import serialized_path\n'
)
# The telemetry path lock is a context manager: a holder enters it and keeps it
# until released, and a contender that times out reports it held.
_SHARED_LOCKS = (
    'class PathLock:\n'
    '    def __init__(self, path):\n'
    '        self._scope = serialized_path(path, timeout_seconds=1.0)\n'
    '        self._scope.__enter__()\n'
    '    def release(self):\n'
    '        self._scope.__exit__(None, None, None)\n'
    'def path_lock(path):\n'
    '    try:\n'
    '        return PathLock(path)\n'
    '    except TimeoutError:\n'
    '        return None\n'
    'def take():\n'
    "    operation = 'verifier.lock-exclusion'\n"
    '    return {\n'
    "        'update': acquire_held_lock(update_lock_path()),\n"
    "        'lifecycle': acquire_lifecycle_lease(LifecycleMode.MAINTENANCE, operation=operation).lease,\n"
    "        'host_config': acquire_host_config_lease(operation=operation).lease,\n"
    "        'telemetry': path_lock(paths.home() / 'queries.jsonl'),\n"
    '    }\n'
)
# Runs in the predecessor's interpreter: holds them until told to stop.
_LOCK_HOLDER = (
    'import json, sys\n' + _LOCK_IMPORTS + _SHARED_LOCKS
    + 'held = take()\n'
    "print(json.dumps({name: lock is not None for name, lock in held.items()}), flush=True)\n"
    'sys.stdin.read()\n'
    'for lock in held.values():\n'
    '    if lock is not None:\n'
    '        lock.release()\n'
)


def _lock_exclusion_readback(drive, *, candidate: Path, predecessor: Path):
    """What the candidate's code sees while the predecessor owns the locks."""
    script = (
        'import json, subprocess, sys\n'
        'from daecore import paths\n'
        'from daecore._exclusive_lock import LockHeldError\n'
        'from daecore.daemon import runtime\n'
        'from daecore.daemon_lock import acquire_exclusive\n' + _LOCK_IMPORTS + _SHARED_LOCKS
        + 'state = runtime.health().state.value\n'
        'try:\n'
        "    with acquire_exclusive(paths.home() / 'daemon.lock'):\n"
        '        daemon_lock_taken = True\n'
        'except LockHeldError:\n'
        '    daemon_lock_taken = False\n'
        f'holder = subprocess.Popen([{str(predecessor)!r}, "-c", {_LOCK_HOLDER!r}],\n'
        '                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)\n'
        'held = json.loads(holder.stdout.readline())\n'
        'mine = take()\n'
        'for lock in mine.values():\n'
        '    if lock is not None:\n'
        '        lock.release()\n'
        'holder.stdin.close()\n'
        'holder.wait(timeout=60)\n'
        "print(json.dumps({'runtime_state': state, 'daemon_lock_taken': daemon_lock_taken,\n"
        "                  'predecessor_holds': held,\n"
        "                  'candidate_took': {name: lock is not None for name, lock in mine.items()}}))\n"
    )
    outcome = drive.probe_python(script, python=candidate, timeout=180)
    try:
        evidence = json.loads(outcome.stdout.strip().splitlines()[-1]) if outcome.ok else {}
    except (IndexError, ValueError):
        evidence = {}
    locks = ('update', 'lifecycle', 'host_config', 'telemetry')
    held, took = evidence.get('predecessor_holds') or {}, evidence.get('candidate_took') or {}
    excluded = bool(
        evidence.get('runtime_state') == 'up'
        and evidence.get('daemon_lock_taken') is False
        and all(held.get(name) is True for name in locks)
        and all(took.get(name) is False for name in locks)
    )
    return outcome, excluded, evidence


# How long the relay may wait for a daemon while the interrupted update recovers.
_RECOVERY_SPAWN_TIMEOUT_SEC = 1500


# Both probes run in the predecessor's interpreter and poll each second up to
# the recovery allowance. This one reads the journal's result first, then the
# update lock through the check that interpreter's relay refuses on.
_RECOVERY_ENDED = (
    'import json, time\n'
    'from pathlib import Path\n'
    'from daecore import paths\n'
    'from daecore.relay import update_in_progress\n'
    'deadline = time.monotonic() + {seconds}\n'
    'while True:\n'
    '    seen = Path({journal!r}, "result.json").is_file()\n'
    '    busy = update_in_progress(paths.home())\n'
    '    if not busy or time.monotonic() >= deadline:\n'
    '        break\n'
    '    time.sleep(1.0)\n'
    "print(json.dumps({{'reached': seen, 'ended': seen and not busy}}))\n"
)
# This one waits until no process runs from the sandbox, names a path in it, or
# still carries the sandbox runtime in __PYVENV_LAUNCHER__ (CPython clears it at
# start, its helpers keep it), leaving out itself and the launcher that started it.
# Two scans a second apart must find nothing, each having inspected every PID
# still present at its end. An uninspected newcomer invalidates the scan;
# unrelated processes exiting during it do not prevent sandbox quiescence.
_SANDBOX_QUIET = (
    'import json, os, time\n'
    'import psutil\n'
    'root = os.path.normcase({root!r})\n'
    'mine = {{os.getpid(), os.getppid()}}\n'
    'def inside(text):\n'
    '    text = os.path.normcase(text or "")\n'
    '    return text == root or text.startswith(root + os.sep)\n'
    'fields = ["pid", "name", "exe", "cmdline", "environ"]\n'
    'def running():\n'
    '    inspected = set()\n'
    '    found = set()\n'
    '    def visit(info):\n'
    '        inspected.add(info["pid"])\n'
    '        launcher = (info["environ"] or {{}}).get("__PYVENV_LAUNCHER__")\n'
    '        if info["pid"] not in mine and any(map(inside, [info["exe"], launcher, *(info["cmdline"] or [])])):\n'
    '            found.add(info["name"] or "?")\n'
    '    for process in psutil.process_iter(fields):\n'
    '        visit(process.info)\n'
    # Processes started elsewhere during the pass are inspected individually,
    # so ordinary activity on a busy machine cannot leave every pass incomplete.
    '    for _ in range(5):\n'
    '        missed = set(psutil.pids()) - inspected\n'
    '        if not missed:\n'
    '            return sorted(found), True\n'
    '        for pid in missed:\n'
    '            try:\n'
    '                visit(psutil.Process(pid).as_dict(fields))\n'
    '            except psutil.NoSuchProcess:\n'
    '                inspected.add(pid)\n'
    '    return sorted(found), False\n'
    'deadline = time.monotonic() + {seconds}\n'
    'quiet_scans = 0\n'
    'while True:\n'
    '    found, steady = running()\n'
    '    quiet_scans = quiet_scans + 1 if steady and not found else 0\n'
    '    if quiet_scans >= 2 or time.monotonic() >= deadline:\n'
    '        break\n'
    '    time.sleep(1.0)\n'
    "print(json.dumps({{'quiet': quiet_scans >= 2, 'processes': found}}))\n"
)


def _predecessor_probe(drive, predecessor: Path, script: str) -> dict:
    outcome = drive.probe_python(script, python=predecessor, timeout=_RECOVERY_SPAWN_TIMEOUT_SEC + 60)
    try:
        observed = json.loads(outcome.stdout) if outcome.ok else {}
    except ValueError:
        observed = {}
    return observed if isinstance(observed, dict) else {}


def _await_quiet(drive, predecessor: Path, *, seconds: int = _RECOVERY_SPAWN_TIMEOUT_SEC) -> dict:
    """Wait until every process in the sandbox has exited: ``{'quiet', 'processes'}``.

    A relay answers the host within its handshake allowance and leaves the
    server it started running, so a host request can return before that
    server has recovered, or even taken the update lock. Once nothing runs
    from the sandbox, no recovery is left to change the journal. Quiet must
    hold across two scans that each inspected every process still present at
    the end, so an unseen child invalidates a scan even if its parent exited. Work
    dispatched outside the sandbox, and a base-interpreter spawn whose
    arguments never name the sandbox once its helpers have exited, are beyond
    this sight. ``processes`` names what was still running when the allowance
    ran out.
    """
    observed = _predecessor_probe(
        drive, predecessor, _SANDBOX_QUIET.format(root=str(drive.box.root), seconds=seconds),
    )
    processes = observed.get('processes')
    return {
        'quiet': observed.get('quiet') is True,
        'processes': processes if isinstance(processes, list) else None,
    }


def _await_recovery(drive, predecessor: Path, journal_id: object) -> dict[str, bool]:
    """Wait until a recovery has journaled its result and then ended: ``{'reached', 'ended'}``.

    ``ended`` holds only when the result was read before the update lock was
    seen free, so the recovery holding the lock when it wrote it has released
    it; its candidate child runs in that holder's custody unless the holder
    died. With no result and no live updater the wait stops at once, leaving
    any remedy to the drill. A server that has not yet taken the lock is
    missed then, and the remedy contends with it and fails the drill: a
    spurious failure, never a false pass.
    """
    if not isinstance(journal_id, str) or not _LOWER_HEX_32.fullmatch(journal_id):
        return {'reached': False, 'ended': False}
    observed = _predecessor_probe(drive, predecessor, _RECOVERY_ENDED.format(
        journal=str(drive.box.home / 'recovery' / 'updates' / journal_id), seconds=_RECOVERY_SPAWN_TIMEOUT_SEC,
    ))
    return {'reached': observed.get('reached') is True, 'ended': observed.get('ended') is True}


def _host_request(drive, host: tuple[tuple[str, ...], dict[str, str]]):
    """One MCP request through the command the host is configured with."""
    server, server_env = host
    return drive.probe_mcp(
        first_call='health', timeout=_RECOVERY_SPAWN_TIMEOUT_SEC,
        spawn_timeout=_RECOVERY_SPAWN_TIMEOUT_SEC, server=server, server_env=server_env,
    )


def _relay_named_restart_remedy(outcome: runner.Outcome) -> bool:
    """Whether the relay, unable to start a server, printed ``daecore restart`` as the remedy."""
    return 'daecore restart' in outcome.stderr


def _host_request_evidence(outcome: runner.Outcome, payload: dict | None) -> dict:
    """One host request's content-free evidence; of stderr, only whether it named the remedy."""
    return {
        **outcome.receipt_evidence(operation='mcp_probe'),
        **(payload or {}),
        'relay_named_restart_remedy': _relay_named_restart_remedy(outcome),
    }


def _exercise_forced_rollbacks(
    drive, *, source: Path, baseline_manifest: Path, candidate_manifest: Path,
    predecessor: Path, before_state: dict,
) -> dict | None:
    """Force a rollback at every switch boundary; the predecessor must serve unchanged.

    The candidate dies undecided at the boundary, then the operator's
    configuration changes, so the candidate's own check can no longer
    certify the update. Recovery follows the host's path: an MCP request
    runs the command the host is configured with, the stable relay, which
    starts the selected runtime's server. When that server cannot recover
    the update and the relay gives up naming ``daecore restart``, the drill
    runs that remedy; the receipt records which path decided and which
    recovered. A relay may answer the host before the server it started
    has finished, or even begun, recovering, so with the configuration
    changed the drill waits until every process in the sandbox has exited,
    and after the restore until the journal holds the result and the
    update lock is free after it. With the configuration changed, recovery must decide
    rollback, yet can neither certify the candidate nor reopen the
    predecessor, whose identity was frozen with the old configuration:
    no result may be written, no request served, and a restart, when one
    runs, must refuse. Once the exact configuration bytes are back, recovery must
    restore the predecessor, verified by the candidate's code, with a
    result bound to this request and naming the configuration change:
    ``runtime/current`` must name the predecessor's managed runtime again,
    and a host request must be served by that runtime. Recovery resumes
    the update to its end before the check fails, so the boundary moves
    where the crash happens, not where the rollback starts. Each drill
    compares the predecessor's state, read by its frozen probe, with the
    state before the first drill. Returns the predecessor's state after a
    final memory read, or ``None`` when a drill failed.
    """
    expected_payload = _manifest_payload_identity(baseline_manifest)
    config = drive.box.home / 'daecore.toml'
    for index, boundary in enumerate(ROLLBACK_BOUNDARIES):
        name = f'candidate_rollback_restores_predecessor:{boundary}'
        crashed, crash_state, proven = _interrupt_update(drive, source, boundary, predecessor=predecessor)
        # Before the decision the transaction is still undecided.
        if not (proven and crash_state.get('decided') is False):
            drive.retain_for_diagnosis(crashed)
            drive.record(
                name, status=STATUS_FAILED,
                detail='the candidate did not die undecided at the selected boundary',
                data={**crashed.receipt_evidence(), **crash_state},
            )
            return None
        host = _host_mcp_command(drive)
        if host is None:
            drive.record(
                name, status=STATUS_FAILED,
                detail="the host's configured MCP command could not be read",
                data={**crashed.receipt_evidence(), **crash_state},
            )
            return None
        journal_id = crash_state.get('id')
        original = config.read_bytes()
        config.write_bytes(original + f'\n# changed after the update was interrupted at {boundary}\n'.encode())
        try:
            changed_outcome, changed_payload = _host_request(drive, host)
            served_while_changed = _mcp_probe_passed(changed_outcome, changed_payload)
            # The change stands until whatever the request started has exited;
            # a request already served has failed the drill without waiting.
            changed_quiet = (
                {'quiet': False, 'processes': None} if served_while_changed
                else _await_quiet(drive, predecessor)
            )
            changed_restart = None
            # Where the relay could not recover, follow the remedy it printed;
            # a relay that failed some other way gets no restart to hide it.
            if (
                changed_quiet['quiet']
                and (_update_journal(drive, journal_id, 'state') or {}).get('decision') != 'rollback'
                and _update_journal(drive, journal_id, 'result') is None
                and _relay_named_restart_remedy(changed_outcome)
            ):
                changed_restart = drive.run('restart', timeout=_RECOVERY_SPAWN_TIMEOUT_SEC, accept=(1,))
                changed_quiet = _await_quiet(drive, predecessor)
            decision = (_update_journal(drive, journal_id, 'state') or {}).get('decision')
            while_changed = _update_journal(drive, journal_id, 'result')
        finally:
            config.write_bytes(original)
        decided_rollback = decision == 'rollback'
        # Recovery can finish neither direction while the change stands.
        held_closed = bool(
            decided_rollback and changed_quiet['quiet'] and while_changed is None
            and not served_while_changed
            and (changed_restart is None or changed_restart.returncode == 1)
        )
        restore_outcome, restore_payload = _host_request(drive, host)
        restore_wait = _await_recovery(drive, predecessor, journal_id)
        restore_restart = None
        if not restore_wait['reached'] and _relay_named_restart_remedy(restore_outcome):
            restore_restart = drive.run('restart', timeout=_RECOVERY_SPAWN_TIMEOUT_SEC)
        if not restore_wait['ended']:
            # A remedy's recovery, or a server that took the lock after the
            # first look, ends before the predecessor is asked to serve.
            _await_recovery(drive, predecessor, journal_id)
        served_outcome, served_payload = _host_request(drive, host)
        served = _mcp_probe_passed(served_outcome, served_payload)
        # The restore is judged by a look taken after the last request, which
        # may itself have started the server that recovers.
        recovery_ended = _await_recovery(drive, predecessor, journal_id)['ended']
        result = _update_journal(drive, journal_id, 'result') or {}
        detail = result.get('detail')
        # The result must answer this request, for the injected cause: the
        # candidate's own check failing on the changed configuration.
        recovery = {
            'status': result.get('status'),
            'daemon_restarted': result.get('daemon_restarted'),
            'bound_to_request': bool(
                result.get('id') == crash_state.get('id')
                and result.get('request_sha256') == crash_state.get('request_sha256')
            ),
            'names_configuration_change': isinstance(detail, str)
            and 'configuration changed during update; candidate cannot be certified' in detail,
            'detail_sha256': hashlib.sha256(detail.encode()).hexdigest() if isinstance(detail, str) else None,
        }
        restored = bool(
            held_closed and recovery_ended and recovery['status'] == 'failed-restored'
            and recovery['bound_to_request'] and recovery['names_configuration_change']
            and (restore_restart is None or restore_restart.ok)
        )
        # The rollback must re-select the predecessor's own runtime; a
        # deleted pointer would leave the pipx seed serving the same payload.
        selected = drive.active_runtime_python()
        payload = _installed_payload_identity(selected) if selected is not None else None
        state_probe, state = _update_pipeline_readback(
            drive, python=predecessor, verify_vectors=False,
        )
        problems = _pipeline_problems(before_state, state, candidate=False)
        fingerprint_outcome, fingerprint = _runtime_fingerprint_readback(drive, predecessor)
        identity = sandbox.wait_for_owned_daemon(drive.box)
        daemon_is_predecessor = bool(
            fingerprint and identity and identity.get('runtime_fingerprint') == fingerprint
        )
        relay_current, relay_evidence = _stable_relay_readback(drive, predecessor)
        passed = bool(
            served and restored and selected == predecessor and expected_payload is not None
            and payload == expected_payload and not problems
            and daemon_is_predecessor and relay_current
        )
        recovery_steps = [
            outcome for outcome in (
                changed_outcome, changed_restart, restore_outcome, restore_restart, served_outcome,
            ) if outcome is not None
        ]
        if not passed:
            for outcome in (*recovery_steps, state_probe, fingerprint_outcome):
                drive.retain_for_diagnosis(outcome)
        drive.record(
            name, status=STATUS_PASSED if passed else STATUS_FAILED,
            detail=(
                'the candidate restored and verified the predecessor, which serves unchanged state'
                if passed else 'the predecessor was not restored with unchanged state and service'
            ),
            data={
                'boundary': boundary,
                'interrupted': {**crashed.receipt_evidence(), **crash_state},
                'decision_with_changed_configuration': {
                    'host_request': _host_request_evidence(changed_outcome, changed_payload),
                    'restart': changed_restart.receipt_evidence() if changed_restart else None,
                    'decided_through': (
                        ('restart' if changed_restart else 'host_relay') if decided_rollback else None
                    ),
                    'decision': decision,
                    'update_status': (while_changed or {}).get('status'),
                    'sandbox_quiet': changed_quiet['quiet'],
                    'still_running': changed_quiet['processes'],
                    'held_closed': held_closed,
                },
                'recovery_with_exact_configuration': {
                    'host_request': _host_request_evidence(restore_outcome, restore_payload),
                    'restart': restore_restart.receipt_evidence() if restore_restart else None,
                    'recovery_ended': recovery_ended,
                    'recovered_through': (
                        ('restart' if restore_restart else 'host_relay') if restored else None
                    ),
                },
                'host_request_after_recovery': _host_request_evidence(served_outcome, served_payload),
                # Product error text can quote stored values: only its digest.
                'update_result': recovery,
                'predecessor_runtime': predecessor.parent.parent.name,
                'selected_runtime': selected.parent.parent.name if selected is not None else None,
                'expected_payload_sha256': expected_payload,
                'active_payload_sha256': payload,
                'state': _pipeline_evidence(state),
                'problems': problems,
                'daemon_identity': identity,
                'predecessor_runtime_fingerprint': fingerprint,
                'relay': relay_evidence,
            },
            duration_ms=crashed.duration_ms + sum(outcome.duration_ms for outcome in recovery_steps),
        )
        if not passed:
            return None
        if index == 0:
            candidate = _runtime_python_with_payload(drive, candidate_manifest)
            outcome, excluded, evidence = (
                _lock_exclusion_readback(drive, candidate=candidate, predecessor=predecessor)
                if candidate is not None else (None, False, {'candidate_runtime': None})
            )
            if not excluded and outcome is not None:
                drive.retain_for_diagnosis(outcome)
            drive.record(
                'predecessor_candidate_lock_exclusion',
                status=STATUS_PASSED if excluded else STATUS_FAILED,
                detail=(
                    'the candidate cannot take the daemon or update lock the predecessor holds'
                    if excluded else 'the candidate and predecessor do not exclude each other'
                ),
                data=evidence,
            )
            if not excluded:
                return None
    memory, memory_ok, memory_evidence = memory_search_readback(drive, token='promotaris')
    state_probe, state = _update_pipeline_readback(
        drive, python=predecessor, verify_vectors=False,
    )
    served = bool(memory_ok and state is not None)
    if not served:
        drive.retain_for_diagnosis(memory)
        drive.retain_for_diagnosis(state_probe)
    drive.record(
        'predecessor_memory_after_rollbacks',
        status=STATUS_PASSED if served else STATUS_FAILED,
        detail=(
            'the restored predecessor returned the baseline memory through search'
            if served else 'the restored predecessor did not return and report its memory'
        ),
        data={**memory_evidence, 'state': _pipeline_evidence(state)},
        duration_ms=memory_evidence['waited_ms'],
    )
    return state if served else None


def exercise_update(
    drive: runner.Runner,
    *,
    candidate_manifest: Path,
    baseline_manifest: Path,
    candidate_version: str,
    candidate_source: Path,
    crash_at: str | None = None,
    accelerator: str = 'cpu',
    candidate_dependency_wheels: list[Path] | None = None,
) -> bool:
    """Promote one explicit supported baseline and prove state continuity."""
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
    predecessor = _seed_update_baseline(
        drive, token="promotaris", baseline_manifest=baseline_manifest,
        accelerator=accelerator,
    )
    if predecessor is None:
        drive.receipt.open_claim(
            name="candidate_source_update",
            status=STATUS_NOT_RUN,
            reason="the explicit baseline did not establish readable state",
        )
        return False

    before_probe, before_state = _update_pipeline_readback(
        drive, python=predecessor, verify_vectors=False,
    )
    baseline_complete = bool(
        before_state
        and before_state['memory_records'] > 0
        and before_state['corpus_chunks'] > 0
        and before_state['corpus_atoms'] > 0
        and before_state['projection_matches']
        and before_state['pending_projection'] == 0
        and before_state.get('profile_mode') == accelerator
    )
    drive.record(
        'baseline_pipeline_snapshot', status=STATUS_PASSED if baseline_complete else STATUS_FAILED,
        detail=(
            'baseline content, projection, and requested profile were verified before update'
            if baseline_complete
            else 'baseline content, projection, or requested profile did not match'
        ),
        data={**before_probe.receipt_evidence(), **_pipeline_evidence(before_state)},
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

    # The forward update is judged against the predecessor as the drills
    # leave it: their closing memory read may add delivery history.
    before_state = _exercise_forced_rollbacks(
        drive, source=source, baseline_manifest=baseline_manifest,
        candidate_manifest=candidate_manifest, predecessor=predecessor, before_state=before_state,
    )
    if before_state is None:
        return False

    try:
        with storage_rehearsal.predecessor_process(drive, predecessor) as held:
            if not _exercise_forward_update(
                drive, source=source, predecessor=predecessor,
                candidate_manifest=candidate_manifest, candidate_version=candidate_version,
                before_state=before_state, crash_at=crash_at, accelerator=accelerator,
            ):
                return False
            return storage_rehearsal.exercise(
                drive, held, read_state=_update_pipeline_readback,
                state_problems=_unchanged_pipeline_problems, state_evidence=_pipeline_evidence,
                read_memory=memory_search_readback,
            )
    except (storage_rehearsal.RehearsalError, OSError, ValueError) as exc:
        storage_rehearsal.record_failure(drive, exc)
        return False


def _exercise_forward_update(
    drive, *, source, predecessor, candidate_manifest, candidate_version,
    before_state, crash_at, accelerator,
) -> bool:
    """The forward proof runs while a predecessor process still owns its pin."""
    if crash_at is not None:
        crashed, crash_state, proven_crash = _interrupt_update(
            drive, source, crash_at, predecessor=predecessor,
        )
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
    convergence_problems = _pipeline_problems(before_state, after_state, candidate=True)
    if after_state is not None and after_state.get('profile_mode') != accelerator:
        convergence_problems.append(f"profile mode is {after_state.get('profile_mode')}, not {accelerator}")
    pipelines_match = not convergence_problems
    drive.record(
        'candidate_pipeline_convergence', status=STATUS_PASSED if pipelines_match else STATUS_FAILED,
        detail=('the candidate preserved every canonical record and event and verified classifier placement, projection, and vector identity'
                if pipelines_match else 'candidate content, provider, or projection readback did not match'),
        data={
            **after_probe.receipt_evidence(), **_pipeline_evidence(after_state),
            'problems': convergence_problems,
        },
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
    # The host's first request runs the relay copy the update republished.
    host = _host_mcp_command(drive)
    if host is None:
        drive.record(
            "candidate_daemon_continuity", status=STATUS_FAILED,
            detail="the host's configured MCP command could not be read",
        )
        return False
    mcp_outcome, mcp_payload = drive.probe_mcp(
        first_call='recall', query='promotaris marker', server=host[0], server_env=host[1],
    )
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

    _await_planned_retries(drive)
    doctor, doctor_completed, doctor_evidence = _doctor_campaign_readback(
        drive, require_no_failures=True,
    )
    if not doctor_completed:
        drive.retain_for_diagnosis(doctor)
    drive.record(
        "candidate_doctor_campaign",
        status=STATUS_PASSED if doctor_completed else STATUS_FAILED,
        detail=(
            "the candidate sealed complete Doctor evidence without a failed check"
            if doctor_completed
            else "the candidate did not seal complete Doctor evidence without failures"
        ),
        data=doctor_evidence,
        duration_ms=doctor.duration_ms,
    )

    return bool(memory_ok and doctor_completed)


__all__ = [
    "exercise_full_removal",
    "exercise_quick",
    "exercise_removal",
    "exercise_update",
    "installed_package_digests",
    "published_index_chunks",
    "record_baseline_matches_installed_runtime",
    "record_memory_readback",
    "record_relevance_mapping",
    "restore_checkpoint",
    "setup_installed",
]
