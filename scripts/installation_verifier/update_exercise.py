"""Promote a supported baseline to the candidate and prove state continuity."""
from __future__ import annotations

from pathlib import Path

from installation_verifier import (
    daemon_readiness,
    doctor_readback,
    equivalence,
    host_wiring,
    memory_readback,
    payload_identity,
    runner,
    sandbox,
    storage_rehearsal,
    update_drills,
    update_pipeline,
)
from installation_verifier.receipt import (
    STATUS_FAILED,
    STATUS_NOT_RUN,
    STATUS_PASSED,
)


def _baseline_key_and_host(drive: runner.Runner, accelerator: str) -> bool:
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
        return False
    profiled = host_wiring.setup_installed(drive, '--accelerator', accelerator)
    drive.step('baseline_execution_profile', profiled,
               proof=f'the predecessor prepared and verified its {accelerator} runtime')
    if not profiled.ok:
        return False
    installed = host_wiring.setup_installed(
        drive, '--yes', '--host', 'codex', '--skip', 'refresh', '--skip', 'doctor',
        timeout=2400,
        accept=(0, 4),
    )
    host_ready = host_wiring.record_host_setup(
        drive,
        name="baseline_host_setup",
        installed=installed,
        proof=(
            "baseline setup converged models and the isolated Codex host"
        ),
    )
    return host_ready


def _select_managed_baseline(drive: runner.Runner, baseline_manifest: Path, accelerator: str) -> Path | None:
    # An installed runtime is a managed one that ``runtime/current`` selects,
    # and an update's rollback restores that selection. A locally installed
    # wheel is only the pipx seed, and it cannot rebuild a provider overlay
    # without source, so the predecessor updates itself from the same
    # release's sealed archive before its workspace is added.
    expected_payload = payload_identity.manifest_payload_identity(baseline_manifest)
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
    managed_payload = payload_identity.installed_payload_identity(managed)
    # The seed's files, compiled core included, were compared with the
    # installed runtime; the managed copy must hold the same ones.
    managed_files = payload_identity.installed_package_digests(managed.parent.parent) if managed is not None else {}
    same_files = bool(managed_files) and managed_files == payload_identity.installed_package_digests(
        drive.box.venv_python.parent.parent,
    )
    selected = bool(
        managed is not None and expected_payload is not None and managed_payload == expected_payload
        and same_files
    )
    if not selected:
        drive.retain_for_diagnosis(activated)
    runner.check(
        drive, 'baseline_managed_runtime', selected,
        passed='the predecessor updated itself into a managed runtime holding its exact payload',
        failed='the predecessor did not select a managed runtime holding its exact payload',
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
    return managed if selected else None


def _absorb_baseline_workspace(drive: runner.Runner) -> bool | None:
    """Whether intake asked for a repair refresh, or ``None`` when intake was refused."""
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
    return repair_required if intake_accepted else None


def _publish_baseline_index(drive: runner.Runner, token: str, *, repair_required: bool) -> bool:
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
    stats = drive.run('status', '--json', timeout=120)
    chunk_count = memory_readback.published_index_chunks(stats)
    index_ready = chunk_count is not None and (
        repaired is None or repaired.ok
    )
    if not index_ready:
        drive.retain_for_diagnosis(stats)
    runner.check(
        drive, "baseline_index_ready", index_ready,
        passed=f"the predecessor serves {chunk_count} indexed chunks",
        failed="the predecessor repair refresh failed"
            if repaired is not None and not repaired.ok
            else "the predecessor did not publish a readable served index",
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
    return index_ready


def _baseline_memory_reads_back(drive: runner.Runner, token: str) -> bool:
    # A partial absorb can leave daemon demand-start behind an offline-
    # maintenance barrier. The direct remember write above does not need the
    # daemon; this daemon-backed read waits until refresh converges the barrier.
    memory, memory_ok, memory_evidence = memory_readback.memory_search_readback(
        drive, token=token,
    )
    if not memory_ok:
        drive.retain_for_diagnosis(memory)
    runner.check(
        drive, "baseline_memory_readback", memory_ok,
        passed="the baseline returned the exact synthetic memory through search",
        failed="the synthetic memory was not readable from the baseline",
        data=memory_evidence,
        duration_ms=memory_evidence["waited_ms"],
    )
    return memory_ok


def _baseline_daemon_ready(drive: runner.Runner, managed: Path) -> bool:
    # The update profile's isolated authority sets keep_running=true. Start and
    # read back that predecessor immediately before promotion so candidate
    # staging, daemon replacement, and relay continuity are exercised instead
    # of bypassed with --no-restart. The daemon must run from the managed
    # runtime, as the operator's does.
    settled = daemon_readiness.wait_for_startup_maintenance(drive)
    restarted = drive.run('restart', timeout=900)
    port_bound = daemon_readiness.port_settles(drive.box.port, expected=True)
    status, ready, readiness = daemon_readiness.wait_for_daemon_readiness(
        drive,
        require_resident=True,
    )
    _fingerprint_outcome, fingerprint = payload_identity.runtime_fingerprint_readback(drive, managed)
    identity = sandbox.wait_for_owned_daemon(drive.box)
    daemon_is_managed = bool(
        fingerprint and identity and identity.get('runtime_fingerprint') == fingerprint
    )
    daemon_running = restarted.ok and ready and port_bound and daemon_is_managed
    runner.check(
        drive, 'baseline_daemon_running_for_update', daemon_running,
        passed='the isolated predecessor is resident and ready for an ordinary live update',
        failed='the isolated predecessor was not resident and ready before update',
        data={
            'settled_before_restart': settled,
            'restart': restarted.receipt_evidence(),
            'status': readiness,
            'port_bound': port_bound,
            'daemon_identity': identity,
            'managed_runtime_fingerprint': fingerprint,
        },
    )
    return daemon_running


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
    if not _baseline_key_and_host(drive, accelerator):
        return None
    managed = _select_managed_baseline(drive, baseline_manifest, accelerator)
    if managed is None:
        return None
    repair_required = _absorb_baseline_workspace(drive)
    if repair_required is None:
        return None
    if not (_publish_baseline_index(drive, token, repair_required=repair_required)
            and _baseline_memory_reads_back(drive, token)):
        return None
    return managed if _baseline_daemon_ready(drive, managed) else None


def _baseline_supports_update(drive: runner.Runner) -> bool:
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
    return runner.check(
        drive, "baseline_update_capability", supported,
        passed="the explicit baseline supports the candidate-owned update protocol",
        failed="the explicit baseline lacks the required update handoff protocol",
        data={
            'source_update': capability.receipt_evidence(),
            'admission_handoff': (
                handoff.receipt_evidence() if handoff is not None else None
            ),
        },
        duration_ms=capability.duration_ms
            + (handoff.duration_ms if handoff is not None else 0.0),
    )


def _complete_baseline_state(drive: runner.Runner, predecessor: Path, accelerator: str) -> dict | None:
    before_probe, before_state = update_pipeline.update_pipeline_readback(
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
    runner.check(
        drive, 'baseline_pipeline_snapshot', baseline_complete,
        passed='baseline content, projection, and requested profile were verified before update',
        failed='baseline content, projection, or requested profile did not match',
        data={**before_probe.receipt_evidence(), **update_pipeline.pipeline_evidence(before_state)},
    )
    return before_state if baseline_complete else None


def _freeze_candidate_source(drive: runner.Runner, candidate_manifest: Path, candidate_source: Path) -> Path | None:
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
        return None
    drive.record(
        'candidate_source_frozen', status=STATUS_PASSED,
        detail='normal update and repeat use one immutable source-archive extraction',
        data={'payload_sha256': payload_identity.manifest_payload_identity(candidate_manifest)},
    )
    return source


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
    if not _baseline_supports_update(drive):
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

    before_state = _complete_baseline_state(drive, predecessor, accelerator)
    if before_state is None:
        return False

    if candidate_dependency_wheels is not None:
        drive.bind_dependency_wheels(candidate_dependency_wheels)

    source = _freeze_candidate_source(drive, candidate_manifest, candidate_source)
    if source is None:
        return False

    # The forward update is judged against the predecessor as the drills
    # leave it: their closing memory read may add delivery history.
    before_state = update_drills.exercise_forced_rollbacks(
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
                drive, held, read_state=update_pipeline.update_pipeline_readback,
                state_problems=update_pipeline.unchanged_pipeline_problems, state_evidence=update_pipeline.pipeline_evidence,
                read_memory=memory_readback.memory_search_readback,
            )
    except (storage_rehearsal.RehearsalError, OSError, ValueError) as exc:
        storage_rehearsal.record_failure(drive, exc)
        return False


def _interrupt_candidate_update(drive, source, crash_at: str, predecessor) -> bool:
    crashed, crash_state, proven_crash = update_drills.interrupt_update(
        drive, source, crash_at, predecessor=predecessor,
    )
    drive.record(
        'candidate_update_interrupted', status=STATUS_PASSED if proven_crash else STATUS_FAILED,
        detail='the exact candidate process died at the selected durable boundary',
        data={'boundary': crash_at, **crashed.receipt_evidence(), **crash_state},
    )
    return proven_crash


def _promote_candidate(drive, source, candidate_manifest) -> Path | None:
    """The active runtime once it resolves to the exact candidate, else ``None``."""
    promoted = drive.run("update", "--source", str(source), timeout=3600)
    drive.step(
        "candidate_source_update",
        promoted,
        proof="the baseline promoted the exact candidate source through normal update",
    )
    if not promoted.ok:
        return None

    active_python = drive.active_runtime_python()
    expected_payload = payload_identity.manifest_payload_identity(candidate_manifest)
    active_payload = payload_identity.installed_payload_identity(active_python)
    payload_matches = bool(
        expected_payload is not None and active_payload == expected_payload
    )
    runner.check(
        drive, "candidate_runtime_resolved", active_python is not None and payload_matches,
        passed="the managed runtime pointer resolves to the exact candidate payload",
        failed="the promoted runtime does not resolve to the exact candidate payload",
        data={
            "expected_payload_sha256": expected_payload,
            "active_payload_sha256": active_payload,
        },
    )
    return active_python if active_python is not None and payload_matches else None


def _candidate_pipelines_match(drive, active_python: Path, before_state: dict, accelerator: str) -> bool:
    after_probe, after_state = update_pipeline.update_pipeline_readback(drive, python=active_python, probe_models=True)
    convergence_problems = update_pipeline.pipeline_problems(before_state, after_state, candidate=True)
    if after_state is not None and after_state.get('profile_mode') != accelerator:
        convergence_problems.append(f"profile mode is {after_state.get('profile_mode')}, not {accelerator}")
    pipelines_match = not convergence_problems
    runner.check(
        drive, 'candidate_pipeline_convergence', pipelines_match,
        passed='the candidate preserved every canonical record and event and verified classifier placement, projection, and vector identity',
        failed='candidate content, provider, or projection readback did not match',
        data={
            **after_probe.receipt_evidence(), **update_pipeline.pipeline_evidence(after_state),
            'problems': convergence_problems,
        },
    )
    return pipelines_match


def _candidate_daemon_continues(drive, active_python: Path) -> bool:
    candidate_port_bound = daemon_readiness.port_settles(drive.box.port, expected=True)
    fingerprint_outcome, expected_fingerprint = payload_identity.runtime_fingerprint_readback(
        drive,
        active_python,
    )
    status_before, ready_before, readiness_before = (
        daemon_readiness.wait_for_daemon_readiness(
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
    host = host_wiring.host_mcp_command(drive)
    if host is None:
        drive.record(
            "candidate_daemon_continuity", status=STATUS_FAILED,
            detail="the host's configured MCP command could not be read",
        )
        return False
    mcp_outcome, mcp_payload = drive.probe_mcp(
        first_call='recall', query='promotaris marker', server=host[0], server_env=host[1],
    )
    mcp_ready = daemon_readiness.mcp_probe_passed(mcp_outcome, mcp_payload)
    if not mcp_ready:
        drive.retain_for_diagnosis(mcp_outcome)
    status_after, ready_after, readiness_after = daemon_readiness.wait_for_daemon_readiness(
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
    runner.check(
        drive, "candidate_daemon_continuity", candidate_continuity,
        passed="the first post-update MCP call reached a ready candidate daemon",
        failed="the post-update MCP path did not reach a ready candidate daemon",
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
        duration_ms=mcp_outcome.duration_ms
            + status_before.duration_ms
            + status_after.duration_ms
            + fingerprint_outcome.duration_ms,
    )
    return candidate_continuity


def _identical_update_is_a_noop(drive, source) -> bool:
    before = drive.active_runtime_python()
    before_payload = payload_identity.installed_payload_identity(before)
    repeated = drive.run("update", "--source", str(source), timeout=1800)
    after = drive.active_runtime_python()
    after_payload = payload_identity.installed_payload_identity(after)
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
    runner.check(
        drive, "candidate_update_noop", no_op,
        passed="the identical candidate update was a truthful no-op",
        failed="the identical candidate update changed state or did not report a no-op",
        data={
            **repeated.receipt_evidence(),
            "runtime_payload_before": before_payload,
            "runtime_payload_after": after_payload,
        },
        duration_ms=repeated.duration_ms,
    )
    return no_op


def _candidate_memory_and_doctor(drive) -> bool:
    memory, memory_ok, memory_evidence = memory_readback.memory_search_readback(
        drive, token="promotaris",
    )
    if not memory_ok:
        drive.retain_for_diagnosis(memory)
    runner.check(
        drive, "post_update_memory_readback", memory_ok,
        passed="the candidate returned the baseline memory through search",
        failed="candidate promotion lost the baseline memory",
        data=memory_evidence,
        duration_ms=memory_evidence["waited_ms"],
    )

    doctor_readback.await_planned_retries(drive)
    doctor, doctor_completed, doctor_evidence = doctor_readback.doctor_campaign_readback(
        drive, require_no_failures=True,
    )
    if not doctor_completed:
        drive.retain_for_diagnosis(doctor)
    runner.check(
        drive, "candidate_doctor_campaign", doctor_completed,
        passed="the candidate sealed complete Doctor evidence without a failed check",
        failed="the candidate did not seal complete Doctor evidence without failures",
        data=doctor_evidence,
        duration_ms=doctor.duration_ms,
    )

    return bool(memory_ok and doctor_completed)


def _exercise_forward_update(
    drive, *, source, predecessor, candidate_manifest, candidate_version,
    before_state, crash_at, accelerator,
) -> bool:
    """The forward proof runs while a predecessor process still owns its pin."""
    if crash_at is not None and not _interrupt_candidate_update(drive, source, crash_at, predecessor):
        return False
    active_python = _promote_candidate(drive, source, candidate_manifest)
    if active_python is None:
        return False
    if not _candidate_pipelines_match(drive, active_python, before_state, accelerator):
        return False
    relay_current, relay_evidence = daemon_readiness.stable_relay_readback(drive, active_python)
    runner.check(
        drive, "candidate_relay_stable_path", relay_current,
        passed="the stable relay outside the runtime directory is the promoted runtime's copy",
        failed="the stable relay is missing, stale, or lives inside a collectable runtime",
        data=relay_evidence,
    )
    if not relay_current:
        return False

    if not _candidate_daemon_continues(drive, active_python):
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

    if not _identical_update_is_a_noop(drive, source):
        return False
    return _candidate_memory_and_doctor(drive)
