"""The operator-facing lifecycle: setup, status, intake, sync and forget."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from packaging.utils import parse_wheel_filename

from installation_verifier import (
    checkpoint_restore,
    daemon_lifecycle,
    daemon_readiness,
    doctor_readback,
    document_reader,
    host_wiring,
    local_index,
    memory_readback,
    payload_identity,
    profiles,
    runner,
)
from installation_verifier.receipt import (
    STATUS_DEGRADED,
    STATUS_FAILED,
    STATUS_NOT_RUN,
    STATUS_PASSED,
)

_FIRST_MEMORY = 'The zarvintel handshake reconciles quorum drift between ledger replicas.'


def exercise_quick(drive: runner.Runner) -> bool:
    """Prepare the models and prove a fresh install can write and read memory."""
    runner.workspace_seed(drive.box.workspace)
    setup = host_wiring.setup_installed(
        drive,
        "--yes",
        "--host",
        "codex",
        "--skip",
        "refresh",
        "--skip",
        "doctor",
        accept=(0, 4),
    )
    host_ready = host_wiring.record_host_setup(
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
    exact, payload = daemon_readiness.record_cold_mcp_recall(drive, bank_cold=False)
    if payload is None:
        return False
    routes_refused = daemon_readiness.record_unauthenticated_route_sweep(drive, payload)

    content = "The quoralis marker proves durable installed-runtime readback."
    remembered = drive.run("remember", content, "--json")
    drive.step(
        "durable_memory_write",
        remembered,
        proof="synthetic memory was accepted by the installed runtime",
    )
    written = runner.json_object(remembered) or {}
    reference = written.get('memory_id')
    # Quick skips the document build. Inspect the returned ID to prove that
    # the daemon stored the exact body independently of index projection.
    memory = (drive.run('search', '--inspect', reference, '--json')
              if isinstance(reference, str) and reference else remembered)
    payload = runner.json_object(memory) or {}
    memory_found = memory_readback.exact_memory_matches(payload, reference, content)
    memory_evidence = {**memory.receipt_evidence(operation='search --inspect'),
                       'response_ok': payload.get('ok'), 'exact_body_returned': memory_found}
    memory_ok = remembered.ok and memory_found
    if not memory_ok:
        drive.retain_for_diagnosis(memory)
    runner.check(
        drive, "durable_memory_readback", memory_ok,
        passed="daemon-backed inspection returned the exact synthetic body",
        failed="the synthetic memory was not returned by daemon-backed inspection",
        data=memory_evidence,
        duration_ms=memory.duration_ms,
    )

    reader_ok = document_reader.exercise(drive)
    # Quick skips setup's Doctor. The first MCP call can finish before the
    # new daemon has created its health record. Use setup's bounded wait in
    # the selected runtime, then let Doctor judge the record even on timeout.
    ready = drive.probe_python(
        'from daecore.config import load_config\n'
        'from daecore.setup.bootstrap.doctor import await_health_record\n'
        'await_health_record(load_config())\n',
    )
    doctor, doctor_completed, doctor_evidence = doctor_readback.doctor_campaign_readback(
        drive, require_model_inference=True,
    )
    doctor_evidence['health_record_wait'] = ready.receipt_evidence(operation='await_health_record')
    doctor_completed = ready.ok and doctor_completed
    if not doctor_completed:
        drive.retain_for_diagnosis(doctor)
        drive.attach_diagnosis('daemon-boot.log', drive.box.home / 'daemon-boot.log')
    runner.check(
        drive, "doctor_campaign", doctor_completed,
        passed="Doctor completed and verified model inference",
        failed="the health record wait, complete Doctor scan or model inference check failed",
        data=doctor_evidence,
        duration_ms=ready.duration_ms + doctor.duration_ms,
    )
    return exact and routes_refused and memory_ok and reader_ok and doctor_completed


def keychain_roundtrip(drive: runner.Runner) -> None:
    """Prove the managed runtime can store and remove a native credential.

    The launcher carries no keyring, so this waits for first setup to make the runtime. The synthetic
    credential never provisions a product key.
    """
    if getattr(drive, 'macos_keychain', None) is not None:
        scenario = 'macos_keychain_roundtrip'
    elif getattr(drive, 'linux_keyring', None) is not None:
        scenario = profiles.LINUX_KEYRING_SCENARIO
    else:
        return
    probe = (
        "import keyring, secrets\n"
        "service = 'daecore-installation-verifier'\n"
        "account = secrets.token_hex(16)\n"
        "value = secrets.token_hex(32)\n"
        "keyring.set_password(service, account, value)\n"
        "assert keyring.get_password(service, account) == value\n"
        "keyring.delete_password(service, account)\n"
        "assert keyring.get_password(service, account) is None\n"
        "print('native keychain roundtrip passed')\n"
    )
    checked = drive.probe_python(probe, timeout=20)
    drive.step(scenario, checked,
               proof='the managed runtime stored, read and removed an isolated native credential')
    if not checked.ok:
        raise RuntimeError('the managed runtime could not use the isolated native keychain')


def first_run_setup(drive: runner.Runner, expected_mode: str) -> bool:
    # Follow normal first-run setup: it provisions the installation's key before
    # any profile transition can seal a recovery checkpoint. Mac qualification
    # first proves automatic selection, then the explicit same-release choice.
    install = host_wiring.setup_installed(drive, '--yes', '--host', 'codex')
    drive.step(
        'daecore_install', install, required=expected_mode == 'metal',
        proof='full setup completed',
    )
    if install.ok:
        keychain_roundtrip(drive)
    else:
        # A setup that stops because the service did not become ready names no cause itself:
        # the service's boot log holds it. Keep what it says before the sandbox is removed.
        drive.attach_diagnosis('daemon-boot.log', drive.box.home / 'daemon-boot.log')
    if expected_mode == 'metal' and (not install.ok or not _record_metal_selection(drive, 'auto')):
        return False
    profile = host_wiring.setup_installed(drive, '--accelerator', expected_mode)
    drive.step('execution_profile_setup', profile,
               proof=f'same-release {expected_mode} runtime prepared and verified')
    if not profile.ok:
        return False
    if expected_mode == 'metal' and not _record_metal_selection(drive, 'metal'):
        return False
    return True


def write_first_memory(drive: runner.Runner, *, require_reference: bool = False) -> str | None:
    remember = drive.run(
        'remember', _FIRST_MEMORY, *(('--json',) if require_reference else ()),
    )
    store_provisioned = drive.store_provisioned()
    drive.step(
        'memory_write',
        remember,
        proof='a durable memory was written',
        data={'store_provisioned_after_write': store_provisioned},
    )
    if remember.ok and not store_provisioned:
        drive.retain_for_diagnosis(remember)
        drive.record(
            'memory_write_readback',
            status=STATUS_FAILED,
            detail='remember exited zero but provisioned no store',
        )

    indexed = memory_readback.record_memory_readback(
        drive, name='memory_read_back_content', token='zarvintel',
        failure_detail='the committed memory was not delivered within the startup and projection deadline',
    )
    if require_reference and remember.ok and store_provisioned and indexed:
        reference = (runner.json_object(remember) or {}).get('memory_id')
        if isinstance(reference, str) and reference:
            return reference
    return None


def _open_claims_after_failed_update(drive: runner.Runner) -> None:
    drive.receipt.open_claim(
        name='post_update_operations',
        status=STATUS_NOT_RUN,
        reason=(
            'the isolated update did not establish its expected selection outcome '
            'and continuity of the runtime and memory'
        ),
    )
    drive.receipt.open_claim(
        name='index_build_and_recall',
        status=STATUS_NOT_RUN,
        reason=(
            'intake was not attempted against a possibly replaced '
            'runtime; see post_update_operations'
        ),
    )


def publish_index(drive: runner.Runner) -> bool:
    free_mb = runner.free_memory_mb()
    drive.receipt.environment_policy(free_memory_mb_at_measurement=free_mb)
    # The product's own residency gate knows the active provider, reserves, and
    # build class. A verifier-side RAM constant would be a shadow policy that can
    # disagree with it, especially on an accelerated runtime, so drive the public
    # commands and let their governed refusal be the evidence.
    added = drive.run('add', '--yes', timeout=2400)
    drive.step('add', added, required=False, proof='workspace added')
    refresh = drive.run('refresh', timeout=3600)
    drive.step('refresh', refresh, required=False, proof='index published')
    published = drive.run('status', '--json')
    published_chunks = memory_readback.published_index_chunks(published)
    if published_chunks is None:
        drive.retain_for_diagnosis(published)
    drive.record(
        'index_published',
        status=STATUS_PASSED if published_chunks is not None else STATUS_DEGRADED,
        detail=(
            f'the contracted status view reports {published_chunks} published file chunks'
            if published_chunks is not None
            else 'the contracted status view reports no positive published index'
        ),
        data={
            **published.receipt_evidence(),
            'published_chunks': published_chunks,
        },
        duration_ms=published.duration_ms,
    )
    # This is a read-back claim, not an inference from the refresh exit. A
    # fresh sandbox cannot have a predecessor generation, and a positive
    # machine-readable count proves what later recall measurements depend on.
    index_published = published_chunks is not None
    if not index_published:
        drive.receipt.open_claim(
            name='index_build_and_recall',
            status=STATUS_NOT_RUN,
            reason='public add and refresh did not yield a readable index',
        )
    return index_published


def _doctor_on_the_provisioned_installation(
    drive: runner.Runner, *, index_published: bool, daemon_ready: bool,
) -> None:
    if index_published and daemon_ready:
        # Check the live provisioned installation after its daemon lifecycle succeeds.
        doctor, evidence = doctor_readback.doctor_when_models_can_run(drive)
        drive.step(
            'doctor_provisioned',
            doctor,
            required=False,
            proof='full diagnostics passed against a live provisioned installation',
            data=evidence,
        )
    else:
        drive.receipt.open_claim(
            name='doctor_on_a_provisioned_installation',
            status=STATUS_NOT_RUN,
            reason=(
                'no index was published; see index_build_and_recall'
                if not index_published
                else 'the daemon did not become ready; see daemon_lifecycle'
            ),
        )


def exercise_lifecycle(drive: runner.Runner, args: argparse.Namespace, *, candidate_wheel: Path) -> bool | None:
    """Drive the operator-facing lifecycle and read every result back.

    Returns None when setup or the update check stops the release profile.
    Otherwise returns whether an index was built and proved readable.
    """
    box = drive.box
    runner.workspace_seed(box.workspace)

    version = drive.run('--version')
    drive.step(
        'version', version, proof='the installed runtime reported its version'
    )
    if not first_run_setup(drive, getattr(args, 'accelerator', 'cpu')):
        return None
    status = drive.run('status')
    drive.step('status', status, proof='status read the sandbox home')

    memory_reference = write_first_memory(drive, require_reference=True)
    selected = getattr(args, 'profile', None)
    if selected is not None and 'platform_key_storage' in profiles.resolve(selected).scenarios:
        _exercise_platform_key_storage(drive)

    # Before intake: what Doctor says about a home that has been created but
    # holds no index yet. The provisioned reading is taken further down, once
    # there is something for it to diagnose.
    doctor, evidence = doctor_readback.doctor_when_models_can_run(drive)
    drive.step(
        'doctor_before_intake',
        doctor,
        required=False,
        proof='full diagnostics completed against a home with no index',
        data=evidence,
    )

    if not _exercise_isolated_update(drive, candidate_wheel, memory_reference):
        _open_claims_after_failed_update(drive)
        return None
    index_published = publish_index(drive)

    # Restore requires registered projection targets. Qualify a successful
    # restore only after ordinary intake established that supported state.
    if index_published and not checkpoint_restore.exercise_checkpoint_restore(drive):
        drive.receipt.open_claim(
            name='post_recovery_operations', status=STATUS_NOT_RUN,
            reason='interrupted restore left a maintenance barrier; later lifecycle and measurement work was not driven',
        )
        return False

    # These follow intake rather than sitting with the other lifecycle verbs:
    # sync has nothing to reconcile and forget nothing to refuse until a
    # workspace and a memory exist, so driving them earlier would measure an
    # empty installation instead of the behavior.
    operations_unfenced, daemon_ready = daemon_lifecycle.exercise_daemon_lifecycle(
        drive, args, index_published=index_published,
    )
    _doctor_on_the_provisioned_installation(
        drive, index_published=index_published, daemon_ready=daemon_ready,
    )
    if operations_unfenced:
        _exercise_sync(drive)
        _exercise_forget(drive)

    footprint = runner.directory_bytes(box.home)
    drive.record(
        'disk_footprint',
        status=STATUS_PASSED,
        detail=f'{round(footprint / (1024 * 1024), 1)} MB under the sandbox home',
        data={'home_bytes': footprint},
    )
    return index_published


def _record_metal_selection(drive: runner.Runner, requested: str) -> bool:
    # Public status is the same boundary the installed operator reads.
    status = drive.run('status', '--json', timeout=120)
    payload = runner.json_object(status)
    observed = ((payload.get('daemon') or {}).get('execution_profile') or {}) if isinstance(payload, dict) else {}
    passed = status.ok and observed.get('mode') == 'metal' and observed.get('requested_mode') == requested
    runner.check(
        drive, 'metal_auto_selection' if requested == 'auto' else 'metal_explicit_selection', passed,
        passed='public status confirms Metal and its requested mode',
        failed='public status did not confirm the selected Metal mode',
        data={'mode': observed.get('mode'), 'requested_mode': observed.get('requested_mode'),
                       **status.receipt_evidence(operation='profile_status')},
    )
    return passed


def _exercise_platform_key_storage(drive: runner.Runner) -> bool:
    """Read a strong backend back without creating or exposing key bytes."""
    from daecore.security.key_material import ProviderId

    outcome, payload = drive.probe_key_storage()
    backend = payload.get('backend') if isinstance(payload, dict) else None
    key_present = (
        payload.get('key_present') is True if isinstance(payload, dict) else False
    )
    sealed = drive.box.home / '.keystore' / 'windows-dpapi.sealed'
    platform_proof = (
        backend == ProviderId.WINDOWS_DPAPI.value and sealed.is_file()
        if sys.platform == 'win32'
        else backend == ProviderId.OS_KEYCHAIN.value
    )
    passed = bool(outcome.ok and key_present and platform_proof)
    if not passed:
        drive.retain_for_diagnosis(outcome)
    runner.check(
        drive, 'platform_key_storage', passed,
        passed='the existing store key resolves from the isolated strong backend',
        failed='no isolated strong backend could read the existing store key',
        data={
            **outcome.receipt_evidence(operation='key_storage_probe'),
            'backend': backend,
            'key_present': key_present,
            'sealed_file_present': sealed.is_file() if sys.platform == 'win32' else None,
        },
        duration_ms=outcome.duration_ms,
    )
    return passed


def _inspect_first_memory(drive: runner.Runner, reference: str) -> bool:
    inspected = drive.run('search', '--inspect', reference, '--json')
    matches = inspected.ok and memory_readback.exact_memory_matches(
        runner.json_object(inspected) or {}, reference, _FIRST_MEMORY,
    )
    if not matches:
        drive.retain_for_diagnosis(inspected)
    return matches


def _exercise_isolated_update(
    drive: runner.Runner, candidate_wheel: Path, memory_reference: str | None,
) -> bool:
    """Drive plain update against only the verified candidate, then read back its state."""
    scenario = profiles.ISOLATED_UPDATE_SCENARIO
    before = drive.active_runtime_python()
    payload_before = payload_identity.installed_payload_identity(before)
    if payload_before is None or memory_reference is None or not _inspect_first_memory(drive, memory_reference):
        drive.record(
            scenario, status=STATUS_FAILED,
            detail='could not establish the active runtime and exact saved memory before update',
        )
        return False

    _, version, _, _ = parse_wheel_filename(candidate_wheel.name)
    index = local_index.write_index(drive.box.root / 'update-candidate-index', [candidate_wheel])
    attempted = drive.run(
        'update', timeout=600, accept=(1,) if version.is_prerelease else (0,),
        # The candidate is the only daecore the resolver sees: uv takes each package from the first
        # index that holds it. The launcher's locked tools still come from PyPI, as in a real update.
        environment={'UV_INDEX': index, 'UV_INDEX_STRATEGY': 'first-index', 'UV_NO_CONFIG': '1'},
    )
    if version.is_prerelease:
        # The resolver must have seen this exact wheel's version and excluded it.
        excluded = (f"pre-releases are available for `daecore` in the requested range (e.g., {version}), "
                    "but pre-releases weren't enabled")
        stderr = attempted.stderr.casefold()
        expected = (attempted.returncode == 1 and 'new version not installed' in stderr
                    and 'no solution found when resolving dependencies' in stderr and excluded in stderr)
        decision = 'plain update excluded the indexed prerelease'
    else:
        output = (attempted.stdout + attempted.stderr).casefold()
        expected = attempted.ok and f'daecore is already up to date (v{version})' in output
        decision = 'plain update found the indexed stable release already current'
    if not expected:
        drive.retain_for_diagnosis(attempted)

    after = drive.active_runtime_python()
    payload_after = payload_identity.installed_payload_identity(after)
    runtime_unchanged = before == after and payload_before == payload_after
    memory_unchanged = _inspect_first_memory(drive, memory_reference)
    return runner.check(
        drive, scenario, expected and runtime_unchanged and memory_unchanged,
        passed=f'{decision} and preserved the active runtime and exact saved memory',
        failed=f'could not prove the expected update decision and continuity. {attempted.failure_summary()}',
        data={
            **attempted.receipt_evidence(),
            'only_indexed_wheel': candidate_wheel.name,
            'expect_prerelease_exclusion': version.is_prerelease,
            'expected_selection': expected,
            'runtime_target_unchanged': before == after,
            'payload_before': payload_before,
            'payload_after': payload_after,
            'exact_memory_unchanged': memory_unchanged,
        },
    )


def _exercise_sync(drive: runner.Runner) -> None:
    """Read the synchronization policy back, then run one explicit catch-up."""
    # 'automatic sync' opens the sources report's summary: finding it proves
    # the report rendered rather than an empty one, and no more -- which
    # value it holds is not something this profile knows to expect.
    reported = drive.run('sources', timeout=600)
    rendered = 'automatic sync' in (reported.stdout + reported.stderr)
    if not (reported.accepted and rendered):
        drive.retain_for_diagnosis(reported)
    runner.check(
        drive, 'sync_status', reported.accepted and rendered,
        passed='the sources report rendered its automatic-sync summary',
        failed='expected a sources report naming the automatic-sync policy; '
                 f'{reported.failure_summary()}',
        data=reported.receipt_evidence(),
    )
    caught_up = drive.run('sync', timeout=1800)
    drive.step(
        'sync_catch_up',
        caught_up,
        required=False,
        proof='an explicit catch-up reconciled every registered source',
    )


def _exercise_forget(drive: runner.Runner) -> None:
    """Prove the forget surface is reachable and that it cannot fire alone.

    Scheduling a forget requires the operator to type an exact phrase, and no
    flag stands in for that. This profile therefore cannot schedule one — and
    supplying a bypass so that it could would remove the property worth
    verifying. What an unattended run can prove is the safety half: asked to
    destroy governed memory with nobody at the keyboard, the installed package
    refuses and leaves the store exactly as it was. Execution and cancellation
    stay open rather than mocked.
    """
    listed = drive.run('forget', 'status', '--json')
    answered = '"requests":[]' in ''.join(
        (listed.stdout + listed.stderr).split()
    ).lower()
    if not (listed.accepted and answered):
        drive.retain_for_diagnosis(listed)
    runner.check(
        drive, 'forget_status_is_readable', listed.accepted and answered,
        passed='the forget status surface returned an empty request list',
        failed='expected an empty forget request list; '
                 f'{listed.failure_summary()}',
        data=listed.receipt_evidence(),
    )
    attempted = drive.run('forget', '--all', '--json', accept=(1,))
    # The refusal is one exit code AND its own sentence. A timeout (124), a
    # usage error from a renamed flag (2), or a crash are all non-zero too,
    # and reading any of them as 'refused' would bank a safety claim the
    # run never established.
    refused = (
        attempted.returncode == 1
        and 'approval-required' in (attempted.stdout + attempted.stderr).lower()
    )
    if not refused:
        drive.retain_for_diagnosis(attempted)
    runner.check(
        drive, 'forget_refuses_without_a_typed_confirmation', refused,
        passed='an unattended destruction request was refused',
        failed='the destruction request did not end in a refusal; '
                 f'{attempted.failure_summary()}',
        data=attempted.receipt_evidence(),
    )
    memory_readback.record_memory_readback(drive, name='memory_survives_a_refused_forget', token='zarvintel',
                                    failure_detail='the memory was not delivered after a refused forget')
    after_refusal = drive.run('forget', 'status', '--json')
    after_payload = runner.json_object(after_refusal)
    no_request = bool(
        after_refusal.accepted
        and isinstance(after_payload, dict)
        and after_payload.get('requests') == []
    )
    if not no_request:
        drive.retain_for_diagnosis(after_refusal)
    runner.check(
        drive, 'a_refused_forget_schedules_nothing', no_request,
        passed='the refused request left no pending erasure operation',
        failed='a refused forget left an operation pending or returned '
                 'an invalid status payload',
        data=after_refusal.receipt_evidence(operation='forget_status'),
        duration_ms=after_refusal.duration_ms,
    )
