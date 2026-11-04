"""The operator-facing lifecycle: setup, status, daemon, sync, forget and custody."""
from __future__ import annotations

import argparse
import functools
import json
import sys
from pathlib import Path

from installation_verifier import (
    daemon_readiness,
    doctor_readback,
    host_wiring,
    measurements,
    memory_readback,
    profiles,
    runner,
    sandbox,
)
from installation_verifier.receipt import (
    STATUS_DEGRADED,
    STATUS_FAILED,
    STATUS_NOT_RUN,
    STATUS_PASSED,
)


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
    if daemon_readiness.port_settles(drive.box.port, expected=False):
        raise RuntimeError('sandbox daemon port did not become idle before restore planning')
    return drive.run('memory', 'restore', str(checkpoint), '--yes', timeout=1200,
                     crash_at=crash_at, accept=(97,) if crash_at else (0,))


def exercise_quick(drive: runner.Runner) -> bool:
    """Prove the fast installed boundary without downloading or loading models."""
    runner.workspace_seed(drive.box.workspace)
    setup = host_wiring.setup_installed(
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
    # probe would test a warm daemon while claiming a cold launcher path. This
    # lane is model-free, so it proves the boundary without banking a number.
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
    written = memory_readback.search_payload(remembered) or {}
    reference = written.get('memory_id')
    # Quick deliberately has no models or index. Exact inspection proves
    # canonical durability through the daemon; release/update still prove
    # indexed retrieval through memory_search_readback after projection.
    memory = (drive.run('search', '--inspect', reference, '--json')
              if isinstance(reference, str) and reference else remembered)
    payload = memory_readback.search_payload(memory) or {}
    memory_found = memory_readback.exact_memory_matches(payload, reference, content)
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

    doctor, doctor_completed, doctor_evidence = doctor_readback.doctor_campaign_readback(drive)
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


DAEMON_MEASUREMENTS = ('daemon_restart',)


# Banked by the cold launcher probe inside the daemon lifecycle, after the kill
# switch has proven the port free and enable has lifted the fence.
COLD_START_MEASUREMENTS = ('recall_cold',)


def _json_object(outcome: runner.Outcome) -> dict[str, object] | None:
    """Parse one command-owned JSON object, never prose or a JSON scalar."""
    try:
        payload = json.loads(outcome.stdout)
    except (TypeError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def exercise_lifecycle(drive: runner.Runner, args: argparse.Namespace) -> bool:
    """Drive the operator-facing lifecycle and read every result back.

    Returns whether an index was built and proved readable, which is the one
    fact the measurement phase must not re-derive for itself.
    """
    box = drive.box
    runner.workspace_seed(box.workspace)

    version = drive.run('--version')
    drive.step(
        'version', version, proof='the installed runtime reported its version'
    )

    # Follow normal first-run setup: it provisions the installation's key before
    # any profile transition can seal a recovery checkpoint. Mac qualification
    # first proves automatic selection, then the explicit same-release choice.
    expected_mode = getattr(args, 'accelerator', 'cpu')
    install = host_wiring.setup_installed(drive, '--yes', '--host', 'codex')
    drive.step(
        'daecore_install', install, required=expected_mode == 'metal',
        proof='full setup completed',
    )
    if expected_mode == 'metal' and (not install.ok or not _record_metal_selection(drive, 'auto')):
        return False
    profile = host_wiring.setup_installed(drive, '--accelerator', expected_mode)
    drive.step('execution_profile_setup', profile,
               proof=f'same-release {expected_mode} runtime prepared and verified')
    if not profile.ok:
        return False
    if expected_mode == 'metal' and not _record_metal_selection(drive, 'metal'):
        return False

    status = drive.run('status')
    drive.step('status', status, proof='status read the sandbox home')

    remember = drive.run(
        'remember',
        'The zarvintel handshake reconciles quorum drift between ledger replicas.',
    )
    drive.step(
        'memory_write',
        remember,
        proof='a durable memory was written',
        data={'store_provisioned_after_write': drive.store_provisioned()},
    )
    if remember.ok and not drive.store_provisioned():
        drive.retain_for_diagnosis(remember)
        drive.record(
            'memory_write_readback',
            status=STATUS_FAILED,
            detail='remember exited zero but provisioned no store',
        )

    memory_readback.record_memory_readback(drive, name='memory_read_back_content', token='zarvintel',
                                    failure_detail='the committed memory was not delivered within the startup and projection deadline')
    selected = getattr(args, 'profile', None)
    if selected is not None and 'platform_key_storage' in profiles.resolve(selected).scenarios:
        _exercise_platform_key_storage(drive)

    # Before intake: what Doctor says about a home that has been created but
    # holds no index yet. The provisioned reading is taken further down, once
    # there is something for it to diagnose.
    doctor = drive.run('doctor', timeout=2400)
    drive.step(
        'doctor_before_intake',
        doctor,
        required=False,
        proof='full diagnostics completed against a home with no index',
    )

    if not _exercise_update_provenance(drive):
        drive.receipt.open_claim(
            name='post_update_operations',
            status=STATUS_NOT_RUN,
            reason=(
                'the installed runtime did not produce the exact pre-mutation '
                'provenance refusal, so the bytes now serving are not trusted '
                'for later artifact claims; nothing after this step was driven'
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
        return False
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

    # Restore requires registered projection targets. Qualify a successful
    # restore only after ordinary intake established that supported state.
    if index_published and not _exercise_custody(drive):
        drive.receipt.open_claim(
            name='post_recovery_operations', status=STATUS_NOT_RUN,
            reason='interrupted restore left a maintenance barrier; later lifecycle and measurement work was not driven',
        )
        return False

    # These follow intake rather than sitting with the other lifecycle verbs:
    # sync has nothing to reconcile and forget nothing to refuse until a
    # workspace and a memory exist, so driving them earlier would measure an
    # empty installation instead of the behavior.
    operations_unfenced, daemon_ready = _exercise_daemon_lifecycle(
        drive, args, index_published=index_published,
    )
    if index_published and daemon_ready:
        # Check the live provisioned installation after its daemon lifecycle succeeds.
        drive.step(
            'doctor_provisioned',
            drive.run('doctor', timeout=2400),
            required=False,
            proof='full diagnostics passed against a live provisioned installation',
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
    payload = _json_object(status)
    observed = ((payload.get('daemon') or {}).get('execution_profile') or {}) if isinstance(payload, dict) else {}
    passed = status.ok and observed.get('mode') == 'metal' and observed.get('requested_mode') == requested
    drive.record('metal_auto_selection' if requested == 'auto' else 'metal_explicit_selection',
                 status=STATUS_PASSED if passed else STATUS_FAILED,
                 detail='public status confirms Metal and its requested mode' if passed
                 else 'public status did not confirm the selected Metal mode',
                 data={'mode': observed.get('mode'), 'requested_mode': observed.get('requested_mode'),
                       **status.receipt_evidence(operation='profile_status')})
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
    drive.record(
        'platform_key_storage',
        status=STATUS_PASSED if passed else STATUS_FAILED,
        detail=(
            'the existing store key resolves from the isolated strong backend'
            if passed
            else 'no isolated strong backend could read the existing store key'
        ),
        data={
            **outcome.receipt_evidence(operation='key_storage_probe'),
            'backend': backend,
            'key_present': key_present,
            'sealed_file_present': sealed.is_file() if sys.platform == 'win32' else None,
        },
        duration_ms=outcome.duration_ms,
    )
    return passed


def _exercise_update_provenance(drive: runner.Runner) -> bool:
    """A wheel installation must not resolve itself to a registry release.

    This installation is the exact artifact under verification. An update that
    silently resolved the published name would replace those bytes with
    whatever a registry serves — and pre-publication it resolves to nothing at
    all, which is how a GPU host's accelerator remediation used to end an
    otherwise valid install. The required behavior is a refusal that names the
    artifact and the flag that would let the operator proceed.
    """
    # A refusal is this drill's required answer, so it is not a child that
    # failed and does not belong in the transcript of ones that did.
    attempted = drive.run('update', timeout=600, accept=(2,))
    output = (attempted.stdout + attempted.stderr).casefold()
    # Current source has two planning-time refusals: a recorded artifact origin
    # after profile activation, and direct installation metadata before it.
    recorded_origin = ('this runtime came from an exact artifact; '
                       'pass --source <local-tree> to choose an update source') in output
    direct_origin = all(marker in output for marker in (
        'this runtime was installed from ', 'not from a package index', 'pass --source <local-tree>',
    ))
    provenance_refusal = attempted.returncode == 2 and (recorded_origin or direct_origin)
    if not provenance_refusal:
        drive.retain_for_diagnosis(attempted)
    drive.record(
        'update_refuses_to_replace_the_verified_artifact',
        status=STATUS_PASSED if provenance_refusal else STATUS_FAILED,
        detail=(
            'the installed runtime refused a registry replacement and named '
            'the source flag'
            if provenance_refusal
            else 'expected the direct-artifact provenance refusal naming '
                 f'--source; {attempted.failure_summary()}'
        ),
        data=attempted.receipt_evidence(),
    )
    # Only the exact planning-time refusal establishes that update stopped
    # before its mutation path. A different non-zero exit may have happened
    # after replacement began, so later claims cannot safely keep attributing
    # the installed bytes to the custody-verified wheel.
    return provenance_refusal


#: One lifecycle verb's listener settles within this wait.
port_settles = functools.partial(sandbox.port_settles, timeout=15.0)


def _exercise_daemon_lifecycle(
    drive: runner.Runner, args: argparse.Namespace, *, index_published: bool,
) -> tuple[bool, bool]:
    """Start, restart, and stop the daemon, reading each transition back.

    The exit status of a lifecycle verb says the command ran, not that a
    listener exists. A running transition therefore requires a matching
    sandbox pidfile and /health identity; a stopped transition requires the
    port to become free. Driven whatever the index state is: whether a daemon
    can serve an installation that has not published one is a question about
    the product, and answering it from the harness would put a claim in the
    receipt that this run never observed.

    Returns ``(operations_unfenced, daemon_ready)``. The verbs after this one do
    not need the daemon but the kill switch would refuse them all; Doctor needs
    both an index and a live daemon-produced health record. Teardown owns the
    last stop.
    """
    box = drive.box

    def listening(name: str, *, expected: bool) -> bool:
        identity = (
            sandbox.wait_for_owned_daemon(box, timeout=15.0)
            if expected
            else None
        )
        observed = bool(identity) if expected else port_settles(
            box.port, expected=False,
        )
        if expected:
            detail = (
                'the sandbox pidfile and /health identify the same daemon'
                if observed
                else 'no daemon matching the sandbox pidfile answered /health'
            )
        else:
            detail = (
                f'run port {box.port} is free as required'
                if not observed
                else f'run port {box.port} is still in use'
            )
        drive.record(
            name,
            status=STATUS_PASSED if observed == expected else STATUS_FAILED,
            detail=detail,
            data=identity or {},
        )
        return observed == expected

    started = drive.run('enable', timeout=900)
    drive.step(
        'daemon_start',
        started,
        required=False,
        proof='the installation is enabled and its daemon started',
    )
    if not started.ok:
        # The refusal names a boot log; keep what it says before the sandbox
        # that holds it is removed.
        drive.attach_diagnosis(
            'daemon-boot.log', box.home / 'daemon-boot.log',
        )
        drive.receipt.open_claim(
            name='daemon_lifecycle',
            status=STATUS_NOT_RUN,
            reason=(
                'the daemon declined to start on this installation, so the '
                'transitions after it were not driven; see daemon_start'
            ),
        )
        measurements.close_measurements(
            drive,
            (*DAEMON_MEASUREMENTS, *COLD_START_MEASUREMENTS),
            'requires a running daemon; see the daemon_lifecycle claim',
        )
        # The kill switch was never used, so the verbs after this are free.
        return True, False
    listening('daemon_listening_after_start', expected=True)

    # Restart is measured as well as exercised: it is the one lifecycle cost an
    # operator pays interactively, and `restart` verifies the replacement
    # answers /health before returning, so each sample is a whole cycle.
    drive.measure(
        DAEMON_MEASUREMENTS[0],
        args=('restart',),
        repeats=min(args.repeats, 3),
        cost_class='cold',
        notes='drain, terminate, respawn, and verify the replacement on /health',
    )
    listening('daemon_listening_after_restart', expected=True)

    stopped = drive.run('disable', timeout=600)
    drive.step(
        'daemon_stop',
        stopped,
        required=False,
        proof='the public kill switch stopped the daemon',
    )
    listening('no_daemon_listening_after_stop', expected=False)

    resumed = drive.run('enable', timeout=900)
    drive.step(
        'daemon_restored_after_stop',
        resumed,
        required=False,
        proof='the installation-wide disable fence was removed',
    )
    demand_ok = False
    if resumed.ok:
        # Enable is deliberately demand-lived: removing the sentinel does not
        # leave an unattached daemon resident. The kill switch just proved the
        # port free, so the cold launcher probe is the first daemon-backed
        # read: with the required models resident it measures recall_cold and,
        # while its lease holds the daemon, sweeps every route without a
        # credential. The CLI read that follows proves the command path. The
        # probe's own pass or fail is recorded by the call as the required
        # first-recall step; the cold number is banked only against a
        # published index, the same condition the warm number it is compared
        # with needs, because a recall over an empty index answers at once.
        probe_payload = daemon_readiness.record_cold_mcp_recall(
            drive,
            bank_cold=index_published,
            first_call='recall',
            query=runner.SEEDED_RECALL_QUERY,
        )[1]
        if probe_payload is None:
            measurements.close_measurements(
                drive,
                COLD_START_MEASUREMENTS,
                'requires a free run port before the cold launcher probe; '
                'see daemon_absent_before_first_mcp_call',
            )
        else:
            daemon_readiness.record_unauthenticated_route_sweep(drive, probe_payload)
        if not index_published:
            measurements.close_measurements(
                drive,
                COLD_START_MEASUREMENTS,
                'requires a published index; see index_build_and_recall',
            )
        demand_ok = memory_readback.record_memory_readback(
            drive, name='daemon_demand_after_enable', token='zarvintel',
            failure_detail='the memory was not delivered after the kill switch was lifted',
        )
    restored_listening = (
        listening('daemon_listening_after_restore', expected=True)
        if demand_ok
        else False
    )
    if not resumed.ok:
        # The kill switch is persistent: every verb after this one would be
        # refused because the installation is disabled, and the receipt
        # would blame each of them for a failure that happened here.
        drive.receipt.open_claim(
            name='post_lifecycle_operations',
            status=STATUS_NOT_RUN,
            reason=(
                'the installation did not come back from the kill switch, so '
                'every later verb would be refused as disabled'
            ),
        )
        measurements.close_measurements(
            drive,
            COLD_START_MEASUREMENTS,
            'requires an enabled installation with a free port; '
            'see post_lifecycle_operations',
        )
    return resumed.ok, resumed.ok and demand_ok and restored_listening


def _exercise_sync(drive: runner.Runner) -> None:
    """Read the synchronization policy back, then run one explicit catch-up."""
    # 'automatic sync' opens the sources report's summary: finding it proves
    # the report rendered rather than an empty one, and no more -- which
    # value it holds is not something this profile knows to expect.
    reported = drive.run('sources', timeout=600)
    rendered = 'automatic sync' in (reported.stdout + reported.stderr)
    if not (reported.accepted and rendered):
        drive.retain_for_diagnosis(reported)
    drive.record(
        'sync_status',
        status=STATUS_PASSED if reported.accepted and rendered else STATUS_FAILED,
        detail=(
            'the sources report rendered its automatic-sync summary'
            if reported.accepted and rendered
            else 'expected a sources report naming the automatic-sync policy; '
                 f'{reported.failure_summary()}'
        ),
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
    drive.record(
        'forget_status_is_readable',
        status=STATUS_PASSED if listed.accepted and answered else STATUS_FAILED,
        detail=(
            'the forget status surface returned an empty request list'
            if listed.accepted and answered
            else 'expected an empty forget request list; '
                 f'{listed.failure_summary()}'
        ),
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
    drive.record(
        'forget_refuses_without_a_typed_confirmation',
        status=STATUS_PASSED if refused else STATUS_FAILED,
        detail=(
            'an unattended destruction request was refused'
            if refused
            else 'the destruction request did not end in a refusal; '
                 f'{attempted.failure_summary()}'
        ),
        data=attempted.receipt_evidence(),
    )
    memory_readback.record_memory_readback(drive, name='memory_survives_a_refused_forget', token='zarvintel',
                                    failure_detail='the memory was not delivered after a refused forget')
    after_refusal = drive.run('forget', 'status', '--json')
    after_payload = _json_object(after_refusal)
    no_request = bool(
        after_refusal.accepted
        and isinstance(after_payload, dict)
        and after_payload.get('requests') == []
    )
    if not no_request:
        drive.retain_for_diagnosis(after_refusal)
    drive.record(
        'a_refused_forget_schedules_nothing',
        status=STATUS_PASSED if no_request else STATUS_FAILED,
        detail=(
            'the refused request left no pending erasure operation'
            if no_request
            else 'a refused forget left an operation pending or returned '
                 'an invalid status payload'
        ),
        data=after_refusal.receipt_evidence(operation='forget_status'),
        duration_ms=after_refusal.duration_ms,
    )


def _exercise_custody(drive: runner.Runner) -> bool:
    """Checkpoint and restore through the installed console commands.

    Restore is run against the sandbox's own home, and its result is read back
    rather than inferred from the exit status: a restore that returns zero and
    leaves no readable store is the exact failure this step exists to catch.
    """
    box = drive.box
    checkpoint_dir = box.root / 'checkpoint'

    backup = drive.run(
        'memory', 'backup', str(checkpoint_dir), timeout=1200
    )
    made = backup.ok and checkpoint_dir.is_dir()
    drive.step(
        'checkpoint_create',
        backup,
        required=True,
        proof='a canonical checkpoint directory was written',
        data={'checkpoint_written': made},
    )
    if backup.ok and not made:
        drive.retain_for_diagnosis(backup)
        drive.record(
            'checkpoint_create_readback',
            status=STATUS_FAILED,
            detail='backup exited zero but wrote no checkpoint directory',
        )

    if made:
        restore = restore_checkpoint(drive, checkpoint_dir)
        store_present = drive.store_provisioned()
        drive.step(
            'checkpoint_restore',
            restore,
            required=True,
            proof='the checkpoint restored over the live sandbox home',
            data={'store_present_after_restore': store_present},
        )
        if restore.ok and not store_present:
            # A successful exit must also leave a real store. Failed restores
            # remain failures even when rollback preserves the predecessor.
            drive.retain_for_diagnosis(restore)
            drive.record(
                'checkpoint_restore_readback',
                status=STATUS_FAILED,
                detail='restore exited zero but left no store behind',
            )
        # A restore that refused and rolled back must leave the pre-restore
        # memory in place; one that silently emptied the store would otherwise
        # exit zero here with nothing to show.
        memory_readback.record_memory_readback(drive, name='post_restore_content', token='zarvintel',
                                        failure_detail='the restored or rolled-back home did not deliver its original memory')

    if not made:
        return True
    # Written after the checkpoint was sealed, so it exists in the live home
    # and nowhere in the checkpoint. Whether it survives the interrupted
    # restore is what tells the two sides apart.
    later = drive.run(
        'remember',
        'The quolvane ledger seals a replica set after the zarvintel handshake.',
    )
    if later.ok:
        # The write committed the record and its projection obligation; the
        # daemon projects it next, so the readback waits for that projection
        # and reports how long it took.
        projected, projected_ok, projected_evidence = (
            memory_readback.memory_search_readback(drive, token='quolvane')
        )
        if not projected_ok:
            drive.retain_for_diagnosis(projected)
        drive.record(
            'post_checkpoint_memory_is_live',
            status=STATUS_PASSED if projected_ok else STATUS_FAILED,
            detail=(
                'the memory written after the checkpoint is readable in the live home'
                if projected_ok
                else 'the memory written after the checkpoint is not in the live home'
            ),
            data=projected_evidence,
            duration_ms=projected_evidence['waited_ms'],
        )
    else:
        # The write itself failed. Asserting the memory live anyway would
        # blame the product for losing a record the harness never wrote.
        drive.step(
            'post_checkpoint_memory_write',
            later,
            required=False,
            proof='a memory written after the checkpoint tells the sides apart',
        )
    return _exercise_interrupted_restore(
        drive,
        checkpoint_dir,
        rollback_token="quolvane" if later.ok else None,
    )


def _exercise_interrupted_restore(
    drive: runner.Runner,
    checkpoint: Path,
    *,
    rollback_token: str | None = None,
) -> bool:
    """Kill a restore with the home torn, then prove automatic convergence.

    The half-second between replacing canonical metadata and replacing the
    project stores is the one window where the home holds two different
    restores at once. An exception thrown here would be caught by the restore's
    own rollback, so the only way to observe the boundary is to kill the
    process at it — which is what the installed package's crashpoint seam is
    for. The claim under test is that status reports the fenced owner and the
    next admitted write converges the exact journal before it runs.
    """
    # The crash is the drill, so its exit is the expected answer here and
    # does not belong in a transcript of children that failed.
    torn = restore_checkpoint(drive, checkpoint, crash_at='restore-meta-replaced')
    drive.record(
        'restore_interrupted_at_the_torn_boundary',
        status=STATUS_PASSED if torn.returncode == 97 else STATUS_NOT_RUN,
        detail=(
            'the restore was killed between the metadata and project halves'
            if torn.returncode == 97
            else f'the crashpoint did not fire; {torn.failure_summary()}'
        ),
        data=torn.receipt_evidence(),
    )
    if torn.returncode != 97:
        drive.receipt.open_claim(
            name='interrupted_restore_recovery',
            status=STATUS_NOT_RUN,
            reason='the restore did not stop at the torn boundary',
        )
        # Nothing was torn, so nothing was left armed.
        return True

    # Status is the read-only operating view. It names the owner and action but
    # does not mutate or expose an internal recovery command.
    fenced = drive.run('status', '--json')
    posture = _json_object(fenced)
    maintenance = (
        posture.get('maintenance') if isinstance(posture, dict) else None
    )
    reported = bool(
        fenced.accepted
        and isinstance(maintenance, dict)
        and maintenance.get('active')
        and maintenance.get('recovery_required')
        and 'store.restore' in str(maintenance.get('operation') or '')
        and maintenance.get('action')
    )
    if not reported:
        drive.retain_for_diagnosis(fenced)
    drive.record(
        'torn_home_is_fenced_not_reported_done',
        status=STATUS_PASSED if reported else STATUS_FAILED,
        detail=(
            'status reports the armed restore barrier and its owner action'
            if reported
            else 'status did not name the interrupted restore and its action'
        ),
        data=fenced.receipt_evidence(),
    )
    # The next admitted write must first converge the exact journal-proven
    # recovery and only then commit its own content.
    trigger = drive.run(
        'remember',
        'The autorestalis marker proves automatic interrupted restore recovery.',
        timeout=900,
    )
    recovered = trigger.accepted
    if not recovered:
        drive.retain_for_diagnosis(trigger)
    drive.record(
        'recovery_applied_on_next_admitted_write',
        status=STATUS_PASSED if recovered else STATUS_FAILED,
        detail=(
            'the next write converged recovery before committing'
            if recovered
            else 'the next write could not converge interrupted restore recovery'
        ),
        data=trigger.receipt_evidence(),
        duration_ms=trigger.duration_ms,
    )
    # The read-back that matters: the pre-checkpoint memory exists on both
    # valid sides, and the post-recovery marker proves the new write landed.
    memory_readback.record_memory_readback(drive, name='recovered_home_holds_governed_state', token='zarvintel',
                                    failure_detail='recovery did not return the memory both valid sides hold')
    if rollback_token is None:
        drive.receipt.open_claim(
            name='interrupted_restore_side_consistency',
            status=STATUS_NOT_RUN,
            reason='no post-checkpoint memory exists to identify the rollback side',
        )
    else:
        memory_readback.record_memory_readback(drive, name='recovered_home_matches_rollback_side', token=rollback_token,
                                        failure_detail='restore recovery did not return the post-checkpoint predecessor memory')
    memory_readback.record_memory_readback(drive, name='post_recovery_write_is_readable', token='autorestalis',
                                    failure_detail='the write that triggered recovery was not delivered afterward')
    settled = drive.run('status', '--json')
    posture = _json_object(settled)
    maintenance = (
        posture.get('maintenance') if isinstance(posture, dict) else None
    )
    cleared = bool(
        settled.accepted
        and isinstance(maintenance, dict)
        and not maintenance.get('active')
        and not maintenance.get('recovery_required')
    )
    if not cleared:
        drive.retain_for_diagnosis(settled)
    drive.record(
        'maintenance_barrier_cleared',
        status=STATUS_PASSED if cleared else STATUS_FAILED,
        detail=(
            'the reported maintenance posture is inactive with nothing owed'
            if cleared
            else 'a maintenance barrier is still reported after recovery'
        ),
        data=settled.receipt_evidence(),
    )
    return cleared
