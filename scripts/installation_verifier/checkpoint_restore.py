"""Checkpoint and restore through the installed commands, including a restore killed part-way."""
from __future__ import annotations

from pathlib import Path

from installation_verifier import (
    daemon_readiness,
    memory_readback,
    runner,
    sandbox,
)
from installation_verifier.receipt import (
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


def _checkpoint_written(drive: runner.Runner, checkpoint_dir: Path) -> bool:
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
    return made


def _restore_over_the_live_home(drive: runner.Runner, checkpoint_dir: Path) -> None:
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
    # A restore leaves the service down, so this request starts it.
    daemon_readiness.record_program_connection(drive)
    # A restore that refused and rolled back must leave the pre-restore
    # memory in place; one that silently emptied the store would otherwise
    # exit zero here with nothing to show.
    memory_readback.record_memory_readback(drive, name='post_restore_content', token='zarvintel',
                                    failure_detail='the restored or rolled-back home did not deliver its original memory')


def _write_past_the_checkpoint(drive: runner.Runner) -> str | None:
    """Write a memory only the live home holds; returns its marker once written.

    Written after the checkpoint was sealed, so it exists in the live home and
    nowhere in the checkpoint. Whether it survives the interrupted restore is
    what tells the two sides apart.
    """
    later = drive.run(
        'remember',
        'The quolvane ledger seals a replica set after the zarvintel handshake.',
    )
    if not later.ok:
        # The write itself failed. Asserting the memory live anyway would
        # blame the product for losing a record the harness never wrote.
        drive.step(
            'post_checkpoint_memory_write',
            later,
            required=False,
            proof='a memory written after the checkpoint tells the sides apart',
        )
        return None
    # The write committed the record and its projection obligation; the
    # daemon projects it next, so the readback waits for that projection
    # and reports how long it took.
    projected, projected_ok, projected_evidence = (
        memory_readback.memory_search_readback(drive, token='quolvane')
    )
    if not projected_ok:
        drive.retain_for_diagnosis(projected)
    runner.check(
        drive, 'post_checkpoint_memory_is_live', projected_ok,
        passed='the memory written after the checkpoint is readable in the live home',
        failed='the memory written after the checkpoint is not in the live home',
        data=projected_evidence,
        duration_ms=projected_evidence['waited_ms'],
    )
    return 'quolvane'


def exercise_checkpoint_restore(drive: runner.Runner) -> bool:
    """Checkpoint and restore through the installed console commands.

    Restore is run against the sandbox's own home, and its result is read back
    rather than inferred from the exit status: a restore that returns zero and
    leaves no readable store is the exact failure this step exists to catch.
    """
    checkpoint_dir = drive.box.root / 'checkpoint'
    if not _checkpoint_written(drive, checkpoint_dir):
        return True
    _restore_over_the_live_home(drive, checkpoint_dir)
    return _exercise_interrupted_restore(
        drive,
        checkpoint_dir,
        rollback_token=_write_past_the_checkpoint(drive),
    )


def _maintenance_posture(outcome: runner.Outcome) -> dict | None:
    posture = runner.json_object(outcome)
    maintenance = posture.get('maintenance') if posture is not None else None
    return maintenance if isinstance(maintenance, dict) else None


def _torn_home_is_fenced(drive: runner.Runner) -> None:
    # Status is the read-only operating view. It names the owner and action but
    # does not mutate or expose an internal recovery command.
    fenced = drive.run('status', '--json')
    maintenance = _maintenance_posture(fenced)
    reported = bool(
        fenced.accepted
        and maintenance is not None
        and maintenance.get('active')
        and maintenance.get('recovery_required')
        and 'store.restore' in str(maintenance.get('operation') or '')
        and maintenance.get('action')
    )
    if not reported:
        drive.retain_for_diagnosis(fenced)
    runner.check(
        drive, 'torn_home_is_fenced_not_reported_done', reported,
        passed='status reports the armed restore barrier and its owner action',
        failed='status did not name the interrupted restore and its action',
        data=fenced.receipt_evidence(),
    )


def _next_write_recovers(drive: runner.Runner) -> None:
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
    runner.check(
        drive, 'recovery_applied_on_next_admitted_write', recovered,
        passed='the next write converged recovery before committing',
        failed='the next write could not converge interrupted restore recovery',
        data=trigger.receipt_evidence(),
        duration_ms=trigger.duration_ms,
    )


def _recovered_memory_reads_back(drive: runner.Runner, rollback_token: str | None) -> None:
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


def _barrier_cleared(drive: runner.Runner) -> bool:
    settled = drive.run('status', '--json')
    maintenance = _maintenance_posture(settled)
    cleared = bool(
        settled.accepted
        and maintenance is not None
        and not maintenance.get('active')
        and not maintenance.get('recovery_required')
    )
    if not cleared:
        drive.retain_for_diagnosis(settled)
    return runner.check(
        drive, 'maintenance_barrier_cleared', cleared,
        passed='the reported maintenance posture is inactive with nothing owed',
        failed='a maintenance barrier is still reported after recovery',
        data=settled.receipt_evidence(),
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
    _torn_home_is_fenced(drive)
    _next_write_recovers(drive)
    _recovered_memory_reads_back(drive, rollback_token)
    return _barrier_cleared(drive)
