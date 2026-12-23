"""Candidate-owned, journaled convergence for the normal updater.

The predecessor stages bytes and holds update.lock. One candidate process owns
the maintenance fence and all data changes. A durable request binds that process
to its installed payload; recovery dispatches to those same bytes before taking
any maintenance authority. No operation context crosses the process boundary.

This module is that process's run: prepare, do the fenced work or resume it, and finish.
"""
from __future__ import annotations

import contextlib
import sys

from daecore import paths
from daecore._exclusive_lock import lock_fault
from daecore.daemon.maintenance.events import measure_update_phases, measure_update_step
from daecore.daemon.update import artifacts as update_artifacts
from daecore.daemon.update import completion as update_completion
from daecore.daemon.update import convergence as update_convergence
from daecore.daemon.update import journal as update_journal
from daecore.daemon.update import progress as update_progress
from daecore.daemon.update import protocol as update_protocol
from daecore.daemon.update import recovery as update_recovery
from daecore.daemon.update import rollback as update_rollback
from daecore.daemon.update.protocol import PROTOCOL_VERSION


def _names_its_repair(exc: BaseException | None) -> bool:
    """Whether a refused pause already says what cures it, which stopping Daecore does not."""
    from daecore.daemon.maintenance.identity import UnreadableIndexError
    from daecore.daemon.maintenance_client import UnprovenDaemonError

    while exc is not None and not isinstance(exc, (UnprovenDaemonError, UnreadableIndexError)):
        exc = exc.__cause__
    return exc is not None


def _refuse_unstarted(journal: update_journal.Journal, summary: str, exc: BaseException, *,
                      repair: str | None = None) -> None:
    """Record an update that failed before maintenance changed anything, and leave no pending update.

    A failed coordination lock's own text names its repair, so every screen that shows the detail shows it;
    ``repair``, which cannot cure such a fault, is then left out.
    """
    from daecore import term

    fault = lock_fault(exc)
    reason = term.reason(fault or exc)
    if summary.startswith("Daecore ") and reason.startswith("Daecore "):
        reason = "it " + reason.removeprefix("Daecore ")
    result = {"id": journal.id, "request_sha256": update_protocol.digest(journal.request), "status": "failed",
              "detail": f"{summary}: {reason}", "daemon_restarted": False,
              "completed_order": update_artifacts.next_completed_order(paths.home(), journal.directory)}
    if repair is not None and fault is None:
        result["repair"] = repair
    update_protocol.write_record(journal.directory / "result.json", result)
    with contextlib.suppress(OSError):
        from daecore.daemon.runtime import record_runtime_outcome

        if journal.request['candidate'] != journal.request['old_runtime']:
            record_runtime_outcome(journal.candidate, verified=False)
    update_journal.active_path().unlink()


def _prepare_acceleration(journal: update_journal.Journal) -> None:
    from daecore.inference.accelerator import ensure_runtime_provider, runtime_install_plan

    update_progress.progress_stage("Preparing acceleration support")
    selected, _, _, _ = update_convergence.select_profile(journal)
    ensure_runtime_provider(
        runtime_install_plan(selected.mode), python_executable=sys.executable,
        allow_install=journal.replaces_runtime,
    )
    if journal.request['explicit_accelerator'] and journal.request['requested_mode'] == 'auto':
        # Keep the verified choice through the second hardware read. The first fenced
        # predecessor capture persists it for recovery. A rejected entry stays unstarted.
        journal.state['verified_auto_profile'] = selected.profile_id


def _prepare_execution(journal: update_journal.Journal, status):
    """Resolve configuration and provider support before any new maintenance entry."""
    from daecore.config import resolve_daemon_authority

    try:
        config, authority = resolve_daemon_authority('exact')
        from daecore.inference.memory_budget import pin_gpu_reserve_mb

        pin_gpu_reserve_mb(config.resources.gpu_reserve_mb)
        configuration_sha256 = authority.content_sha256 if authority.path is not None else None
        if not status.active and not journal.state.get("decided"):
            if (blocker := update_convergence.rebuild_blocker(config)) is not None:
                problem, fix = blocker
                _refuse_unstarted(journal, "the search index cannot be rebuilt for this version",
                                  RuntimeError(problem), repair=f"{fix}, then run `daecore update`")
                return
            _prepare_acceleration(journal)
    except Exception as exc:
        if status.active or journal.state != {"schema": PROTOCOL_VERSION, "decision": "forward"}:
            raise
        # No maintenance entry, predecessor capture or live mutation began.
        # Retrying an immutable failing accelerator/config request must not
        # prevent the next ordinary update from selecting a working request.
        _refuse_unstarted(journal, "update preparation failed before maintenance", exc)
        return
    return config, configuration_sha256


def _undo_cause(state: dict, *, starting: bool) -> str | None:
    """Why an undecided update is undone instead of finished, or None when it is not."""
    if state.get("decided"):
        return None
    if not state.get("preimage_sha256"):
        return state.get("failure") or "the update stopped before it changed anything"
    if starting and state.get("decision") == "forward":
        return (f"{state.get('failure') or 'the update was interrupted'}; Daecore restored the previous "
                "version while starting instead of finishing it; run `daecore update` to try again")
    return None


def _record_stopped_service(journal: update_journal.Journal) -> None:
    """Record the service an entry stopped before it captured its predecessor.

    Recovery leaves service start to this update and removes the manifest, the only other record of it.
    """
    from daecore.daemon.maintenance.manifest import read_maintenance_manifest

    manifest = read_maintenance_manifest()
    if manifest is None or manifest.operation_journal_id != journal.id or not manifest.daemon_was_running:
        return
    if journal.state.get("daemon_was_running") is not True:
        journal.record(daemon_was_running=True)


def _recover_or_compensate(config, journal: update_journal.Journal) -> None:
    from daecore import term
    from daecore.daemon.recovery import recover_offline_maintenance

    # Already inside the selected candidate: call the central adoption
    # owner directly; automatic dispatch must never recursively spawn us.
    try:
        recover_offline_maintenance(config, apply=True, restart_daemon=False)
    except Exception as exc:
        failed = update_journal.read_state(journal.directory)
        if failed.get("decided") or failed["decision"] == "rollback":
            raise
        # The first recovery fence has closed without reopening. Record
        # compensation, then obtain a NEW adjudication bound to rollback;
        # never change a disposition inside an already adjudicated plan.
        update_progress.show_failure(exc)
        failed.update(decision="rollback", failure=term.reason(exc))
        update_protocol.write_record(journal.directory / "state.json", failed)
        recover_offline_maintenance(config, apply=True, restart_daemon=False)


def _recover_interrupted(config, journal: update_journal.Journal, *, restart_service: bool) -> bool:
    """Resume the existing fence, returning whether it undid an entry that changed nothing.

    A caller that does not restart the service is the service starting up. It
    restores the previous version of an undecided update instead of finishing
    it: the forward work can take minutes, longer than a start may wait.
    """
    update_progress.progress_stage("Recovering the interrupted update")
    if (cause := _undo_cause(journal.state, starting=not restart_service)) is not None:
        journal.record(decision="rollback", failure=cause)
    if journal.state.get("decision") == "rollback" and journal.state.get("failure"):
        # The interrupted run's cause, told once on this run's screen.
        update_progress.show_failure(RuntimeError(journal.state["failure"]))
    _record_stopped_service(journal)
    _recover_or_compensate(config, journal)
    # An interrupted entry may be safely aborted by the central owner before a
    # domain transaction existed; the update is then closed, not started again.
    return not update_journal.read_state(journal.directory).get("decided")


def _restart_stopped_service(journal: update_journal.Journal) -> None:
    from daecore.daemon import fence
    from daecore.daemon.spawn_guard import user_disabled_spawn_refusal

    if journal.state.get("daemon_was_running") is not True or fence.restart_daemon():
        return
    if user_disabled_spawn_refusal() is None:
        raise RuntimeError("the interrupted update was cleared, but Daecore did not restart; retry the update")


def _close_undone_update(journal: update_journal.Journal, *, restart_service: bool) -> bool:
    """Close an update whose interrupted entry recovery undid before it changed anything.

    With no maintenance active, an undecided journal without a captured
    predecessor is an entry recovery cleared, in this run or in one that died
    before closing it. Recovery never starts the whole update again: that takes
    minutes, which a starting service cannot wait for, so the result names
    ``daecore update`` instead. The service that entry stopped comes back
    first, and the journal forgets it only afterwards, so a run that dies here
    still owes the start. A caller that is the starting service gets no second
    one. Returns whether there was such an update.
    """
    state = journal.state
    unstarted = {"schema": PROTOCOL_VERSION, "decision": "forward"}
    if state.get("decided") or state.get("preimage_sha256") or state == unstarted:
        return False
    if restart_service:
        _restart_stopped_service(journal)
    journal.state = unstarted
    journal.save()
    cause = RuntimeError(state.get("failure") or "the update stopped before it changed anything")
    _refuse_unstarted(journal, "the interrupted update was undone before it changed anything", cause,
                      repair="daecore update")
    return True


def _run_fenced_update(config, journal: update_journal.Journal, configuration_sha256, timings) -> bool:
    """Keep convergence, compensation, decision persistence and reopening under one fence."""
    from daecore import term
    from daecore.config import ConfigError
    from daecore.daemon.fence import enter_offline_maintenance
    from daecore.daemon.maintenance.identity import HeldReads
    from daecore.daemon.maintenance.status import read_maintenance_status
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    update_progress.progress_stage("Pausing Daecore and waiting for active work to finish")
    with (
        operation_scope(update_protocol.OPERATION, initiator=Initiator.INTERNAL) as operation,
        measure_update_phases('fence_entry', update_id=journal.id, record=timings) as next_phase,
    ):
        try:
            fence = enter_offline_maintenance(
                config,
                operation_context=operation,
                operation_journal_kind=update_protocol.JOURNAL_KIND,
                operation_journal_id=journal.id,
                update_read_measurement=update_artifacts.update_read_measurement(paths.home()),
            )
        except Exception as exc:
            unstarted = update_journal.read_state(journal.directory) == {
                "schema": PROTOCOL_VERSION, "decision": "forward",
            }
            if read_maintenance_status().active:
                if unstarted:
                    # The entry stays for recovery. Keep its cause, which recovery
                    # then reports when it undoes the entry and closes the update.
                    with contextlib.suppress(OSError):
                        journal.record(failure=term.reason(exc))
                raise
            if not unstarted:
                raise
            # Daecore refused to pause and nothing began: like a failure
            # before maintenance, report it and leave no pending update.
            _refuse_unstarted(journal, "Daecore could not be paused safely", exc,
                              repair=None if _names_its_repair(exc) else "daecore disable, then daecore update")
            return False
        fence.restart_on_reopen = False
        next_phase('checkpoint_revalidation' if journal.state.get('preimage_sha256')
                   else 'fence_to_checkpoint_manifest')
        held_reads = HeldReads()
        with fence:
            try:
                if configuration_sha256 != fence.manifest.frozen_identity.config_sha256:
                    raise ConfigError('configuration changed during update preparation; retry the update')
                update_convergence.converge(config, journal, fence, next_phase=next_phase, held_reads=held_reads)
            except Exception as exc:  # noqa: BLE001 - any convergence failure rolls the update back
                update_progress.show_failure(exc)
                next_phase('rollback')
                journal.reload()
                journal.record(decision="rollback", failure=term.reason(exc))
                update_rollback.roll_back(config, journal, fence)
            # Persist the domain decision BEFORE selected identity can
            # authorize reopening. Recovery of VERIFYING may select that
            # identity without calling the domain adapter again.
            update_recovery.record_decision(journal)
            evidence = {"update": journal.id, "decision": journal.state["decision"]}
            update_progress.progress_stage("Verifying that Daecore can reopen safely")
            with measure_update_step('reopen', update_id=journal.id):
                if journal.forward:
                    fence.verify_current_and_reopen(evidence=evidence, held_reads=held_reads)
                else:
                    fence.verify_frozen_and_reopen(evidence=evidence)
    return True


def _finish_execution(config, journal: update_journal.Journal, timings, *, restart_service: bool) -> None:
    """Finish service and evidence after reopening, without replaying historical data work."""
    if journal.forward:
        update_convergence.verify_candidate(config, journal, check_data=False)
    else:
        update_rollback.verify_predecessor(journal)
    completion = update_completion.complete_service(journal, timings, restart_service=restart_service)
    update_completion.complete_order(journal, completion)
    result = update_completion.terminal_result(journal, completion, timings)
    update_protocol.write_record(journal.directory / "result.json", result)
    if result['status'] == 'committed' and completion.order is not None:
        # Without this record the next update only stays offline and tests
        # its models in full; it never revokes this success. A record left
        # naming an older receipt is never trusted: its order is older.
        with contextlib.suppress(OSError, RuntimeError):
            update_protocol.write_record(journal.directory.parent / '.last-committed', journal.id)
    if not completion.error:
        update_journal.active_path().unlink()
        (paths.home() / "runtime" / "current.rollback").unlink(missing_ok=True)
        update_completion.release_recovery_kit(journal)


def _execute(request, directory, *, restart_service: bool = True):
    """Run preparation, fenced work and post-decision completion in their ownership order."""
    from daecore.daemon.maintenance.status import read_maintenance_status

    journal = update_journal.Journal.open(request, directory)
    status = read_maintenance_status()
    if not status.active and _close_undone_update(journal, restart_service=restart_service):
        return
    timings: dict[str, float] = {}
    prepared = _prepare_execution(journal, status)
    if prepared is None:
        return
    config, configuration_sha256 = prepared
    if status.active:
        if _recover_interrupted(config, journal, restart_service=restart_service):
            return _execute(request, directory, restart_service=restart_service)
    elif not journal.state.get("decided"):
        if not _run_fenced_update(config, journal, configuration_sha256, timings):
            return
    journal.reload()
    _finish_execution(config, journal, timings, restart_service=restart_service)


def _dispatched_update(arguments: list[str]) -> tuple[str, bool]:
    """The update a live predecessor handed over, and whether this process restarts the service."""
    from daecore.daemon.update.ownership import update_owner_is_live

    args = list(arguments)
    restart_service = not (len(args) == 4 and args[-1] == "--defer-service-start")
    if not restart_service:
        args.pop()
    if len(args) != 3:
        raise RuntimeError("candidate continuation requires a request and live parent custody")
    journal_id, pid_text, start = args
    if not update_owner_is_live(int(pid_text), start):
        raise RuntimeError("update parent custody is no longer live or does not hold the OS update lock")
    return journal_id, restart_service


def run_candidate(arguments: list[str]) -> int:
    """Carry out the update a predecessor dispatched to this candidate (the ``update`` entry of daecore.entry).

    ``arguments`` are the journal id, the predecessor's process id and start identity, and
    ``--defer-service-start`` when the predecessor restarts the daemon itself.
    """
    from daecore import term
    from daecore.held_lock import acquire_held_lock

    journal_id, restart_service = _dispatched_update(arguments)
    executor = acquire_held_lock(update_journal.executor_lock_path())
    if executor is None:
        raise RuntimeError("the update candidate is already executing")
    with executor:
        # Indexing writes to stderr, while model preparation writes to stdout.
        # This dedicated CLI worker has no stdout data protocol: its result is
        # journaled. Give both existing renderers one stream and one child row;
        # captured output uses the same child flow, so only problems print.
        flow = term.ChildFlow(stream=sys.stderr)
        with contextlib.redirect_stdout(sys.stderr), flow:
            update_progress.progress_stage("Checking the prepared update")
            try:
                request, directory = update_journal.read_request(journal_id, executing=True)
                _execute(request, directory, restart_service=restart_service)
            except Exception as exc:  # noqa: BLE001 - the journal keeps recovery; the screen gets one cause
                update_progress.show_failure(exc)
                return 1
    return 0
