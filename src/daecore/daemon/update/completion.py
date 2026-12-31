"""Finishing an update after its data decision: cleanup, service and the terminal result.

The decision is already durable here, so a failure in this module is reported and can be retried, and never undoes it.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass

from daecore import paths
from daecore.daemon.maintenance.events import measure_update_phases
from daecore.daemon.update import artifacts as update_artifacts
from daecore.daemon.update import journal as update_journal
from daecore.daemon.update import progress as update_progress
from daecore.daemon.update import protocol as update_protocol


def _cleanup_committed(journal: update_journal.Journal):
    from daecore._exclusive_lock import LockHeldError
    from daecore.daemon.runtime_retirement import gc_runtimes
    from daecore.daemon.runtime_switch import emit_flip_event as _emit_flip_event
    from daecore.daemon.runtime_switch import emit_rollback_event as _emit_rollback_event
    from daecore.operation_files.results import WorkError
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect, Initiator
    from daecore.operations.runtime import operation_scope

    state = journal.state
    if not state.get("decided"):
        raise RuntimeError("update cleanup requires a durable domain decision")
    with operation_scope("daecore.internal.runtime.update.cleanup", initiator=Initiator.INTERNAL):
        require_operation_authority(Authority.RECOVERY_ARTIFACT, Effect.DESTROY)
        candidate = journal.candidate
        old = journal.old_runtime
        notes = []
        try:
            from daecore.daemon.runtime import record_runtime_outcome

            record_runtime_outcome(candidate, verified=state['decision'] == 'forward' or candidate == old)
        except OSError as exc:
            notes.append(f'runtime outcome could not be published: {exc}')
        if state['decision'] == 'rollback' and old is not None:
            from daecore.reader_sandbox.activation import enroll_reader

            with enroll_reader(old, warn=update_progress.warn):
                pass
        try:
            # The kit stays until the update has ended: one stopped before then finishes from it, offline too.
            cleanup = update_artifacts.release_preimages(
                paths.home(), journal.directory, names=('preimage', '.preimage-stage'),
            )
            notes.extend(f'{result.path}: {result.reason}' for result in cleanup
                         if result.status not in {'removed', 'absent'})
        except (OSError, WorkError, LockHeldError) as exc:
            notes.append(f'predecessor cleanup refused: {exc}')
        try:
            notes.extend(gc_runtimes(candidate.parent, keep=set()))
        except (OSError, RuntimeError) as exc:
            notes.append(f'runtime cleanup refused: {exc}')
        if state["decision"] == "forward" and not state.get("completion_reported"):
            _emit_flip_event(
                target_version=journal.request["candidate_version"], target_dir=candidate, prior_dir=old
            )
        elif state["decision"] == "rollback" and not state.get("completion_reported"):
            _emit_rollback_event(target_dir=old, prior_dir=candidate)
        journal.record(completion_reported=True, cleanup_notes=list(notes))


def release_recovery_kit(journal: update_journal.Journal) -> None:
    """Remove the recovery kit once the update has ended; housekeeping removes one left behind.

    The update has ended by now, so nothing here may change how it is reported, including
    a refused admission while Doctor holds writes.
    """
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect, Initiator
    from daecore.operations.runtime import operation_scope

    # A refused admission, a held lock and an unproven owner are all RuntimeErrors.
    with contextlib.suppress(OSError, RuntimeError), operation_scope(
        "daecore.internal.runtime.update.cleanup", initiator=Initiator.INTERNAL,
    ):
        require_operation_authority(Authority.RECOVERY_ARTIFACT, Effect.DESTROY)
        update_artifacts.release_preimages(paths.home(), journal.directory, names=('kit',))


@dataclass
class Completion:
    """Post-decision service and cleanup results; the data decision cannot change."""

    restarted: bool = False
    error: str | None = None
    order: int | None = None


def complete_service(journal: update_journal.Journal, timings, *, restart_service: bool) -> Completion:
    """Finish eligible cleanup and restore the selected service, retaining failures."""
    from daecore import term
    from daecore.daemon.runtime_switch import (
        candidate_exe,
        restart_runtime_daemon,
        verify_activated_daemon,
    )
    from daecore.daemon.spawn_guard import user_disabled_spawn_refusal
    from daecore.daemon.uninstall_barrier import uninstall_blocks_startup

    completion = Completion()
    selected_profile = journal.selected_profile
    profile_id = selected_profile["active_profile"] if selected_profile else None
    restarts = (
        restart_service
        and (journal.request["restart_daemon"] or not journal.forward)
        and journal.state.get("daemon_was_running")
        and user_disabled_spawn_refusal() is None
        # Behind a finished uninstall Daecore starts again only from full setup.
        and not uninstall_blocks_startup()
    )
    last = update_progress.RESTART if restarts else update_progress.FINISH
    try:
        update_progress.show(last, 'cleaning up')
        _cleanup_committed(journal)
    except Exception as exc:  # noqa: BLE001 - data is decided; a cleanup failure is reported, never undone
        completion.error = f"update data is decided, but cleanup failed: {term.reason(exc)}"
    if restarts:
        update_progress.show(last, 'waiting until it answers')
        exe = candidate_exe(journal.selected_runtime)
        with measure_update_phases('restart', update_id=journal.id, record=timings):
            completion.restarted = restart_runtime_daemon(exe) and verify_activated_daemon(exe, profile_id)
        if not completion.restarted:
            completion.error = "data update is complete, but Daecore did not start; retry update to restore service"
    return completion


def complete_order(journal: update_journal.Journal, completion: Completion) -> None:
    """Keep an older successful receipt from being trusted when ordering fails."""
    from daecore import term

    completion.order = None
    if not completion.error:
        completion.order = update_artifacts.next_completed_order(paths.home(), journal.directory)
        if completion.order is None:
            # Without an order this receipt cannot prove it is the newest, so
            # the record naming an older receipt must go; recovery stays open
            # until it does.
            try:
                (journal.directory.parent / '.last-committed').unlink(missing_ok=True)
            except OSError as exc:
                completion.error = (f"data update is complete, but an older update record could not be removed "
                                 f"({term.reason(exc)}); retry update to finish")


def _verified_detail(journal: update_journal.Journal) -> str:
    proof = journal.state.get("proof") or {}
    search = "a real search" if proof.get("searched") else "saved files only, no real search"
    reason = f" ({proof['reason']})" if proof.get("reason") else ""
    if journal.state.get("models_reused"):
        return (f"runtime, stored data, and projection verified with {search}{reason}; "
                "models unchanged since the last verified update")
    return f"runtime, models, stored data, and projection verified with {search}{reason}"


def terminal_result(journal: update_journal.Journal, completion: Completion, timings) -> dict:
    """Describe the existing data decision and this attempt's completion truthfully."""
    state = journal.state
    if completion.error:
        status = "committed-incomplete" if journal.forward else "restoration-failed"
    else:
        status = "committed" if journal.forward else "failed-restored"
    result = {
        "id": journal.id,
        "request_sha256": update_protocol.digest(journal.request),
        "status": status,
        "detail": completion.error or state.get("failure") or _verified_detail(journal),
        "daemon_restarted": completion.restarted,
    }
    if result['status'] in update_journal.RESOLVED_RECOVERY:
        result['completed_order'] = completion.order
        if completion.order is None:
            result['detail'] += '; cleanup could not establish the result order, so this receipt is retained'
        if state.get('cleanup_notes'):
            result['detail'] += '; cleanup is pending; automatic maintenance or a later update can retry eligible removals'
    if result['status'] == 'committed':
        result['phase_durations_ms'] = timings
        if state.get('model_fingerprint'):
            result['model_fingerprint'] = state['model_fingerprint']
    return result


__all__ = [
    'Completion',
    'complete_order',
    'complete_service',
    'release_recovery_kit',
    'terminal_result',
]
