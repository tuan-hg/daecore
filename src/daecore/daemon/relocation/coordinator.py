"""Move a home under the shared maintenance fence, record its new location, and start Daecore there.

The fence owns daemon shutdown and admission. Once the home is at its new place and verifies, the
coordinator records it as Daecore's location. That record is the commit point: every Daecore program
reads it again each time it looks for the home. Until then the source remains the home and can rebuild
its decoder enrollment. Afterwards the move only finishes forward.
"""
from __future__ import annotations

import os
import sys
import uuid
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from daecore import exception_text, home_pointer
from daecore.daemon.relocation import mover, planning
from daecore.daemon.relocation.outcome import (
    SERVICE_FAILED,
    SERVICE_ON_DEMAND,
    SERVICE_RUNNING,
    RelocatePlan,
    RelocateResult,
)
from daecore.daemon.relocation.state import (
    RelocationStateError,
    normalize_relocation_path,
    relocation_paths_equal,
)
from daecore.home_pointer import HOME_ENV_VAR
from daecore.paths import home as daecore_home


class MoveCommittedError(RelocationStateError):
    """The move is recorded, so it stands, but finishing it here failed; Daecore finishes it when it next starts."""


def restart_daemon(target: Path) -> bool:
    """Use the shared selected-runtime spawn and readiness owner."""
    from daecore.daemon.fence import restart_daemon as restart_current

    if not relocation_paths_equal(target, daecore_home()):
        return False
    return restart_current()


def maintenance_recovery_pending() -> bool:
    """Report whether durable maintenance barriers remain armed."""
    try:
        from daecore.daemon.spawn_guard import maintenance_artifact_spawn_refusal

        return maintenance_artifact_spawn_refusal() is not None
    except Exception:  # noqa: BLE001 -- an unreadable barrier is itself a refusal state
        return True


def _relocation_identity_config(root: Path):
    root = normalize_relocation_path(root)
    return SimpleNamespace(
        repo_root=root,
        memory_root=root / "memory",
        index_path=root / "index.db",
    )


def relocate_home(plan: RelocatePlan, *,
                  copied_bytes: Callable[[int, int], None] | None = None) -> RelocateResult:
    """Move the home as ``plan`` says, under the offline fence, and start Daecore again at the new folder.

    After the location is recorded the move stands: a failure while finishing it raises
    :class:`MoveCommittedError`, and Daecore finishes the move when it next starts. A rename the
    system refuses changed nothing: its recovery undoes the move, and the home is copied instead
    under a new journal (operator ruling, 2026-11-15).
    """
    try:
        return _relocate(plan, copied_bytes)
    except mover.RenameRefused as refused:
        from daecore.daemon.automatic_recovery import (
            AutomaticRecoveryState,
            attempt_automatic_maintenance_recovery,
        )

        # The undo also starts a service it found running, so a copy that cannot go ahead
        # leaves Daecore as it was, and one that can stops it again and restarts it after.
        undone = attempt_automatic_maintenance_recovery()
        if undone.state is not AutomaticRecoveryState.RECOVERED:
            raise RelocationStateError(
                f'the refused rename could not be undone ({undone.reason}); run `daecore status`') from refused
        copying = planning.plan_relocate_home(plan.source, plan.target, method='copy')
        if not copying.allowed:
            return RelocateResult(plan.source, plan.target, False, False,
                                  f'the folder could not be renamed ({refused}), and copying it is not possible: '
                                  f'{copying.reason}', plan=copying, rename_refused=str(refused))
        return replace(_relocate(copying, copied_bytes), rename_refused=str(refused))


def _relocate(plan: RelocatePlan, copied_bytes) -> RelocateResult:
    from daecore.artifact_cleanup import prepare_capacity
    from daecore.daemon.fence import enter_offline_maintenance
    from daecore.daemon.maintenance.records import MaintenancePhase
    from daecore.operations.runtime import domain_operation_scope

    source, target = plan.source, plan.target
    current_home = normalize_relocation_path(daecore_home())
    if not relocation_paths_equal(source, current_home):
        raise RuntimeError(
            "live relocation source must match the active Daecore home; "
            "use --dry-run to inspect an inactive source"
        )
    operation_type = "daecore.cli.store.relocate.apply"
    journal_id = uuid.uuid4().hex
    with domain_operation_scope(operation_type) as operation:
        if not plan.can_attempt():
            return RelocateResult(source, target, False, False, plan.reason, plan=plan)

        def inspect():
            current = planning.plan_relocate_home(source, target, method=plan.method)
            if (current.capacity is not None
                    and replace(current, allowed=plan.allowed, reason=plan.reason, action_hint=plan.action_hint) != plan):
                return replace(current, allowed=False, capacity=None, reason='the approved relocation plan changed',
                               action_hint='Review the current relocation plan and approve it again.')
            return current

        preparation = prepare_capacity(
            source, inspect=inspect,
            fits=lambda current: current.capacity.sufficient if current.capacity is not None else None,
        )
        plan = preparation.after
        if not preparation.allowed or not plan.allowed:
            return RelocateResult(source, target, False, False, plan.reason, plan=plan)
        fence = enter_offline_maintenance(
            _relocation_identity_config(source),
            operation_context=operation,
            operation_journal_kind="home-relocation-v2",
            operation_journal_id=journal_id,
        )
        with fence:
            cutover_started = False

            def before_move() -> None:
                nonlocal cutover_started
                fence.mark_cutover()
                from daecore.operations.contract import Authority, Effect

                for authority, effect in (
                    (Authority.CONFIGURATION, Effect.REPLACE),
                    (Authority.CANONICAL_STORE, Effect.REPLACE),
                    (Authority.INDEX_GENERATION, Effect.REPLACE),
                    (Authority.RUNTIME, Effect.MUTATE),
                    (Authority.RECOVERY_ARTIFACT, Effect.MUTATE),
                ):
                    fence.operation_context.require(authority, effect)
                if sys.platform == 'win32':
                    from daecore.decoder_installation import Installation

                    Installation(source).uninstall(relocating=True)
                fence.release_home_local_daemon_lock()
                cutover_started = True

            try:
                result = (mover.rename_home_payload(plan, before_move=before_move, journal_id=journal_id,
                                              service_was_running=fence.daemon_was_running)
                          if plan.method == 'rename' else
                          mover.move_home_payload(plan, before_move=before_move, journal_id=journal_id,
                                            copied_bytes=copied_bytes,
                                            service_was_running=fence.daemon_was_running))
            except BaseException as exc:
                if not cutover_started and fence.manifest.phase is MaintenancePhase.FENCED:
                    fence.verify_frozen_and_reopen(
                        evidence={
                            "schema_version": 1,
                            "operation_type": operation_type,
                            "journal_id": journal_id,
                            "outcome": "preflight-refused",
                            "error_type": exception_text.type_name(exc),
                        }
                    )
                raise
            if not result.moved:
                fence.verify_frozen_and_reopen(
                    evidence={
                        "schema_version": 1,
                        "operation_type": operation_type,
                        "journal_id": journal_id,
                        "outcome": "preflight-refused",
                    }
                )
                return result

            daemon_was_running = fence.daemon_was_running
            from daecore.daemon.relocation.recovery import finish_committed_move

            def verify_target() -> None:
                """The moved home serves: its runtime can be selected, and the fence records the check."""
                from daecore.daemon.candidate_checks import validate_runtime_candidate
                from daecore.operations.recovery_contracts import operation_evidence_sha256
                from daecore.relay_support.runtime_selection import select_runtime

                fence.daemon_was_running = False
                fence.config = _relocation_identity_config(target)
                selected = select_runtime(target)
                if selected.target is not None:
                    validate_runtime_candidate(selected.target)
                elif selected.managed:
                    raise RelocationStateError(f'the moved runtime cannot be selected: {selected.refusal()}')
                fence.begin_verification(
                    select_captured=True,
                    operation_verification_sha256=operation_evidence_sha256({
                        "schema_version": 1, "operation_type": operation_type, "journal_id": journal_id,
                        "outcome": "home-relocated", "activation_target": str(target),
                    }),
                )

            def started_service() -> str:
                # A disabled Daecore is never moved: the kill switch refuses the command before it starts.
                if not daemon_was_running:
                    return SERVICE_ON_DEMAND
                return SERVICE_RUNNING if restart_daemon(target) else SERVICE_FAILED

            if plan.method == 'rename':
                # The rename recorded the new location at once, which committed the move: from
                # here it only finishes forward, as recovery would, and is checked after.
                try:
                    finish_committed_move(source, journal_id=journal_id)
                    verify_target()
                    fence.reopen()
                except Exception as exc:
                    raise MoveCommittedError(
                        f'the move to {target} is recorded, but finishing it failed ({exc}); '
                        'Daecore finishes it when it next starts'
                    ) from exc
                return replace(result, service=started_service())

            # Until the location is recorded, only this process resolves the target, through
            # its own environment. Otherwise a log write during verification would land in the
            # retired source home. The variable is dropped before any service is started, so
            # nothing inherits an override that outranks the record.
            os.environ[HOME_ENV_VAR] = str(target)
            try:
                # Verify the destination before recording it as the location.
                verify_target()
                try:
                    home_pointer.record_home(target, journal=journal_id)
                except (OSError, RuntimeError, ValueError) as exc:
                    # The record is the commit point, so only what it says now decides: a write
                    # that landed before failing is a finished move.
                    try:
                        committed = home_pointer.moved_by(journal_id) is not None
                    except (OSError, ValueError):
                        committed = False
                    if committed:
                        raise MoveCommittedError(
                            f'the new location was recorded but could not be confirmed ({exc}); '
                            'Daecore finishes the move when it next starts'
                        ) from exc
                    # Returning while still VERIFYING makes the fence arm its
                    # journal-bound rollback. No daemon serves a destination
                    # that is not the recorded location, and the source was
                    # never marked or changed.
                    return replace(
                        result,
                        moved=True,
                        activated=False,
                        recovery_required=True,
                        detail=(
                            f"{result.detail}; the copy is complete but its location could not be "
                            f"recorded ({exc}). Daecore remains closed until recovery sets the copy "
                            "aside and reopens the original home."
                        ),
                    )
            finally:
                os.environ.pop(HOME_ENV_VAR, None)
            # Committed. Everything from here only finishes forward, and recovery repeats it for
            # a move that stops before the fence reopens.
            try:
                finish_committed_move(source, journal_id=journal_id)
                fence.reopen()
            except Exception as exc:
                raise MoveCommittedError(
                    f'the move to {target} is recorded, but finishing it failed ({exc}); '
                    'Daecore finishes it when it next starts'
                ) from exc
            return replace(result, activated=True, service=started_service(),
                           detail=f'copied, verified and recorded {target} as Daecore\'s folder')
