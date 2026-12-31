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
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

from daecore import exception_text, home_pointer
from daecore.daemon.relocation import mover, planning, recovery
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

if TYPE_CHECKING:
    from daecore.daemon.fence import OfflineMaintenanceFence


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


def _with_room(plan: RelocatePlan) -> tuple[RelocatePlan, bool]:
    """The plan as it stands once approved cleanup made what room it could, and whether it may go ahead."""
    from daecore.artifact_cleanup import prepare_capacity

    def inspect() -> RelocatePlan:
        current = planning.plan_relocate_home(plan.source, plan.target, method=plan.method)
        if (current.capacity is not None
                and replace(current, allowed=plan.allowed, reason=plan.reason, action_hint=plan.action_hint) != plan):
            return replace(current, allowed=False, capacity=None, reason='the approved relocation plan changed',
                           action_hint='Review the current relocation plan and approve it again.')
        return current

    preparation = prepare_capacity(
        plan.source, inspect=inspect,
        fits=lambda current: current.capacity.sufficient if current.capacity is not None else None,
    )
    return preparation.after, preparation.allowed and preparation.after.allowed


def _relocate(plan: RelocatePlan, copied_bytes: Callable[[int, int], None] | None) -> RelocateResult:
    from daecore.daemon.fence import enter_offline_maintenance
    from daecore.operations.runtime import domain_operation_scope

    if not relocation_paths_equal(plan.source, normalize_relocation_path(daecore_home())):
        raise RuntimeError('live relocation source must match the active Daecore home; '
                           'use --dry-run to inspect an inactive source')
    journal_id = uuid.uuid4().hex
    with domain_operation_scope(recovery.OPERATION_TYPE) as operation:
        ready = plan.can_attempt()
        if ready:
            plan, ready = _with_room(plan)
        if not ready:
            return RelocateResult(plan.source, plan.target, False, False, plan.reason, plan=plan)
        fence = enter_offline_maintenance(
            _relocation_identity_config(plan.source),
            operation_context=operation,
            operation_journal_kind=recovery.JOURNAL_KIND,
            operation_journal_id=journal_id,
        )
        with fence:
            return _FencedMove(plan, fence, journal_id).run(copied_bytes)


@dataclass(frozen=True)
class _FencedMove:
    """One approved move under its offline fence, until Daecore runs from the new folder."""

    plan: RelocatePlan
    fence: OfflineMaintenanceFence
    journal_id: str

    def run(self, copied_bytes: Callable[[int, int], None] | None) -> RelocateResult:
        result = self._put_in_place(copied_bytes)
        if not result.moved:
            self.fence.verify_frozen_and_reopen(evidence=self._evidence('preflight-refused'))
            return result
        # Read before the target is verified, which clears it so that only this move starts the service.
        service_was_running = self.fence.daemon_was_running
        if self.plan.method == 'rename':
            # The rename recorded the new location at once, which committed the move: from
            # here it only finishes forward, as recovery would, and is checked after.
            self._finish()
            return replace(result, service=self._start_service(service_was_running))
        unrecorded = self._verify_and_record()
        if unrecorded is not None:
            # Returning while still VERIFYING makes the fence arm its journal-bound rollback. No
            # daemon serves a destination that is not the recorded location, and the source was
            # never marked or changed.
            return replace(result, moved=True, activated=False, recovery_required=True, detail=(
                f'{result.detail}; the copy is complete but its location could not be recorded ({unrecorded}). '
                'Daecore remains closed until recovery sets the copy aside and reopens the original home.'))
        self._finish()
        return replace(result, activated=True, service=self._start_service(service_was_running),
                       detail=f"copied, verified and recorded {self.plan.target} as Daecore's folder")

    def _evidence(self, outcome: str, **details: str) -> dict[str, object]:
        return {'schema_version': 1, 'operation_type': recovery.OPERATION_TYPE, 'journal_id': self.journal_id,
                'outcome': outcome, **details}

    def _put_in_place(self, copied_bytes: Callable[[int, int], None] | None) -> RelocateResult:
        """Copy or rename the home; a move that stops before anything changed reopens Daecore as it was."""
        from daecore.daemon.maintenance.records import MaintenancePhase

        try:
            if self.plan.method == 'rename':
                return mover.rename_home_payload(self.plan, before_move=self._begin_cutover, journal_id=self.journal_id,
                                                 service_was_running=self.fence.daemon_was_running)
            return mover.move_home_payload(self.plan, before_move=self._begin_cutover, journal_id=self.journal_id,
                                           copied_bytes=copied_bytes,
                                           service_was_running=self.fence.daemon_was_running)
        except BaseException as exc:
            if self.fence.manifest.phase is MaintenancePhase.FENCED:  # The cutover never began.
                self.fence.verify_frozen_and_reopen(
                    evidence=self._evidence('preflight-refused', error_type=exception_text.type_name(exc)))
            raise

    def _begin_cutover(self) -> None:
        """Mark the point after which only recovery may undo the move, and let go of the home."""
        from daecore.operations.contract import Authority, Effect

        self.fence.mark_cutover()
        for authority, effect in (
            (Authority.CONFIGURATION, Effect.REPLACE),
            (Authority.CANONICAL_STORE, Effect.REPLACE),
            (Authority.INDEX_GENERATION, Effect.REPLACE),
            (Authority.RUNTIME, Effect.MUTATE),
            (Authority.RECOVERY_ARTIFACT, Effect.MUTATE),
        ):
            self.fence.operation_context.require(authority, effect)
        if sys.platform == 'win32':
            from daecore.reader_sandbox.installation import Installation

            Installation(self.plan.source).uninstall(relocating=True)
        self.fence.release_home_local_daemon_lock()

    def _verify_target(self) -> None:
        """The moved home serves: its runtime can be selected, and the fence records the check."""
        from daecore.daemon.candidate_checks import validate_runtime_candidate
        from daecore.operations.recovery_contracts import operation_evidence_sha256
        from daecore.relay_support.runtime_selection import select_runtime

        target = self.plan.target
        self.fence.daemon_was_running = False
        self.fence.config = _relocation_identity_config(target)
        selected = select_runtime(target)
        if selected.target is not None:
            validate_runtime_candidate(selected.target)
        elif selected.managed:
            raise RelocationStateError(f'the moved runtime cannot be selected: {selected.refusal()}')
        self.fence.begin_verification(
            select_captured=True,
            operation_verification_sha256=operation_evidence_sha256(
                self._evidence('home-relocated', activation_target=str(target))),
        )

    def _verify_and_record(self) -> Exception | None:
        """Verify the copy, then record its location, which commits the move; returns why it was not recorded.

        Until the location is recorded, only this process resolves the target, through its own
        environment. Otherwise a log write during verification would land in the source home. The
        variable is dropped before any service is started, so nothing inherits an override that
        outranks the record.
        """
        os.environ[HOME_ENV_VAR] = str(self.plan.target)
        try:
            self._verify_target()
            return self._record_location()
        finally:
            os.environ.pop(HOME_ENV_VAR, None)

    def _record_location(self) -> Exception | None:
        try:
            home_pointer.record_home(self.plan.target, journal=self.journal_id)
        except (OSError, RuntimeError, ValueError) as exc:
            # The record is the commit point, so only what it says now decides: a write that
            # landed before failing is a finished move.
            try:
                committed = home_pointer.moved_by(self.journal_id) is not None
            except (OSError, ValueError):
                committed = False
            if not committed:
                return exc
            raise MoveCommittedError(f'the new location was recorded but could not be confirmed ({exc}); '
                                     'Daecore finishes the move when it next starts') from exc
        return None

    def _finish(self) -> None:
        """Finish a committed move and reopen; recovery repeats this for a move that stops before then."""
        try:
            recovery.finish_committed_move(self.plan.source, journal_id=self.journal_id)
            if self.plan.method == 'rename':
                self._verify_target()
            self.fence.reopen()
        except Exception as exc:
            raise MoveCommittedError(f'the move to {self.plan.target} is recorded, but finishing it failed ({exc}); '
                                     'Daecore finishes it when it next starts') from exc

    def _start_service(self, was_running: bool) -> str:
        # A disabled Daecore is never moved: the kill switch refuses the command before it starts.
        if not was_running:
            return SERVICE_ON_DEMAND
        return SERVICE_RUNNING if restart_daemon(self.plan.target) else SERVICE_FAILED
