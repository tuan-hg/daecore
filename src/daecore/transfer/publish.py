"""Publish the validated contents of an export file into this device’s memory store.

The import command yields its admission to the offline publication operation.
That operation journals the store and index, validates the candidate, and
restores the original state if publication fails before verification is recorded.
The device's forget ledger stays under its existing owner.
"""
from __future__ import annotations

import uuid
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from daecore import exception_text, term
from daecore.time_utils import utc_now
from daecore.transfer import journal
from daecore.transfer.contracts import (
    PUBLICATION_JOURNAL_KIND,
    PUBLICATION_OPERATION_TYPE,
    Progress,
    TransferError,
    TransferRecoveryRequired,
    TransferRefusal,
    silent_progress,
)
from daecore.transfer.export_payload import ExportManifest
from daecore.transfer.import_job import ImportJob, VerifiedPublication
from daecore.transfer.members import REPAIR_DOCTOR
from daecore.transfer.publication import (
    complete_publication,
    plan_publication,
    prepare_publication,
)

REPAIR_STATUS = 'daecore status'


def publish_import(
    config: Any,
    *,
    state: ImportJob,
    master_key: bytes,
    approved_digest: str,
    pairs=(),
    progress: Progress | None = None,
) -> dict[str, Any]:
    """Publish the authenticated file's staged payload as one journaled offline operation.

    Raises :class:`TransferRefusal` when this device refuses before any
    canonical byte changes or after a clean rollback, and
    :class:`TransferRecoveryRequired` when rollback itself failed and the
    installation's recovery owner must finish the job.
    """
    from daecore.daemon.fence import (
        MaintenanceFenceError,
        enter_offline_maintenance,
    )
    from daecore.daemon.maintenance.records import MaintenancePhase
    from daecore.memory.canonical.location import resolve_memory_store_location
    from daecore.operations.contract import Initiator
    from daecore.operations.errors import OperationAuthorityError, OperationRefusedError
    from daecore.operations.runtime import operation_scope, yield_operation_admission

    fence_failures = (MaintenanceFenceError, OperationAuthorityError, OperationRefusedError)

    report = progress or silent_progress
    home = resolve_memory_store_location(config).home
    manifest, digest = state.manifest, state.manifest_digest
    journal_id = uuid.uuid4().hex
    rollback_dir = journal.ROLLBACK_FAMILY.rollback_dir_path(home, journal_id)

    try:
        report('Pausing Daecore', None)
        with yield_operation_admission():
            with operation_scope(
                PUBLICATION_OPERATION_TYPE,
                initiator=Initiator.INTERNAL,
            ) as operation:
                fence = enter_offline_maintenance(
                    config,
                    operation_context=operation,
                    operation_journal_kind=PUBLICATION_JOURNAL_KIND,
                    operation_journal_id=journal_id,
                )
                with fence:
                    try:
                        sealed = _publish_fenced(
                            config,
                            home=home,
                            state=state,
                            manifest=manifest,
                            manifest_digest=digest,
                            master_key=master_key,
                            journal_id=journal_id,
                            rollback_dir=rollback_dir,
                            fence=fence,
                            report=report,
                            approved_digest=approved_digest, pairs=pairs,
                        )
                    except BaseException as exc:
                        if (
                            fence.manifest.phase in {MaintenancePhase.FENCED, MaintenancePhase.ROLLBACK}
                            and not isinstance(exc, TransferRecoveryRequired)
                        ):
                            rolled_back = fence.manifest.phase is MaintenancePhase.ROLLBACK
                            reopen = (
                                fence.verify_current_and_reopen
                                if fence.manifest.phase is MaintenancePhase.FENCED
                                else fence.verify_frozen_and_reopen
                            )
                            report('Resuming Daecore', None)
                            reopen(
                                evidence={
                                    'schema_version': 1,
                                    'operation_type': PUBLICATION_OPERATION_TYPE,
                                    'journal_id': journal_id,
                                    'outcome': (
                                        'preflight-refused'
                                        if fence.manifest.phase is MaintenancePhase.FENCED
                                        else 'rolled-back'
                                    ),
                                    'error_type': exception_text.type_name(exc),
                                },
                            )
                            if rolled_back:
                                state.release(operation_id=fence.manifest.operation_id, journal_id=journal_id)
                        raise
                    report('Resuming Daecore', None)
                    fence.verify_current_and_reopen(
                        evidence=sealed.evidence(),
                    )
    except BaseExceptionGroup as group:
        # Under CLI dispatch the parent admission is yielded for publication
        # and resumed afterwards. When publication left a maintenance barrier
        # behind, that resumption is refused by design and the yield reports
        # both failures together. The child's failure is the one the operator
        # acts on: fence failures become the same typed refusals as below,
        # and every other leaf (typed transfer failure, interrupt, crash)
        # propagates as itself. The closed parent context ends with the
        # command anyway; the remaining cleanup takes no operation authority.
        leaf = _first_leaf(group)
        if isinstance(leaf, fence_failures):
            raise _fence_refusal(state, leaf) from group
        raise leaf from group
    except fence_failures as exc:
        raise _fence_refusal(state, exc) from exc
    return sealed.result


def _first_leaf(group: BaseExceptionGroup) -> BaseException:
    for member in group.exceptions:
        if isinstance(member, BaseExceptionGroup):
            return _first_leaf(member)
        return member
    raise ValueError('exception group without members')


def _fence_refusal(state: ImportJob, exc: BaseException) -> TransferRefusal:
    if state.phase == 'verified':
        # Cutover, verification, and the recorded publication are done; only
        # the fence's reopen failed. The next run finishes from the state.
        return TransferRefusal(
            'reopen_failed',
            f'the saved memories were added and verified, but the maintenance '
            f'fence could not reopen: {exc}. Run the same memory import command '
            'again to finish',
            repair=REPAIR_STATUS,
        )
    return TransferRefusal(
        'publication_refused',
        f'this device could not enter offline maintenance: {exc}',
        repair=REPAIR_STATUS,
    )


def _publish_fenced(
    config: Any,
    *,
    home: Path,
    state: ImportJob,
    manifest: ExportManifest,
    manifest_digest: str,
    master_key: bytes,
    journal_id: str,
    rollback_dir: Path,
    fence: Any,
    report: Progress,
    approved_digest: str,
    pairs,
) -> VerifiedPublication:
    from daecore.backup.checkpoint.contracts import CheckpointError, checkpoint_reference
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
    from daecore.memory.canonical.access_lock import StoreAccessBusyError, store_access
    from daecore.memory.canonical.errors import MemoryStoreLockError
    from daecore.memory.publication import exclusive_publication
    from daecore.operations.contract import Authority, Effect
    from daecore.security.key_material import derive_index_key
    from daecore.storage.index.snapshots import ProjectionUndo
    from daecore.testing.crashpoints import crashpoint

    try:
        with (exclusive_publication(), store_access(home, operation='memory import'),
              journal.ROLLBACK_FAMILY.allocate(home, journal_id) as rollback_work, ExitStack() as resources):
            crashpoint('transfer-before-snapshot')
            report('Rechecking this device’s memories', None)
            plan = plan_publication(config, home=home, state=state, master_key=master_key, at=utc_now(),
                                    selected_scopes=tuple(source for source, _ in pairs))
            if plan.approval_digest(pairs) != approved_digest:
                raise TransferRefusal('preview_changed', 'the memories on this device changed before publication')
            if plan.projects and pairs:
                from daecore.transfer.capacity import check_import_space

                check_import_space(config, home, manifest, master_key, citation_bytes=plan.projects.citation_bytes,
                                   staged=True, collect=False)
            source = plan.source
            if source.manifest != manifest or source.manifest_digest != manifest_digest:
                raise TransferError('the authenticated manifest changed during preparation')

            def copied(done, total):
                report('Copying recovery data', (done, total))
                if done == total:
                    report('Saving a recovery copy', None)

            report('Saving a recovery copy', None)
            try:
                engine = CanonicalCheckpointEngine(home, master_key, on_copy=copied if report is not silent_progress else None)
                checkpoint = engine.ensure_pre_mutation(held_store=fence.store_read)
                if checkpoint is None:
                    raise CheckpointError('no verified recovery copy was created')
            except (CheckpointError, OSError) as exc:
                raise TransferRefusal('checkpoint_unavailable', f'this device could not make a recovery copy: {exc}',
                                      repair=REPAIR_DOCTOR) from exc
            journal.snapshot_publication_targets(
                config, home, rollback_dir,
                journal_id=journal_id,
                export_id=manifest.export_id, manifest_digest=manifest_digest, operation_id=fence.manifest.operation_id,
                checkpoint=checkpoint,
            )
            crashpoint('import-rollback-manifest-sealed')
            undo = resources.enter_context(ProjectionUndo.create(rollback_work, derive_index_key(master_key),
                                                                 fence.manifest.operation_id))
            rollback_work.retain('resumable', reason='maintenance journal may require the recovery checkpoint',
                                 reference=checkpoint_reference(checkpoint.checkpoint_id, checkpoint.manifest_digest))
            state.bind_publication(operation_id=fence.manifest.operation_id, journal_id=journal_id)
            crashpoint('import-checkpoint-pinned')
            try:
                fence.mark_cutover()
                fence.operation_context.require(Authority.CANONICAL_STORE, Effect.REPLACE)
                fence.operation_context.require(Authority.INDEX_GENERATION, Effect.REPLACE)

                report('Adding saved memories', None)
                prepared = resources.enter_context(prepare_publication(
                    config, home=home, state=state, master_key=master_key, plan=plan, pairs=pairs,
                ))
                receipt = complete_publication(
                    config, home=home, master_key=master_key,
                    prepared=prepared, report=report, undo=undo,
                )
                sealed = state.record_verified(
                    operation_id=fence.manifest.operation_id, journal_id=journal_id,
                    journal_sha256=journal.ROLLBACK_FAMILY.snapshot_sha256(rollback_dir), result=receipt,
                    scopes=tuple(source for source, _ in pairs),
                )
                crashpoint('transfer-sealed-pre-reopen')
            except BaseException as exc:
                # SQL may have committed even if record_verified never returned to its caller.
                # Only a positively unsealed job authorizes restoration of its checkpoint.
                if state.verified_publication() is not None:
                    raise
                try:
                    report('Restoring the previous state', None)
                    resources.close()
                    fence.begin_rollback(reason=f'publication did not commit: {term.error_kind(exc)}')
                    journal.restore_publication_targets(home, rollback_dir, journal_id=journal_id)
                except BaseException as rollback_exc:
                    from daecore.operations.rollback_snapshot import rollback_preserved_message

                    raise TransferRecoveryRequired(
                        rollback_preserved_message('memory import', exc, rollback_exc, rollback_dir),
                    ) from rollback_exc
                if not isinstance(exc, Exception):
                    raise
                if isinstance(exc, TransferRefusal):
                    raise
                raise TransferRefusal(
                    'publication_failed',
                    f'adding memories failed and this device’s original store and index were restored: '
                    f'{term.error_kind(exc)}',
                    repair=REPAIR_DOCTOR,
                ) from exc
    except StoreAccessBusyError as exc:
        raise TransferRefusal(
            'destination_busy',
            f'another process holds the memory store on this device: {exc}',
            repair=REPAIR_STATUS,
        ) from exc
    except MemoryStoreLockError as exc:
        # A lock fault before cutover lands here with nothing published; one
        # after cutover is rolled back above and refused as publication_failed.
        raise TransferRefusal(
            'destination_not_ready',
            f'this device could not lock its memory store: {exc}',
            repair=REPAIR_DOCTOR,
        ) from exc
    return sealed
