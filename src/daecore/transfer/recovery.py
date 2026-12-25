"""Recover an interrupted import from its publication journal.

Before the seal, recovery restores the pinned store checkpoint and the index
changes recorded in the journal. While the device is fenced, a fresh process
verifies a sealed publication once. After reopen, its durable proof authorizes
completion even if the person has since changed their memories.
The local forget and agent memory consent ledgers remain under their own writers.
"""
from __future__ import annotations

from pathlib import Path

from daecore import file_probe
from daecore.operations.recovery_contracts import OperationRecoveryPlan, operation_evidence_sha256
from daecore.transfer import journal, verification
from daecore.transfer.contracts import (
    PUBLICATION_JOURNAL_KIND,
    PUBLICATION_OPERATION_TYPE,
    TransferError,
)


class _VerifiedImportPlan(OperationRecoveryPlan):
    """A fresh observation of the job seal and journal, scoped to one recovery decision."""


def _verified_publication_digest(config, home, journal_id, binding, journal_digest, previous) -> str | None:
    from daecore.operations.recovery_contracts import OperationRecoveryError
    from daecore.security.key_material import derive_transfer_key, resolve_master
    from daecore.transfer.import_job import ImportJob

    try:
        master = resolve_master(config=config, home=home)
        with ImportJob.open(home, derive_transfer_key(bytes(master.key)), export_id=binding['export_id'],
                            manifest_digest=binding['manifest_digest'], publication=(binding['operation_id'], journal_id)) as state:
            sealed = state.verified_publication()
            if sealed is None:
                return None
            if (sealed.operation_id, sealed.journal_id, sealed.journal_sha256) != (
                    binding['operation_id'], journal_id, journal_digest):
                raise OperationRecoveryError('the import journal differs from the verified publication; run `daecore doctor -v`')
            digest = operation_evidence_sha256(sealed.evidence())
            if isinstance(previous, _VerifiedImportPlan) and previous.artifact_sha256 == digest:
                return digest
            verification.verify_in_fresh_process(home, expected=sealed.result['publication_identity'],
                                                 payload_bytes=state.manifest.total_bytes,
                                                 projects=tuple(p.original_id for p in state.manifest.projects), scopes=sealed.scopes)
            return digest
    except OperationRecoveryError:
        raise
    except Exception as exc:  # noqa: BLE001 - uncertainty cannot authorize rollback
        raise OperationRecoveryError(f'the import publication could not be verified: {exc}. Run `daecore doctor -v`.') from exc


class _TransferPublicationRecoveryAdapter:
    """Interpret and apply only the rollback snapshot bound to one publication.

    The journal identifies the export whose encrypted local job proves whether the
    publication was recorded. An unsealed publication rolls back. A sealed
    publication stays fenced until its journal and live verification agree.
    """

    @staticmethod
    def requires_journal_recovery(request, *, selected_identity_sha256, recovery_started_fenced, journal_recovery_started):
        from daecore.paths import home

        # Before cutover only work files and checkpoint bookkeeping are written.
        # Neither belongs to the installation identity, which can still prove a safe reopen.
        if request.manifest_phase == 'fenced':
            return False
        if journal_recovery_started or selected_identity_sha256 not in {None, request.frozen_identity_sha256}:
            return True
        return file_probe.path_is_file(
            journal.ROLLBACK_FAMILY.rollback_dir_path(home(), request.journal_id) / 'manifest.json'
        )

    def inspect(self, config, request):
        return self._inspect(config, request, previous=None)

    def reinspect(self, config, plan):
        return self._inspect(config, plan.request, previous=plan)

    @staticmethod
    def _inspect(config, request, *, previous):
        from daecore.operations.recovery_contracts import OperationRecoveryError

        if (
            request.operation_type != PUBLICATION_OPERATION_TYPE
            or request.journal_kind != PUBLICATION_JOURNAL_KIND
        ):
            raise OperationRecoveryError('import recovery lineage is invalid')
        home = _home(config)
        try:
            rollback_dir = journal.ROLLBACK_FAMILY.rollback_dir_path(home, request.journal_id)
            with journal.ROLLBACK_FAMILY.read(home, request.journal_id):
                binding = journal.publication_snapshot(home, rollback_dir, journal_id=request.journal_id).manifest
                artifact_sha256 = journal.ROLLBACK_FAMILY.snapshot_sha256(rollback_dir)
        except TransferError as exc:
            raise OperationRecoveryError(str(exc)) from exc
        # The checkpoint journal can exist before the job is retained. Cutover
        # starts only after retention, and the seal cannot precede cutover.
        verified = None if request.manifest_phase == 'fenced' else _verified_publication_digest(
            config, home, request.journal_id, binding, artifact_sha256, previous)
        if verified is not None:
            return _VerifiedImportPlan(
                request=request,
                disposition='roll_forward',
                resume_phase='cutover',
                expected_identity_sha256=None,
                artifact_sha256=verified,
                reason='the import job recorded a publication that a fresh process verified again',
                verification_mode='post_commit_reobservation',
            )
        return OperationRecoveryPlan(
            request=request,
            disposition='roll_back',
            resume_phase='rollback',
            expected_identity_sha256=request.frozen_identity_sha256,
            artifact_sha256=artifact_sha256,
            reason='the bound import rollback snapshot is complete',
        )

    @staticmethod
    def apply(config, plan, *, operation_context, recovery_fence=None) -> None:
        del recovery_fence
        from daecore.memory.canonical.access_lock import store_access
        from daecore.operations.contract import Authority, Effect
        from daecore.operations.errors import OperationAuthorityError
        from daecore.operations.recovery_contracts import OperationRecoveryError

        if operation_context.descriptor.operation_type != plan.request.operation_type:
            raise OperationRecoveryError('import recovery context belongs to another operation')
        if plan.disposition == 'roll_forward':
            return  # The publication is recorded and verified; nothing is redone.
        home = _home(config)
        rollback_dir = journal.ROLLBACK_FAMILY.rollback_dir_path(home, plan.request.journal_id)
        try:
            operation_context.require(Authority.CANONICAL_STORE, Effect.REPLACE)
            operation_context.require(Authority.INDEX_GENERATION, Effect.REPLACE)
            operation_context.require(Authority.RECOVERY_ARTIFACT, Effect.MUTATE)
            with store_access(home, operation='memory import recovery'), journal.ROLLBACK_FAMILY.read(home, plan.request.journal_id):
                journal.restore_publication_targets(home, rollback_dir, journal_id=plan.request.journal_id)
        except (TransferError, OperationAuthorityError, OSError) as exc:
            raise OperationRecoveryError(f'import recovery could not be completed: {exc}') from exc

    @staticmethod
    def verify(config, plan):
        """Re-observe the installation after a roll-forward keeps the published store."""
        from daecore.daemon.maintenance.identity import capture_installation_identity
        from daecore.daemon.maintenance.verification import installation_identity_sha256
        from daecore.operations.recovery_contracts import OperationRecoveryVerification

        identity_sha256 = installation_identity_sha256(capture_installation_identity(config))
        return OperationRecoveryVerification(identity_sha256, plan.artifact_sha256)

    @staticmethod
    def finalize(config, plan, *, operation_context) -> None:
        from daecore.operations.contract import Authority, Effect
        from daecore.operations.errors import OperationAuthorityError
        from daecore.operations.recovery_contracts import OperationRecoveryError

        if operation_context.descriptor.operation_type != plan.request.operation_type:
            raise OperationRecoveryError('import recovery context belongs to another operation')
        try:
            operation_context.require(Authority.RECOVERY_ARTIFACT, Effect.DESTROY)
        except (TransferError, OperationAuthorityError, OSError) as exc:
            raise OperationRecoveryError(
                f'import recovery snapshot could not be finalized: {exc}'
            ) from exc

    @staticmethod
    def release_verified_work(home: Path, completion):
        return _release_completed_transfer(home, completion)


def _release_completed_transfer(home: Path, completion):
    """Settle the encrypted job and then its rollback preimage under terminal proof."""
    from daecore.operation_files.results import WorkResult
    from daecore.operation_files.work_area import WorkArea
    from daecore.operations.context import current_operation_context
    from daecore.paths import import_job_directory
    from daecore.security.key_material import derive_transfer_key, resolve_master
    from daecore.transfer.completion import finish_job
    from daecore.transfer.import_job import ImportJob, has_retained_job

    journal_id = completion.operation_journal_id
    area = WorkArea(home)
    rollback = journal.ROLLBACK_FAMILY.rollback_dir_path(home, journal_id)
    path = rollback
    try:
        if not file_probe.path_exists(rollback):
            if has_retained_job(area, operation_id=completion.operation_id, journal_id=journal_id):
                return (WorkResult(rollback, 'retained', 'import work exists without its publication journal'),)
            return (journal.ROLLBACK_FAMILY.release(home, journal_id),)
        if area.retention(rollback.parent) == 'ready':
            return (journal.ROLLBACK_FAMILY.release(home, journal_id),)
        with journal.ROLLBACK_FAMILY.read(home, journal_id):
            binding = journal.publication_snapshot(home, rollback, journal_id=journal_id).manifest
        if binding['operation_id'] != completion.operation_id:
            return (WorkResult(rollback, 'retained', 'the journal belongs to another operation'),)
        path = import_job_directory(home, binding['export_id']).parent
        if file_probe.path_exists(path):
            current = current_operation_context()
            if area.retention(path) != 'ready':
                if current and current.descriptor.operation_type == PUBLICATION_OPERATION_TYPE:
                    return (WorkResult(path, 'deferred', 'the import is completing reopening'),)
                key = derive_transfer_key(bytes(resolve_master(home=home).key))
                with ImportJob.open(home, key, export_id=binding['export_id'],
                                    manifest_digest=binding['manifest_digest'], read_only=False,
                                    publication=(completion.operation_id, journal_id)) as state:
                    finish_job(home, state, completion)
            removed = area.collect_released(path, reference=binding['manifest_digest'])
            if removed.status not in {'absent', 'removed'}:
                return (removed,)
        journal.settle_projection(rollback, binding, bytes(resolve_master(home=home).key), undo=False)
        return (journal.ROLLBACK_FAMILY.release(home, journal_id),)
    except Exception as exc:  # noqa: BLE001 - preserve dependencies when their proof is unavailable
        return (WorkResult(path, 'retained', f'import completion cleanup: {exc}'),)


def _home(config) -> Path:
    from daecore.memory.canonical.location import resolve_memory_store_location

    return resolve_memory_store_location(config).home


TRANSFER_PUBLICATION_RECOVERY_ADAPTER = _TransferPublicationRecoveryAdapter()

__all__ = ['TRANSFER_PUBLICATION_RECOVERY_ADAPTER']
