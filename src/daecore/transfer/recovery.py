"""Recover an interrupted import from its publication journal.

The bound snapshot restores the device's previous store and index after a
failure before publication is recorded. A recorded publication is kept only
after a fresh process verifies it again. The local forget and agent memory
consent ledgers are never written by import or its recovery.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from daecore import disk_capacity, file_probe
from daecore.operations.rollback_snapshot import (
    RollbackSnapshot,
    RollbackSnapshotFamily,
    SnapshotLayout,
)
from daecore.transfer import verification
from daecore.transfer.contracts import (
    DISK_SAFETY_MARGIN_BYTES,
    PUBLICATION_JOURNAL_KIND,
    PUBLICATION_OPERATION_TYPE,
    TransferError,
)
from daecore.tree_copy import remove_control_file

ROLLBACK_FAMILY = RollbackSnapshotFamily(
    label='transfer',
    operation_type=PUBLICATION_OPERATION_TYPE,
    error=TransferError,
)
#: What publication may change: every numbered index generation (or the single
#: served index when none exists), its pointer and activation marker, and the
#: projects tree. The journal also identifies the export file being published.
_PUBLICATION_LAYOUT = SnapshotLayout(
    rows=('index', 'index_generations', 'index_control'),
    trees=('projects',),
)


def import_storage_requirements(config: Any, home: Path, incoming_bytes: int) -> list[tuple[Path, int]]:
    """Budget import staging and rollback on the volumes that hold the copies."""
    from daecore.storage.database import database_family_paths
    from daecore.storage.index.generations import numeric_generations
    from daecore.storage.index.pointer import (
        generation_activation_marker,
        pointer_path,
        resolve_index_path,
    )

    home_paths: list[Path] = []
    index_paths: list[Path] = []
    index_probe: Path | None = None
    index_base = getattr(config, 'index_path', None)
    if index_base:
        base = Path(index_base)
        index_probe = base.parent
        generations = [path for _number, path in numeric_generations(base)]
        if generations:
            for generation in generations:
                index_paths.extend(database_family_paths(generation))
        else:
            index_paths.extend(database_family_paths(resolve_index_path(base)))
        index_paths.extend((pointer_path(base), generation_activation_marker(base)))
    projects = Path(home) / 'projects'
    if file_probe.path_is_dir(projects):
        home_paths.extend(entry for entry in file_probe.path_rglob(projects, '*') if file_probe.path_is_file(entry))

    # Both source families land in the home-owned rollback work group. Index
    # SQL snapshots may hold their destination main and WAL together; shared
    # payloads remain pinned in place. The later index build has its own demand.
    rollback_bytes = (disk_capacity.logical_file_bytes(home_paths)
                      + 3 * disk_capacity.logical_file_bytes(index_paths))
    requirements = [(home, incoming_bytes + rollback_bytes + DISK_SAFETY_MARGIN_BYTES)]
    if index_probe is not None:
        requirements.append((index_probe, incoming_bytes + DISK_SAFETY_MARGIN_BYTES))
    return requirements


def snapshot_publication_targets(
    config: Any,
    home: Path,
    rollback_dir: Path,
    *,
    journal_id: str,
    export_id: str,
    manifest_digest: str,
    operation_id: str,
) -> Path:
    """Journal everything publication may change so rollback is exact.

    The journal binds the import and manifest it publishes so recovery can tell a
    sealed publication (roll forward) from an unfinished one (roll back).
    """
    from daecore.storage.index.generations import numeric_generations
    from daecore.storage.index.pointer import (
        generation_activation_marker,
        pointer_path,
        resolve_index_path,
    )
    from daecore.storage.index.snapshots import snapshot_family

    index_base = getattr(config, 'index_path', None)
    base = Path(index_base) if index_base else None
    capture = ROLLBACK_FAMILY.capture(
        rollback_dir, _PUBLICATION_LAYOUT, journal_id=journal_id, owner_home=home,
        fields={'export_id': export_id, 'manifest_digest': manifest_digest, 'operation_id': operation_id, 'index_base': None if base is None else str(base)},
    )
    if base is not None:
        generations = [path for _number, path in numeric_generations(base)]
        for generation in generations:
            capture.record('index_generations', snapshot_family(generation, capture.section('index_generations')))
        if not generations:
            capture.record('index', snapshot_family(resolve_index_path(base), capture.section('index')))
        capture.copy_files('index_control', (pointer_path(base), generation_activation_marker(base)))
    capture.copy_tree('projects', Path(home) / 'projects')
    return capture.seal()


def publication_snapshot(home: Path, rollback_dir: Path, *, journal_id: str) -> RollbackSnapshot:
    """Load a sealed publication snapshot, bound to its import and maintenance operation."""
    snapshot = ROLLBACK_FAMILY.load(rollback_dir, _PUBLICATION_LAYOUT, journal_id=journal_id, owner_home=home)
    from daecore.relay_support.protocol import is_lower_hex

    if any(not is_lower_hex(snapshot.manifest.get(name), length) for name, length in
           (('export_id', 32), ('manifest_digest', 64), ('operation_id', 32))):
        raise TransferError('the import journal has an invalid publication binding')
    index_base = snapshot.manifest.get('index_base')
    if index_base is not None and not isinstance(index_base, str):
        raise TransferError('import recovery journal index base is invalid')
    return snapshot


def restore_publication_targets(home: Path, rollback_dir: Path, *, journal_id: str) -> None:
    """Put back everything publication may have changed, starting with the index."""
    from daecore.storage.index.snapshots import restore_families

    snapshot = publication_snapshot(home, rollback_dir, journal_id=journal_id)
    if snapshot.manifest['index_base']:
        _remove_current_generations(Path(snapshot.manifest['index_base']))
    for section in ('index_generations', 'index'):
        restore_families(snapshot.rows(section), snapshot.section(section))
    snapshot.restore_files('index_control')
    snapshot.restore_tree('projects')


def _remove_current_generations(base: Path) -> None:
    """Remove every generation publication may have added; the snapshot restores its predecessors."""
    from daecore.storage.database import database_family_paths
    from daecore.storage.index.generations import (
        numeric_generations,
        orphaned_generation_sidecars,
    )

    for _number, generation in numeric_generations(base):
        for candidate in reversed(database_family_paths(generation)):
            remove_control_file(candidate)
    for candidate in orphaned_generation_sidecars(base):
        remove_control_file(candidate)


def _publication_recorded(config, home, journal_id, binding) -> bool:
    from daecore.security.key_material import derive_transfer_key, resolve_master
    from daecore.transfer.import_job import ImportJob

    try:
        master = resolve_master(config=config, home=home)
        with ImportJob.open(home, derive_transfer_key(bytes(master.key)), export_id=binding['export_id'],
                            manifest_digest=binding['manifest_digest']) as state:
            sealed = state.verified_publication()
            if sealed is None or (sealed.operation_id, sealed.journal_id) != (binding['operation_id'], journal_id):
                return False
            verification.verify_in_fresh_process(home, expected=sealed.result['publication_identity'],
                                                 payload_bytes=state.manifest.total_bytes)
            return True
    except Exception:  # noqa: BLE001 - unreadable or unverified publication requires rollback
        return False


class _TransferPublicationRecoveryAdapter:
    """Interpret and apply only the rollback snapshot bound to one publication.

    The journal identifies the export whose encrypted local job proves whether the
    publication was recorded. A recorded, verified publication is kept;
    anything else rolls back.
    """

    @staticmethod
    def inspect(config, request):
        from daecore.operations.recovery_contracts import (
            OperationRecoveryError,
            OperationRecoveryPlan,
        )

        if (
            request.operation_type != PUBLICATION_OPERATION_TYPE
            or request.journal_kind != PUBLICATION_JOURNAL_KIND
        ):
            raise OperationRecoveryError('import recovery lineage is invalid')
        home = _home(config)
        try:
            rollback_dir = ROLLBACK_FAMILY.rollback_dir_path(home, request.journal_id)
            with ROLLBACK_FAMILY.read(home, request.journal_id):
                binding = publication_snapshot(home, rollback_dir, journal_id=request.journal_id).manifest
                artifact_sha256 = ROLLBACK_FAMILY.snapshot_sha256(rollback_dir)
        except TransferError as exc:
            raise OperationRecoveryError(str(exc)) from exc
        if _publication_recorded(config, home, request.journal_id, binding):
            return OperationRecoveryPlan(
                request=request,
                disposition='roll_forward',
                resume_phase='cutover',
                expected_identity_sha256=None,
                artifact_sha256=artifact_sha256,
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
        rollback_dir = ROLLBACK_FAMILY.rollback_dir_path(home, plan.request.journal_id)
        try:
            operation_context.require(Authority.CANONICAL_STORE, Effect.REPLACE)
            operation_context.require(Authority.INDEX_GENERATION, Effect.REPLACE)
            operation_context.require(Authority.RECOVERY_ARTIFACT, Effect.MUTATE)
            with store_access(home, operation='memory import recovery'), ROLLBACK_FAMILY.read(home, plan.request.journal_id):
                restore_publication_targets(home, rollback_dir, journal_id=plan.request.journal_id)
        except (TransferError, OperationAuthorityError, OSError) as exc:
            raise OperationRecoveryError(f'import recovery could not be completed: {exc}') from exc

    @staticmethod
    def verify(config, plan):
        """Re-observe the installation after a roll-forward keeps the published store."""
        from daecore.daemon.maintenance.identity import capture_installation_identity
        from daecore.daemon.maintenance.verification import installation_identity_sha256
        from daecore.operations.recovery_contracts import (
            OperationRecoveryVerification,
            operation_evidence_sha256,
        )
        from daecore.transfer.completion import recovery_publication_evidence

        identity_sha256 = installation_identity_sha256(capture_installation_identity(config))
        evidence = operation_evidence_sha256(recovery_publication_evidence(
            plan.request.journal_id, plan.evidence_sha256, identity_sha256,
        ))
        return OperationRecoveryVerification(identity_sha256, evidence)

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
    from daecore.operation_files import WorkArea, WorkResult
    from daecore.operations.context import current_operation_context
    from daecore.paths import import_job_directory
    from daecore.security.key_material import derive_transfer_key, resolve_master
    from daecore.transfer.completion import finish_job
    from daecore.transfer.import_job import ImportJob, has_retained_job

    journal = completion.operation_journal_id
    area = WorkArea(home)
    rollback = ROLLBACK_FAMILY.rollback_dir_path(home, journal)
    path = rollback
    try:
        if file_probe.path_exists(rollback.parent) and area.retention(rollback.parent) == 'ready':
            return (ROLLBACK_FAMILY.release(home, journal),)
        if not file_probe.path_exists(rollback):
            if has_retained_job(area):
                return (WorkResult(rollback, 'retained', 'import work exists without its publication journal'),)
            return (ROLLBACK_FAMILY.release(home, journal),)
        with ROLLBACK_FAMILY.read(home, journal):
            binding = publication_snapshot(home, rollback, journal_id=journal).manifest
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
                                    manifest_digest=binding['manifest_digest'], read_only=False) as state:
                    finish_job(home, state, completion)
            removed = area.collect_released(path, reference=binding['manifest_digest'])
            if removed.status not in {'absent', 'removed'}:
                return (removed,)
        return (ROLLBACK_FAMILY.release(home, journal),)
    except Exception as exc:  # noqa: BLE001 - preserve dependencies when their proof is unavailable
        return (WorkResult(path, 'retained', f'import completion cleanup: {exc}'),)


def _home(config) -> Path:
    from daecore.memory.canonical.location import resolve_memory_store_location

    return resolve_memory_store_location(config).home


TRANSFER_PUBLICATION_RECOVERY_ADAPTER = _TransferPublicationRecoveryAdapter()

__all__ = [
    'ROLLBACK_FAMILY',
    'TRANSFER_PUBLICATION_RECOVERY_ADAPTER',
    'publication_snapshot',
    'import_storage_requirements',
    'restore_publication_targets',
    'snapshot_publication_targets',
]
