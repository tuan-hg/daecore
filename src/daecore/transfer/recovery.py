"""Journal-led recovery for an interrupted destination publication.

Publication starts from an empty destination. Before permanent exclusion
decisions are accepted, the bound snapshot can restore that emptiness. Once
the encrypted request records acceptance, recovery preserves the decisions and
finishes the same staged publication. A recorded, verified publication also
rolls forward. Unreadable acceptance state never authorizes rollback.

Transfer never writes the destination's native-source consent, so the consent
ledger is not a rollback target: its bytes are unchanged through success,
refusal, rollback, and crash recovery alike.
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
#: projects tree. The journal also names the request it publishes.
_PUBLICATION_LAYOUT = SnapshotLayout(
    rows=('index', 'index_generations', 'index_control'),
    trees=('projects',),
)


def receive_storage_requirements(config: Any, home: Path, incoming_bytes: int) -> list[tuple[Path, int]]:
    """Budget receive staging and rollback on the volumes that receive the copies."""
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
    request_id: str,
) -> Path:
    """Journal everything publication may change so rollback is exact.

    The journal names the receive request it publishes so recovery can tell a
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
        fields={'request_id': request_id, 'index_base': None if base is None else str(base)},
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
    """Load a sealed publication snapshot, which must name its receive request."""
    snapshot = ROLLBACK_FAMILY.load(rollback_dir, _PUBLICATION_LAYOUT, journal_id=journal_id, owner_home=home)
    request_id = snapshot.manifest.get('request_id')
    if not isinstance(request_id, str) or not request_id:
        raise TransferError('transfer recovery journal names no receive request')
    index_base = snapshot.manifest.get('index_base')
    if index_base is not None and not isinstance(index_base, str):
        raise TransferError('transfer recovery journal index base is invalid')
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


def _publication_recorded(config: Any, home: Path, request_id: str) -> bool:
    """Whether the request's encrypted state records a completed publication.

    The plaintext receipt file is derived state and proves nothing on its
    own; only the encrypted request state written together with the
    published phase does. Any state that cannot be opened proves no
    publication, so recovery restores the snapshot.
    """
    from daecore.security.key_material import (
        KeyMaterialUnavailableError,
        derive_transfer_key,
        resolve_master,
    )
    from daecore.transfer.completion import recorded_receipt
    from daecore.transfer.contracts import TransferRefusal
    from daecore.transfer.request import PHASE_PUBLISHED, ReceiveRequestState

    try:
        master = resolve_master(config=config, home=home)
        state = ReceiveRequestState.open(home, derive_transfer_key(bytes(master.key)), request_id, read_only=True)
    except (KeyMaterialUnavailableError, TransferError, TransferRefusal, OSError):
        return False
    except Exception:  # noqa: BLE001 - an unreadable encrypted state proves no publication
        # Rolling back is recoverable: the next run re-observes the store and
        # republishes the still-staged payload when the record outlived it.
        return False
    try:
        if state.phase != PHASE_PUBLISHED:
            return False
        manifest, manifest_digest = state.bound_manifest()
        if manifest is None or manifest_digest is None:
            return False
        _document, receipt = recorded_receipt(state)
        verification.verify_in_fresh_process(
            home,
            expected=receipt.publication_identity,
            payload_bytes=manifest.total_bytes,
        )
        return True
    except (TransferError, TransferRefusal, OSError, ValueError, KeyError, TypeError):
        return False
    finally:
        state.close()


def _authority_admission(config, home, request_id, *, journal_id):
    """Missing or unreadable decision state cannot authorize rolling it back."""
    from daecore.security.key_material import derive_transfer_key, resolve_master
    from daecore.transfer.request import ReceiveRequestState

    master = resolve_master(config=config, home=home)
    with ReceiveRequestState.open(home, derive_transfer_key(bytes(master.key)), request_id, read_only=True) as state:
        admission = state.authority_admission()
        if admission is not None and admission['journal_id'] != journal_id:
            raise TransferError('the exclusion authority admission belongs to another publication')
        return admission


class _TransferPublicationRecoveryAdapter:
    """Interpret and apply only the rollback snapshot bound to one publication.

    The journal names the request whose encrypted state proves whether rollback
    remains available or accepted exclusion authority requires forward recovery.
    Live execution and forward recovery share the publication implementation.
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
            raise OperationRecoveryError('transfer recovery lineage is invalid')
        home = _home(config)
        try:
            rollback_dir = ROLLBACK_FAMILY.rollback_dir_path(home, request.journal_id)
            with ROLLBACK_FAMILY.read(home, request.journal_id):
                request_id = publication_snapshot(home, rollback_dir, journal_id=request.journal_id).manifest['request_id']
                artifact_sha256 = ROLLBACK_FAMILY.snapshot_sha256(rollback_dir)
        except TransferError as exc:
            raise OperationRecoveryError(str(exc)) from exc
        try:
            admitted = _authority_admission(config, home, request_id, journal_id=request.journal_id)
        except Exception as exc:
            raise OperationRecoveryError(
                'Cannot prove whether the transfer accepted exclusion authority; rollback is not authorized.'
            ) from exc
        if admitted is not None or _publication_recorded(config, home, request_id):
            return OperationRecoveryPlan(
                request=request,
                disposition='roll_forward',
                resume_phase='cutover',
                expected_identity_sha256=None,
                artifact_sha256=artifact_sha256,
                reason=(
                    'the request accepted permanent exclusion decisions or completed publication; '
                    'recovery must preserve those decisions and finish publication'
                ),
                verification_mode='post_commit_reobservation',
            )
        return OperationRecoveryPlan(
            request=request,
            disposition='roll_back',
            resume_phase='rollback',
            expected_identity_sha256=request.frozen_identity_sha256,
            artifact_sha256=artifact_sha256,
            reason='the bound transfer predecessor snapshot is complete',
        )

    @staticmethod
    def apply(config, plan, *, operation_context, recovery_fence=None) -> None:
        del recovery_fence
        from daecore.memory.canonical.access_lock import store_access
        from daecore.memory.publication import exclusive_publication
        from daecore.operations.contract import Authority, Effect
        from daecore.operations.errors import OperationAuthorityError
        from daecore.operations.recovery_contracts import OperationRecoveryError

        if operation_context.descriptor.operation_type != plan.request.operation_type:
            raise OperationRecoveryError('transfer recovery context belongs to another operation')
        home = _home(config)
        rollback_dir = ROLLBACK_FAMILY.rollback_dir_path(home, plan.request.journal_id)
        try:
            if plan.disposition == 'roll_forward':
                with ROLLBACK_FAMILY.read(home, plan.request.journal_id):
                    snapshot = publication_snapshot(home, rollback_dir, journal_id=plan.request.journal_id)
                request_id = snapshot.manifest['request_id']
                if not _publication_recorded(config, home, request_id):
                    from daecore.security.key_material import derive_transfer_key, resolve_master
                    from daecore.time_utils import parse_time
                    from daecore.transfer.publication import (
                        complete_publication,
                        plan_publication,
                        prepare_publication,
                        recover_admitted_authority,
                        validate_publication_source,
                    )
                    from daecore.transfer.request import ReceiveRequestState

                    operation_context.require(Authority.CANONICAL_STORE, Effect.REPLACE)
                    operation_context.require(Authority.INDEX_GENERATION, Effect.REPLACE)
                    master_key = bytes(resolve_master(config=config, home=home).key)
                    with (exclusive_publication(), store_access(home, operation='memory receive forward recovery'),
                          ROLLBACK_FAMILY.read(home, plan.request.journal_id),
                          ReceiveRequestState.open(home, derive_transfer_key(master_key), request_id) as state):
                        admission = state.authority_admission()
                        if admission is None or admission['journal_id'] != plan.request.journal_id:
                            raise TransferError('forward recovery does not own this authority admission')
                        source = validate_publication_source(state)
                        # Reset only the partial payload/index, keeping both
                        # exclusion authority and the maintenance fence intact.
                        restore_publication_targets(home, rollback_dir, journal_id=plan.request.journal_id)
                        recover_admitted_authority(home=home, master_key=master_key, admission=admission)
                        publication_plan = plan_publication(config, home=home, state=state, master_key=master_key,
                                                            source=source, at=parse_time(admission['arrival_at']))
                        with prepare_publication(config, home=home, state=state, master_key=master_key,
                                                  plan=publication_plan) as prepared:
                            complete_publication(
                                config, home=home, state=state, master_key=master_key,
                                journal_id=plan.request.journal_id, operation_id=admission['operation_id'],
                                prepared=prepared, report=lambda *_: None,
                            )
                return
            operation_context.require(Authority.CANONICAL_STORE, Effect.REPLACE)
            operation_context.require(Authority.INDEX_GENERATION, Effect.REPLACE)
            operation_context.require(Authority.RECOVERY_ARTIFACT, Effect.MUTATE)
            with store_access(home, operation='memory receive recovery'), ROLLBACK_FAMILY.read(home, plan.request.journal_id):
                restore_publication_targets(home, rollback_dir, journal_id=plan.request.journal_id)
        except (TransferError, OperationAuthorityError, OSError) as exc:
            raise OperationRecoveryError(f'transfer recovery could not be completed: {exc}') from exc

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
            raise OperationRecoveryError('transfer recovery context belongs to another operation')
        try:
            operation_context.require(Authority.RECOVERY_ARTIFACT, Effect.DESTROY)
        except (TransferError, OperationAuthorityError, OSError) as exc:
            raise OperationRecoveryError(
                f'transfer recovery snapshot could not be finalized: {exc}'
            ) from exc

    @staticmethod
    def release_verified_work(home: Path, completion):
        return _release_completed_transfer(home, completion)


def _release_completed_transfer(home: Path, completion):
    """Complete only the request bound to this retired maintenance proof."""
    from daecore.operation_files import WorkArea, WorkResult
    from daecore.security.key_material import derive_transfer_key, resolve_master
    from daecore.transfer.cleanup import receive_lock
    from daecore.transfer.completion import (
        completion_disposition,
        consume_request,
        rollback_completed,
    )
    from daecore.transfer.contracts import TransferRefusal
    from daecore.transfer.request import (
        PHASE_PUBLISHED,
        PHASE_RECEIVED,
        ReceiveRequestState,
        RequestCleanupPending,
        find_request_states,
        remove_request_state,
        request_dir,
    )

    journal_id = completion.operation_journal_id
    rollback_dir = ROLLBACK_FAMILY.rollback_dir_path(home, journal_id)
    try:
        if WorkArea(home).retention(rollback_dir.parent) == 'ready':
            return (ROLLBACK_FAMILY.release(home, journal_id),)
    except FileNotFoundError:
        pass
    if not file_probe.path_exists(rollback_dir):
        unknown = []
        pending = find_request_states(home, on_error=lambda path, reason: unknown.append((path, reason)))
        if pending or unknown:
            released = (ROLLBACK_FAMILY.release(home, journal_id),) if rollback_completed(completion) else ()
            return (*released, WorkResult(rollback_dir, 'retained',
                                          'the transfer journal is missing while receive input still needs completion proof'))
        return (ROLLBACK_FAMILY.release(home, journal_id),)
    with ROLLBACK_FAMILY.read(home, journal_id):
        request_id = publication_snapshot(home, rollback_dir, journal_id=journal_id).manifest['request_id']
    directory = request_dir(home, request_id)
    if not file_probe.path_exists(directory):
        return (ROLLBACK_FAMILY.release(home, journal_id),)
    try:
        if WorkArea(home).retention(directory.parent) == 'ready':
            removed = remove_request_state(home, request_id, timeout=0)
            return (removed, ROLLBACK_FAMILY.release(home, journal_id))
        key = derive_transfer_key(bytes(resolve_master(home=home).key))
        # A live receiver may already have acknowledged this rollback. This
        # read does not mutate its request or acquire its producer lock again.
        if rollback_completed(completion):
            with ReceiveRequestState.open(home, key, request_id, read_only=True, timeout=0) as state:
                if (state.phase == PHASE_RECEIVED or state.phase == PHASE_PUBLISHED
                        and state.published_operation() != (completion.operation_id, journal_id)):
                    return (ROLLBACK_FAMILY.release(home, journal_id),)
        from daecore.operations.context import current_operation_context

        operation = current_operation_context()
        if operation is not None and operation.descriptor.operation_type == PUBLICATION_OPERATION_TYPE:
            # Verified rollback may release a redundant preimage above. Input
            # consumption waits until the publication owner finishes reopening.
            return (WorkResult(directory, 'deferred', 'the publication owner is still completing reopening'),)
        with receive_lock(home), ReceiveRequestState.open(home, key, request_id, timeout=0) as state:
            if state.phase != PHASE_PUBLISHED:
                raise TransferRefusal('completion_missing', 'the request has no publication matching its completion proof')
            disposition = completion_disposition(state, completion)
            if disposition == 'rolled_back':
                state.publication_rolled_back()
                return (ROLLBACK_FAMILY.release(home, journal_id),)
            consumed = consume_request(home, state)
            if consumed.consumed:
                return (*consumed.outcomes, ROLLBACK_FAMILY.release(home, journal_id))
            return consumed.outcomes
    except RequestCleanupPending as exc:
        return (exc.outcome,)
    except TransferRefusal as exc:
        return (WorkResult(directory, 'deferred' if exc.code == 'destination_busy' else 'retained', str(exc)),)
    except Exception as exc:  # noqa: BLE001 - completion cannot discard uncertain request ownership
        return (WorkResult(directory, 'retained', f'transfer completion cleanup: {exc}'),)


def _home(config) -> Path:
    from daecore.memory.canonical.location import resolve_memory_store_location

    return resolve_memory_store_location(config).home


TRANSFER_PUBLICATION_RECOVERY_ADAPTER = _TransferPublicationRecoveryAdapter()

__all__ = [
    'ROLLBACK_FAMILY',
    'TRANSFER_PUBLICATION_RECOVERY_ADAPTER',
    'publication_snapshot',
    'receive_storage_requirements',
    'restore_publication_targets',
    'snapshot_publication_targets',
]
