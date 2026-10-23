"""Journal-led recovery for an interrupted destination publication.

Publication starts from an empty destination. Unless the request's encrypted
state records a completed publication, the safe disposition is rolling back
to that emptiness: the journal-bound snapshot restores the served index files
and the (absent or empty) canonical store exactly as they were, and the
untouched request state lets the same manifest be published again on the next
run. A recorded publication rolls forward instead, and the next run finishes
it from that record.

Transfer never writes the destination's native-source consent, so the consent
ledger is not a rollback target: its bytes are unchanged through success,
refusal, rollback, and crash recovery alike.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from daecore import file_probe
from daecore._atomic_file import atomic_copy_file
from daecore.operations.rollback_snapshot import (
    RollbackSnapshotFamily,
    rollback_journal_hash,
)
from daecore.private_files import control_directory, create_private_directory
from daecore.transfer import verification
from daecore.transfer.contracts import (
    PUBLICATION_JOURNAL_KIND,
    TransferError,
)
from daecore.tree_copy import copy_private_tree, remove_control_tree

PUBLICATION_OPERATION_TYPE = 'daecore.internal.continuity.transfer.publication'

ROLLBACK_FAMILY = RollbackSnapshotFamily(
    label='transfer',
    operation_type=PUBLICATION_OPERATION_TYPE,
    error=TransferError,
)


def rollback_dir_path(home: Path, journal_id: str) -> Path:
    return ROLLBACK_FAMILY.rollback_dir_path(Path(home), journal_id)


def _index_sidecars(path: Path) -> list[Path]:
    return [path, path.with_name(path.name + '-wal'), path.with_name(path.name + '-shm')]


def _copy_existing(source: Path, target: Path) -> bool:
    target.parent.mkdir(parents=True, exist_ok=True)
    if not file_probe.path_exists(source):
        return False
    if not atomic_copy_file(source, target):
        raise TransferError('could not capture index control for rollback')
    return True


def rollback_footprint_parts(config: Any, home: Path) -> tuple[int, int, Path | None]:
    """Separate home-owned and index-owned rollback bytes for disk preflight."""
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
                index_paths.extend(_index_sidecars(generation))
        else:
            index_paths.extend(_index_sidecars(resolve_index_path(base)))
        index_paths.extend((pointer_path(base), generation_activation_marker(base)))
    projects = Path(home) / 'projects'
    if file_probe.path_is_dir(projects):
        home_paths.extend(entry for entry in file_probe.path_rglob(projects, '*') if file_probe.path_is_file(entry))

    def _total(paths: list[Path]) -> int:
        total = 0
        for path in paths:
            try:
                total += path.stat().st_size
            except OSError:
                continue
        return total

    return _total(home_paths), _total(index_paths), index_probe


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
    from daecore._atomic_file import publish_bytes
    from daecore.storage.index.generations import numeric_generations
    from daecore.storage.index.pointer import (
        generation_activation_marker,
        pointer_path,
        resolve_index_path,
    )

    if file_probe.path_exists(rollback_dir):
        raise TransferError('transfer recovery snapshot already exists')
    with control_directory(rollback_dir.parent, create=True, trusted=True):
        create_private_directory(rollback_dir)
    manifest: dict[str, Any] = {
        'schema_version': 1,
        'operation_type': PUBLICATION_OPERATION_TYPE,
        'journal_id': journal_id,
        'request_id': request_id,
        'index_base': None,
        'index': [],
        'index_generations': [],
        'index_control': [],
    }
    index_base = getattr(config, 'index_path', None)
    if index_base:
        base = Path(index_base)
        manifest['index_base'] = str(base)
        from daecore.storage.index.snapshots import snapshot_family

        generations = [path for _number, path in numeric_generations(base)]
        if generations:
            for generation in generations:
                manifest['index_generations'].extend(snapshot_family(generation, rollback_dir / 'index-generations'))
        else:
            manifest['index'] = snapshot_family(resolve_index_path(base), rollback_dir / 'index')
        for source in (pointer_path(base), generation_activation_marker(base)):
            existed = _copy_existing(source, rollback_dir / 'index-control' / source.name)
            manifest['index_control'].append({'name': source.name, 'target': str(source), 'existed': existed})
    projects = Path(home) / 'projects'
    projects_existed = file_probe.path_exists(projects)
    if projects_existed:
        create_private_directory(rollback_dir / 'projects')
        copy_private_tree(projects, rollback_dir / 'projects')
    manifest['projects'] = {'target': str(projects), 'existed': projects_existed}
    manifest['journal_hash'] = rollback_journal_hash(manifest)
    payload = (json.dumps(manifest, indent=2, sort_keys=True) + '\n').encode('utf-8')
    manifest_path = rollback_dir / 'manifest.json'
    try:
        publish_bytes(manifest_path, payload, owner_home=home)
    except OSError as exc:
        raise TransferError('transfer recovery journal could not be published') from exc
    return manifest_path


def load_publication_manifest(rollback_dir: Path, *, journal_id: str) -> dict[str, Any]:
    manifest = ROLLBACK_FAMILY.load_manifest_header(rollback_dir, journal_id=journal_id)
    if not isinstance(manifest.get('request_id'), str) or not manifest['request_id']:
        raise TransferError('transfer recovery journal names no receive request')
    if manifest.get('index_base') is not None and not isinstance(manifest['index_base'], str):
        raise TransferError('transfer recovery journal index base is invalid')
    for section in ('index', 'index_generations', 'index_control'):
        rows = manifest.get(section)
        if not isinstance(rows, list):
            raise TransferError(f'transfer recovery journal section {section} is invalid')
        for row in rows:
            if (
                not isinstance(row, dict)
                or not isinstance(row.get('name'), str)
                or not isinstance(row.get('target'), str)
                or type(row.get('existed')) is not bool
            ):
                raise TransferError(f'transfer recovery journal section {section} is invalid')
            if row['existed']:
                source = rollback_dir / section.replace('_', '-') / row['name']
                if not file_probe.path_is_file(source) or file_probe.path_is_symlink(source):
                    raise TransferError(f'transfer recovery snapshot is incomplete: {source}')
    projects = manifest.get('projects')
    if (
        not isinstance(projects, dict)
        or not isinstance(projects.get('target'), str)
        or type(projects.get('existed')) is not bool
    ):
        raise TransferError('transfer recovery journal target metadata is invalid')
    if projects['existed'] and not file_probe.path_is_dir(rollback_dir / 'projects'):
        raise TransferError('transfer recovery projects snapshot is incomplete')
    return manifest


def restore_publication_targets(rollback_dir: Path, *, journal_id: str) -> None:
    manifest = load_publication_manifest(rollback_dir, journal_id=journal_id)
    index_base = manifest.get('index_base')
    if isinstance(index_base, str) and index_base:
        from daecore.storage.index.generations import (
            numeric_generations,
            orphaned_generation_sidecars,
        )

        base = Path(index_base)
        current = [path for _number, path in numeric_generations(base)]
        for generation in current:
            for candidate in reversed(_index_sidecars(generation)):
                _unlink_control(candidate)
        for candidate in orphaned_generation_sidecars(base):
            _unlink_control(candidate)
    from daecore.storage.index.snapshots import restore_families

    for section in ('index_generations', 'index'):
        restore_families(manifest[section], rollback_dir / section.replace('_', '-'))
    for item in manifest['index_control']:
        target = Path(item['target'])
        source = rollback_dir / 'index-control' / item['name']
        if item['existed']:
            target.parent.mkdir(parents=True, exist_ok=True)
            if not atomic_copy_file(source, target):
                raise TransferError('could not restore index control from rollback')
        else:
            _unlink_control(target)
    projects = manifest['projects']
    target = Path(projects['target'])
    if file_probe.path_exists(target):
        remove_control_tree(target)
    if projects['existed']:
        create_private_directory(target)
        copy_private_tree(rollback_dir / 'projects', target)


def _unlink_control(path: Path) -> None:
    try:
        with control_directory(path.parent, trusted=True) as parent:
            os.unlink(path if parent is None else path.name, dir_fd=parent)
    except FileNotFoundError:
        pass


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
    from daecore.transfer.contracts import TransferRefusal
    from daecore.transfer.receipt import (
        parse_receipt_document,
        publication_identity_sha256,
    )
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
        document = state.published_receipt()
        if manifest is None or manifest_digest is None or document is None:
            return False
        receipt = parse_receipt_document(
            document,
            request_id=request_id,
            manifest_digest=manifest_digest,
        )
        if (
            publication_identity_sha256(receipt.publication_identity)
            != state.published_identity_sha256()
        ):
            return False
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


class _TransferPublicationRecoveryAdapter:
    """Interpret and apply only the rollback snapshot bound to one publication.

    The journal names the receive request it publishes. When that request's
    encrypted state records the publication, it completed inside the fence and
    recovery rolls forward: the published store stays, the predecessor snapshot
    is discarded, and the next ``memory receive`` run consumes the request.
    Otherwise the snapshot is restored exactly.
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
            rollback_dir = rollback_dir_path(home, request.journal_id)
            with ROLLBACK_FAMILY.read(home, request.journal_id):
                manifest = load_publication_manifest(rollback_dir, journal_id=request.journal_id)
                artifact_sha256 = ROLLBACK_FAMILY.snapshot_sha256(rollback_dir)
        except TransferError as exc:
            raise OperationRecoveryError(str(exc)) from exc
        if _publication_recorded(config, home, manifest['request_id']):
            return OperationRecoveryPlan(
                request=request,
                disposition='roll_forward',
                resume_phase='cutover',
                expected_identity_sha256=None,
                artifact_sha256=artifact_sha256,
                reason=(
                    'the request state records a completed publication; '
                    'the published store stays and the predecessor snapshot is discarded'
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
        from daecore.operations.contract import Authority, Effect
        from daecore.operations.errors import OperationAuthorityError
        from daecore.operations.recovery_contracts import OperationRecoveryError

        if operation_context.descriptor.operation_type != plan.request.operation_type:
            raise OperationRecoveryError('transfer recovery context belongs to another operation')
        home = _home(config)
        rollback_dir = rollback_dir_path(home, plan.request.journal_id)
        try:
            if plan.disposition == 'roll_forward':
                with ROLLBACK_FAMILY.read(home, plan.request.journal_id):
                    manifest = load_publication_manifest(rollback_dir, journal_id=plan.request.journal_id)
                if not _publication_recorded(config, home, manifest['request_id']):
                    raise TransferError('the recorded publication disappeared after adjudication')
                return
            operation_context.require(Authority.CANONICAL_STORE, Effect.REPLACE)
            operation_context.require(Authority.INDEX_GENERATION, Effect.REPLACE)
            operation_context.require(Authority.RECOVERY_ARTIFACT, Effect.MUTATE)
            with store_access(home, operation='memory receive recovery'), ROLLBACK_FAMILY.read(home, plan.request.journal_id):
                restore_publication_targets(rollback_dir, journal_id=plan.request.journal_id)
        except (TransferError, OperationAuthorityError, OSError) as exc:
            raise OperationRecoveryError(f'transfer rollback could not be applied: {exc}') from exc

    @staticmethod
    def verify(config, plan):
        """Re-observe the installation after a roll-forward keeps the published store."""
        from daecore.daemon.maintenance.identity import capture_installation_identity
        from daecore.daemon.maintenance.verification import (
            installation_identity_sha256,
            operation_evidence_sha256,
        )
        from daecore.operations.recovery_contracts import OperationRecoveryVerification

        identity_sha256 = installation_identity_sha256(capture_installation_identity(config))
        evidence = operation_evidence_sha256({
            'schema_version': 1,
            'journal_id': plan.request.journal_id,
            'plan_sha256': plan.evidence_sha256,
            'outcome': 'transfer-publication-sealed',
            'identity_sha256': identity_sha256,
        })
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
    def release_verified_work(home: Path, journal_id: str):
        return (ROLLBACK_FAMILY.release(home, journal_id),)


def _home(config) -> Path:
    from daecore.memory.canonical.location import resolve_memory_store_location

    return resolve_memory_store_location(config).home


TRANSFER_PUBLICATION_RECOVERY_ADAPTER = _TransferPublicationRecoveryAdapter()

__all__ = [
    'PUBLICATION_OPERATION_TYPE',
    'ROLLBACK_FAMILY',
    'TRANSFER_PUBLICATION_RECOVERY_ADAPTER',
    'load_publication_manifest',
    'restore_publication_targets',
    'rollback_dir_path',
    'rollback_footprint_parts',
    'snapshot_publication_targets',
]
