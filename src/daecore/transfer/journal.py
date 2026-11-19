"""Capture and restore the checkpoint and search changes owned by one import."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from daecore import file_probe
from daecore.operations.rollback_snapshot import (
    RollbackSnapshot,
    RollbackSnapshotFamily,
    SnapshotLayout,
)
from daecore.transfer.contracts import PUBLICATION_OPERATION_TYPE, TransferError

ROLLBACK_FAMILY = RollbackSnapshotFamily(
    label='transfer',
    operation_type=PUBLICATION_OPERATION_TYPE,
    error=TransferError,
)
# The checkpoint owns the store preimage. ProjectionUndo owns the descriptor
# rows and catalog acquisitions. Only these control files need byte copies.
_INDEX_CONTROLS = SnapshotLayout(rows=('index_control',))


def snapshot_publication_targets(
    config: Any,
    home: Path,
    rollback_dir: Path,
    *,
    journal_id: str,
    export_id: str,
    manifest_digest: str,
    operation_id: str,
    checkpoint,
) -> Path:
    """Bind the pinned checkpoint and capture the serving pointer and activation marker."""
    from daecore.storage.index.diagnostics import replacement_controls
    from daecore.storage.index.pointer import generation_activation_marker, pointer_path

    base = Path(config.index_path)
    capture = ROLLBACK_FAMILY.capture(
        rollback_dir, _INDEX_CONTROLS, journal_id=journal_id, owner_home=home,
        fields={
            'export_id': export_id, 'manifest_digest': manifest_digest, 'operation_id': operation_id,
            'index_base': str(base), 'checkpoint': [checkpoint.checkpoint_id, checkpoint.manifest_digest],
        },
    )
    controls = (pointer_path(base), generation_activation_marker(base))
    if not file_probe.path_exists(pointer_path(base)) and not file_probe.path_exists(base):
        controls += replacement_controls(base)
    capture.copy_files('index_control', controls)
    return capture.seal()


def publication_snapshot(home: Path, rollback_dir: Path, *, journal_id: str) -> RollbackSnapshot:
    """Load a sealed publication snapshot, bound to its import and maintenance operation."""
    snapshot = ROLLBACK_FAMILY.load(rollback_dir, _INDEX_CONTROLS, journal_id=journal_id, owner_home=home)
    from daecore.relay_support.protocol import is_lower_hex

    if any(not is_lower_hex(snapshot.manifest.get(name), length) for name, length in
           (('export_id', 32), ('manifest_digest', 64), ('operation_id', 32))):
        raise TransferError('the import journal has an invalid publication binding')
    index_base = snapshot.manifest.get('index_base')
    if not isinstance(index_base, str) or not index_base:
        raise TransferError('import recovery journal index base is invalid')
    from daecore.backup.checkpoint.contracts import CheckpointError, checkpoint_reference

    checkpoint = snapshot.manifest.get('checkpoint')
    if not isinstance(checkpoint, list) or len(checkpoint) != 2:
        raise TransferError('the import journal is missing its checkpoint binding')
    try:
        checkpoint_reference(*checkpoint)
    except CheckpointError as exc:
        raise TransferError('the import journal has an invalid checkpoint binding') from exc
    return snapshot


def restore_publication_targets(home: Path, rollback_dir: Path, *, journal_id: str) -> None:
    """Put back everything publication may have changed, starting with the index."""
    from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
    from daecore.security.key_material import resolve_master

    snapshot = publication_snapshot(home, rollback_dir, journal_id=journal_id)
    master = bytes(resolve_master(home=home).key)
    settle_projection(rollback_dir, snapshot.manifest, master, undo=True)
    CanonicalCheckpointEngine(home, master).rollback_memory_store(*snapshot.manifest['checkpoint'])
    snapshot.restore_files('index_control')


def settle_projection(rollback_dir, manifest, master, *, undo):
    from daecore.security.key_material import derive_index_key
    from daecore.storage.index.snapshots import ProjectionUndo

    key = derive_index_key(master)
    with ProjectionUndo.read(rollback_dir, key, manifest['operation_id']) as projection:
        projection.settle(manifest['index_base'], key, undo=undo)
