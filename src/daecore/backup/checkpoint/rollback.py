"""Restore a single pinned memory store after a failed publication."""

from __future__ import annotations

import hashlib
import hmac
import os
from pathlib import Path

from daecore import file_probe
from daecore.backup.checkpoint.contracts import (
    CheckpointError,
    manifest_authentication,
)
from daecore.file_read import open_checked_regular
from daecore.memory.canonical.location import GLOBAL_MEMORY_STORE_ID, memory_store_location_for_home
from daecore.operation_files import replace_file, sync_parent
from daecore.storage.database import database_family_paths
from daecore.tree_copy import remove_control_file

from .verify import (
    load_manifest,
)


def _copy_verified_store(checkpoint: Path, entry, stage):
    observed = hashlib.sha256()
    with open_checked_regular(checkpoint / entry['path']) as fd:
        while block := os.read(fd, 1 << 20):
            observed.update(block)
            stage.handle.write(block)
    if observed.hexdigest() != entry['ciphertext_sha256']:
        raise CheckpointError('the pinned memory database failed its content check')
    stage.handle.flush()
    os.fsync(stage.handle.fileno())


def _replace_store(home, checkpoint, entry, target):
    from daecore._atomic_file import publication_area

    target.parent.mkdir(parents=True, exist_ok=True)
    with publication_area(target, owner_home=home).atomic_file() as stage:
        _copy_verified_store(checkpoint, entry, stage)
        with stage.publication() as source:
            for sidecar in database_family_paths(target):
                if sidecar != target:
                    remove_control_file(sidecar)
            replace_file(source, target)
            sync_parent(target)


def restore_pinned_store(home, checkpoint: Path, master_key, manifest_digest: str) -> None:
    """Caller holds both the home lease and the checkpoint read pin."""
    target = memory_store_location_for_home(home).store_dir / 'store.enc'
    manifest, digest = load_manifest(checkpoint)
    identity = digest, manifest['checkpoint_id'], manifest['trigger']
    if identity != (manifest_digest, checkpoint.name, 'pre-mutation'):
        raise CheckpointError('the pinned recovery checkpoint no longer matches the publication')
    if not hmac.compare_digest(
        manifest['authentication'], manifest_authentication(manifest, master_key)
    ):
        raise CheckpointError('the pinned recovery checkpoint no longer matches the publication')
    entry = next(
        (p for p in manifest['canonical']['projects'] if p['id'] == GLOBAL_MEMORY_STORE_ID), None
    )
    if entry is None:
        for member in reversed(database_family_paths(target)):
            remove_control_file(member)
        if file_probe.path_is_dir(target.parent):
            sync_parent(target)
        return
    _replace_store(home, checkpoint, entry, target)
