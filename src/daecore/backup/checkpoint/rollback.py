"""Restore a single pinned memory store after a failed publication."""

from __future__ import annotations

import hashlib
import hmac
import os
from pathlib import Path

from daecore import file_probe
from daecore.backup.checkpoint.contracts import (
    PRE_CHANGE_TRIGGERS,
    CheckpointError,
    CheckpointTrigger,
    manifest_authentication,
)
from daecore.file_read import open_checked_regular
from daecore.file_replace import LONG_WAIT_S, sync_parent
from daecore.memory.canonical.location import GLOBAL_MEMORY_STORE_ID, memory_store_location_for_home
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
    stage.flush()  # Before the live store loses its sidecars.


def _replace_store(home, checkpoint, entry, target):
    from daecore._atomic_file import publication_area
    from daecore.operation_files.publication import staged_file

    target.parent.mkdir(parents=True, exist_ok=True)
    with staged_file(publication_area(target, owner_home=home)) as stage:
        _copy_verified_store(checkpoint, entry, stage)
        for sidecar in database_family_paths(target):
            if sidecar != target:
                remove_control_file(sidecar)
        stage.replace(target, seconds=LONG_WAIT_S)


def restore_pinned_store(home, checkpoint: Path, master_key, manifest_digest: str) -> None:
    """Caller holds both the home lease and the checkpoint read pin."""
    target = memory_store_location_for_home(home).store_dir / 'store.enc'
    manifest, digest = load_manifest(checkpoint)
    # An import that 0.3.14 left unfinished pinned the general kind.
    if (digest, manifest['checkpoint_id']) != (manifest_digest, checkpoint.name) or (
            CheckpointTrigger(manifest['trigger']) not in PRE_CHANGE_TRIGGERS):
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
