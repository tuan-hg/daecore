"""Preserve damaged store copies and roll back an interrupted restore."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from daecore import exception_text, file_probe
from daecore.backup import core as backup_core
from daecore.file_hash import sha256_file

from .contracts import (
    CheckpointError,
    DamagedLiveStore,
    digest_json,
)


def durable_bytes_sha256(path: Path) -> str:
    """Readers change the shared-memory index and can create empty write logs. Ignore both."""
    wal = path.with_name(path.name + '-wal')
    return digest_json(
        {
            'database': sha256_file(path),
            'wal': sha256_file(wal)
            if file_probe.path_is_file(wal) and wal.stat().st_size
            else None,
        }
    )


def keep_damaged_aside(
    home: Path,
    rollback_dir: Path,
    damaged: tuple[DamagedLiveStore, ...],
    journal_id: str,
) -> Path | None:
    """Keep a durable, byte-checked copy of damaged stores before releasing rollback."""
    if not damaged:
        return None
    from daecore.operation_files import sync_parent
    from daecore.private_files import control_directory, create_private_directory, open_private

    kept = home / 'recovery' / f'damaged-{journal_id}'
    with control_directory(kept.parent, create=True):
        pass
    create_private_directory(kept)
    try:
        for store in damaged:
            relative = Path(store.path)
            # The snapshot keeps the meta family under canonical-files/ and copies projects/ whole.
            snapshot = (
                rollback_dir / 'canonical-files' / relative
                if len(relative.parts) == 1
                else rollback_dir / relative
            )
            target = kept / relative
            with control_directory(target.parent, create=True):
                pass
            for suffix in ('', '-wal'):
                member = snapshot.with_name(snapshot.name + suffix)
                if file_probe.path_is_file(member):
                    copied = target.with_name(target.name + suffix)
                    with member.open('rb') as source, open(open_private(copied), 'wb') as copy:
                        shutil.copyfileobj(source, copy, 1 << 20)
                        copy.flush()
                        os.fsync(copy.fileno())
            if durable_bytes_sha256(target) != durable_bytes_sha256(snapshot):
                raise CheckpointError(
                    f'the damaged store {store.path} could not be kept aside unchanged'
                )
            directory = target
            while directory != home:
                sync_parent(directory)
                directory = directory.parent
    except BaseException:
        # Rollback returns the damaged state itself, so a partial copy has no use.
        shutil.rmtree(kept, ignore_errors=True)
        raise
    return kept


def clear_breach_after_trusted_restore(home: Path, master_key: bytes | None) -> None:
    """Resolve the external gate only when the restored ledger proves clean."""
    from daecore.assurance.integrity.breach import BreachWatcher

    watcher = BreachWatcher(home)
    if not watcher.current_state().active:
        return
    if master_key is None or not file_probe.path_is_file(home / "meta.enc"):
        raise CheckpointError("the trusted restore did not include verifiable assurance state")
    from daecore.storage.meta_store import open_meta_store

    store = open_meta_store(
        home,
        master_key,
        allow_provision=False,
        read_only=False,
    )
    try:
        from daecore.assurance.integrity.proof import AssuranceIntegrityOwner

        owner = AssuranceIntegrityOwner(
            home=home,
            ledger=store.assurance_ledger(),
            meta_store=store,
            master_key=master_key,
            watcher=watcher,
        )
        proof = owner.clear_after_trusted_restore()
        if not proof.ok or watcher.current_state().active:
            raise CheckpointError(
                "the restored checkpoint did not pass the complete integrity proof: "
                f"{proof.reason_code}"
            )
    finally:
        store.close()


def roll_back(fence, config, rollback_dir: Path, journal_id: str, exc: BaseException) -> None:
    try:
        if file_probe.path_exists(rollback_dir / "manifest.json"):
            fence.begin_rollback(reason=f"restore did not commit: {exception_text.error_kind(exc)}")
            backup_core.restore_rollback(
                config,
                rollback_dir,
                journal_id=journal_id,
            )
    except BaseException as rollback_exc:
        from daecore.operations.rollback_snapshot import rollback_preserved_message

        raise backup_core._RestoreRecoveryRequired(
            rollback_preserved_message(
                "restore",
                exc,
                rollback_exc,
                rollback_dir,
            )
        ) from rollback_exc
