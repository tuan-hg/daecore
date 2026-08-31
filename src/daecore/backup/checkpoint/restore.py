"""Offline, rollback-protected restore for canonical-state checkpoints."""
from __future__ import annotations

import json
import os
import shutil
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from daecore.backup import core as backup_core
from daecore.backup.core import BackupRestoreError, backup_encrypted_store
from daecore.daemon.maintenance.manifest import MaintenancePhase
from daecore.operations.contract import Authority, Effect
from daecore.storage.meta_store import derive_meta_key
from daecore.storage.schema import sha256_file

from .contracts import CheckpointError, CheckpointRestoreResult
from .verify import _verify_checkpoint, load_manifest


def _canonical_state_exists(home: Path) -> bool:
    if (home / "meta.enc").is_file():
        return True
    projects = home / "projects"
    if not projects.is_dir():
        return False
    return any(path.is_file() for path in projects.glob("*/store.enc"))


def _same_home_identity(home: Path, manifest: dict[str, Any]) -> None:
    declared = manifest["identity"]
    live = home / ".keystore" / "home-id.json"
    if not declared["included"] or not live.is_file():
        return
    try:
        payload = json.loads(live.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CheckpointError("current installation identity is unreadable") from exc
    if not isinstance(payload, dict) or payload.get("home_id") != declared["home_id"]:
        raise CheckpointError(
            "checkpoint belongs to a different installation identity"
        )


def _copy_declared_file(source: Path, target: Path, expected_sha256: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    if sha256_file(target) != expected_sha256:
        raise CheckpointError(f"checkpoint copy changed while staging: {source.name}")


_READ_COPY_DIR = ".checkpoint-source"


@contextmanager
def _readable_copy(
    checkpoint: Path, entry: dict[str, Any], scratch: Path,
) -> Iterator[Path]:
    """Lend one declared checkpoint database as a scratch copy, then drop it.

    Opening a SQLCipher database creates ``-wal`` and ``-shm`` beside it, so
    reading a checkpoint where it lies adds files its own sealed manifest does
    not declare. The next restore compares that manifest against the directory
    and refuses the checkpoint as altered — meaning one restore that failed for
    any reason at all, low memory included, would leave the operator with a
    checkpoint that can never be restored again. Reading a checkpoint has to
    leave it byte-identical, so the read happens on a copy.
    """
    target = scratch / Path(entry["path"])
    _copy_declared_file(
        checkpoint / entry["path"], target, entry["ciphertext_sha256"]
    )
    try:
        yield target
    finally:
        # One extra copy on disk at a time. Holding every copy until the end
        # would make a restore need twice the checkpoint's size in free space
        # at peak, which on a large store is the difference between restoring
        # and running out of room. The sidecars are this read's own journal
        # files, which is why they were kept off the checkpoint to begin with.
        try:
            target.unlink(missing_ok=True)
            for sidecar in target.parent.glob(f'{target.name}-*'):
                sidecar.unlink(missing_ok=True)
        except OSError:
            # A scanner still holding a copy this restore has already read is
            # not a restore failure, and must not replace whatever the caller
            # was raising. The stage's own cleanup reclaims the directory.
            pass


def _prepare_stage(
    checkpoint: Path,
    stage: Path,
    manifest: dict[str, Any],
    master_key: bytes | None,
) -> None:
    if stage.exists():
        raise CheckpointError("restore staging path already exists")
    stage.mkdir(parents=True)
    meta = manifest["canonical"]["meta"]
    projects = manifest["canonical"]["projects"]
    if (meta["included"] or projects) and master_key is None:
        raise CheckpointError("a master key is required to restore canonical state")

    # Inside the stage, so a crash between here and publication leaves the
    # copies with the rest of the staged artifacts for the same cleanup to
    # reclaim; `_publish_stage` moves named children only and never this one.
    read_copies = stage / _READ_COPY_DIR
    if meta["included"]:
        assert master_key is not None
        with _readable_copy(checkpoint, meta, read_copies) as source:
            backup_encrypted_store(
                source,
                stage / "meta.enc",
                derive_meta_key(master_key),
            )

    from daecore.security.keys import derive_project_key

    staged_projects = stage / "projects"
    staged_projects.mkdir()
    for project in projects:
        assert master_key is not None
        with _readable_copy(checkpoint, project, read_copies) as source:
            backup_encrypted_store(
                source,
                staged_projects / project["id"] / "store.enc",
                derive_project_key(master_key, project["id"]),
            )
    shutil.rmtree(read_copies, ignore_errors=True)

    for envelope in manifest["key_envelopes"]:
        _copy_declared_file(
            checkpoint / envelope["path"],
            stage / "key-envelopes" / envelope["name"],
            envelope["ciphertext_sha256"],
        )
    identity = manifest["identity"]
    if identity["included"]:
        _copy_declared_file(
            checkpoint / identity["path"],
            stage / "identity" / "home-id.json",
            identity["ciphertext_sha256"],
        )


def _remove_database(path: Path) -> None:
    for candidate in (
        path,
        Path(str(path) + "-wal"),
        Path(str(path) + "-shm"),
    ):
        candidate.unlink(missing_ok=True)


def _publish_stage(
    home: Path,
    stage: Path,
    manifest: dict[str, Any],
) -> None:
    from daecore.testing.crashpoints import crashpoint

    meta = manifest["canonical"]["meta"]
    live_meta = home / "meta.enc"
    _remove_database(live_meta)
    if meta["included"]:
        live_meta.parent.mkdir(parents=True, exist_ok=True)
        os.replace(stage / "meta.enc", live_meta)

    # Restored metadata beside the predecessor's project stores: the live
    # home is torn. Dying here must be detected on the next open, never read
    # back as a completed restore.
    crashpoint('restore-meta-replaced')

    live_projects = home / "projects"
    if live_projects.exists():
        if not live_projects.is_dir() or live_projects.is_symlink():
            raise CheckpointError("canonical projects target is not a trusted directory")
        shutil.rmtree(live_projects)
    os.replace(stage / "projects", live_projects)

    keystore = home / ".keystore"
    if keystore.exists() and (not keystore.is_dir() or keystore.is_symlink()):
        raise CheckpointError("canonical keystore target is not a trusted directory")
    keystore.mkdir(parents=True, exist_ok=True)
    staged_envelopes = stage / "key-envelopes"
    if staged_envelopes.is_dir():
        for source in sorted(staged_envelopes.iterdir(), key=lambda item: item.name):
            target = keystore / source.name
            # Preserve a working live envelope. The checkpoint copy is recovery
            # material for a missing envelope, not authority to replace an
            # already-resolved platform key handle.
            if not target.exists():
                os.replace(source, target)
    staged_identity = stage / "identity" / "home-id.json"
    live_identity = keystore / "home-id.json"
    if staged_identity.is_file() and not live_identity.exists():
        os.replace(staged_identity, live_identity)


def _verify_live_state(
    home: Path,
    manifest: dict[str, Any],
    master_key: bytes | None,
) -> int:
    from .engine import _inspect_meta, _inspect_project

    meta = manifest["canonical"]["meta"]
    if meta["included"]:
        assert master_key is not None
        observed = _inspect_meta(home / "meta.enc", master_key)
        expected = (
            str(meta["schema_version"]),
            str(meta["semantic_sha256"]),
            int(meta["governed_row_count"]),
            int(meta["ledger_sequence"]),
            str(meta["ledger_event_hash"]),
            str(meta["projection_digest"]),
        )
        actual = (
            observed.schema_version,
            observed.semantic_sha256,
            observed.governed_row_count,
            observed.ledger_sequence,
            observed.ledger_event_hash,
            observed.projection_digest,
        )
        if actual != expected:
            raise CheckpointError("restored meta-store differs from its checkpoint")
    elif (home / "meta.enc").exists():
        raise CheckpointError("empty checkpoint left an undeclared meta-store")

    declared_projects = {
        str(project["id"]): project
        for project in manifest["canonical"]["projects"]
    }
    live_projects = {
        path.parent.name
        for path in (home / "projects").glob("*/store.enc")
        if path.is_file()
    }
    if live_projects != set(declared_projects):
        raise CheckpointError("restored project inventory differs from its checkpoint")
    record_count = 0
    for project_id, expected_project in declared_projects.items():
        assert master_key is not None
        observed = _inspect_project(
            home / "projects" / project_id / "store.enc",
            project_id,
            master_key,
        )
        expected = (
            str(expected_project["schema_version"]),
            str(expected_project["semantic_sha256"]),
            int(expected_project["record_count"]),
            int(expected_project["canonical_row_count"]),
            int(expected_project["projection_outbox_count"]),
            int(expected_project["projection_outbox_max_seq"]),
        )
        actual = (
            observed.schema_version,
            observed.semantic_sha256,
            observed.record_count,
            observed.canonical_row_count,
            observed.projection_outbox_count,
            observed.projection_outbox_max_seq,
        )
        if actual != expected:
            raise CheckpointError(
                f"restored project {project_id} differs from its checkpoint"
            )
        record_count += observed.record_count

    for envelope in manifest["key_envelopes"]:
        live = home / ".keystore" / envelope["name"]
        if not live.is_file():
            raise CheckpointError("restored key envelope is missing")
    return record_count


def _enforce_erasure_authority(
    config: Any,
    home: Path,
    master_key: bytes | None,
) -> int:
    """Delete restored records the permanent erasure authority fences.

    Runs after the restored state is verified against its checkpoint and
    before the derived index is rebuilt, so a checkpoint predating a completed
    erasure can never republish the erased memory. The pass is fail-closed: an
    unreadable or rolled-back erasure ledger fails the restore, which then
    rolls back to the predecessor state. A deliberately re-created record has
    a new incarnation and is preserved without relying on wall-clock order.
    """
    from daecore.memory.erasure_ledger import erasure_admission
    from daecore.memory.store import MemoryStore, StoreNotProvisionedError
    from daecore.security.keys import derive_memory_key
    if master_key is None:
        return 0
    try:
        store = MemoryStore(
            config,
            encryption_key=derive_memory_key(master_key),
            create=False,
        )
    except StoreNotProvisionedError:
        return 0
    try:
        snapshot = erasure_admission(
            home,
            generation_floor=store.backend.erasure_generation_floor(),
            master_key=master_key,
        )
        if snapshot.marker_count == 0:
            return 0
        refused: dict[str, str] = {}
        for record_id, incarnation_id in (
            store.backend.record_erasure_target_rows()
        ):
            if snapshot.is_refused(record_id, incarnation_id):
                refused[record_id] = incarnation_id
        # The checkpoint's projects/ replacement reverted daecore_meta to the
        # checkpoint's epoch, so the store's monotone floor must be re-armed
        # from the ledger even when nothing is refused — otherwise deleting
        # the ledger afterwards would read as a genuinely fresh installation
        # and disarm the rollback detector.
        counts = store.backend.commit_erasure(
            refused, erasure_generation=snapshot.generation,
        )
        return counts.records_deleted
    finally:
        store.close()


def _derived_index_artifacts_exist(config: Any) -> bool:
    value = getattr(config, "index_path", None)
    if value is None:
        return False
    from daecore.storage.index_generations import (
        generation_activation_marker,
        pointer_path,
    )

    base = Path(value)
    fixed = (
        base,
        Path(str(base) + "-wal"),
        Path(str(base) + "-shm"),
        pointer_path(base),
        generation_activation_marker(base),
    )
    if any(path.exists() for path in fixed):
        return True
    return any(path.is_file() for path in base.parent.glob(base.name + ".gen-*"))


def _rebuild_derived_index(config: Any, *, required: bool) -> int | None:
    """Build one clean derived generation from restored canonical state."""
    from daecore.retrieval.indexer import build_global_index
    from daecore.storage.index_generations import manual_build_priority
    from daecore.workspace.registry import load_registry

    registry = load_registry()
    if registry is None or not registry.workspaces:
        if not required:
            return None
        raise CheckpointError(
            "restored canonical state cannot be projected because no workspace "
            "is registered"
        )
    if not registry.enabled_workspaces():
        if not required:
            return None
        raise CheckpointError(
            "restored canonical state cannot be projected because every "
            "registered workspace is disabled"
        )
    with manual_build_priority("checkpoint restore"):
        result = build_global_index(config, registry, cold=True)
    incomplete = result.get("publication_incomplete")
    if incomplete:
        raise CheckpointError(
            f"restored index publication did not complete: {incomplete}"
        )
    return int(result.get("chunk_count", 0) or 0)


def _discard_restore_artifacts(rollback_dir: Path, stage: Path) -> None:
    backup_core._discard_rollback_dir(rollback_dir)
    shutil.rmtree(stage, ignore_errors=True)


def _clear_breach_after_trusted_restore(home: Path, master_key: bytes | None) -> None:
    """Resolve the external gate only when the restored ledger proves clean."""
    from daecore.assurance.integrity.breach import BreachWatcher

    watcher = BreachWatcher(home)
    if not watcher.current_state().active:
        return
    if master_key is None or not (home / "meta.enc").is_file():
        raise CheckpointError(
            "the trusted restore did not include verifiable assurance state"
        )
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


def _restore_checkpoint_owned(
    config: Any,
    checkpoint: Path,
    *,
    home: Path,
    master_key: bytes | None,
    force: bool,
    journal_id: str,
    fence: Any,
) -> CheckpointRestoreResult:
    from daecore.testing.crashpoints import crashpoint

    manifest, manifest_digest = load_manifest(checkpoint)
    _verify_checkpoint(checkpoint, master_key=master_key, scratch_root=None)
    _same_home_identity(home, manifest)
    replaced_existing = _canonical_state_exists(home)
    if replaced_existing and not force:
        raise CheckpointError(
            "canonical state already exists; rerun restore with --force to replace it"
        )

    from daecore.setup.fs_probe import read_virtualization_ack
    from daecore.storage.fs_safety import ensure_active_store_fs

    ensure_active_store_fs(home, ack_present=read_virtualization_ack() is not None)
    rollback_dir = backup_core._restore_rollback_dir(config, journal_id)
    stage = backup_core._restore_stage_dir_path(config, journal_id)
    try:
        with backup_core._store_access_for(config, operation="store restore"):
            try:
                backup_core._snapshot_restore_targets(
                    config,
                    rollback_dir,
                    journal_id=journal_id,
                )
                _prepare_stage(checkpoint, stage, manifest, master_key)
                fence.mark_cutover()
                fence.operation_context.require(
                    Authority.CANONICAL_STORE,
                    Effect.REPLACE,
                )
                fence.operation_context.require(Authority.KEY_MATERIAL, Effect.MUTATE)
                _publish_stage(home, stage, manifest)
                # Every declared file is in place but nothing has verified the
                # live result. Dying here must not present an unverified home
                # as a completed restore.
                crashpoint('restore-published-pre-verify')
                record_count = _verify_live_state(home, manifest, master_key)
                erasure_refused_count = _enforce_erasure_authority(
                    config, home, master_key,
                )
                record_count -= erasure_refused_count
                index_chunk_count = _rebuild_derived_index(
                    config,
                    required=(
                        record_count > 0 or _derived_index_artifacts_exist(config)
                    ),
                )
                _clear_breach_after_trusted_restore(home, master_key)
            except BaseException as exc:
                try:
                    if (rollback_dir / "manifest.json").exists():
                        fence.begin_rollback(
                            reason=f"{type(exc).__name__}: restore did not commit"
                        )
                        backup_core._restore_rollback(
                            config,
                            rollback_dir,
                            journal_id=journal_id,
                        )
                except BaseException as rollback_exc:
                    from daecore.storage.recovery import rollback_preserved_message

                    raise backup_core._RestoreRecoveryRequired(
                        rollback_preserved_message(
                            "restore",
                            exc,
                            rollback_exc,
                            rollback_dir,
                        )
                    ) from rollback_exc
                if not isinstance(exc, Exception):
                    raise
                if isinstance(exc, CheckpointError):
                    raise
                raise CheckpointError(f"checkpoint restore failed and rolled back: {exc}") from exc
    finally:
        shutil.rmtree(stage, ignore_errors=True)

    return CheckpointRestoreResult(
        path=checkpoint,
        checkpoint_id=str(manifest["checkpoint_id"]),
        manifest_digest=manifest_digest,
        meta_restored=bool(manifest["canonical"]["meta"]["included"]),
        project_count=len(manifest["canonical"]["projects"]),
        record_count=record_count,
        key_envelope_count=len(manifest["key_envelopes"]),
        replaced_existing=replaced_existing,
        index_rebuilt=index_chunk_count is not None,
        index_chunk_count=index_chunk_count or 0,
        erasure_refused_count=erasure_refused_count,
    )


def restore_checkpoint(
    config: Any,
    checkpoint: Path | str,
    *,
    home: Path | str,
    master_key: bytes | None,
    force: bool = False,
) -> CheckpointRestoreResult:
    """Restore one checkpoint through the installation's offline fence."""
    from daecore.assurance.access import resolve_assurance_home
    from daecore.daemon.maintenance.fence import (
        MaintenanceFenceError,
        enter_offline_maintenance,
    )
    from daecore.operations.errors import OperationAuthorityError, OperationRefusedError
    from daecore.operations.runtime import domain_operation_scope

    root = Path(home)
    configured_home = resolve_assurance_home(config_override=config)
    if root.resolve(strict=False) != configured_home.resolve(strict=False):
        raise CheckpointError("checkpoint restore home differs from configuration")
    source = Path(checkpoint)
    operation_type = "daecore.cli.store.restore"
    journal_id = uuid.uuid4().hex
    rollback_dir = backup_core._restore_rollback_dir_path(config, journal_id)
    stage = backup_core._restore_stage_dir_path(config, journal_id)
    try:
        with domain_operation_scope(operation_type) as operation:
            fence = enter_offline_maintenance(
                config,
                operation_context=operation,
                operation_journal_kind="store-restore-v1",
                operation_journal_id=journal_id,
            )
            with fence:
                try:
                    result = _restore_checkpoint_owned(
                        config,
                        source,
                        home=root,
                        master_key=master_key,
                        force=force,
                        journal_id=journal_id,
                        fence=fence,
                    )
                except BaseException as exc:
                    if (
                        fence.manifest.phase
                        in {MaintenancePhase.FENCED, MaintenancePhase.ROLLBACK}
                        and not isinstance(exc, backup_core._RestoreRecoveryRequired)
                    ):
                        fence.verify_frozen_and_reopen(
                            evidence={
                                "schema_version": 1,
                                "operation_type": operation_type,
                                "journal_id": journal_id,
                                "outcome": (
                                    "preflight-refused"
                                    if fence.manifest.phase is MaintenancePhase.FENCED
                                    else "rolled-back"
                                ),
                                "error_type": type(exc).__name__,
                            },
                            finalize=lambda: _discard_restore_artifacts(
                                rollback_dir,
                                stage,
                            ),
                        )
                    raise
                fence.verify_current_and_reopen(
                    evidence={
                        "schema_version": 1,
                        "operation_type": operation_type,
                        "journal_id": journal_id,
                        "outcome": "restored",
                        "checkpoint_id": result.checkpoint_id,
                        "manifest_digest": result.manifest_digest,
                        "project_count": result.project_count,
                        "record_count": result.record_count,
                    },
                    finalize=lambda: _discard_restore_artifacts(
                        rollback_dir,
                        stage,
                    ),
                )
                return result
    except (MaintenanceFenceError, OperationAuthorityError, OperationRefusedError) as exc:
        raise CheckpointError(str(exc)) from exc
    except BackupRestoreError as exc:
        raise CheckpointError(str(exc)) from exc


__all__ = ["restore_checkpoint"]
