"""Offline, rollback-protected restore for canonical-state checkpoints."""
from __future__ import annotations

import json
import os
import shutil
import uuid
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

from daecore import exception_text, file_probe
from daecore.backup import core as backup_core
from daecore.daemon.maintenance.records import MaintenancePhase
from daecore.file_hash import sha256_file
from daecore.operations.contract import Authority, Effect
from daecore.security.key_material import derive_meta_key
from daecore.storage.database import is_database_interruption, open_encrypted_db
from daecore.storage.encrypted_snapshot import BackupRestoreError, backup_encrypted_store

from . import inspection
from .contracts import (
    CheckpointError,
    CheckpointRestoreResult,
    DamagedLiveStore,
    RestorePlan,
    digest_json,
)
from .verify import _verify_checkpoint, authenticate_manifest, checkpoint_access, load_manifest


def _canonical_state_exists(home: Path) -> bool:
    if file_probe.path_is_file(home / "meta.enc"):
        return True
    projects = home / "projects"
    if not file_probe.path_is_dir(projects):
        return False
    return any(file_probe.path_is_file(path) for path in file_probe.path_glob(projects, "*/store.enc"))


def _same_home_identity(home: Path, manifest: dict[str, Any]) -> None:
    declared = manifest["identity"]
    live = home / ".keystore" / "home-id.json"
    if not declared["included"]:
        raise CheckpointError(
            'checkpoint does not carry an installation identity and cannot '
            'be proved to belong to this installation'
        )
    if not file_probe.path_is_file(live):
        return
    try:
        payload = json.loads(live.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CheckpointError("current installation identity is unreadable") from exc
    if not isinstance(payload, dict) or payload.get("home_id") != declared["home_id"]:
        raise CheckpointError(
            "checkpoint belongs to a different installation identity"
        )


def _erasure_state(home: Path, master_key: bytes | None, *, generation_floor: int = 0) -> tuple[int, int]:
    from daecore.memory.canonical.erasure_ledger import (
        ErasureAuthority,
        erasure_ledger_path,
    )

    if master_key is None:
        if generation_floor or file_probe.path_exists(erasure_ledger_path(home)):
            raise CheckpointError(
                'the live erasure ledger exists but its key is unavailable'
            )
        return 0, 0
    try:
        with ErasureAuthority.open(
            home,
            master_key=master_key,
            create=False,
            read_only=True,
        ) as authority:
            generation = authority.generation()
            if generation < generation_floor:
                raise CheckpointError('the live erasure authority is older than the canonical generation floor')
            return generation, authority.marker_count()
    except Exception as exc:
        raise CheckpointError(
            f'the live erasure authority cannot be proved: {exc}'
        ) from exc


def _provider_record_digest(home: Path) -> str | None:
    from daecore.security.key_material._records import (
        provider_record_path,
        read_provider_record,
    )

    record = read_provider_record(home)
    if record is None:
        return None
    path = provider_record_path(home)
    try:
        return sha256_file(path)
    except OSError as exc:
        raise CheckpointError('live provider record is unreadable') from exc


def _durable_bytes_sha256(path: Path) -> str:
    """Digest a database and its write-ahead log exactly as stored.

    The ``-shm`` index beside them is rebuilt from the log and rewritten by every
    reader, so binding it would make an untouched store look changed. An empty
    log counts as absent because a read-only open may create one.
    """
    wal = path.with_name(path.name + '-wal')
    return digest_json({
        'database': sha256_file(path),
        'wal': sha256_file(wal) if file_probe.path_is_file(wal) and wal.stat().st_size else None,
    })


def _verified_or_damaged(home: Path, path: Path, inspect, *args) -> tuple[Any, DamagedLiveStore | None]:
    """Verify one live database, or disclose it as damaged with its reason.

    Replacing damaged state is what restore is for. A file whose bytes cannot
    even be read stays a refusal, since they could not be kept aside.
    """
    try:
        return inspect(*args), None
    except Exception as exc:  # noqa: BLE001 - every content failure is shown before approval
        if isinstance(exc, MemoryError) or is_database_interruption(exc):
            # Contention, cancellation or exhausted memory says nothing about the content.
            raise
        reason = exception_text.reason(exc)
        try:
            _durable_bytes_sha256(path)
        except OSError as read_exc:
            raise CheckpointError(f'live canonical state could not be verified: {reason}') from read_exc
        return None, DamagedLiveStore(path.relative_to(home).as_posix(), reason)


def _disclosed_floor(path: Path, project_id: str, master_key: bytes) -> int | None:
    """The erasure floor a damaged project store still discloses; None when it cannot.

    Damage elsewhere in the store must not hide a floor that still reads: the
    floor is what exposes a lost or rolled-back erasure ledger. No recorded
    floor means no erasure reached the store.
    """
    from daecore.security.key_material import derive_project_key

    try:
        conn = open_encrypted_db(path, derive_project_key(master_key, project_id), mode='recovery-ro')
        try:
            row = conn.execute("SELECT value FROM daecore_meta WHERE key='erasure_generation_floor'").fetchone()
        finally:
            conn.close()
    except Exception as exc:  # noqa: BLE001 - a floor that cannot be read is unknown
        if isinstance(exc, MemoryError) or is_database_interruption(exc):
            raise
        return None
    if row is None:
        return 0
    try:
        floor = int(row[0])
    except (TypeError, ValueError):
        return None
    return floor if floor >= 0 else None


def _live_preimage(
    home: Path, master_key: bytes | None,
) -> tuple[str, int, int, tuple[DamagedLiveStore, ...]]:
    try:
        # Custody, key and trusted-file refusals stay refusals.
        files = inspection._source_files(home, master_key)
        damaged: list[DamagedLiveStore] = []
        meta_state = None
        if files.meta is not None:
            meta, damage = _verified_or_damaged(home, files.meta, inspection.inspect_meta, files.meta, master_key)
            # A damaged store is bound by path; a recovered or newly damaged one still changes the plan.
            meta_state = meta.change_sha256 if damage is None else 'damaged'
            if damage is not None:
                damaged.append(damage)
        projects: list[dict[str, str]] = []
        # The ledger itself must still open. Every floor a store still discloses
        # bounds it; only a floor the damage made unreadable cannot.
        floor = 0
        for project_id, path in files.projects:
            project, damage = _verified_or_damaged(
                home, path, inspection.inspect_project, path, project_id, master_key,
            )
            if damage is None:
                projects.append({'id': project_id, 'schema_version': project.schema_version,
                                 'change_sha256': project.change_sha256})
                floor = max(floor, project.erasure_generation_floor)
            else:
                disclosed = _disclosed_floor(path, project_id, master_key)
                damage = replace(damage, erasure_floor_unknown=disclosed is None)
                # Whether the floor still reads decides what approval promises about erasure.
                projects.append({'id': project_id, 'damaged': True,
                                 'erasure_floor_unknown': damage.erasure_floor_unknown})
                damaged.append(damage)
                floor = max(floor, disclosed or 0)
        generation, marker_count = _erasure_state(home, master_key, generation_floor=floor)
        return (
            digest_json({
                'canonical_and_custody': {
                    'meta': meta_state,
                    'projects': projects,
                    'key_envelopes': [{'name': item.name, 'sha256': item.sha256} for item in files.envelopes],
                    'identity': None if files.identity is None else files.identity.sha256,
                },
                'provider_record': _provider_record_digest(home),
                'erasure_generation': generation,
                'erasure_marker_count': marker_count,
            }),
            generation,
            marker_count,
            tuple(damaged),
        )
    except CheckpointError:
        raise
    except Exception as exc:
        # Custody, erasure-authority and provider proof may fail at any boundary.
        # Never turn that into an approvable plan.
        raise CheckpointError(f'live canonical state could not be verified: {exc}') from exc


def _checkpoint_master(
    checkpoint: Path,
    manifest: dict[str, Any],
    current_master: bytes | None,
) -> bytes | None:
    if current_master is not None:
        authenticate_manifest(manifest, current_master)
        return current_master

    identity = manifest['identity']
    if not identity['included']:
        raise CheckpointError(
            'checkpoint has no installation '
            'identity that can resolve its recovery key'
        )
    from daecore.security.key_material import recovery_master_candidates

    envelopes = tuple(
        checkpoint / str(item['path']) for item in manifest['key_envelopes']
    )
    accepted: list[bytes] = []
    for candidate in recovery_master_candidates(
        home_id=str(identity['home_id']),
        sealed_files=envelopes,
    ):
        try:
            authenticate_manifest(manifest, candidate.key)
        except CheckpointError:
            continue
        accepted.append(candidate.key)
    unique = set(accepted)
    if len(unique) != 1:
        raise CheckpointError(
            'checkpoint recovery key could not be proved uniquely against '
            'its authenticated manifest and canonical state'
        )
    return unique.pop()


def plan_restore(
    checkpoint: Path | str,
    *,
    home: Path | str,
    master_key: bytes | None,
) -> RestorePlan:
    """Resolve and prove the exact replacement before operator approval."""
    with checkpoint_access(checkpoint):
        root = Path(home)
        source = Path(checkpoint)
        manifest, manifest_digest = load_manifest(source)
        _same_home_identity(root, manifest)
        resolved_master = _checkpoint_master(source, manifest, master_key)
        verification = _verify_checkpoint(
            source,
            master_key=resolved_master,
            scratch_root=None,
            expected_manifest_digest=manifest_digest,
        )
        preimage, generation, marker_count, damaged = _live_preimage(root, master_key)
        identity = manifest['identity']
        return RestorePlan(
            path=source,
            checkpoint_id=str(manifest['checkpoint_id']),
            created_at=str(manifest['created_at']),
            manifest_digest=manifest_digest,
            destination_home=root,
            destination_home_id=(
                str(identity['home_id']) if identity['included'] else None
            ),
            live_preimage_digest=preimage,
            erasure_generation=generation,
            erasure_marker_count=marker_count,
            meta_included=bool(manifest['canonical']['meta']['included']),
            project_count=verification.project_count,
            record_count=verification.record_count,
            key_envelope_count=len(manifest['key_envelopes']),
            custody_binding_required=(master_key is None and resolved_master is not None),
            master_key=resolved_master,
            damaged_live_stores=damaged,
        )


def _revalidate_plan(plan: RestorePlan) -> dict[str, Any]:
    manifest, digest = load_manifest(plan.path)
    if digest != plan.manifest_digest:
        raise CheckpointError('checkpoint changed after the restore plan was approved')
    _verify_checkpoint(
        plan.path,
        master_key=plan.master_key,
        scratch_root=None,
        expected_manifest_digest=plan.manifest_digest,
    )
    _same_home_identity(plan.destination_home, manifest)
    preimage, generation, marker_count, _damaged = _live_preimage(
        plan.destination_home,
        plan.master_key,
    )
    if (
        preimage != plan.live_preimage_digest
        or generation != plan.erasure_generation
        or marker_count != plan.erasure_marker_count
    ):
        raise CheckpointError(
            'the live installation changed after the restore plan was approved'
        )
    return manifest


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
            for sidecar in file_probe.path_glob(target.parent, f'{target.name}-*'):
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
    *,
    owner_home: Path,
) -> None:
    if file_probe.path_exists(stage):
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
                owner_home=owner_home,
            )

    from daecore.security.key_material import derive_project_key

    staged_projects = stage / "projects"
    staged_projects.mkdir()
    for project in projects:
        assert master_key is not None
        with _readable_copy(checkpoint, project, read_copies) as source:
            backup_encrypted_store(
                source,
                staged_projects / project["id"] / "store.enc",
                derive_project_key(master_key, project["id"]),
                owner_home=owner_home,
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
    from daecore.operations.context import require_operation_authority
    from daecore.testing.crashpoints import crashpoint

    require_operation_authority(Authority.CANONICAL_STORE, Effect.REPLACE)
    require_operation_authority(Authority.KEY_MATERIAL, Effect.MUTATE)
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
    if file_probe.path_exists(live_projects):
        if not file_probe.path_is_dir(live_projects) or file_probe.path_is_symlink(live_projects):
            raise CheckpointError("canonical projects target is not a trusted directory")
        shutil.rmtree(live_projects)
    os.replace(stage / "projects", live_projects)

    keystore = home / ".keystore"
    if file_probe.path_exists(keystore) and (not file_probe.path_is_dir(keystore) or file_probe.path_is_symlink(keystore)):
        raise CheckpointError("canonical keystore target is not a trusted directory")
    keystore.mkdir(parents=True, exist_ok=True)
    staged_envelopes = stage / "key-envelopes"
    if file_probe.path_is_dir(staged_envelopes):
        for source in sorted(staged_envelopes.iterdir(), key=lambda item: item.name):
            target = keystore / source.name
            # Preserve a working live envelope. The checkpoint copy is recovery
            # material for a missing envelope, not authority to replace an
            # already-resolved platform key handle.
            if not file_probe.path_exists(target):
                os.replace(source, target)
    staged_identity = stage / "identity" / "home-id.json"
    live_identity = keystore / "home-id.json"
    if file_probe.path_is_file(staged_identity) and not file_probe.path_exists(live_identity):
        os.replace(staged_identity, live_identity)


def _verify_live_state(
    home: Path,
    manifest: dict[str, Any],
    master_key: bytes | None,
) -> int:
    meta = manifest["canonical"]["meta"]
    if meta["included"]:
        assert master_key is not None
        observed = inspection.inspect_meta(home / "meta.enc", master_key)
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
    elif file_probe.path_exists(home / "meta.enc"):
        raise CheckpointError("empty checkpoint left an undeclared meta-store")

    declared_projects = {
        str(project["id"]): project
        for project in manifest["canonical"]["projects"]
    }
    live_projects = {
        path.parent.name
        for path in file_probe.path_glob(home / "projects", "*/store.enc")
        if file_probe.path_is_file(path)
    }
    if live_projects != set(declared_projects):
        raise CheckpointError("restored project inventory differs from its checkpoint")
    record_count = 0
    for project_id, expected_project in declared_projects.items():
        assert master_key is not None
        observed = inspection.inspect_project(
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
        if not file_probe.path_is_file(live):
            raise CheckpointError("restored key envelope is missing")
    return record_count


def _bind_restored_custody(
    config: Any, home: Path, expected_master: bytes | None,
) -> None:
    """Finish provider ownership after restoring identity and key envelopes."""
    if expected_master is None:
        return
    import hmac

    from daecore.security.key_material import bootstrap_master

    resolved = bootstrap_master(config=config, home=home)
    if not hmac.compare_digest(bytes(resolved.key), bytes(expected_master)):
        raise CheckpointError(
            'restored key custody does not match the key that verified the checkpoint'
        )


def _enforce_erasure_authority(
    config: Any, home: Path, master_key: bytes | None, *, generation_floor: int, texts,
) -> int:
    """Converge the unpublished restored state against permanent decisions.

    The same inverse and erasure owner governs warm recovery and transfer.
    Dependency proof uses the exact sources selected for this restore, never
    an unrelated live index. Any conflict leaves rollback in charge.
    """
    from contextlib import nullcontext

    from daecore.memory.canonical.erasure_ledger import ErasureAuthority, erasure_admission
    from daecore.memory.correction_dependencies import source_view
    from daecore.memory.exclusion_recovery import converge_exclusions
    from daecore.memory.store import MemoryStore, StoreNotProvisionedError
    from daecore.security.key_material import derive_memory_key

    if master_key is None:
        return 0
    try:
        store = MemoryStore(config, encryption_key=derive_memory_key(master_key), create=generation_floor > 0)
    except StoreNotProvisionedError:
        return 0
    try:
        snapshot = erasure_admission(home,
                                     generation_floor=max(generation_floor, store.database.erasure_generation_floor()),
                                     master_key=master_key)
        if snapshot.generation == 0:
            return 0
        proof = (source_view(texts) if texts is not None
                 else nullcontext((lambda _identity: set(), None)))
        with proof as (references, deadline), ErasureAuthority.open(home, master_key=master_key) as authority:
            counts = converge_exclusions(store, snapshot.exclusions, source_references=references,
                                         deadline=deadline, admit=authority.import_exclusions)
            authority.complete_pending_cancellations()
        return counts.records_deleted
    finally:
        store.close()


def _prepare_restored_memory(config: Any, master_key: bytes | None) -> None:
    """Prepare verified restored memory for a new publication.

    Labels are derived from text; the labeler derives them again for the
    restored records and documents. Old edit handles must not regain validity
    from the snapshot. The checkpoint itself is never modified; a failed,
    unpublished restore still rolls back to the exact prior installation.
    """
    from daecore.memory.store import MemoryStore, StoreNotProvisionedError
    from daecore.security.key_material import derive_memory_key
    from daecore.workspace.project_membership import local_descriptor
    from daecore.workspace.registry import load_registry

    if master_key is None:
        return
    registry = load_registry()
    entries = registry.workspaces if registry is not None else ()
    try:
        store = MemoryStore(config, encryption_key=derive_memory_key(master_key), create=bool(entries))
    except StoreNotProvisionedError:
        return
    try:
        missing_entries = entries
        if entries and file_probe.path_exists(store.database.store_path):
            existing = store.database.project_view(registry).descriptors
            missing_entries = [entry for entry in entries if entry.workspace_id not in existing]
        # Only a fresh observation can distinguish a network remote from a local Git path.
        missing = [local_descriptor(entry) for entry in missing_entries]
        store.database.rotate_publication_epoch(registered_projects=tuple(e.workspace_id for e in entries),
                                                missing_descriptors=missing)
        store.purge_facet_labels()
    finally:
        store.close()


def _rebuild_derived_index(config: Any, *, required: bool, restore: str, documents_sealed) -> int | None:
    """Build one clean derived generation from restored canonical state."""
    from daecore.retrieval.rebuild import rebuild_index, rebuild_restored_memories
    from daecore.storage.index.generations import manual_build_priority
    from daecore.workspace.registry import load_registry

    registry = load_registry()
    memory_only = registry is None or not registry.enabled_workspaces()
    if memory_only and not required:
        documents_sealed(None)
        return None
    with manual_build_priority("checkpoint restore"):
        if memory_only:
            result = rebuild_restored_memories(config, registry, restore=restore, documents_sealed=documents_sealed)
        else:
            result = rebuild_index(config, registry, cold=True, persist_workspace_availability=False,
                                   restore=restore, documents_sealed=documents_sealed)
    incomplete = result.get("publication_incomplete")
    if incomplete:
        raise CheckpointError(
            f"restored index publication did not complete: {incomplete}"
        )
    return int(result.get("chunk_count", 0) or 0)


def _keep_damaged_aside(
    home: Path, rollback_dir: Path, damaged: tuple[DamagedLiveStore, ...], journal_id: str,
) -> Path | None:
    """Copy each replaced damaged database out of the rollback snapshot, byte for byte.

    The snapshot holds the store as it was once restore stopped Daecore, and it
    is released once the restore completes; this copy stays for the person to
    inspect or delete. A copy that differs from the snapshot fails the restore,
    which then rolls back to the damaged state rather than lose it. Each copy
    and directory entry reaches the disk before the snapshot can be released.
    """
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
            snapshot = rollback_dir / 'canonical-files' / relative if len(relative.parts) == 1 else rollback_dir / relative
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
            if _durable_bytes_sha256(target) != _durable_bytes_sha256(snapshot):
                raise CheckpointError(f'the damaged store {store.path} could not be kept aside unchanged')
            directory = target
            while directory != home:
                sync_parent(directory)
                directory = directory.parent
    except BaseException:
        # Rollback returns the damaged state itself, so a partial copy has no use.
        shutil.rmtree(kept, ignore_errors=True)
        raise
    return kept


def _clear_breach_after_trusted_restore(home: Path, master_key: bytes | None) -> None:
    """Resolve the external gate only when the restored ledger proves clean."""
    from daecore.assurance.integrity.breach import BreachWatcher

    watcher = BreachWatcher(home)
    if not watcher.current_state().active:
        return
    if master_key is None or not file_probe.path_is_file(home / "meta.enc"):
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
    plan: RestorePlan,
    *,
    journal_id: str,
    fence: Any,
) -> CheckpointRestoreResult:
    with checkpoint_access(plan.path):
        from daecore.testing.crashpoints import crashpoint

        home = plan.destination_home
        checkpoint = plan.path
        master_key = plan.master_key
        from daecore.daemon.maintenance.completion import settle_retained_imports
        from daecore.operation_files import WorkError
        from daecore.retrieval.rebuild import derived_index_artifacts_exist

        manifest = _revalidate_plan(plan)
        manifest_digest = plan.manifest_digest
        # Restore always replaces the complete checkpointed state as one unit.
        # Approving that replacement is the command surface's job, and it happens
        # against a rendered plan before this fence is ever entered.
        replaced_existing = _canonical_state_exists(home)

        from daecore.storage.database import ensure_active_store_fs, read_virtualization_ack

        ensure_active_store_fs(home, ack_present=read_virtualization_ack() is not None)
        from daecore.memory.publication import exclusive_publication
        from daecore.operation_files import WorkArea

        with (
            exclusive_publication(),
            backup_core.RESTORE_ROLLBACK_FAMILY.allocate(home, journal_id) as rollback_work,
            WorkArea(home).allocate('restore-stage', work_id=journal_id, reason='restore stage is no longer in use') as stage_work,
        ):
            rollback_dir = rollback_work.payload
            stage = stage_work.payload
            kept_aside = None
            with backup_core._store_access_for(config, operation="memory restore"):
                try:
                    backup_core.snapshot_restore_targets(
                        config,
                        rollback_dir,
                        journal_id=journal_id,
                    )
                    rollback_work.retain('resumable', reason='maintenance journal may require rollback', reference=journal_id)
                    _prepare_stage(checkpoint, stage, manifest, master_key, owner_home=home)
                    fence.mark_cutover()
                    try:
                        settle_retained_imports(home)
                    except (OSError, WorkError) as exc:
                        raise CheckpointError(f'the previous import still needs its completion proof: {exc}') from exc
                    fence.operation_context.require(
                        Authority.CANONICAL_STORE,
                        Effect.REPLACE,
                    )
                    fence.operation_context.require(Authority.KEY_MATERIAL, Effect.MUTATE)
                    _erasure_state(home, master_key, generation_floor=plan.erasure_generation)
                    _publish_stage(home, stage, manifest)
                    # Every declared file is in place but nothing has verified the
                    # live result. Dying here must not present an unverified home
                    # as a completed restore.
                    crashpoint('restore-published-pre-verify')
                    if plan.custody_binding_required:
                        _bind_restored_custody(config, home, master_key)
                    record_count = _verify_live_state(home, manifest, master_key)
                    erasure_refused_count = 0

                    def prove_documents(connection):
                        from contextlib import nullcontext

                        from daecore.retrieval.build.ledger_candidate import sealed_document_texts

                        nonlocal erasure_refused_count
                        documents = closing(sealed_document_texts(connection)) if connection is not None else nullcontext()
                        with documents as texts:
                            erasure_refused_count = _enforce_erasure_authority(
                                config, home, master_key, generation_floor=plan.erasure_generation, texts=texts)
                        crashpoint('restore-converged-pre-index')
                        _prepare_restored_memory(config, master_key)

                    index_chunk_count = _rebuild_derived_index(
                        config, restore=journal_id, documents_sealed=prove_documents,
                        required=(
                            record_count > 0 or derived_index_artifacts_exist(config)
                        ),
                    )
                    record_count -= erasure_refused_count
                    # After every verification, so a failure rolls back to the
                    # damaged state instead of losing it, and before the breach
                    # gate is cleared, which a rollback would not restore.
                    fence.operation_context.require(Authority.RECOVERY_ARTIFACT, Effect.MUTATE)
                    kept_aside = _keep_damaged_aside(home, rollback_dir, plan.damaged_live_stores, journal_id)
                    _clear_breach_after_trusted_restore(home, master_key)
                except BaseException as exc:
                    try:
                        if file_probe.path_exists(rollback_dir / "manifest.json"):
                            fence.begin_rollback(
                                reason=f"restore did not commit: {exception_text.error_kind(exc)}"
                            )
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
                    if kept_aside is not None:
                        # The rollback put the damaged store itself back.
                        shutil.rmtree(kept_aside, ignore_errors=True)
                    if not isinstance(exc, Exception):
                        raise
                    if isinstance(exc, CheckpointError):
                        raise
                    raise CheckpointError(f"checkpoint restore failed and rolled back: {exc}") from exc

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
            kept_aside=kept_aside,
        )


def restore_checkpoint(
    config: Any,
    plan: RestorePlan,
    *,
    home: Path | str,
) -> CheckpointRestoreResult:
    """Restore one checkpoint through the installation's offline fence."""
    from daecore.assurance.access import resolve_assurance_home
    from daecore.daemon.fence import (
        MaintenanceFenceError,
        enter_offline_maintenance,
    )
    from daecore.operations.errors import OperationAuthorityError, OperationRefusedError
    from daecore.operations.runtime import domain_operation_scope

    root = Path(home)
    configured_home = resolve_assurance_home(config_override=config)
    if root.resolve(strict=False) != configured_home.resolve(strict=False):
        raise CheckpointError("checkpoint restore home differs from configuration")
    if root.resolve(strict=False) != plan.destination_home.resolve(strict=False):
        raise CheckpointError('restore plan targets a different Daecore home')
    operation_type = "daecore.cli.store.restore"
    journal_id = uuid.uuid4().hex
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
                        plan,
                        journal_id=journal_id,
                        fence=fence,
                    )
                except BaseException as exc:
                    if (
                        fence.manifest.phase
                        in {MaintenancePhase.FENCED, MaintenancePhase.ROLLBACK}
                        and not isinstance(exc, backup_core._RestoreRecoveryRequired)
                    ):
                        evidence = {
                            "schema_version": 1,
                            "operation_type": operation_type,
                            "journal_id": journal_id,
                            "outcome": (
                                "preflight-refused"
                                if fence.manifest.phase is MaintenancePhase.FENCED
                                else "rolled-back"
                            ),
                            "error_type": exception_text.type_name(exc),
                        }
                        reopen = (
                            fence.verify_current_and_reopen
                            if fence.manifest.phase is MaintenancePhase.FENCED
                            else fence.verify_frozen_and_reopen
                        )
                        reopen(
                            evidence=evidence,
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
                )
                return result
    except (MaintenanceFenceError, OperationAuthorityError, OperationRefusedError) as exc:
        raise CheckpointError(str(exc)) from exc
    except BackupRestoreError as exc:
        raise CheckpointError(str(exc)) from exc


__all__ = ["plan_restore", "restore_checkpoint"]
