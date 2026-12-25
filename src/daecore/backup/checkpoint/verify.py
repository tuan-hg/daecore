"""Independent scratch verification for canonical-state checkpoints."""

from __future__ import annotations

import contextlib
import hashlib
import os
import shutil
import stat
import tempfile
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from daecore import disk_capacity, file_probe
from daecore._exclusive_lock import LockHeldError, acquire_exclusive
from daecore.assurance.events import AssuranceEventType
from daecore.assurance.ledger import AssuranceLedger
from daecore.backup.checkpoint.contracts import (
    MANIFEST_DIGEST_NAME,
    MANIFEST_NAME,
    CheckpointError,
    CheckpointScratchUnavailable,
    ScratchVerification,
    digest_json,
)
from daecore.file_hash import sha256_file
from daecore.operation_files import collection
from daecore.operation_files.results import WorkError, WorkResult
from daecore.operation_files.work_area import WorkArea
from daecore.operations.contract import Authority, Effect
from daecore.operations.registry import INTERNAL_OPERATION_TYPES
from daecore.operations.runtime import domain_authority_scope
from daecore.private_files import restrict_owned_directory
from daecore.security.key_material import derive_meta_key
from daecore.sqlite_identity import require_database_integrity, semantic_database_digest
from daecore.stage_timings import stage
from daecore.storage.database import open_encrypted_db, verify_page_integrity
from daecore.storage.encrypted_meta_schema import validate_encrypted_meta_schema

from .manifest import authenticate_manifest, load_manifest, validate_identity


class CheckpointInUse(CheckpointError):
    """An active reader or restore plan still depends on this artifact."""


@dataclass(frozen=True, slots=True)
class CreationEvidence:
    """A creator can reuse its source ledger proof only if its private copy matches the source."""

    ledger_proven: bool
    whole_digests: Mapping[str, str]


@contextlib.contextmanager
def checkpoint_access(checkpoint: Path | str, *, removing: bool = False):
    """A removal must acquire the exclusive pin before changing checkpoint bytes."""
    key = os.path.normcase(str(Path(checkpoint).resolve()))
    identity = hashlib.sha256(key.encode('utf-8')).hexdigest()
    with contextlib.ExitStack() as stack:
        try:
            area = WorkArea(_scratch_parent(None, create=True))
            stack.enter_context(
                area.pin(
                    'checkpoint-read',
                    identity,
                    exclusive=removing,
                    reason='checkpoint access finished',
                )
            )
        except LockHeldError as exc:
            raise CheckpointInUse('checkpoint is being read or restored') from exc
        except (OSError, WorkError) as exc:
            # The reader record lives in the verification scratch area, not the checkpoint.
            raise CheckpointScratchUnavailable(
                f'checkpoint read ownership is not verifiable: {exc}'
            ) from exc
        yield


_VERIFY_OPERATION = INTERNAL_OPERATION_TYPES["recovery-checkpoint-verify"]
_META_GOVERNANCE_TABLES = (
    "checkpoints",
    "merkle_roots",
)
# Source inspection and verification exclude the same recorder bookkeeping.
_GOVERNED_EXCLUDED_EVENT_TYPES = tuple(
    item.value
    for item in (
        AssuranceEventType.CHECKPOINT_CREATED,
        AssuranceEventType.CHECKPOINT_VERIFIED,
        AssuranceEventType.CHECKPOINT_FAILED,
        AssuranceEventType.OBSERVATION_HEARTBEAT,
        AssuranceEventType.OBSERVATION_SEALED,
        AssuranceEventType.MONITOR_RESUMED,
    )
)


def _declared_files(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    declared: dict[str, dict[str, Any]] = {}
    meta = manifest["canonical"]["meta"]
    if meta["included"]:
        declared[meta["path"]] = meta
    for project in manifest["canonical"]["projects"]:
        declared[project["path"]] = project
    for envelope in manifest["key_envelopes"]:
        declared[envelope["path"]] = envelope
    identity = manifest["identity"]
    if identity["included"]:
        declared[identity["path"]] = identity
    return declared


def _actual_files(root: Path) -> set[str]:
    files: set[str] = set()
    try:
        for current, directories, names in file_probe.path_walk(root):
            current_path = Path(current)
            for name in tuple(directories) + tuple(names):
                if file_probe.path_is_symlink(current_path / name):
                    raise CheckpointError("checkpoint cannot contain symbolic links")
            for name in names:
                files.add((current_path / name).relative_to(root).as_posix())
    except OSError as exc:
        raise CheckpointError("checkpoint file inventory is unreadable") from exc
    return files


@stage('digests')
def _verify_declared_files(root: Path, manifest: dict[str, Any]) -> int:
    declared = _declared_files(manifest)
    expected = set(declared) | {MANIFEST_NAME, MANIFEST_DIGEST_NAME}
    actual = _actual_files(root)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise CheckpointError(
            f"checkpoint files differ from the sealed manifest (missing={missing}, extra={extra})"
        )
    total_size = 0
    for relative, entry in declared.items():
        path = root / Path(relative)
        try:
            size = path.stat().st_size
        except OSError as exc:
            raise CheckpointError(f"checkpoint file is unreadable: {relative}") from exc
        if size != entry["size_bytes"] or sha256_file(path) != entry["ciphertext_sha256"]:
            raise CheckpointError(f"checkpoint file identity differs: {relative}")
        total_size += size
    return total_size


def _copy_to_scratch(root: Path, scratch: Path, manifest: dict[str, Any]) -> None:
    for relative in _declared_files(manifest):
        if not relative.startswith("canonical/"):
            continue
        source = root / Path(relative)
        destination = scratch / Path(relative)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)


def _governed_row_count(conn) -> int:
    governed_row_count = sum(
        int(conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0])
        for table in _META_GOVERNANCE_TABLES
    )
    placeholders = ",".join("?" for _ in _GOVERNED_EXCLUDED_EVENT_TYPES)
    governed_row_count += int(
        conn.execute(
            f"SELECT COUNT(*) FROM assurance_ledger WHERE event_type NOT IN ({placeholders})",
            _GOVERNED_EXCLUDED_EVENT_TYPES,
        ).fetchone()[0]
    )
    return governed_row_count


def _verify_meta(
    path: Path,
    master_key: bytes,
    expected: dict[str, Any],
    *,
    creation: CreationEvidence | None,
) -> None:
    immutable = creation is not None
    conn = open_encrypted_db(
        path,
        derive_meta_key(master_key),
        mode="snapshot-ro" if immutable else "recovery-ro",
    )
    lock = threading.RLock()
    try:
        conn.execute('BEGIN')
        with stage('database'):
            validate_encrypted_meta_schema(conn)
            require_database_integrity(conn)
        with stage('pages'):
            if not verify_page_integrity(conn):
                raise CheckpointError("checkpoint meta cipher integrity failed")
        ledger = AssuranceLedger(lambda: conn, lock)
        with stage('ledger'):
            if creation is not None and creation.ledger_proven:
                # The creator proved this ledger on the source it copied; the
                # semantic digest below shows the copy holds exactly that state.
                head, projection_digest = ledger.head(), ledger.projection_digest()
            else:
                # One pass proves the chain, the heartbeat journal and the projection
                # replay; the separate integrity check would only repeat the first two.
                head, projection_digest, _events = ledger.verify_projection_consistency_boundary()
        with stage('digests'):
            semantic_digest = semantic_database_digest(conn)
        schema_row = conn.execute(
            "SELECT value FROM daecore_meta WHERE key='encrypted_meta_schema_version'"
        ).fetchone()
        schema_version = None if schema_row is None else str(schema_row[0])
        governed_row_count = _governed_row_count(conn)
    finally:
        conn.close()
    actual = {
        "semantic_sha256": semantic_digest,
        "schema_version": schema_version,
        "ledger_sequence": head.sequence,
        "ledger_event_hash": head.event_hash,
        "projection_digest": projection_digest,
        "governed_row_count": governed_row_count,
    }
    if any(expected[key] != value for key, value in actual.items()):
        raise CheckpointError("checkpoint meta semantic identity differs from its manifest")


def _verify_project(
    path: Path,
    master_key: bytes,
    expected: dict[str, Any],
    *,
    creation: CreationEvidence | None,
) -> None:
    immutable = creation is not None
    whole_sha256 = creation.whole_digests[expected['id']] if immutable else None
    from daecore.memory.canonical.store_schema import (
        open_store_snapshot,
        read_encrypted_store_identity,
    )
    from daecore.security.key_material import derive_project_key

    with (
        stage('database'),
        open_store_snapshot(
            path,
            derive_project_key(master_key, expected['id']),
            immutable=immutable,
        ) as conn,
    ):
        with stage('pages'):
            if not verify_page_integrity(conn):
                raise CheckpointError(
                    f"checkpoint project {expected['id']} cipher integrity failed"
                )
        with stage('digests'):
            identity = read_encrypted_store_identity(conn)
    comparisons = {
        "schema_version": str(identity["schema_version"]),
        "semantic_sha256": str(identity["semantic_sha256"]),
        "record_count": int(identity["record_count"]),
        "canonical_row_count": int(identity["canonical_row_count"]),
        "projection_outbox_count": int(identity["projection_outbox_count"]),
        "projection_outbox_max_seq": int(identity["projection_outbox_max_seq"]),
    }
    whole_differs = whole_sha256 is not None and identity['whole_sha256'] != whole_sha256
    if whole_differs or any(expected[key] != value for key, value in comparisons.items()):
        raise CheckpointError(f"checkpoint project {expected['id']} semantic identity differs")


def _protect_directory(parent, uid, info, create):
    if not stat.S_ISDIR(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
        raise CheckpointScratchUnavailable(
            'checkpoint verification directory is not owned and protected'
        )
    if uid is None:
        if create:
            _protect_windows_directory(parent)
        return
    _protect_posix_directory(parent, uid, info)


def _protect_posix_directory(parent, uid, info):
    if info.st_uid != uid or info.st_mode & 0o022:
        raise CheckpointScratchUnavailable(
            'checkpoint verification directory is not owned and protected'
        )
    if info.st_mode & 0o077:
        # Tighten an owned root without following a replacement link or
        # moving live locks.
        descriptor = os.open(parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            current = os.fstat(descriptor)
            if (current.st_dev, current.st_ino, current.st_uid) != (info.st_dev, info.st_ino, uid):
                raise CheckpointScratchUnavailable('checkpoint verification directory changed')
            os.fchmod(descriptor, 0o700)
        finally:
            os.close(descriptor)


def _protect_windows_directory(parent):
    # The shared temp folder may grant other principals write access
    # (host sandboxes do); this owned folder must not inherit it.
    try:
        restrict_owned_directory(parent)
    except OSError as exc:
        raise CheckpointScratchUnavailable(
            f'checkpoint verification directory cannot be protected: {exc}'
        ) from exc


def _scratch_parent(scratch_root: Path | str | None, *, create: bool = False) -> Path:
    if scratch_root is not None:
        return Path(scratch_root)
    base = Path(tempfile.gettempdir()) / 'daecore-checkpoint-verification'
    uid = os.getuid() if hasattr(os, 'getuid') else None
    parent = base if uid is None else base.with_name(f'{base.name}-{uid}')
    if create:
        parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        info = parent.lstat()
    except FileNotFoundError:
        return parent
    _protect_directory(parent, uid, info, create)
    return parent


def _verify_payload(
    root: Path,
    manifest: dict[str, Any],
    master_key: bytes | None,
    *,
    creation: CreationEvidence | None = None,
) -> ScratchVerification:
    immutable = creation is not None
    meta = manifest["canonical"]["meta"]
    if meta["included"]:
        assert master_key is not None
        _verify_meta(
            root / meta["path"],
            master_key,
            meta,
            creation=creation,
        )
    record_count = 0
    for project in manifest["canonical"]["projects"]:
        assert master_key is not None
        _verify_project(
            root / project["path"],
            master_key,
            project,
            creation=creation,
        )
        record_count += int(project["record_count"])
    evidence = digest_json(
        {
            "checkpoint_id": manifest["checkpoint_id"],
            "source_digest": manifest["source_digest"],
            "project_count": len(manifest["canonical"]["projects"]),
            "record_count": record_count,
            "meta_included": bool(meta["included"]),
            "index_rebuild_plannable": True,
        }
    )
    return ScratchVerification(
        checkpoint_id=manifest["checkpoint_id"],
        evidence_digest=evidence,
        project_count=len(manifest["canonical"]["projects"]),
        record_count=record_count,
        empty=(
            int(meta.get("governed_row_count", 0)) == 0
            and all(
                int(project["canonical_row_count"]) == 0
                for project in manifest["canonical"]["projects"]
            )
        ),
        index_rebuild_plannable=True,
        scratch_removed=immutable,
    )


def _file_stamps(root: Path) -> dict[str, tuple[int, ...]]:
    """Bracket the creator's full verification with file identities under its work lease."""
    result = {}
    for relative in _actual_files(root):
        info = (root / relative).stat()
        result[relative] = (
            info.st_dev,
            info.st_ino,
            info.st_size,
            info.st_mtime_ns,
            info.st_ctime_ns,
        )
    return result


def _require_scratch_capacity(parent: Path, total_size: int) -> None:
    required_free = max(1024 * 1024, total_size * 2)
    capacity = disk_capacity.assess_capacity([(parent, required_free)])
    if capacity.sufficient is False:
        raise CheckpointScratchUnavailable("checkpoint scratch verification has insufficient space")
    if capacity.sufficient is not True:
        raise CheckpointScratchUnavailable(
            f'checkpoint scratch capacity cannot be measured: {capacity.error}'
        )


def _cleanup_progressed(cleanup):
    if cleanup is None or cleanup.status != 'deferred':
        return False
    return cleanup.bytes_removed > 0 or cleanup.entries_removed > 0


def _finish_cleanup(area, work) -> None:
    # Larger copies can take several collection pages. Stop on contention or lack of progress.
    cleanup = work.cleanup
    deadline = time.monotonic() + 30.0
    while _cleanup_progressed(cleanup) and time.monotonic() < deadline:
        cleanup = area.collect_released(work.path, seconds=max(0.0, deadline - time.monotonic()))
    removed = cleanup is not None and cleanup.status in {'removed', 'absent'}
    if not removed:
        reason = cleanup.reason if cleanup is not None else 'cleanup produced no result'
        # The checkpoint verified; only its scratch could not be removed yet.
        raise CheckpointScratchUnavailable(
            f'checkpoint scratch cleanup remains pending: {work.path} ({reason})'
        )


@contextlib.contextmanager
def _scratch_copy(root, manifest, scratch_root, total_size):
    preparing = True
    try:
        parent = _scratch_parent(scratch_root, create=True)
        parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        lock_path = parent / ".verify.lock"
        lock_context = acquire_exclusive(
            lock_path,
            contention_message="another checkpoint scratch verification is active",
        )
        with lock_context:
            _require_scratch_capacity(parent, total_size)
            area = WorkArea(parent)
            with area.allocate(
                'checkpoint-verify', reason='independent verification finished'
            ) as work:
                scratch = work.payload
                scratch.mkdir(mode=0o700)
                _copy_to_scratch(root, scratch, manifest)
                preparing = False
                yield scratch
            _finish_cleanup(area, work)
    except (CheckpointError, LockHeldError):
        raise
    except Exception as exc:
        if preparing:
            raise CheckpointScratchUnavailable(f"checkpoint scratch is unavailable: {exc}") from exc
        raise


def _verify_identity(root, manifest):
    identity = manifest["identity"]
    if identity["included"]:
        validate_identity(root / identity["path"], identity["home_id"])


def _read_verified_manifest(root, expected_manifest_digest, master_key):
    manifest, _manifest_digest = load_manifest(root)
    if expected_manifest_digest is not None and _manifest_digest != expected_manifest_digest:
        raise CheckpointError('checkpoint changed during verification')
    authenticate_manifest(manifest, master_key)
    total_size = _verify_declared_files(root, manifest)
    has_encrypted_state = bool(
        manifest["canonical"]["meta"]["included"] or manifest["canonical"]["projects"]
    )
    key_size = 0 if master_key is None else len(master_key)
    if has_encrypted_state and key_size != 32:
        raise CheckpointError("a 32-byte master key is required to verify this checkpoint")
    return manifest, total_size


@contextlib.contextmanager
def _verification_errors():
    try:
        yield
    except LockHeldError as exc:
        raise CheckpointScratchUnavailable(str(exc)) from exc
    except CheckpointError:
        raise
    except Exception as exc:
        raise CheckpointError(f"checkpoint scratch verification failed: {exc}") from exc


def _verify_checkpoint(
    checkpoint: Path | str,
    *,
    master_key: bytes | None,
    scratch_root: Path | str | None,
    expected_manifest_digest: str | None = None,
    creation: CreationEvidence | None = None,
) -> ScratchVerification:
    """Only creators holding the private stage may verify directly on its immutable files."""
    with checkpoint_access(checkpoint):
        root = Path(checkpoint)
        if not file_probe.path_is_dir(root):
            raise CheckpointError("checkpoint directory does not exist")
        stamps = _file_stamps(root) if creation is not None else None
        manifest, total_size = _read_verified_manifest(root, expected_manifest_digest, master_key)
        with _verification_errors():
            if creation is not None:
                result = _verify_payload(root, manifest, master_key, creation=creation)
                _verify_identity(root, manifest)
                if _file_stamps(root) != stamps:
                    raise CheckpointError("checkpoint files changed during verification")
                return result

            with _scratch_copy(root, manifest, scratch_root, total_size) as scratch:
                result = _verify_payload(scratch, manifest, master_key)
                _verify_identity(root, manifest)
            return replace(result, scratch_removed=True)


def verify_checkpoint(
    checkpoint: Path | str,
    *,
    home: Path | str | None = None,
    master_key: bytes | None,
    scratch_root: Path | str | None = None,
) -> ScratchVerification:
    """Restore and semantically verify one artifact outside authoritative paths."""
    del home  # The proof intentionally does not trust or mutate the live home.
    with domain_authority_scope(
        internal_operation_type=_VERIFY_OPERATION,
        authority=Authority.CANONICAL_STORE,
        effect=Effect.OBSERVE,
    ):
        return _verify_checkpoint(
            checkpoint,
            master_key=master_key,
            scratch_root=scratch_root,
        )


def reap_stale_checkpoint_scratch(
    *,
    scratch_root: Path | str | None = None,
) -> int:
    """Run the scheduler's scratch sweep and return its removed-group count."""
    results = collect_verification_scratch(scratch_root=scratch_root)
    failures = [item for item in results if item.status == 'failed']
    if failures:
        raise CheckpointError('; '.join(item.reason for item in failures))
    return sum(item.status == 'removed' for item in results)


def collect_verification_scratch(
    *,
    scratch_root: Path | str | None = None,
) -> tuple[WorkResult, ...]:
    """Collect only work admitted by the current ownership mechanism."""
    parent = _scratch_parent(scratch_root)
    if not file_probe.path_exists(parent):
        return ()
    return collection.collect(parent)


__all__ = [
    'checkpoint_access',
    'CheckpointInUse',
    'CreationEvidence',
    'load_manifest',
    'verify_checkpoint',
    'reap_stale_checkpoint_scratch',
    'collect_verification_scratch',
]
