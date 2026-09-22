"""Independent scratch verification for canonical-state checkpoints."""
from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import os
import shutil
import stat
import tempfile
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from daecore._exclusive_lock import LockHeldError, acquire_exclusive
from daecore.assurance.events import AssuranceEventType
from daecore.assurance.ledger import AssuranceLedger
from daecore.backup.checkpoint.contracts import (
    CHECKPOINT_KIND,
    CHECKPOINT_SCHEMA_VERSION,
    MANIFEST_DIGEST_NAME,
    MANIFEST_NAME,
    CheckpointError,
    ScratchVerification,
    canonical_json_bytes,
    digest_json,
    parse_timestamp,
    require_digest,
    validate_checkpoint_id,
)
from daecore.operations.contract import Authority, Effect
from daecore.operations.registry import INTERNAL_OPERATION_TYPES
from daecore.operations.runtime import domain_authority_scope
from daecore.security.key_material import derive_meta_key
from daecore.sqlite_identity import require_database_integrity, semantic_database_digest
from daecore.storage.encrypted import open_encrypted_db, verify_page_integrity
from daecore.storage.encrypted_meta_schema import validate_encrypted_meta_schema
from daecore.storage.schema import sha256_file
from daecore.work import WorkArea, WorkError, WorkResult


class CheckpointInUse(CheckpointError):
    """An active reader or restore plan still depends on this artifact."""


@contextlib.contextmanager
def checkpoint_access(checkpoint: Path | str, *, removing: bool = False):
    """Pin immutable checkpoint bytes through reads, approval, and restore.

    Reader bookkeeping uses the independent verification area. Removing also
    joins the old verifier's lock until pre-adoption verifiers are retired.
    """
    key = os.path.normcase(str(Path(checkpoint).resolve()))
    identity = hashlib.sha256(key.encode('utf-8')).hexdigest()
    with contextlib.ExitStack() as stack:
        try:
            area = WorkArea(_scratch_parent(None, create=True))
            if removing:
                stack.enter_context(acquire_exclusive(area.home / '.verify.lock'))
            stack.enter_context(area.pin(
                'checkpoint-read', identity, exclusive=removing,
                reason='checkpoint access finished',
            ))
        except LockHeldError as exc:
            raise CheckpointInUse('checkpoint is being read or restored') from exc
        except (OSError, WorkError) as exc:
            raise CheckpointError(f'checkpoint read ownership is not verifiable: {exc}') from exc
        yield


_VERIFY_OPERATION = INTERNAL_OPERATION_TYPES["recovery-checkpoint-verify"]
_SCRATCH_PREFIX = ".checkpoint-scratch-"
_SCRATCH_MARKER = ".daecore-checkpoint-scratch.json"
_DEFAULT_STALE_AFTER = timedelta(hours=24)
_META_GOVERNANCE_TABLES = (
    "checkpoints",
    "merkle_roots",
)
# Recorder-owned bookkeeping (checkpoint lifecycle events and heartbeat
# anchors) is not governed content. Creation manifests and every later
# recomputation must apply this one exclusion set, so the engine imports it.
_GOVERNED_EXCLUDED_EVENT_TYPES = tuple(
    item.value
    for item in (
        AssuranceEventType.CHECKPOINT_CREATED,
        AssuranceEventType.CHECKPOINT_VERIFIED,
        AssuranceEventType.CHECKPOINT_FAILED,
        AssuranceEventType.OBSERVATION_HEARTBEAT,
    )
)
_MANIFEST_TOP_LEVEL = frozenset(
    {
        "kind",
        "schema_version",
        "checkpoint_id",
        "created_at",
        "trigger",
        "expires_at",
        "source_digest",
        "canonical",
        "key_envelopes",
        "identity",
    }
)


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise CheckpointError(f"checkpoint JSON repeats key {key!r}")
        result[key] = value
    return result


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
        )
    except CheckpointError:
        raise
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise CheckpointError(f"checkpoint JSON is unreadable: {path.name}") from exc
    if not isinstance(value, dict):
        raise CheckpointError(f"checkpoint JSON must be an object: {path.name}")
    return value


def _require_exact_keys(
    value: dict[str, Any], expected: frozenset[str], *, field: str
) -> None:
    actual = frozenset(value)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        detail = []
        if missing:
            detail.append("missing=" + ",".join(missing))
        if extra:
            detail.append("extra=" + ",".join(extra))
        raise CheckpointError(f"checkpoint {field} shape differs ({'; '.join(detail)})")


def _require_int(value: Any, *, field: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise CheckpointError(f"checkpoint {field} must be an integer >= {minimum}")
    return value


def _safe_segment(value: Any, *, field: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value in {".", ".."}
        or "/" in value
        or "\\" in value
        or "\x00" in value
    ):
        raise CheckpointError(f"checkpoint {field} is not a safe path segment")
    return value


def _validate_file_entry(
    entry: dict[str, Any],
    *,
    expected_path: str,
    field: str,
    extra_keys: frozenset[str],
) -> None:
    _require_exact_keys(
        entry,
        frozenset({"path", "ciphertext_sha256", "size_bytes"}) | extra_keys,
        field=field,
    )
    if entry["path"] != expected_path:
        raise CheckpointError(f"checkpoint {field} path is not canonical")
    require_digest(entry["ciphertext_sha256"], field=f"{field} ciphertext_sha256")
    _require_int(entry["size_bytes"], field=f"{field} size_bytes", minimum=1)


def load_manifest(checkpoint: Path | str) -> tuple[dict[str, Any], str]:
    """Read and structurally validate a manifest without creating any state."""
    root = Path(checkpoint)
    manifest_path = root / MANIFEST_NAME
    digest_path = root / MANIFEST_DIGEST_NAME
    manifest = _read_json_object(manifest_path)
    _require_exact_keys(manifest, _MANIFEST_TOP_LEVEL, field="manifest")
    if manifest["kind"] != CHECKPOINT_KIND:
        raise CheckpointError("checkpoint kind is unsupported")
    if manifest["schema_version"] != CHECKPOINT_SCHEMA_VERSION:
        raise CheckpointError("checkpoint schema version is unsupported")
    validate_checkpoint_id(manifest["checkpoint_id"])
    parse_timestamp(manifest["created_at"], field="created_at")
    if manifest["expires_at"] is not None:
        parse_timestamp(manifest["expires_at"], field="expires_at")
    if manifest["trigger"] not in {"explicit", "managed", "pre-mutation"}:
        raise CheckpointError("checkpoint trigger is unsupported")
    require_digest(manifest["source_digest"], field="source_digest")

    actual_digest = hashlib.sha256(canonical_json_bytes(manifest)).hexdigest()
    try:
        declared_digest = digest_path.read_text(encoding="ascii").strip()
    except (OSError, UnicodeError) as exc:
        raise CheckpointError("checkpoint manifest digest is unreadable") from exc
    require_digest(declared_digest, field="manifest_digest")
    if not hmac.compare_digest(actual_digest, declared_digest):
        raise CheckpointError("checkpoint manifest digest does not match")

    canonical = manifest["canonical"]
    if not isinstance(canonical, dict):
        raise CheckpointError("checkpoint canonical section must be an object")
    _require_exact_keys(canonical, frozenset({"meta", "projects"}), field="canonical")
    meta = canonical["meta"]
    if not isinstance(meta, dict) or not isinstance(meta.get("included"), bool):
        raise CheckpointError("checkpoint canonical meta declaration is invalid")
    if meta["included"]:
        _validate_file_entry(
            meta,
            expected_path="canonical/meta.enc",
            field="canonical meta",
            extra_keys=frozenset(
                {
                    "included",
                    "schema_version",
                    "semantic_sha256",
                    "governed_row_count",
                    "ledger_sequence",
                    "ledger_event_hash",
                    "projection_digest",
                }
            ),
        )
        if not isinstance(meta["schema_version"], str) or not meta["schema_version"]:
            raise CheckpointError("checkpoint meta schema version is invalid")
        require_digest(meta["semantic_sha256"], field="meta semantic_sha256")
        _require_int(meta["governed_row_count"], field="meta governed_row_count")
        _require_int(meta["ledger_sequence"], field="meta ledger_sequence")
        require_digest(meta["ledger_event_hash"], field="meta ledger_event_hash")
        require_digest(meta["projection_digest"], field="meta projection_digest")
    else:
        _require_exact_keys(meta, frozenset({"included"}), field="canonical meta")

    projects = canonical["projects"]
    if not isinstance(projects, list):
        raise CheckpointError("checkpoint projects declaration must be a list")
    seen_projects: set[str] = set()
    for index, project in enumerate(projects):
        if not isinstance(project, dict):
            raise CheckpointError("checkpoint project declaration must be an object")
        project_id = _safe_segment(project.get("id"), field="project id")
        if project_id in seen_projects:
            raise CheckpointError("checkpoint repeats a project id")
        seen_projects.add(project_id)
        _validate_file_entry(
            project,
            expected_path=f"canonical/projects/{project_id}/store.enc",
            field=f"project {index}",
            extra_keys=frozenset(
                {
                    "id",
                    "schema_version",
                    "semantic_sha256",
                    "record_count",
                    "canonical_row_count",
                    "projection_outbox_count",
                    "projection_outbox_max_seq",
                }
            ),
        )
        if not isinstance(project["schema_version"], str) or not project["schema_version"]:
            raise CheckpointError("checkpoint project schema version is invalid")
        require_digest(project["semantic_sha256"], field="project semantic_sha256")
        for name in (
            "record_count",
            "canonical_row_count",
            "projection_outbox_count",
            "projection_outbox_max_seq",
        ):
            _require_int(project[name], field=f"project {name}")

    envelopes = manifest["key_envelopes"]
    if not isinstance(envelopes, list):
        raise CheckpointError("checkpoint key envelopes declaration must be a list")
    seen_envelopes: set[str] = set()
    for index, envelope in enumerate(envelopes):
        if not isinstance(envelope, dict):
            raise CheckpointError("checkpoint key envelope declaration is invalid")
        name = _safe_segment(envelope.get("name"), field="key envelope name")
        if not name.endswith(".sealed") or name in seen_envelopes:
            raise CheckpointError("checkpoint key envelope name is invalid or repeated")
        seen_envelopes.add(name)
        _validate_file_entry(
            envelope,
            expected_path=f"key-envelopes/{name}",
            field=f"key envelope {index}",
            extra_keys=frozenset({"name"}),
        )

    identity = manifest["identity"]
    if not isinstance(identity, dict) or not isinstance(identity.get("included"), bool):
        raise CheckpointError("checkpoint identity declaration is invalid")
    if identity["included"]:
        _validate_file_entry(
            identity,
            expected_path="identity/home-id.json",
            field="identity",
            extra_keys=frozenset({"included", "home_id"}),
        )
        home_id = identity["home_id"]
        if (
            not isinstance(home_id, str)
            or len(home_id) != 32
            or any(char not in "0123456789abcdef" for char in home_id)
        ):
            raise CheckpointError("checkpoint home identity is invalid")
    else:
        _require_exact_keys(identity, frozenset({"included"}), field="identity")
    return manifest, declared_digest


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
        for current, directories, names in os.walk(root, followlinks=False):
            current_path = Path(current)
            for name in tuple(directories) + tuple(names):
                if (current_path / name).is_symlink():
                    raise CheckpointError("checkpoint cannot contain symbolic links")
            for name in names:
                files.add((current_path / name).relative_to(root).as_posix())
    except OSError as exc:
        raise CheckpointError("checkpoint file inventory is unreadable") from exc
    return files


def _verify_declared_files(root: Path, manifest: dict[str, Any]) -> int:
    declared = _declared_files(manifest)
    expected = set(declared) | {MANIFEST_NAME, MANIFEST_DIGEST_NAME}
    actual = _actual_files(root)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise CheckpointError(
            "checkpoint files differ from the sealed manifest "
            f"(missing={missing}, extra={extra})"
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


def _validate_identity(path: Path, expected_home_id: str) -> None:
    value = _read_json_object(path)
    if value.get("version") != 1 or value.get("home_id") != expected_home_id:
        raise CheckpointError("checkpoint home identity payload differs from its manifest")


def _copy_to_scratch(root: Path, scratch: Path, manifest: dict[str, Any]) -> None:
    for relative in _declared_files(manifest):
        if not relative.startswith("canonical/"):
            continue
        source = root / Path(relative)
        destination = scratch / Path(relative)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)


def _verify_meta(path: Path, master_key: bytes, expected: dict[str, Any]) -> None:
    conn = open_encrypted_db(path, derive_meta_key(master_key), durability="full")
    lock = threading.RLock()
    try:
        validate_encrypted_meta_schema(conn)
        require_database_integrity(conn)
        if not verify_page_integrity(conn):
            raise CheckpointError("checkpoint meta cipher integrity failed")
        ledger = AssuranceLedger(lambda: conn, lock)
        head = ledger.verify_integrity()
        projection_digest = ledger.verify_projection_consistency()
        semantic_digest = semantic_database_digest(conn)
        schema_row = conn.execute(
            "SELECT value FROM daecore_meta WHERE key='encrypted_meta_schema_version'"
        ).fetchone()
        schema_version = None if schema_row is None else str(schema_row[0])
        governed_row_count = sum(
            int(conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0])
            for table in _META_GOVERNANCE_TABLES
        )
        placeholders = ",".join("?" for _ in _GOVERNED_EXCLUDED_EVENT_TYPES)
        governed_row_count += int(
            conn.execute(
                "SELECT COUNT(*) FROM assurance_ledger "
                f"WHERE event_type NOT IN ({placeholders})",
                _GOVERNED_EXCLUDED_EVENT_TYPES,
            ).fetchone()[0]
        )
    finally:
        conn.close()
    if (
        semantic_digest != expected["semantic_sha256"]
        or schema_version != expected["schema_version"]
        or head.sequence != expected["ledger_sequence"]
        or head.event_hash != expected["ledger_event_hash"]
        or projection_digest != expected["projection_digest"]
        or governed_row_count != expected["governed_row_count"]
    ):
        raise CheckpointError("checkpoint meta semantic identity differs from its manifest")


def _verify_project(path: Path, master_key: bytes, expected: dict[str, Any]) -> None:
    from daecore.security.key_material import derive_project_key
    from daecore.storage.encrypted_schema import open_store_snapshot, read_encrypted_store_identity

    with open_store_snapshot(path, derive_project_key(master_key, expected['id'])) as conn:
        identity = read_encrypted_store_identity(conn)
        canonical_count = _canonical_project_row_count(conn)
    comparisons = {
        "schema_version": str(identity["schema_version"]),
        "semantic_sha256": str(identity["semantic_sha256"]),
        "record_count": int(identity["record_count"]),
        "canonical_row_count": canonical_count,
        "projection_outbox_count": int(identity["projection_outbox_count"]),
        "projection_outbox_max_seq": int(identity["projection_outbox_max_seq"]),
    }
    if any(comparisons[key] != expected[key] for key in comparisons):
        raise CheckpointError(
            f"checkpoint project {expected['id']} semantic identity differs"
        )


_NON_RESTORABLE_PROJECT_TABLES = frozenset(
    {"daecore_meta", "projection_outbox", "runtime_state"}
)


def _canonical_project_row_count(conn: Any) -> int:
    from daecore.storage.query_projection import QUERY_TABLES

    tables = tuple(
        str(row[0])
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        if str(row[0]) not in _NON_RESTORABLE_PROJECT_TABLES | QUERY_TABLES
    )
    total = 0
    for table in tables:
        quoted = '"' + table.replace('"', '""') + '"'
        # The provisioned zero clock is schema scaffolding. Once a request has
        # advanced it, the watermark is irreplaceable even after result pruning.
        predicate = ' WHERE checked_ms > 0 OR not_before_ms > 0' if table == 'mutation_invocation_clock' else ''
        total += int(conn.execute(f"SELECT COUNT(*) FROM {quoted}{predicate}").fetchone()[0])
    return total


def _scratch_parent(scratch_root: Path | str | None, *, create: bool = False) -> Path:
    if scratch_root is not None:
        return Path(scratch_root)
    legacy = Path(tempfile.gettempdir()) / 'daecore-checkpoint-verification'
    uid = os.getuid() if hasattr(os, 'getuid') else None
    parent = legacy if uid is None else legacy.with_name(f'{legacy.name}-{uid}')
    if uid is not None and not os.path.lexists(parent) and os.path.lexists(legacy):
        # Keep an existing same-user reader's lock location during adoption.
        # A different user's legacy directory is never adopted or inspected.
        if legacy.lstat().st_uid == uid:
            parent = legacy
    if create:
        parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        info = parent.lstat()
    except FileNotFoundError:
        return parent
    if (not stat.S_ISDIR(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400
            or uid is not None and (info.st_uid != uid or info.st_mode & 0o022)):
        raise CheckpointError('checkpoint verification directory is not owned and protected')
    if uid is not None and info.st_mode & 0o077:
        # Older same-user roots inherited the umask. Tighten the actual owned
        # directory without following a replacement link or moving live locks.
        descriptor = os.open(parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            current = os.fstat(descriptor)
            if (current.st_dev, current.st_ino, current.st_uid) != (info.st_dev, info.st_ino, uid):
                raise CheckpointError('checkpoint verification directory changed')
            os.fchmod(descriptor, 0o700)
        finally:
            os.close(descriptor)
    return parent


def _verify_checkpoint(
    checkpoint: Path | str,
    *,
    master_key: bytes | None,
    scratch_root: Path | str | None,
) -> ScratchVerification:
    with checkpoint_access(checkpoint):
        root = Path(checkpoint)
        if not root.is_dir():
            raise CheckpointError("checkpoint directory does not exist")
        manifest, _manifest_digest = load_manifest(root)
        total_size = _verify_declared_files(root, manifest)
        has_encrypted_state = bool(
            manifest["canonical"]["meta"]["included"]
            or manifest["canonical"]["projects"]
        )
        if has_encrypted_state and (master_key is None or len(master_key) != 32):
            raise CheckpointError("a 32-byte master key is required to verify this checkpoint")

        try:
            parent = _scratch_parent(scratch_root, create=True)
            parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            lock_path = parent / ".verify.lock"
            lock_context = acquire_exclusive(
                lock_path,
                contention_message="another checkpoint scratch verification is active",
            )
            with lock_context:
                required_free = max(1024 * 1024, total_size * 2)
                if shutil.disk_usage(parent).free < required_free:
                    raise CheckpointError("checkpoint scratch verification has insufficient space")
                area = WorkArea(parent)
                with area.allocate('checkpoint-verify', reason='independent verification finished') as work:
                    scratch = work.payload
                    scratch.mkdir(mode=0o700)
                    _copy_to_scratch(root, scratch, manifest)
                    meta = manifest["canonical"]["meta"]
                    if meta["included"]:
                        assert master_key is not None
                        _verify_meta(scratch / meta["path"], master_key, meta)
                    record_count = 0
                    for project in manifest["canonical"]["projects"]:
                        assert master_key is not None
                        _verify_project(scratch / project["path"], master_key, project)
                        record_count += int(project["record_count"])
                    identity = manifest["identity"]
                    if identity["included"]:
                        _validate_identity(root / identity["path"], identity["home_id"])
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
                    result = ScratchVerification(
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
                        scratch_removed=False,
                    )
                cleanup = work.cleanup
                # A large copy can exceed the short background collection page.
                # Finish progressing pages here; contention or a real failure stays
                # visible instead of making verification claim that cleanup passed.
                deadline = time.monotonic() + 30.0
                while (cleanup is not None and cleanup.status == 'deferred'
                       and (cleanup.bytes_removed > 0 or cleanup.entries_removed > 0)
                       and time.monotonic() < deadline):
                    cleanup = area.collect_released(work.path, seconds=max(0.0, deadline - time.monotonic()))
                removed = cleanup is not None and cleanup.status in {'removed', 'absent'}
                if not removed:
                    reason = cleanup.reason if cleanup is not None else 'cleanup produced no result'
                    raise CheckpointError(f'checkpoint scratch cleanup remains pending: {work.path} ({reason})')
                return ScratchVerification(
                    checkpoint_id=result.checkpoint_id,
                    evidence_digest=result.evidence_digest,
                    project_count=result.project_count,
                    record_count=result.record_count,
                    empty=result.empty,
                    index_rebuild_plannable=result.index_rebuild_plannable,
                    scratch_removed=removed,
                )
        except LockHeldError as exc:
            raise CheckpointError(str(exc)) from exc
        except CheckpointError:
            raise
        except Exception as exc:
            raise CheckpointError(f"checkpoint scratch verification failed: {exc}") from exc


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
    now: datetime | None = None,
    stale_after: timedelta = _DEFAULT_STALE_AFTER,
) -> int:
    """Run the scheduler's scratch sweep and return its removed-group count."""
    results = collect_verification_scratch(scratch_root=scratch_root, now=now, stale_after=stale_after)
    failures = [item for item in results if item.status == 'failed']
    if failures:
        raise CheckpointError('; '.join(item.reason for item in failures))
    return sum(item.status == 'removed' for item in results)


def collect_verification_scratch(
    *, scratch_root: Path | str | None = None, now: datetime | None = None,
    stale_after: timedelta = _DEFAULT_STALE_AFTER,
) -> tuple[WorkResult, ...]:
    """Collect new released work and precisely marked pre-adoption scratch."""
    if stale_after <= timedelta(0):
        raise ValueError('stale_after must be positive')
    parent = _scratch_parent(scratch_root)
    if not parent.exists():
        return ()
    area = WorkArea(parent)
    results = list(area.collect())
    current = (now or datetime.now(UTC)).astimezone(UTC)
    deadline = time.monotonic() + 2.0
    attempted = 0
    try:
        with acquire_exclusive(parent / '.verify.lock'):
            with os.scandir(parent) as children:
                for child in children:
                    if attempted >= 128 or time.monotonic() >= deadline:
                        results.append(WorkResult(parent, 'deferred', 'legacy verification census budget exhausted'))
                        break
                    if not child.name.startswith(_SCRATCH_PREFIX):
                        continue
                    attempted += 1
                    candidate = parent / child.name
                    try:
                        info = candidate.lstat()
                    except FileNotFoundError:
                        results.append(WorkResult(candidate, 'absent', 'verification scratch was already removed'))
                        continue
                    if candidate.is_symlink() or getattr(info, 'st_file_attributes', 0) & 0x400 or not candidate.is_dir():
                        results.append(WorkResult(candidate, 'retained', 'legacy scratch ownership is ambiguous'))
                        continue
                    try:
                        marker_path = candidate / _SCRATCH_MARKER
                        marker_info = marker_path.lstat()
                        if (not stat.S_ISREG(marker_info.st_mode) or marker_info.st_nlink != 1
                                or getattr(marker_info, 'st_file_attributes', 0) & 0x400
                                or marker_info.st_size > 8192):
                            raise CheckpointError('legacy scratch marker ownership is ambiguous')
                        marker = _read_json_object(marker_path)
                        if marker.get('kind') != 'daecore_checkpoint_scratch':
                            raise CheckpointError('legacy scratch marker has an unknown owner')
                        created_at = parse_timestamp(marker.get('created_at'), field='scratch created_at')
                    except (OSError, CheckpointError) as exc:
                        results.append(WorkResult(candidate, 'retained', str(exc)))
                        continue
                    if current - created_at < stale_after:
                        results.append(WorkResult(candidate, 'retained', 'legacy scratch retention has not elapsed'))
                        continue
                    try:
                        with area.allocate('checkpoint-verify', reason='expired legacy verification scratch') as work:
                            os.replace(candidate, work.payload)
                        if work.cleanup is not None:
                            results.append(work.cleanup)
                    except FileNotFoundError:
                        results.append(WorkResult(candidate, 'absent', 'verification scratch was already removed'))
                    except LockHeldError:
                        results.append(WorkResult(candidate, 'deferred', 'verification work allocation is busy'))
                    except (OSError, WorkError) as exc:
                        results.append(WorkResult(candidate, 'failed', str(exc)))
    except LockHeldError:
        results.append(WorkResult(parent, 'deferred', 'a legacy verifier is active'))
    except (OSError, WorkError) as exc:
        results.append(WorkResult(parent, 'failed', str(exc)))
    return tuple(results)


__all__ = [
    'checkpoint_access', 'CheckpointInUse', 'load_manifest',
    'verify_checkpoint', 'reap_stale_checkpoint_scratch', 'collect_verification_scratch',
]
