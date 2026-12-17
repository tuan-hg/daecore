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
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from daecore import disk_capacity, file_probe
from daecore._exclusive_lock import LockHeldError, acquire_exclusive
from daecore.assurance.events import AssuranceEventType
from daecore.assurance.ledger import AssuranceLedger
from daecore.backup.checkpoint.contracts import (
    CHECKPOINT_KIND,
    CHECKPOINT_SCHEMA_VERSION,
    MANIFEST_DIGEST_NAME,
    MANIFEST_NAME,
    MAX_ENVELOPE_BYTES,
    MAX_MANIFEST_BYTES,
    CheckpointError,
    CheckpointScratchUnavailable,
    ScratchVerification,
    UnsupportedCheckpointFormat,
    canonical_json_bytes,
    digest_json,
    manifest_authentication,
    parse_timestamp,
    require_digest,
    validate_checkpoint_id,
)
from daecore.file_hash import sha256_file
from daecore.file_read import read_bounded_regular
from daecore.operation_files import WorkArea, WorkError, WorkResult
from daecore.operations.contract import Authority, Effect
from daecore.operations.registry import INTERNAL_OPERATION_TYPES
from daecore.operations.runtime import domain_authority_scope
from daecore.private_files import restrict_owned_directory
from daecore.security.key_material import derive_meta_key
from daecore.sqlite_identity import require_database_integrity, semantic_database_digest
from daecore.stage_timings import stage
from daecore.storage.database import open_encrypted_db, verify_page_integrity
from daecore.storage.encrypted_meta_schema import validate_encrypted_meta_schema


class CheckpointInUse(CheckpointError):
    """An active reader or restore plan still depends on this artifact."""


@dataclass(frozen=True, slots=True)
class CreationEvidence:
    """What a creator learned from the source of the private copy it is checking.

    ``ledger_proven`` says it proved the assurance ledger on that very state,
    so the copy is checked for physical integrity and semantic equality
    instead of replaying that history. ``whole_digests`` holds each project's
    digest of all its tables, which no manifest carries.
    """

    ledger_proven: bool
    whole_digests: Mapping[str, str]


@contextlib.contextmanager
def checkpoint_access(checkpoint: Path | str, *, removing: bool = False):
    """Pin immutable checkpoint bytes through reads, approval, and restore.

    Reader bookkeeping uses the independent verification area. A removal must
    acquire the checkpoint's exclusive pin before changing its bytes.
    """
    key = os.path.normcase(str(Path(checkpoint).resolve()))
    identity = hashlib.sha256(key.encode('utf-8')).hexdigest()
    with contextlib.ExitStack() as stack:
        try:
            area = WorkArea(_scratch_parent(None, create=True))
            stack.enter_context(area.pin(
                'checkpoint-read', identity, exclusive=removing,
                reason='checkpoint access finished',
            ))
        except LockHeldError as exc:
            raise CheckpointInUse('checkpoint is being read or restored') from exc
        except (OSError, WorkError) as exc:
            # The reader record lives in the verification scratch area, not the checkpoint.
            raise CheckpointScratchUnavailable(f'checkpoint read ownership is not verifiable: {exc}') from exc
        yield


_VERIFY_OPERATION = INTERNAL_OPERATION_TYPES["recovery-checkpoint-verify"]
_META_GOVERNANCE_TABLES = (
    "checkpoints",
    "merkle_roots",
)
# Recorder-owned bookkeeping (checkpoint lifecycle events, heartbeat seals and
# resumed monitoring) is not governed content. Creation manifests and every later
# recomputation must apply this one exclusion set, so source inspection imports it.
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
        "authentication",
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
            read_bounded_regular(path, max_bytes=MAX_MANIFEST_BYTES).decode('utf-8'),
            object_pairs_hook=_reject_duplicate_keys,
        )
    except CheckpointError:
        raise
    except (OSError, UnicodeError, ValueError, RecursionError) as exc:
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
    if manifest.get('schema_version') != CHECKPOINT_SCHEMA_VERSION:
        raise UnsupportedCheckpointFormat("this version cannot read the backup's format; keep it for offline recovery or conversion")
    _require_exact_keys(manifest, _MANIFEST_TOP_LEVEL, field="manifest")
    if manifest["kind"] != CHECKPOINT_KIND:
        raise CheckpointError("checkpoint kind is unsupported")
    if manifest["schema_version"] != CHECKPOINT_SCHEMA_VERSION:
        raise CheckpointError("checkpoint schema version is unsupported")
    validate_checkpoint_id(manifest["checkpoint_id"])
    parse_timestamp(manifest["created_at"], field="created_at")
    if manifest["expires_at"] is not None:
        parse_timestamp(manifest["expires_at"], field="expires_at")
    if not isinstance(manifest['trigger'], str) or manifest["trigger"] not in {"explicit", "managed", "pre-mutation"}:
        raise CheckpointError("checkpoint trigger is unsupported")
    require_digest(manifest["source_digest"], field="source_digest")
    require_digest(manifest['authentication'], field='manifest authentication')

    actual_digest = hashlib.sha256(canonical_json_bytes(manifest)).hexdigest()
    try:
        declared_digest = read_bounded_regular(digest_path, max_bytes=66).decode('ascii').strip()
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
        if envelope['size_bytes'] > MAX_ENVELOPE_BYTES:
            raise CheckpointError('checkpoint key envelope exceeds the bounded checkpoint size')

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


def authenticate_manifest(manifest: dict[str, Any], master_key: bytes | None) -> None:
    if not hmac.compare_digest(manifest_authentication(manifest, master_key), manifest['authentication']):
        raise CheckpointError('checkpoint manifest authentication failed')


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


def _verify_meta(
    path: Path,
    master_key: bytes,
    expected: dict[str, Any],
    *,
    immutable: bool = False,
    ledger_proven: bool = False,
) -> None:
    conn = open_encrypted_db(
        path, derive_meta_key(master_key), mode="snapshot-ro" if immutable else "recovery-ro",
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
            if ledger_proven:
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


def _verify_project(
    path: Path,
    master_key: bytes,
    expected: dict[str, Any],
    *,
    immutable: bool = False,
    whole_sha256: str | None = None,
) -> None:
    from daecore.memory.canonical.store_schema import (
        open_store_snapshot,
        read_encrypted_store_identity,
    )
    from daecore.security.key_material import derive_project_key

    with stage('database'), open_store_snapshot(
        path, derive_project_key(master_key, expected['id']), immutable=immutable,
    ) as conn:
        with stage('pages'):
            if not verify_page_integrity(conn):
                raise CheckpointError(f"checkpoint project {expected['id']} cipher integrity failed")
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
    if (any(comparisons[key] != expected[key] for key in comparisons)
            or (whole_sha256 is not None and identity["whole_sha256"] != whole_sha256)):
        raise CheckpointError(
            f"checkpoint project {expected['id']} semantic identity differs"
        )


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
    if (not stat.S_ISDIR(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400
            or uid is not None and (info.st_uid != uid or info.st_mode & 0o022)):
        raise CheckpointScratchUnavailable('checkpoint verification directory is not owned and protected')
    if create and uid is None:
        # The shared temp folder may grant other principals write access
        # (host sandboxes do); this owned folder must not inherit it.
        try:
            restrict_owned_directory(parent)
        except OSError as exc:
            raise CheckpointScratchUnavailable(
                f'checkpoint verification directory cannot be protected: {exc}') from exc
    if uid is not None and info.st_mode & 0o077:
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
            root / meta["path"], master_key, meta,
            immutable=immutable, ledger_proven=immutable and creation.ledger_proven,
        )
    record_count = 0
    for project in manifest["canonical"]["projects"]:
        assert master_key is not None
        _verify_project(
            root / project["path"], master_key, project, immutable=immutable,
            whole_sha256=creation.whole_digests[project["id"]] if immutable else None,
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
    """Bind a creation-time read-back to the same held, immutable files.

    This is not a digest cache or a proof carried across calls. Full declared
    hashes and semantic checks run inside these brackets. The creator keeps
    the work owner held until the verified directory is atomically published.
    """
    result = {}
    for relative in _actual_files(root):
        info = (root / relative).stat()
        result[relative] = (info.st_dev, info.st_ino, info.st_size,
                            info.st_mtime_ns, info.st_ctime_ns)
    return result


def _verify_checkpoint(
    checkpoint: Path | str,
    *,
    master_key: bytes | None,
    scratch_root: Path | str | None,
    expected_manifest_digest: str | None = None,
    creation: CreationEvidence | None = None,
) -> ScratchVerification:
    """Read a checkpoint independently; only its creator may avoid a scratch copy.

    A creator passes its ``creation`` evidence, and this is the one check of
    its copy, on the files it will publish. Scratch verification always proves
    the ledger itself.
    """
    with checkpoint_access(checkpoint):
        root = Path(checkpoint)
        if not file_probe.path_is_dir(root):
            raise CheckpointError("checkpoint directory does not exist")
        stamps = _file_stamps(root) if creation is not None else None
        manifest, _manifest_digest = load_manifest(root)
        if expected_manifest_digest is not None and _manifest_digest != expected_manifest_digest:
            raise CheckpointError('checkpoint changed during verification')
        authenticate_manifest(manifest, master_key)
        total_size = _verify_declared_files(root, manifest)
        has_encrypted_state = bool(
            manifest["canonical"]["meta"]["included"]
            or manifest["canonical"]["projects"]
        )
        if has_encrypted_state and (master_key is None or len(master_key) != 32):
            raise CheckpointError("a 32-byte master key is required to verify this checkpoint")

        # Every declared file was just read and hashed, so until the scratch
        # copy is in place a failure is about the scratch space, not the
        # checkpoint, and must not read as a failed checkpoint.
        preparing_scratch = False
        try:
            identity = manifest["identity"]
            if creation is not None:
                # The creator owns these already-published database files in
                # its private stage. A fresh immutable open checks the actual
                # destination, without copying or creating WAL/SHM files.
                result = _verify_payload(root, manifest, master_key, creation=creation)
                if identity["included"]:
                    _validate_identity(root / identity["path"], identity["home_id"])
                if _file_stamps(root) != stamps:
                    raise CheckpointError("checkpoint files changed during verification")
                return result
            preparing_scratch = True
            parent = _scratch_parent(scratch_root, create=True)
            parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            lock_path = parent / ".verify.lock"
            lock_context = acquire_exclusive(
                lock_path,
                contention_message="another checkpoint scratch verification is active",
            )
            with lock_context:
                required_free = max(1024 * 1024, total_size * 2)
                capacity = disk_capacity.assess_capacity([(parent, required_free)])
                if capacity.sufficient is False:
                    raise CheckpointScratchUnavailable("checkpoint scratch verification has insufficient space")
                if capacity.sufficient is not True:
                    raise CheckpointScratchUnavailable(
                        f'checkpoint scratch capacity cannot be measured: {capacity.error}')
                area = WorkArea(parent)
                with area.allocate('checkpoint-verify', reason='independent verification finished') as work:
                    scratch = work.payload
                    scratch.mkdir(mode=0o700)
                    _copy_to_scratch(root, scratch, manifest)
                    preparing_scratch = False
                    result = _verify_payload(scratch, manifest, master_key)
                    if identity["included"]:
                        _validate_identity(root / identity["path"], identity["home_id"])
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
                    # The checkpoint verified; only its scratch could not be removed yet.
                    raise CheckpointScratchUnavailable(
                        f'checkpoint scratch cleanup remains pending: {work.path} ({reason})')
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
            raise CheckpointScratchUnavailable(str(exc)) from exc
        except CheckpointError:
            raise
        except Exception as exc:
            if preparing_scratch:
                raise CheckpointScratchUnavailable(f"checkpoint scratch is unavailable: {exc}") from exc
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
) -> int:
    """Run the scheduler's scratch sweep and return its removed-group count."""
    results = collect_verification_scratch(scratch_root=scratch_root)
    failures = [item for item in results if item.status == 'failed']
    if failures:
        raise CheckpointError('; '.join(item.reason for item in failures))
    return sum(item.status == 'removed' for item in results)


def collect_verification_scratch(
    *, scratch_root: Path | str | None = None,
) -> tuple[WorkResult, ...]:
    """Collect only work admitted by the current ownership mechanism."""
    parent = _scratch_parent(scratch_root)
    if not file_probe.path_exists(parent):
        return ()
    return WorkArea(parent).collect()


__all__ = [
    'checkpoint_access', 'CheckpointInUse', 'CreationEvidence', 'load_manifest',
    'verify_checkpoint', 'reap_stale_checkpoint_scratch', 'collect_verification_scratch',
]
