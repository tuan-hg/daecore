"""Creation, scheduling, and retention for canonical-state checkpoints."""
from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import os
import shutil
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from daecore.assurance.events import AssuranceEventType
from daecore.assurance.ledger import AssuranceLedger
from daecore.backup.checkpoint.contracts import (
    CHECKPOINT_KIND,
    CHECKPOINT_SCHEMA_VERSION,
    MANAGED_CHECKPOINT_DIRNAME,
    MANAGED_MIN_INTERVAL,
    MANIFEST_DIGEST_NAME,
    MANIFEST_NAME,
    CheckpointError,
    CheckpointInventoryEntry,
    CheckpointResult,
    CheckpointTrigger,
    canonical_json_bytes,
    digest_json,
    format_timestamp,
    parse_timestamp,
    require_aware,
    retained_checkpoint_ids,
    validate_checkpoint_id,
)
from daecore.backup.core import BackupRestoreError, backup_encrypted_store
from daecore.memory.access_lock import store_access
from daecore.operations.contract import Authority, Effect
from daecore.operations.registry import INTERNAL_OPERATION_TYPES
from daecore.operations.runtime import domain_authority_scope
from daecore.sqlite_identity import require_database_integrity, semantic_database_digest
from daecore.storage.encrypted import open_encrypted_db, verify_page_integrity
from daecore.storage.encrypted_meta_schema import validate_encrypted_meta_schema
from daecore.storage.meta_store import derive_meta_key, open_meta_store
from daecore.storage.schema import sha256_file
from daecore.time_utils import utc_now

from .verify import (
    _GOVERNED_EXCLUDED_EVENT_TYPES,
    _META_GOVERNANCE_TABLES,
    _canonical_project_row_count,
    _verify_checkpoint,
    load_manifest,
)

_CREATE_OPERATION = INTERNAL_OPERATION_TYPES["recovery-checkpoint-create"]
_PROJECT_CHANGE_EXCLUSIONS = frozenset(
    {"daecore_meta", "projection_outbox", "runtime_state"}
)
_MAX_ENVELOPE_BYTES = 4 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class _MetaIdentity:
    semantic_sha256: str
    change_sha256: str
    schema_version: str
    ledger_sequence: int
    ledger_event_hash: str
    projection_digest: str
    governed_row_count: int


@dataclass(frozen=True, slots=True)
class _ProjectIdentity:
    project_id: str
    source_path: Path
    semantic_sha256: str
    change_sha256: str
    schema_version: str
    record_count: int
    canonical_row_count: int
    projection_outbox_count: int
    projection_outbox_max_seq: int


@dataclass(frozen=True, slots=True)
class _FileIdentity:
    name: str
    source_path: Path
    sha256: str
    size_bytes: int
    home_id: str | None = None


@dataclass(frozen=True, slots=True)
class _SourceState:
    meta: _MetaIdentity | None
    projects: tuple[_ProjectIdentity, ...]
    envelopes: tuple[_FileIdentity, ...]
    identity: _FileIdentity | None
    source_digest: str

    @property
    def restorable(self) -> bool:
        return bool(
            (self.meta is not None and self.meta.governed_row_count > 0)
            or any(item.canonical_row_count > 0 for item in self.projects)
        )

    @property
    def record_count(self) -> int:
        return sum(item.record_count for item in self.projects)


def _framed(value: bytes) -> bytes:
    return len(value).to_bytes(8, "big") + value


def _value_bytes(value: Any) -> bytes:
    if value is None:
        return b"n"
    if isinstance(value, bytes):
        return b"b" + value
    if isinstance(value, str):
        return b"s" + value.encode("utf-8")
    if isinstance(value, int):
        return b"i" + str(value).encode("ascii")
    if isinstance(value, float):
        return b"f" + value.hex().encode("ascii")
    return b"r" + repr(value).encode("utf-8")


def _rowset_digest(conn: Any, queries: tuple[tuple[str, str, tuple[Any, ...]], ...]) -> str:
    digest = hashlib.sha256()
    for label, query, parameters in queries:
        digest.update(_framed(label.encode("utf-8")))
        row_hashes: list[bytes] = []
        for row in conn.execute(query, parameters):
            row_digest = hashlib.sha256()
            for value in tuple(row):
                row_digest.update(_framed(_value_bytes(value)))
            row_hashes.append(row_digest.digest())
        digest.update(len(row_hashes).to_bytes(8, "big"))
        for row_hash in sorted(row_hashes):
            digest.update(row_hash)
    return digest.hexdigest()


def _meta_change_identity(conn: Any) -> tuple[str, int]:
    queries: list[tuple[str, str, tuple[Any, ...]]] = []
    governed_count = 0
    for table in _META_GOVERNANCE_TABLES:
        quoted = '"' + table.replace('"', '""') + '"'
        count = int(conn.execute(f"SELECT COUNT(*) FROM {quoted}").fetchone()[0])
        governed_count += count
        queries.append((table, f"SELECT * FROM {quoted}", ()))

    placeholders = ",".join("?" for _ in _GOVERNED_EXCLUDED_EVENT_TYPES)
    ledger_rows = conn.execute(
        "SELECT schema_version,event_id,event_type,timestamp,correlation_id,"
        "scope_ref,payload FROM assurance_ledger "
        f"WHERE event_type NOT IN ({placeholders}) ORDER BY sequence",
        _GOVERNED_EXCLUDED_EVENT_TYPES,
    ).fetchall()
    governed_count += len(ledger_rows)
    logical_rows = tuple((ordinal, *tuple(row)) for ordinal, row in enumerate(ledger_rows, 1))
    digest = hashlib.sha256()
    base_digest = _rowset_digest(conn, tuple(queries))
    digest.update(base_digest.encode("ascii"))
    digest.update(len(logical_rows).to_bytes(8, "big"))
    for row in logical_rows:
        row_digest = hashlib.sha256()
        for value in row:
            row_digest.update(_framed(_value_bytes(value)))
        digest.update(row_digest.digest())
    schema = conn.execute(
        "SELECT value FROM daecore_meta WHERE key='encrypted_meta_schema_version'"
    ).fetchone()
    digest.update(_framed(str(schema[0] if schema is not None else "").encode("ascii")))
    return digest.hexdigest(), governed_count


def _project_change_identity(conn: Any) -> str:
    tables = tuple(
        str(row[0])
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        if str(row[0]) not in _PROJECT_CHANGE_EXCLUSIONS
    )
    queries = tuple(
        (table, f'SELECT * FROM "{table.replace(chr(34), chr(34) * 2)}"', ())
        for table in tables
    )
    return _rowset_digest(conn, queries)


def _inspect_meta(path: Path, master_key: bytes) -> _MetaIdentity:
    conn = open_encrypted_db(path, derive_meta_key(master_key), durability="full")
    lock = threading.RLock()
    try:
        validate_encrypted_meta_schema(conn)
        require_database_integrity(conn)
        if not verify_page_integrity(conn):
            raise CheckpointError("live meta-store cipher integrity failed")
        ledger = AssuranceLedger(lambda: conn, lock)
        head = ledger.verify_integrity()
        projection_digest = ledger.verify_projection_consistency()
        semantic_digest = semantic_database_digest(conn)
        change_digest, governed_count = _meta_change_identity(conn)
        row = conn.execute(
            "SELECT value FROM daecore_meta WHERE key='encrypted_meta_schema_version'"
        ).fetchone()
        if row is None or not str(row[0]).strip():
            raise CheckpointError("live meta-store schema identity is missing")
        schema_version = str(row[0])
    finally:
        conn.close()
    return _MetaIdentity(
        semantic_sha256=semantic_digest,
        change_sha256=change_digest,
        schema_version=schema_version,
        ledger_sequence=head.sequence,
        ledger_event_hash=head.event_hash,
        projection_digest=projection_digest,
        governed_row_count=governed_count,
    )


def _inspect_project(path: Path, project_id: str, master_key: bytes) -> _ProjectIdentity:
    from daecore.memory.sqlcipher_backend import SqlcipherBackend
    from daecore.security.keys import derive_project_key

    backend = SqlcipherBackend(
        path.parent,
        derive_project_key(master_key, project_id),
        mode="recovery-ro",
    )
    try:
        identity = backend.read_identity_snapshot()
        conn = backend._connection()  # package-owned read-only recovery backend
        canonical_count = _canonical_project_row_count(conn)
        change_digest = _project_change_identity(conn)
    finally:
        backend.close()
    return _ProjectIdentity(
        project_id=project_id,
        source_path=path,
        semantic_sha256=str(identity["semantic_sha256"]),
        change_sha256=change_digest,
        schema_version=str(identity["schema_version"]),
        record_count=int(identity["record_count"]),
        canonical_row_count=canonical_count,
        projection_outbox_count=int(identity["projection_outbox_count"]),
        projection_outbox_max_seq=int(identity["projection_outbox_max_seq"]),
    )


def _read_small_file(path: Path, *, description: str) -> bytes:
    try:
        stat = path.stat()
        if stat.st_size > _MAX_ENVELOPE_BYTES:
            raise CheckpointError(f"{description} exceeds the bounded checkpoint size")
        return path.read_bytes()
    except CheckpointError:
        raise
    except OSError as exc:
        raise CheckpointError(f"{description} is unreadable") from exc


def _inspect_home_identity(path: Path) -> _FileIdentity:
    body = _read_small_file(path, description="home identity")
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise CheckpointError("home identity is malformed") from exc
    home_id = payload.get("home_id") if isinstance(payload, dict) else None
    if (
        not isinstance(payload, dict)
        or payload.get("version") != 1
        or not isinstance(home_id, str)
        or len(home_id) != 32
        or any(char not in "0123456789abcdef" for char in home_id)
    ):
        raise CheckpointError("home identity is malformed")
    return _FileIdentity(
        name=path.name,
        source_path=path,
        sha256=hashlib.sha256(body).hexdigest(),
        size_bytes=len(body),
        home_id=home_id,
    )


def _inspect_file(path: Path, *, description: str) -> _FileIdentity:
    body = _read_small_file(path, description=description)
    return _FileIdentity(
        name=path.name,
        source_path=path,
        sha256=hashlib.sha256(body).hexdigest(),
        size_bytes=len(body),
    )


def _enumerate_project_stores(home: Path) -> tuple[tuple[str, Path], ...]:
    root = home / "projects"
    if not root.exists():
        return ()
    if not root.is_dir() or root.is_symlink():
        raise CheckpointError("canonical projects path is not a trusted directory")
    projects: list[tuple[str, Path]] = []
    try:
        candidates = sorted(root.iterdir(), key=lambda item: item.name)
    except OSError as exc:
        raise CheckpointError("canonical project inventory is unreadable") from exc
    for candidate in candidates:
        if not candidate.is_dir() or candidate.is_symlink():
            continue
        store_path = candidate / "store.enc"
        if not store_path.exists():
            continue
        if not store_path.is_file() or store_path.is_symlink():
            raise CheckpointError(f"project store is not a trusted file: {candidate.name}")
        projects.append((candidate.name, store_path))
    return tuple(projects)


def _inspect_source(home: Path, master_key: bytes | None) -> _SourceState:
    if home.exists() and (not home.is_dir() or home.is_symlink()):
        raise CheckpointError("Daecore home is not a trusted directory")
    meta_path = home / "meta.enc"
    if meta_path.exists() and (not meta_path.is_file() or meta_path.is_symlink()):
        raise CheckpointError("canonical meta-store is not a trusted file")
    project_sources = _enumerate_project_stores(home) if home.exists() else ()
    has_encrypted_state = meta_path.is_file() or bool(project_sources)
    if has_encrypted_state and (master_key is None or len(master_key) != 32):
        raise CheckpointError("a 32-byte master key is required for canonical state")

    meta = None
    projects: tuple[_ProjectIdentity, ...] = ()
    if meta_path.is_file():
        assert master_key is not None
        meta = _inspect_meta(meta_path, master_key)
    if project_sources:
        assert master_key is not None
        projects = tuple(
            _inspect_project(path, project_id, master_key)
            for project_id, path in project_sources
        )

    keystore = home / ".keystore"
    envelopes: tuple[_FileIdentity, ...] = ()
    identity = None
    if keystore.exists():
        if not keystore.is_dir() or keystore.is_symlink():
            raise CheckpointError("keystore path is not a trusted directory")
        try:
            envelope_paths = sorted(keystore.glob("*.sealed"), key=lambda item: item.name)
        except OSError as exc:
            raise CheckpointError("key envelope inventory is unreadable") from exc
        for path in envelope_paths:
            if not path.is_file() or path.is_symlink():
                raise CheckpointError("key envelope is not a trusted file")
        envelopes = tuple(
            _inspect_file(path, description=f"key envelope {path.name}")
            for path in envelope_paths
        )
        identity_path = keystore / "home-id.json"
        if identity_path.exists():
            if not identity_path.is_file() or identity_path.is_symlink():
                raise CheckpointError("home identity is not a trusted file")
            identity = _inspect_home_identity(identity_path)

    source_digest = digest_json(
        {
            "meta": None if meta is None else meta.change_sha256,
            "projects": [
                {
                    "id": item.project_id,
                    "schema_version": item.schema_version,
                    "change_sha256": item.change_sha256,
                }
                for item in projects
            ],
            "key_envelopes": [
                {"name": item.name, "sha256": item.sha256} for item in envelopes
            ],
            "identity": None if identity is None else identity.sha256,
        }
    )
    return _SourceState(meta, projects, envelopes, identity, source_digest)


def _write_private_file(path: Path, body: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as handle:
            handle.write(body)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            path.chmod(0o600)
        except OSError:
            pass
    except OSError as exc:
        raise CheckpointError(f"could not write staged checkpoint file {path.name}") from exc


def _copy_exact(source: _FileIdentity, destination: Path, *, description: str) -> dict[str, Any]:
    body = _read_small_file(source.source_path, description=description)
    digest = hashlib.sha256(body).hexdigest()
    if len(body) != source.size_bytes or not hmac.compare_digest(digest, source.sha256):
        raise CheckpointError(f"{description} changed during checkpoint creation")
    _write_private_file(destination, body)
    return {
        "ciphertext_sha256": digest,
        "size_bytes": len(body),
    }


def _database_file_fields(path: Path) -> dict[str, Any]:
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise CheckpointError("staged encrypted database is unreadable") from exc
    if size <= 0:
        raise CheckpointError("staged encrypted database is empty")
    return {"ciphertext_sha256": sha256_file(path), "size_bytes": size}


def _remove_staged_database_sidecars(path: Path) -> None:
    """Remove closed-connection WAL artifacts that are not checkpoint payload."""
    partial = path.with_suffix(path.suffix + ".partial")
    for candidate in (
        Path(str(path) + "-wal"),
        Path(str(path) + "-shm"),
        Path(str(partial) + "-wal"),
        Path(str(partial) + "-shm"),
    ):
        candidate.unlink(missing_ok=True)


def _equivalent_meta(left: _MetaIdentity, right: _MetaIdentity) -> bool:
    return left == right


def _equivalent_project(left: _ProjectIdentity, right: _ProjectIdentity) -> bool:
    return (
        left.project_id == right.project_id
        and left.semantic_sha256 == right.semantic_sha256
        and left.change_sha256 == right.change_sha256
        and left.schema_version == right.schema_version
        and left.record_count == right.record_count
        and left.canonical_row_count == right.canonical_row_count
        and left.projection_outbox_count == right.projection_outbox_count
        and left.projection_outbox_max_seq == right.projection_outbox_max_seq
    )


def _checkpoint_id(trigger: CheckpointTrigger, created_at: datetime, source_digest: str) -> str:
    compact = created_at.astimezone(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    suffix = {
        CheckpointTrigger.EXPLICIT: "e",
        CheckpointTrigger.MANAGED: "m",
        CheckpointTrigger.PRE_MUTATION: "p",
    }[trigger]
    return f"cp-{compact}-{source_digest[:12]}-{suffix}"


def _remove_stage(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)


def _checkpoint_declares_current_schemas(path: Path) -> bool:
    """Whether this runtime can attempt the checkpoint's encrypted stores.

    The managed interval protects ordinary checkpoint work. It must not keep
    the only restore point on a schema the running code deliberately refuses
    to open after an upgrade. This is a cheap manifest decision; full content
    and restore verification remain owned by the checkpoint verifier.
    """
    from daecore.storage.encrypted_meta_schema import ENCRYPTED_META_SCHEMA_VERSION
    from daecore.storage.encrypted_schema import ENCRYPTED_SCHEMA_VERSION

    manifest, _digest = load_manifest(path)
    canonical = manifest["canonical"]
    meta = canonical["meta"]
    if meta["included"] and meta["schema_version"] != str(
        ENCRYPTED_META_SCHEMA_VERSION
    ):
        return False
    return all(
        project["schema_version"] == str(ENCRYPTED_SCHEMA_VERSION)
        for project in canonical["projects"]
    )


class CanonicalCheckpointEngine:
    """The single checkpoint engine used by explicit, managed, and mutation flows."""

    def __init__(
        self,
        home: Path | str,
        master_key: bytes | None,
        *,
        managed_root: Path | str | None = None,
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        self.home = Path(home)
        self.master_key = None if master_key is None else bytes(master_key)
        if self.master_key is not None and len(self.master_key) != 32:
            raise ValueError("master_key must be exactly 32 bytes")
        self.managed_root = (
            Path(managed_root)
            if managed_root is not None
            else self.home / "recovery" / MANAGED_CHECKPOINT_DIRNAME
        )
        self._clock = clock

    def _now(self) -> datetime:
        return require_aware(self._clock(), field="checkpoint clock")

    def _home_lease(self):
        if not self.home.exists():
            return contextlib.nullcontext()
        return store_access(self.home, operation="canonical checkpoint")

    def refresh_applicability(self) -> bool:
        """Set the durable one-way latch after first restorable state appears."""
        with domain_authority_scope(
            internal_operation_type=_CREATE_OPERATION,
            authority=Authority.CANONICAL_STORE,
            effect=Effect.MUTATE,
        ):
            with self._home_lease():
                if self.master_key is not None and (self.home / "meta.enc").is_file():
                    store = open_meta_store(
                        self.home,
                        self.master_key,
                        allow_provision=False,
                    )
                    try:
                        if store.assurance_ledger().recovery_policy() is not None:
                            return True
                    finally:
                        store.close()
                source = _inspect_source(self.home, self.master_key)
                if not source.restorable:
                    return False
                if self.master_key is None:
                    raise CheckpointError("restorable state has no usable master key")
                store = open_meta_store(self.home, self.master_key)
                try:
                    ledger = store.assurance_ledger()
                    if ledger.recovery_policy() is None:
                        evidence_digest = digest_json(
                            {
                                "source_digest": source.source_digest,
                                "project_count": len(source.projects),
                                "record_count": source.record_count,
                                "governed_row_count": (
                                    0
                                    if source.meta is None
                                    else source.meta.governed_row_count
                                ),
                            }
                        )
                        ledger.append(
                            AssuranceEventType.RECOVERY_APPLICABILITY_LATCHED,
                            {
                                "state": "applicable",
                                "reason_code": "first_restorable_state",
                                "evidence_digest": evidence_digest,
                            },
                            correlation_id=f"recovery-latch-{evidence_digest[:24]}",
                            event_id=f"recovery-latch-{evidence_digest[:32]}",
                            timestamp=format_timestamp(self._now()),
                        )
                    return True
                finally:
                    store.close()

    def _append_checkpoint_event(
        self,
        event_type: AssuranceEventType,
        *,
        checkpoint_id: str,
        state: str,
        manifest_digest: str | None = None,
        evidence_digest: str | None = None,
        reason_code: str | None = None,
    ) -> None:
        if self.master_key is None or not (self.home / "meta.enc").is_file():
            return
        payload: dict[str, Any] = {"checkpoint_id": checkpoint_id, "state": state}
        if manifest_digest is not None:
            payload["manifest_digest"] = manifest_digest
        if evidence_digest is not None:
            payload["evidence_digest"] = evidence_digest
        if reason_code is not None:
            payload["reason_code"] = reason_code
        store = open_meta_store(self.home, self.master_key)
        try:
            event_suffix = event_type.value.replace(".", "-")
            store.assurance_ledger().append(
                event_type,
                payload,
                correlation_id=f"checkpoint-{checkpoint_id}",
                event_id=f"{event_suffix}-{checkpoint_id}",
                timestamp=format_timestamp(self._now()),
            )
        finally:
            store.close()

    def _build_stage(
        self,
        stage: Path,
        *,
        source: _SourceState,
        checkpoint_id: str,
        created_at: datetime,
        trigger: CheckpointTrigger,
        expires_at: datetime | None,
    ) -> tuple[dict[str, Any], str]:
        stage.mkdir(parents=False, exist_ok=False)
        meta_manifest: dict[str, Any] = {"included": False}
        if source.meta is not None:
            assert self.master_key is not None
            destination = stage / "canonical" / "meta.enc"
            try:
                backup_encrypted_store(
                    self.home / "meta.enc",
                    destination,
                    derive_meta_key(self.master_key),
                )
            except BackupRestoreError as exc:
                raise CheckpointError(str(exc)) from exc
            copied = _inspect_meta(destination, self.master_key)
            if not _equivalent_meta(source.meta, copied):
                raise CheckpointError("meta-store changed across its checkpoint snapshot")
            _remove_staged_database_sidecars(destination)
            meta_manifest = {
                "included": True,
                "path": "canonical/meta.enc",
                **_database_file_fields(destination),
                "schema_version": copied.schema_version,
                "semantic_sha256": copied.semantic_sha256,
                "governed_row_count": copied.governed_row_count,
                "ledger_sequence": copied.ledger_sequence,
                "ledger_event_hash": copied.ledger_event_hash,
                "projection_digest": copied.projection_digest,
            }

        project_manifests: list[dict[str, Any]] = []
        from daecore.security.keys import derive_project_key

        for project in source.projects:
            assert self.master_key is not None
            relative = f"canonical/projects/{project.project_id}/store.enc"
            destination = stage / Path(relative)
            try:
                backup_encrypted_store(
                    project.source_path,
                    destination,
                    derive_project_key(self.master_key, project.project_id),
                )
            except BackupRestoreError as exc:
                raise CheckpointError(str(exc)) from exc
            copied = _inspect_project(destination, project.project_id, self.master_key)
            if not _equivalent_project(project, copied):
                raise CheckpointError(
                    f"project {project.project_id} changed across its checkpoint snapshot"
                )
            _remove_staged_database_sidecars(destination)
            project_manifests.append(
                {
                    "id": project.project_id,
                    "path": relative,
                    **_database_file_fields(destination),
                    "schema_version": copied.schema_version,
                    "semantic_sha256": copied.semantic_sha256,
                    "record_count": copied.record_count,
                    "canonical_row_count": copied.canonical_row_count,
                    "projection_outbox_count": copied.projection_outbox_count,
                    "projection_outbox_max_seq": copied.projection_outbox_max_seq,
                }
            )

        envelope_manifests: list[dict[str, Any]] = []
        for envelope in source.envelopes:
            relative = f"key-envelopes/{envelope.name}"
            fields = _copy_exact(
                envelope,
                stage / Path(relative),
                description=f"key envelope {envelope.name}",
            )
            envelope_manifests.append(
                {"name": envelope.name, "path": relative, **fields}
            )

        identity_manifest: dict[str, Any] = {"included": False}
        if source.identity is not None:
            relative = "identity/home-id.json"
            fields = _copy_exact(
                source.identity,
                stage / Path(relative),
                description="home identity",
            )
            identity_manifest = {
                "included": True,
                "path": relative,
                "home_id": source.identity.home_id,
                **fields,
            }

        manifest = {
            "kind": CHECKPOINT_KIND,
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "checkpoint_id": checkpoint_id,
            "created_at": format_timestamp(created_at),
            "trigger": trigger.value,
            "expires_at": None if expires_at is None else format_timestamp(expires_at),
            "source_digest": source.source_digest,
            "canonical": {
                "meta": meta_manifest,
                "projects": project_manifests,
            },
            "key_envelopes": envelope_manifests,
            "identity": identity_manifest,
        }
        body = canonical_json_bytes(manifest)
        manifest_digest = hashlib.sha256(body).hexdigest()
        _write_private_file(stage / MANIFEST_NAME, body)
        _write_private_file(
            stage / MANIFEST_DIGEST_NAME,
            (manifest_digest + "\n").encode("ascii"),
        )
        return manifest, manifest_digest

    @staticmethod
    def _recover_interrupted_replacement(target: Path) -> bool:
        """Restore or retire the one predecessor bound to ``target``.

        Forced directory replacement briefly moves the previous sealed
        checkpoint to a UUID-named sibling. If the process stops in that
        window, the name is sufficient recovery lineage: only an exact,
        sealed sibling for this target is eligible.
        """
        parent = target.parent
        if not parent.is_dir():
            return False
        prefix = f".{target.name}.replace-"
        candidates: list[Path] = []
        try:
            children = tuple(parent.iterdir())
        except OSError as exc:
            raise CheckpointError("checkpoint destination is unreadable") from exc
        for candidate in children:
            if not candidate.name.startswith(prefix):
                continue
            suffix = candidate.name[len(prefix):]
            if len(suffix) != 32 or any(ch not in "0123456789abcdef" for ch in suffix):
                continue
            if not candidate.is_dir() or candidate.is_symlink():
                raise CheckpointError("checkpoint replacement predecessor is unsafe")
            load_manifest(candidate)
            candidates.append(candidate)
        if not candidates:
            return False
        if len(candidates) != 1:
            raise CheckpointError("checkpoint replacement has ambiguous predecessors")

        rollback = candidates[0]
        if target.exists():
            load_manifest(target)
            shutil.rmtree(rollback, ignore_errors=True)
        else:
            os.replace(rollback, target)
        return True

    @staticmethod
    def _publish(stage: Path, target: Path, *, force: bool) -> None:
        from daecore.testing.crashpoints import crashpoint

        if target.exists():
            if not force:
                raise CheckpointError("checkpoint target already exists")
            if not target.is_dir() or target.is_symlink():
                raise CheckpointError("checkpoint target is not a replaceable directory")
            load_manifest(target)
            rollback = target.parent / f".{target.name}.replace-{uuid.uuid4().hex}"
            os.replace(target, rollback)
            # The target name is momentarily unoccupied and the only copy of the
            # predecessor is its parked sibling. Dying here must leave a ring
            # that recovery restores to that predecessor.
            crashpoint('checkpoint-predecessor-parked')
            try:
                os.replace(stage, target)
            except BaseException:
                os.replace(rollback, target)
                raise
            # Publication already committed when the new directory reached
            # ``target``. A stale handle (especially on Windows) may delay
            # removing the predecessor, but must not turn a verified publish
            # into a reported failure.
            shutil.rmtree(rollback, ignore_errors=True)
            return
        os.replace(stage, target)

    def _create(
        self,
        target: Path,
        *,
        trigger: CheckpointTrigger,
        force: bool,
        expires_at: datetime | None,
        source: _SourceState | None = None,
        checkpoint_id: str | None = None,
        created_at: datetime | None = None,
    ) -> CheckpointResult:
        from daecore.testing.crashpoints import crashpoint

        target_parent = target.parent
        target_parent.mkdir(parents=True, exist_ok=True)
        self._recover_interrupted_replacement(target)
        if target.exists() and not force:
            raise CheckpointError("checkpoint target already exists")
        created_at = (
            self._now()
            if created_at is None
            else require_aware(created_at, field="checkpoint created_at")
        )
        normalized_expiry = (
            None
            if expires_at is None
            else require_aware(expires_at, field="checkpoint expires_at")
        )
        source_verified = False
        resolved_id = checkpoint_id
        stage = target_parent / f".{target.name}.stage-{uuid.uuid4().hex}"
        try:
            if source is None:
                source = _inspect_source(self.home, self.master_key)
            source_verified = True
            if resolved_id is None:
                resolved_id = _checkpoint_id(trigger, created_at, source.source_digest)
            _manifest, manifest_digest = self._build_stage(
                stage,
                source=source,
                checkpoint_id=resolved_id,
                created_at=created_at,
                trigger=trigger,
                expires_at=normalized_expiry,
            )
            verification = _verify_checkpoint(
                stage,
                master_key=self.master_key,
                scratch_root=None,
            )
            # A fully built, independently verified checkpoint that has not been
            # published. Dying here must leave the previous ring intact and the
            # stage reclaimable, never a half-visible checkpoint.
            crashpoint('checkpoint-verified-pre-publish')
            self._publish(stage, target, force=force)
            # The checkpoint directory is live but no ledger event names it.
            # Dying here must not let a later read treat it as verified.
            crashpoint('checkpoint-published-pre-event')
            self._append_checkpoint_event(
                AssuranceEventType.CHECKPOINT_CREATED,
                checkpoint_id=resolved_id,
                state="created",
                manifest_digest=manifest_digest,
            )
            self._append_checkpoint_event(
                AssuranceEventType.CHECKPOINT_VERIFIED,
                checkpoint_id=resolved_id,
                state="verified",
                manifest_digest=manifest_digest,
                evidence_digest=verification.evidence_digest,
            )
            return CheckpointResult(
                path=target,
                checkpoint_id=resolved_id,
                manifest_digest=manifest_digest,
                source_digest=source.source_digest,
                meta_included=source.meta is not None,
                project_count=len(source.projects),
                record_count=source.record_count,
                key_envelope_count=len(source.envelopes),
                empty=not source.restorable,
            )
        except CheckpointError as exc:
            failure_recorded = False
            if source_verified and resolved_id is not None:
                try:
                    self._append_checkpoint_event(
                        AssuranceEventType.CHECKPOINT_FAILED,
                        checkpoint_id=resolved_id,
                        state="failed",
                        reason_code="checkpoint_create_failed",
                    )
                    failure_recorded = True
                except Exception:
                    pass
            exc.failure_recorded = failure_recorded
            raise
        except Exception as exc:
            failure_recorded = False
            if source_verified and resolved_id is not None:
                try:
                    self._append_checkpoint_event(
                        AssuranceEventType.CHECKPOINT_FAILED,
                        checkpoint_id=resolved_id,
                        state="failed",
                        reason_code="checkpoint_create_failed",
                    )
                    failure_recorded = True
                except Exception:
                    pass
            wrapped = CheckpointError(f"checkpoint creation failed: {exc}")
            wrapped.failure_recorded = failure_recorded
            raise wrapped from exc
        finally:
            _remove_stage(stage)

    def create_explicit(
        self,
        target: Path | str,
        *,
        force: bool = False,
        expires_at: datetime | None = None,
    ) -> CheckpointResult:
        """Create and independently verify an operator-selected checkpoint."""
        with domain_authority_scope(
            internal_operation_type=_CREATE_OPERATION,
            authority=Authority.CANONICAL_STORE,
            effect=Effect.MUTATE,
        ):
            self.refresh_applicability()
            with self._home_lease():
                return self._create(
                    Path(target),
                    trigger=CheckpointTrigger.EXPLICIT,
                    force=force,
                    expires_at=expires_at,
                )

    def managed_inventory(self) -> tuple[CheckpointInventoryEntry, ...]:
        """Return every sealed checkpoint in the managed ring; ignore unknown files."""
        if not self.managed_root.is_dir():
            return ()
        entries: list[CheckpointInventoryEntry] = []
        try:
            candidates = sorted(self.managed_root.iterdir(), key=lambda item: item.name)
        except OSError as exc:
            raise CheckpointError("managed checkpoint inventory is unreadable") from exc
        for candidate in candidates:
            if candidate.name.startswith(".") or not candidate.is_dir() or candidate.is_symlink():
                continue
            if not (candidate / MANIFEST_NAME).is_file():
                continue
            manifest, manifest_digest = load_manifest(candidate)
            entries.append(
                CheckpointInventoryEntry(
                    checkpoint_id=str(manifest["checkpoint_id"]),
                    path=candidate,
                    created_at=parse_timestamp(manifest["created_at"], field="created_at"),
                    manifest_digest=manifest_digest,
                    source_digest=str(manifest["source_digest"]),
                    expires_at=(
                        None
                        if manifest["expires_at"] is None
                        else parse_timestamp(manifest["expires_at"], field="expires_at")
                    ),
                )
            )
        return tuple(
            sorted(entries, key=lambda item: (item.created_at, item.checkpoint_id), reverse=True)
        )

    def recover_managed_publications(self) -> int:
        """Recover interrupted replacements in the managed checkpoint ring."""
        if not self.managed_root.is_dir():
            return 0
        marker = ".replace-"
        try:
            names = tuple(item.name for item in self.managed_root.iterdir())
        except OSError as exc:
            raise CheckpointError("managed checkpoint inventory is unreadable") from exc
        target_names: set[str] = set()
        for name in names:
            if not name.startswith(".") or marker not in name:
                continue
            target_name, suffix = name[1:].rsplit(marker, 1)
            if len(suffix) != 32 or any(
                character not in "0123456789abcdef"
                for character in suffix
            ):
                continue
            try:
                target_names.add(validate_checkpoint_id(target_name))
            except CheckpointError:
                continue
        if not target_names:
            return 0
        with domain_authority_scope(
            internal_operation_type=_CREATE_OPERATION,
            authority=Authority.CANONICAL_STORE,
            effect=Effect.MUTATE,
        ):
            with self._home_lease():
                return sum(
                    self._recover_interrupted_replacement(
                        self.managed_root / target_name
                    )
                    for target_name in sorted(target_names)
                )

    def _prune_managed(self, *, now: datetime) -> None:
        inventory = self.managed_inventory()
        keep = retained_checkpoint_ids(inventory, now=now)
        candidates = [item for item in inventory if item.checkpoint_id not in keep]
        if not candidates:
            return
        root = self.managed_root.resolve(strict=True)
        renamed: list[tuple[Path, Path]] = []
        try:
            for entry in candidates:
                assert entry.path is not None
                source = entry.path.resolve(strict=True)
                if source.parent != root:
                    raise CheckpointError("managed checkpoint prune escaped its ring")
                hidden = root / f".{source.name}.prune-{uuid.uuid4().hex}"
                os.replace(source, hidden)
                renamed.append((source, hidden))
        except BaseException:
            for source, hidden in reversed(renamed):
                if hidden.exists() and not source.exists():
                    os.replace(hidden, source)
            raise
        for source, hidden in renamed:
            try:
                shutil.rmtree(hidden)
            except BaseException:
                if hidden.exists() and not source.exists():
                    os.replace(hidden, source)
                raise

    def maybe_create_managed(
        self,
        *,
        changed: bool,
        idle: bool,
    ) -> CheckpointResult | None:
        """Create at the first changed-and-idle opportunity after six hours."""
        with domain_authority_scope(
            internal_operation_type=_CREATE_OPERATION,
            authority=Authority.CANONICAL_STORE,
            effect=Effect.MUTATE,
        ):
            applicable = self.refresh_applicability()
            if not applicable or not changed or not idle:
                return None
            self.recover_managed_publications()
            with self._home_lease():
                now = self._now()
                inventory = self.managed_inventory()
                newest = inventory[0] if inventory else None
                newest_schema_current = (
                    newest is None
                    or (
                        newest.path is not None
                        and _checkpoint_declares_current_schemas(newest.path)
                    )
                )
                if (
                    newest is not None
                    and newest_schema_current
                    and now - newest.created_at < MANAGED_MIN_INTERVAL
                ):
                    return None
                source = _inspect_source(self.home, self.master_key)
                if (
                    newest is not None
                    and newest_schema_current
                    and newest.source_digest == source.source_digest
                ):
                    return None
                self.managed_root.mkdir(parents=True, exist_ok=True)
                checkpoint_id = _checkpoint_id(
                    CheckpointTrigger.MANAGED, now, source.source_digest
                )
                target = self.managed_root / checkpoint_id
                result = self._create(
                    target,
                    trigger=CheckpointTrigger.MANAGED,
                    force=False,
                    expires_at=None,
                    source=source,
                    checkpoint_id=checkpoint_id,
                    created_at=now,
                )
                self._prune_managed(now=now)
                return result

    def restore_explicit(
        self,
        config: Any,
        checkpoint: Path | str,
        *,
        force: bool = False,
    ):
        """Restore a sealed checkpoint through the offline recovery boundary."""
        from .restore import restore_checkpoint

        return restore_checkpoint(
            config,
            checkpoint,
            home=self.home,
            master_key=self.master_key,
            force=force,
        )

    def ensure_pre_mutation(
        self,
        *,
        expires_at: datetime | None = None,
        privacy_erase: bool = False,
    ) -> CheckpointResult | None:
        """Seal the current state before a high-risk canonical mutation.

        Privacy erase is deliberately checkpoint-free; ordinary expiring
        recovery material keeps its exact expiry and can never become an anchor.
        """
        with domain_authority_scope(
            internal_operation_type=_CREATE_OPERATION,
            authority=Authority.CANONICAL_STORE,
            effect=Effect.MUTATE,
        ):
            self.refresh_applicability()
            if privacy_erase:
                return None
            with self._home_lease():
                now = self._now()
                source = _inspect_source(self.home, self.master_key)
                self.managed_root.mkdir(parents=True, exist_ok=True)
                checkpoint_id = _checkpoint_id(
                    CheckpointTrigger.PRE_MUTATION, now, source.source_digest
                )
                target = self.managed_root / checkpoint_id
                if target.exists():
                    manifest, digest = load_manifest(target)
                    verification = _verify_checkpoint(
                        target,
                        master_key=self.master_key,
                        scratch_root=None,
                    )
                    return CheckpointResult(
                        path=target,
                        checkpoint_id=checkpoint_id,
                        manifest_digest=digest,
                        source_digest=str(manifest["source_digest"]),
                        meta_included=bool(manifest["canonical"]["meta"]["included"]),
                        project_count=verification.project_count,
                        record_count=verification.record_count,
                        key_envelope_count=len(manifest["key_envelopes"]),
                        empty=verification.empty,
                    )
                result = self._create(
                    target,
                    trigger=CheckpointTrigger.PRE_MUTATION,
                    force=False,
                    expires_at=expires_at,
                    source=source,
                    checkpoint_id=checkpoint_id,
                    created_at=now,
                )
                self._prune_managed(now=now)
                return result


__all__ = ["CanonicalCheckpointEngine"]
