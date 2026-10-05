"""Creation, scheduling, and retention for canonical-state checkpoints."""
from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from daecore._exclusive_lock import LockHeldError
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
)
from daecore.backup.core import (
    BackupRestoreError,
    EncryptedStoreSnapshot,
    backup_encrypted_store,
)
from daecore.memory.canonical.access_lock import StoreAccessBusyError, store_access
from daecore.operations.contract import Authority, Effect
from daecore.operations.registry import INTERNAL_OPERATION_TYPES
from daecore.operations.runtime import domain_authority_scope
from daecore.security.key_material import derive_meta_key
from daecore.sqlite_identity import require_database_integrity, semantic_database_digest
from daecore.storage.database import open_encrypted_db, verify_page_integrity
from daecore.storage.encrypted_meta_schema import validate_encrypted_meta_schema
from daecore.storage.index.schema import sha256_file
from daecore.storage.meta_store import open_meta_store
from daecore.time_utils import utc_now
from daecore.work import WorkArea, WorkError, WorkResult

from .verify import (
    _GOVERNED_EXCLUDED_EVENT_TYPES,
    _META_GOVERNANCE_TABLES,
    CheckpointInUse,
    _canonical_project_row_count,
    _verify_checkpoint,
    checkpoint_access,
    load_manifest,
)

_CREATE_OPERATION = INTERNAL_OPERATION_TYPES["recovery-checkpoint-create"]
_PROJECT_CHANGE_EXCLUSIONS = frozenset(
    {"daecore_meta", "projection_outbox", "runtime_state"}
)
_MAX_ENVELOPE_BYTES = 4 * 1024 * 1024
_MAX_CHECKPOINT_CENSUS = 4096
_CLEANUP_SECONDS = 2.0
def collect_checkpoint_artifacts(home: Path) -> tuple[WorkResult, ...]:
    """Key-free retention of the managed ring and collection of owned work."""
    from daecore.operations.context import require_operation_authority

    require_operation_authority(Authority.RECOVERY_ARTIFACT, Effect.DESTROY)
    engine = CanonicalCheckpointEngine(home, None)
    results = []
    try:
        if engine._managed_boundary() is not None:
            with store_access(home, operation='checkpoint cleanup', timeout_seconds=0):
                results.extend(engine._prune_managed(now=utc_now()))
    except StoreAccessBusyError:
        results.append(WorkResult(engine.managed_root, 'deferred', 'canonical state is in use'))
    except (OSError, CheckpointError, WorkError) as exc:
        results.append(WorkResult(engine.managed_root, 'failed', str(exc)))
    # Read pins live in the existing independent verification space, not in
    # canonical state. They carry no content and use the same lifetime rules.
    from .verify import collect_verification_scratch

    try:
        results.extend(collect_verification_scratch())
    except (OSError, CheckpointError, WorkError) as exc:
        results.append(WorkResult(engine.managed_root, 'failed', f'verification scratch cleanup: {exc}'))
    return tuple(results)


@dataclass(frozen=True, slots=True)
class _MetaIdentity:
    source_path: Path = field(compare=False)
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
class _SourceFiles:
    meta: Path | None
    projects: tuple[tuple[str, Path], ...]
    envelopes: tuple[_FileIdentity, ...]
    identity: _FileIdentity | None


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
    from daecore.memory.canonical.query_projection import QUERY_TABLES

    tables = tuple(
        str(row[0])
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        if str(row[0]) not in _PROJECT_CHANGE_EXCLUSIONS | QUERY_TABLES
    )
    queries = tuple(
        (table, f'SELECT * FROM "{table.replace(chr(34), chr(34) * 2)}"', ())
        for table in tables
    )
    return _rowset_digest(conn, queries)


def _inspect_meta(path: Path, master_key: bytes) -> _MetaIdentity:
    conn = open_encrypted_db(path, derive_meta_key(master_key), mode="recovery-ro")
    lock = threading.RLock()
    try:
        conn.execute('BEGIN')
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
        source_path=path,
        semantic_sha256=semantic_digest,
        change_sha256=change_digest,
        schema_version=schema_version,
        ledger_sequence=head.sequence,
        ledger_event_hash=head.event_hash,
        projection_digest=projection_digest,
        governed_row_count=governed_count,
    )


def _inspect_project(path: Path, project_id: str, master_key: bytes) -> _ProjectIdentity:
    from daecore.memory.canonical.store_schema import (
        open_store_snapshot,
        read_encrypted_store_identity,
    )
    from daecore.security.key_material import derive_project_key

    with open_store_snapshot(path, derive_project_key(master_key, project_id)) as conn:
        identity = read_encrypted_store_identity(conn)
        canonical_count = _canonical_project_row_count(conn)
        change_digest = _project_change_identity(conn)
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


def _source_files(home: Path, master_key: bytes | None) -> _SourceFiles:
    if home.exists() and (not home.is_dir() or home.is_symlink()):
        raise CheckpointError("Daecore home is not a trusted directory")
    meta_path = home / "meta.enc"
    if meta_path.exists() and (not meta_path.is_file() or meta_path.is_symlink()):
        raise CheckpointError("canonical meta-store is not a trusted file")
    project_sources = _enumerate_project_stores(home) if home.exists() else ()
    has_encrypted_state = meta_path.is_file() or bool(project_sources)
    if has_encrypted_state and (master_key is None or len(master_key) != 32):
        raise CheckpointError("a 32-byte master key is required for canonical state")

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

    return _SourceFiles(
        meta_path if meta_path.is_file() else None, project_sources, envelopes, identity,
    )


def _inspect_source(home: Path, master_key: bytes | None) -> _SourceState:
    files = _source_files(home, master_key)
    meta = None
    projects: tuple[_ProjectIdentity, ...] = ()
    if files.meta is not None:
        assert master_key is not None
        meta = _inspect_meta(files.meta, master_key)
    if files.projects:
        assert master_key is not None
        projects = tuple(
            _inspect_project(path, project_id, master_key)
            for project_id, path in files.projects
        )
    envelopes, identity = files.envelopes, files.identity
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


def _checkpoint_declares_current_schemas(path: Path) -> bool:
    """Whether this runtime can attempt the checkpoint's encrypted stores.

    The managed interval protects ordinary checkpoint work. It must not keep
    the only restore point on a schema the running code deliberately refuses
    to open after an upgrade. This is a cheap manifest decision; full content
    and restore verification remain owned by the checkpoint verifier.
    """
    from daecore.memory.canonical.store_schema import ENCRYPTED_SCHEMA_VERSION
    from daecore.storage.encrypted_meta_schema import ENCRYPTED_META_SCHEMA_VERSION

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


def _refuse_existing_entry(target: Path) -> None:
    """Refuse any entry already occupying the checkpoint destination.

    ``lstat`` is used rather than ``exists`` so a symlink or junction pointing
    at a missing path still counts as an occupied name: publishing through it
    would write outside the destination the operator named.
    """
    try:
        target.lstat()
    except FileNotFoundError:
        return
    except OSError as exc:
        raise CheckpointError(
            f"checkpoint destination cannot be inspected: {exc}"
        ) from exc
    raise CheckpointError(
        f"checkpoint destination already exists: {target}. Every checkpoint is "
        "immutable at its destination; choose a new path."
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
        self._default_managed_root = managed_root is None
        self._clock = clock

    def _now(self) -> datetime:
        return require_aware(self._clock(), field="checkpoint clock")

    def _home_lease(self):
        if not self.home.exists():
            return contextlib.nullcontext()
        return store_access(self.home, operation="canonical checkpoint")

    @contextlib.contextmanager
    def _source_snapshot(self):
        """Capture one cross-store view; inspect only private copies after unlocking."""
        from daecore.security.key_material import derive_project_key

        try:
            with WorkArea(self.home).allocate(
                'checkpoint-source', reason='private canonical checkpoint source',
            ) as work:
                snapshot = work.payload
                snapshot.mkdir()
                with contextlib.ExitStack() as readers:
                    with self._home_lease():
                        files = _source_files(self.home, self.master_key)
                        databases = []
                        if files.meta is not None:
                            assert self.master_key is not None
                            databases.append((files.meta, derive_meta_key(self.master_key)))
                        for project_id, path in files.projects:
                            assert self.master_key is not None
                            databases.append((path, derive_project_key(self.master_key, project_id)))
                        pinned = [readers.enter_context(EncryptedStoreSnapshot(path, key))
                                  for path, key in databases]
                        for item in (*files.envelopes, files.identity):
                            if item is not None:
                                _copy_exact(
                                    item, snapshot / '.keystore' / item.name,
                                    description=item.name,
                                )
                    for database in pinned:
                        database.backup_to(
                            snapshot / database.path.relative_to(self.home), owner_home=self.home,
                        )
                yield _inspect_source(snapshot, self.master_key)
        except CheckpointError:
            raise
        except (BackupRestoreError, WorkError, LockHeldError, OSError) as exc:
            raise CheckpointError(f'checkpoint source capture failed: {exc}') from exc

    def _managed_boundary(self) -> tuple[tuple[int, int], ...] | None:
        """Bind the owned ring, including parents below an implicitly chosen home."""
        paths = (self.home / 'recovery', self.managed_root) if self._default_managed_root else (self.managed_root,)
        identities = []
        for path in paths:
            try:
                info = path.lstat()
            except FileNotFoundError:
                return None
            if path.is_symlink() or getattr(info, 'st_file_attributes', 0) & 0x400 or not path.is_dir():
                raise CheckpointError('managed checkpoint boundary is linked or not a directory')
            identities.append((info.st_dev, info.st_ino))
        return tuple(identities)

    def refresh_applicability(self) -> bool:
        """Set the durable one-way latch after first restorable state appears."""
        with domain_authority_scope(
            internal_operation_type=_CREATE_OPERATION,
            authority=Authority.CANONICAL_STORE,
            effect=Effect.MUTATE,
        ):
            with self._home_lease():
                from daecore.security.key_material import home_identity

                # Every checkpoint, including an intentionally empty one,
                # must be bound to one installation before it can be approved
                # as a complete replacement later.
                home_identity(create=True, home=self.home)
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
            with self._source_snapshot() as source:
                if not source.restorable:
                    return False
                if self.master_key is None:
                    raise CheckpointError("restorable state has no usable master key")
                with self._home_lease():
                    return self._latch_applicability(source)

    def _latch_applicability(self, source: _SourceState) -> bool:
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
                            0 if source.meta is None else source.meta.governed_row_count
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
        with self._home_lease():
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
                    source.meta.source_path,
                    destination,
                    derive_meta_key(self.master_key),
                    owner_home=self.home,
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
        from daecore.security.key_material import derive_project_key

        for project in source.projects:
            assert self.master_key is not None
            relative = f"canonical/projects/{project.project_id}/store.enc"
            destination = stage / Path(relative)
            try:
                backup_encrypted_store(
                    project.source_path,
                    destination,
                    derive_project_key(self.master_key, project.project_id),
                    owner_home=self.home,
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
    def _publish(stage: Path, target: Path) -> None:
        """Move the verified staging directory onto an unoccupied name.

        Every checkpoint is immutable at its destination, so publication never
        replaces or merges into anything. Nonexistence is rechecked here, at
        the commit boundary, rather than trusted from planning time: a
        destination that appeared in between must refuse rather than be
        overwritten.

        ``os.rename`` is used rather than ``os.replace`` because it refuses an
        existing destination on Windows and a non-empty one everywhere. It is
        not a complete interlock: POSIX ``rename(2)`` will still replace an
        empty directory that appeared after the recheck. Concurrency is the
        home lease's job -- ``_create`` holds it during publication --
        and an empty directory holds no checkpoint to lose, so
        that residual window destroys nothing.
        """
        _refuse_existing_entry(target)
        try:
            os.rename(stage, target)
        except OSError as exc:
            raise CheckpointError(
                f"checkpoint destination was claimed during publication: {exc}"
            ) from exc

    def _create(
        self,
        target: Path,
        *,
        trigger: CheckpointTrigger,
        expires_at: datetime | None,
        source: _SourceState,
        checkpoint_id: str | None = None,
        created_at: datetime | None = None,
    ) -> CheckpointResult | None:
        from daecore.testing.crashpoints import crashpoint

        target_parent = target.parent
        target_parent.mkdir(parents=True, exist_ok=True)
        _refuse_existing_entry(target)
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
        try:
            area = WorkArea.for_publication(self.home, target)
            with area.allocate('checkpoint', reason='unpublished checkpoint creation files') as work:
                stage = work.payload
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
                with self._home_lease():
                    # Another creator may have finished while this private copy
                    # was checked. Never publish an older managed snapshot over it.
                    if trigger is CheckpointTrigger.MANAGED and not self._managed_due(
                        created_at, source.source_digest,
                    ):
                        return None
                    self._publish(stage, target)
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
                except Exception:  # noqa: BLE001 untriaged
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
                except Exception:  # noqa: BLE001 untriaged
                    pass
            wrapped = CheckpointError(f"checkpoint creation failed: {exc}")
            wrapped.failure_recorded = failure_recorded
            raise wrapped from exc

    def create_explicit(
        self,
        target: Path | str,
        *,
        expires_at: datetime | None = None,
    ) -> CheckpointResult:
        """Create and independently verify an operator-selected checkpoint.

        The destination must not already exist. A checkpoint is immutable
        recovery material: replacing one in place would destroy the only
        verified copy of the state it captured at the moment a person is most
        likely to need it.
        """
        with domain_authority_scope(
            internal_operation_type=_CREATE_OPERATION,
            authority=Authority.CANONICAL_STORE,
            effect=Effect.MUTATE,
        ):
            self.refresh_applicability()
            with self._source_snapshot() as source:
                result = self._create(
                    Path(target),
                    trigger=CheckpointTrigger.EXPLICIT,
                    expires_at=expires_at,
                    source=source,
                )
                assert result is not None
                return result

    def managed_inventory(self) -> tuple[CheckpointInventoryEntry, ...]:
        """Return every sealed checkpoint in the managed ring; ignore unknown files."""
        entries, outcomes = self._managed_inventory()
        incomplete = [item.reason for item in outcomes if item.status in {'failed', 'deferred'}]
        if incomplete:
            raise CheckpointError('managed checkpoint inventory is incomplete: ' + '; '.join(incomplete))
        return entries

    def _managed_inventory(self) -> tuple[tuple[CheckpointInventoryEntry, ...], tuple[WorkResult, ...]]:
        """Keep retention evidence separate from excluded or unreadable artifacts."""
        entries: list[CheckpointInventoryEntry] = []
        outcomes = []
        deadline = time.monotonic() + _CLEANUP_SECONDS
        try:
            if self._managed_boundary() is None:
                return (), ()
            candidates = []
            with os.scandir(self.managed_root) as children:
                for count, child in enumerate(children):
                    if count >= _MAX_CHECKPOINT_CENSUS or time.monotonic() >= deadline:
                        outcomes.append(WorkResult(self.managed_root, 'deferred', 'checkpoint inventory budget exhausted'))
                        break
                    candidates.append(self.managed_root / child.name)
        except FileNotFoundError:
            return (), ()
        except (OSError, CheckpointError) as exc:
            return (), (WorkResult(self.managed_root, 'failed', str(exc)),)
        for candidate in sorted(candidates):
            if time.monotonic() >= deadline:
                outcomes.append(WorkResult(self.managed_root, 'deferred', 'checkpoint inventory budget exhausted'))
                break
            if candidate.name.startswith('.'):
                continue
            try:
                info = candidate.lstat()
                if candidate.is_symlink() or getattr(info, 'st_file_attributes', 0) & 0x400 or not candidate.is_dir():
                    continue
                if not (candidate / MANIFEST_NAME).is_file():
                    continue
                manifest, manifest_digest = load_manifest(candidate)
                if manifest['trigger'] != CheckpointTrigger.MANAGED.value or candidate.name != manifest['checkpoint_id']:
                    outcomes.append(WorkResult(candidate, 'retained', 'checkpoint does not belong to the managed ring'))
                    continue
                entries.append(
                    CheckpointInventoryEntry(
                        checkpoint_id=str(manifest['checkpoint_id']),
                        path=candidate,
                        created_at=parse_timestamp(manifest['created_at'], field='created_at'),
                        manifest_digest=manifest_digest,
                        source_digest=str(manifest['source_digest']),
                        expires_at=(None if manifest['expires_at'] is None else
                                    parse_timestamp(manifest['expires_at'], field='expires_at')),
                    )
                )
            except FileNotFoundError:
                outcomes.append(WorkResult(candidate, 'absent', 'checkpoint was already removed'))
            except (OSError, CheckpointError, ValueError) as exc:
                outcomes.append(WorkResult(candidate, 'failed', str(exc)))
        return (tuple(sorted(entries, key=lambda item: (item.created_at, item.checkpoint_id), reverse=True)),
                tuple(outcomes))

    def _prune_managed(self, *, now: datetime) -> tuple[WorkResult, ...]:
        """Release eligible artifacts; interrupted deletion stays retryable work."""
        try:
            boundary = self._managed_boundary()
        except (OSError, CheckpointError) as exc:
            return (WorkResult(self.managed_root, 'failed', str(exc)),)
        inventory, outcomes = self._managed_inventory()
        # Adding checkpoints can displace a retained choice, but cannot make an
        # already excluded entry necessary. A partial census therefore permits
        # removing its excluded entries while keeping every uncertain artifact.
        keep = retained_checkpoint_ids(inventory, now=now)
        candidates = [item for item in inventory if item.checkpoint_id not in keep]
        results = list(outcomes)
        deadline = time.monotonic() + _CLEANUP_SECONDS
        for count, entry in enumerate(candidates):
            if count >= 128 or time.monotonic() >= deadline:
                results.append(WorkResult(self.managed_root, 'deferred', 'checkpoint cleanup budget exhausted'))
                break
            assert entry.path is not None
            source = entry.path.absolute()
            try:
                if source.parent != self.managed_root.absolute() or source.is_symlink() or getattr(source.lstat(), 'st_file_attributes', 0) & 0x400:
                    raise CheckpointError('managed checkpoint prune escaped its ring')
                with checkpoint_access(source, removing=True):
                    if self._managed_boundary() != boundary:
                        results.append(WorkResult(source, 'changed', 'managed checkpoint boundary changed during retention'))
                        continue
                    _manifest, digest = load_manifest(source)
                    if digest != entry.manifest_digest:
                        results.append(WorkResult(source, 'changed', 'checkpoint changed during retention'))
                        continue
                    area = WorkArea.for_publication(self.home, source)
                    with area.allocate('checkpoint-prune', reason='outside the managed checkpoint recovery ring', reference=entry.checkpoint_id, timeout=0) as work:
                        os.replace(source, work.payload)
                        from daecore.testing.crashpoints import crashpoint
                        crashpoint('checkpoint-prune-detached')
                    if work.cleanup is not None:
                        results.append(work.cleanup)
            except CheckpointInUse:
                results.append(WorkResult(source, 'deferred', 'checkpoint has an active reader or restore plan'))
            except LockHeldError:
                results.append(WorkResult(source, 'deferred', 'checkpoint work allocation is busy'))
            except (OSError, CheckpointError, WorkError) as exc:
                results.append(WorkResult(source, 'failed', str(exc)))
        return tuple(results)

    def _managed_due(self, now: datetime, source_digest: str | None = None) -> bool:
        inventory = self.managed_inventory()
        newest = inventory[0] if inventory else None
        if newest is None or (
            newest.path is not None and not _checkpoint_declares_current_schemas(newest.path)
        ):
            return True
        return (
            now - newest.created_at >= MANAGED_MIN_INTERVAL
            and (source_digest is None or newest.source_digest != source_digest)
        )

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
            with self._home_lease():
                now = self._now()
                if not self._managed_due(now):
                    return None
            with self._source_snapshot() as source:
                with self._home_lease():
                    if not self._managed_due(now, source.source_digest):
                        return None
                self.managed_root.mkdir(parents=True, exist_ok=True)
                checkpoint_id = _checkpoint_id(
                    CheckpointTrigger.MANAGED, now, source.source_digest
                )
                target = self.managed_root / checkpoint_id
                result = self._create(
                    target,
                    trigger=CheckpointTrigger.MANAGED,
                    expires_at=None,
                    source=source,
                    checkpoint_id=checkpoint_id,
                    created_at=now,
                )
                if result is None:
                    return None
                with self._home_lease():
                    cleanup = self._prune_managed(now=now)
                for outcome in cleanup:
                    if outcome.status == 'failed':
                        import logging
                        logging.getLogger(__name__).warning('checkpoint cleanup pending: %s', outcome.reason)
                return result

    def plan_explicit_restore(
        self, config: Any, checkpoint: Path | str,
    ):
        """Build the immutable replacement plan shown before approval."""
        from .restore import plan_restore

        return plan_restore(
            config,
            checkpoint,
            home=self.home,
            master_key=self.master_key,
        )

    def restore_explicit(self, config: Any, plan):
        """Apply one previously proved restore plan through the offline boundary."""
        from .restore import restore_checkpoint

        return restore_checkpoint(
            config,
            plan,
            home=self.home,
        )

    def ensure_pre_mutation(
        self,
        *,
        expires_at: datetime | None = None,
    ) -> CheckpointResult | None:
        """Seal the current state before a high-risk canonical mutation.

        Expiring recovery material keeps its exact expiry and can never
        become an anchor. Permanent erasure never calls this: a completed
        forget deliberately leaves no recovery material at all.
        """
        from daecore.operations.context import checkpoint_preparation_scope

        with checkpoint_preparation_scope(), domain_authority_scope(
            internal_operation_type=_CREATE_OPERATION,
            authority=Authority.CANONICAL_STORE,
            effect=Effect.MUTATE,
        ):
            self.refresh_applicability()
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
                    expires_at=expires_at,
                    source=source,
                    checkpoint_id=checkpoint_id,
                    created_at=now,
                )
                cleanup = self._prune_managed(now=now)
                for outcome in cleanup:
                    if outcome.status == 'failed':
                        import logging
                        logging.getLogger(__name__).warning('checkpoint cleanup pending: %s', outcome.reason)
                return result


__all__ = ["CanonicalCheckpointEngine"]
