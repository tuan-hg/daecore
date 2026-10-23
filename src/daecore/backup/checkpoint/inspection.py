"""Coherent identities and digests of live canonical checkpoint sources."""
from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from daecore import file_probe
from daecore.assurance.ledger import AssuranceLedger
from daecore.backup.checkpoint.contracts import MAX_ENVELOPE_BYTES, CheckpointError, digest_json
from daecore.file_read import read_bounded_regular
from daecore.security.key_material import derive_meta_key
from daecore.sqlite_identity import require_database_integrity, semantic_database_digest
from daecore.storage.database import open_encrypted_db, verify_page_integrity
from daecore.storage.encrypted_meta_schema import validate_encrypted_meta_schema

from .verify import (
    _GOVERNED_EXCLUDED_EVENT_TYPES,
    _META_GOVERNANCE_TABLES,
    _canonical_project_row_count,
)

_PROJECT_CHANGE_EXCLUSIONS = frozenset(
    {"daecore_meta", "projection_outbox", "runtime_state"}
)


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
    erasure_generation_floor: int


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
    predicate = f"WHERE event_type NOT IN ({placeholders})"
    ledger_count = conn.execute(
        f"SELECT COUNT(*) FROM assurance_ledger {predicate}", _GOVERNED_EXCLUDED_EVENT_TYPES,
    ).fetchone()[0]
    governed_count += ledger_count
    ledger_rows = conn.execute(
        "SELECT schema_version,event_id,event_type,timestamp,correlation_id,"
        "scope_ref,payload FROM assurance_ledger "
        f"{predicate} ORDER BY sequence",
        _GOVERNED_EXCLUDED_EVENT_TYPES,
    )
    digest = hashlib.sha256()
    base_digest = _rowset_digest(conn, tuple(queries))
    digest.update(base_digest.encode("ascii"))
    digest.update(ledger_count.to_bytes(8, "big"))
    for ordinal, row in enumerate(ledger_rows, 1):
        row_digest = hashlib.sha256()
        for value in (ordinal, *row):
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


def inspect_meta(path: Path, master_key: bytes) -> _MetaIdentity:
    conn = open_encrypted_db(path, derive_meta_key(master_key), mode="recovery-ro")
    lock = threading.RLock()
    try:
        conn.execute('BEGIN')
        validate_encrypted_meta_schema(conn)
        require_database_integrity(conn)
        if not verify_page_integrity(conn):
            raise CheckpointError("live meta-store cipher integrity failed")
        ledger = AssuranceLedger(lambda: conn, lock)
        # One pass proves the chain, the heartbeat journal and the projection
        # replay; the separate integrity check would only repeat the first two.
        head, projection_digest, _events = ledger.verify_projection_consistency_boundary()
        del _events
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


def inspect_project(path: Path, project_id: str, master_key: bytes) -> _ProjectIdentity:
    from daecore.memory.canonical.store_schema import (
        open_store_snapshot,
        read_encrypted_store_identity,
    )
    from daecore.security.key_material import derive_project_key

    with open_store_snapshot(path, derive_project_key(master_key, project_id)) as conn:
        identity = read_encrypted_store_identity(conn)
        canonical_count = _canonical_project_row_count(conn)
        change_digest = _project_change_identity(conn)
        row = conn.execute("SELECT value FROM daecore_meta WHERE key='erasure_generation_floor'").fetchone()
        floor = 0 if row is None else int(row[0])
        if floor < 0:
            raise CheckpointError('live erasure-generation floor is invalid')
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
        erasure_generation_floor=floor,
    )


def _read_small_file(path: Path, *, description: str) -> bytes:
    try:
        return read_bounded_regular(path, max_bytes=MAX_ENVELOPE_BYTES)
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
    if not file_probe.path_exists(root):
        return ()
    if not file_probe.path_is_dir(root) or file_probe.path_is_symlink(root):
        raise CheckpointError("canonical projects path is not a trusted directory")
    projects: list[tuple[str, Path]] = []
    try:
        candidates = sorted(root.iterdir(), key=lambda item: item.name)
    except OSError as exc:
        raise CheckpointError("canonical project inventory is unreadable") from exc
    for candidate in candidates:
        if not file_probe.path_is_dir(candidate) or file_probe.path_is_symlink(candidate):
            continue
        store_path = candidate / "store.enc"
        if not file_probe.path_exists(store_path):
            continue
        if not file_probe.path_is_file(store_path) or file_probe.path_is_symlink(store_path):
            raise CheckpointError(f"project store is not a trusted file: {candidate.name}")
        projects.append((candidate.name, store_path))
    return tuple(projects)


def _source_files(home: Path, master_key: bytes | None) -> _SourceFiles:
    if file_probe.path_exists(home) and (not file_probe.path_is_dir(home) or file_probe.path_is_symlink(home)):
        raise CheckpointError("Daecore home is not a trusted directory")
    meta_path = home / "meta.enc"
    if file_probe.path_exists(meta_path) and (not file_probe.path_is_file(meta_path) or file_probe.path_is_symlink(meta_path)):
        raise CheckpointError("canonical meta-store is not a trusted file")
    project_sources = _enumerate_project_stores(home) if file_probe.path_exists(home) else ()
    has_encrypted_state = file_probe.path_is_file(meta_path) or bool(project_sources)
    if has_encrypted_state and (master_key is None or len(master_key) != 32):
        raise CheckpointError("a 32-byte master key is required for canonical state")

    keystore = home / ".keystore"
    envelopes: tuple[_FileIdentity, ...] = ()
    identity = None
    if file_probe.path_exists(keystore):
        if not file_probe.path_is_dir(keystore) or file_probe.path_is_symlink(keystore):
            raise CheckpointError("keystore path is not a trusted directory")
        try:
            envelope_paths = sorted(file_probe.path_glob(keystore, "*.sealed"), key=lambda item: item.name)
        except OSError as exc:
            raise CheckpointError("key envelope inventory is unreadable") from exc
        for path in envelope_paths:
            if not file_probe.path_is_file(path) or file_probe.path_is_symlink(path):
                raise CheckpointError("key envelope is not a trusted file")
        envelopes = tuple(
            _inspect_file(path, description=f"key envelope {path.name}")
            for path in envelope_paths
        )
        identity_path = keystore / "home-id.json"
        if file_probe.path_exists(identity_path):
            if not file_probe.path_is_file(identity_path) or file_probe.path_is_symlink(identity_path):
                raise CheckpointError("home identity is not a trusted file")
            identity = _inspect_home_identity(identity_path)

    return _SourceFiles(
        meta_path if file_probe.path_is_file(meta_path) else None, project_sources, envelopes, identity,
    )


def inspect_source(home: Path, master_key: bytes | None) -> _SourceState:
    files = _source_files(home, master_key)
    meta = None
    projects: tuple[_ProjectIdentity, ...] = ()
    if files.meta is not None:
        assert master_key is not None
        meta = inspect_meta(files.meta, master_key)
    if files.projects:
        assert master_key is not None
        projects = tuple(
            inspect_project(path, project_id, master_key)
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


__all__ = ["inspect_meta", "inspect_project", "inspect_source"]
