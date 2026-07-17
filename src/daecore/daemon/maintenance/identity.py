"""Stable installation identity captured under an offline maintenance fence."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from daecore.daemon.maintenance.manifest import InstallationIdentity
from daecore.time_utils import format_time, utc_now


class MaintenanceIdentityError(RuntimeError):
    """The installation could not be represented by one stable identity."""


@dataclass(frozen=True)
class StoreIdentitySnapshot:
    semantic_sha256: str
    schema_version: str
    record_count: int
    projection_outbox_count: int
    projection_outbox_max_seq: int


@dataclass(frozen=True)
class IndexIdentitySnapshot:
    generation: int
    pointer_sha256: str | None
    semantic_sha256: str | None
    schema_version: str | None
    config_hash: str | None
    chunk_count: int
    indexed_at_micro: str | None


def _runtime_fingerprint() -> str:
    from daecore.daemon.identity import runtime_fingerprint

    return runtime_fingerprint()


def _sha256_file(path: Path) -> str:
    try:
        payload = path.read_bytes()
    except OSError as exc:
        raise MaintenanceIdentityError(
            f"maintenance identity could not read {path.name}"
        ) from exc
    return hashlib.sha256(payload).hexdigest()


def _required_snapshot_field(snapshot: dict[str, object], name: str) -> object:
    if name not in snapshot:
        raise MaintenanceIdentityError(
            f"encrypted store identity omitted {name.replace('_', ' ')}"
        )
    return snapshot[name]


def _capture_store_identity(config: Any) -> StoreIdentitySnapshot:
    from daecore.memory.store import MemoryStore

    try:
        store = MemoryStore(config, create=False, recovery_ro=True)
    except Exception as exc:
        raise MaintenanceIdentityError(
            "maintenance identity could not open the canonical store read-only"
        ) from exc
    try:
        raw = store.read_identity_snapshot()
    except Exception as exc:
        raise MaintenanceIdentityError(
            "maintenance identity could not read the canonical store"
        ) from exc
    finally:
        store.close()
    try:
        return StoreIdentitySnapshot(
            semantic_sha256=str(_required_snapshot_field(raw, "semantic_sha256")),
            schema_version=str(_required_snapshot_field(raw, "schema_version")),
            record_count=int(_required_snapshot_field(raw, "record_count")),
            projection_outbox_count=int(
                _required_snapshot_field(raw, "projection_outbox_count")
            ),
            projection_outbox_max_seq=int(
                _required_snapshot_field(raw, "projection_outbox_max_seq")
            ),
        )
    except (TypeError, ValueError) as exc:
        raise MaintenanceIdentityError(
            "encrypted store identity contains invalid values"
        ) from exc


def _read_index_meta(conn: Any, key: str) -> str | None:
    row = conn.execute(
        "SELECT value FROM daecore_meta WHERE key = ?",
        (key,),
    ).fetchone()
    return None if row is None else str(row[0])


def _capture_index_identity(index_path: Path) -> IndexIdentitySnapshot:
    from daecore import storage
    from daecore.sqlite_identity import (
        require_database_integrity,
        semantic_database_digest,
    )
    from daecore.storage.index_generations import (
        capture_generation_snapshot,
        generation_token,
        pointer_path,
    )

    try:
        snapshot = capture_generation_snapshot(index_path)
    except Exception as exc:
        raise MaintenanceIdentityError(
            "maintenance identity could not capture the serving generation"
        ) from exc
    if snapshot.generation is None:
        if snapshot.path.exists():
            raise MaintenanceIdentityError(
                "maintenance identity requires an activated index generation"
            )
        return IndexIdentitySnapshot(-1, None, None, None, None, 0, None)

    pointer = pointer_path(index_path)
    pointer_sha256 = _sha256_file(pointer)
    try:
        conn = storage.open_db(snapshot.path)
        conn.execute("PRAGMA query_only=ON")
        conn.execute("BEGIN")
        try:
            require_database_integrity(conn)
            schema_version = _read_index_meta(conn, "schema_version")
            config_hash = _read_index_meta(conn, "config_hash")
            indexed_at_micro = _read_index_meta(conn, "indexed_at_micro")
            chunk_count = int(
                conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            )
            semantic_sha256 = semantic_database_digest(conn)
        finally:
            conn.rollback()
            conn.close()
    except Exception as exc:
        raise MaintenanceIdentityError(
            "maintenance identity could not read the serving index"
        ) from exc
    if generation_token(index_path) != snapshot.token:
        raise MaintenanceIdentityError(
            "serving index changed during maintenance identity capture"
        )
    if _sha256_file(pointer) != pointer_sha256:
        raise MaintenanceIdentityError(
            "serving index pointer changed during maintenance identity capture"
        )
    return IndexIdentitySnapshot(
        generation=snapshot.generation,
        pointer_sha256=pointer_sha256,
        semantic_sha256=semantic_sha256,
        schema_version=schema_version,
        config_hash=config_hash,
        chunk_count=chunk_count,
        indexed_at_micro=indexed_at_micro,
    )


def capture_installation_identity(config: Any) -> InstallationIdentity:
    """Capture path-free runtime, store, index, and configuration identity."""
    store = _capture_store_identity(config)
    index = _capture_index_identity(Path(config.index_path))
    config_path = getattr(config, "config_path", None)
    config_sha256 = (
        None if config_path is None else _sha256_file(Path(config_path))
    )
    config_signature = (
        getattr(config, "registry_signature", None) or config.index_signature()
    )
    return InstallationIdentity(
        runtime_fingerprint=_runtime_fingerprint(),
        store_semantic_sha256=store.semantic_sha256,
        store_schema_version=store.schema_version,
        store_record_count=store.record_count,
        projection_outbox_count=store.projection_outbox_count,
        projection_outbox_max_seq=store.projection_outbox_max_seq,
        index_generation=index.generation,
        index_pointer_sha256=index.pointer_sha256,
        index_semantic_sha256=index.semantic_sha256,
        index_schema_version=index.schema_version,
        index_config_hash=index.config_hash,
        index_chunk_count=index.chunk_count,
        source_indexed_at_micro=index.indexed_at_micro,
        config_sha256=config_sha256,
        config_index_signature=str(config_signature),
        captured_at=format_time(utc_now()),
    )


__all__ = [
    "IndexIdentitySnapshot",
    "MaintenanceIdentityError",
    "StoreIdentitySnapshot",
    "capture_installation_identity",
]
