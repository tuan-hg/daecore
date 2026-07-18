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


def _raw_index_family_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    for candidate in (
        path,
        path.with_name(path.name + "-wal"),
        path.with_name(path.name + "-shm"),
    ):
        digest.update(candidate.name.encode("utf-8"))
        digest.update(b"\0")
        try:
            payload = candidate.read_bytes()
        except FileNotFoundError:
            payload = b""
        except OSError as exc:
            raise MaintenanceIdentityError(
                "maintenance identity could not read the index family"
            ) from exc
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return digest.hexdigest()


def _raw_store_family_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    for candidate in (
        path,
        path.with_name(path.name + "-wal"),
        path.with_name(path.name + "-shm"),
    ):
        digest.update(candidate.name.encode("utf-8"))
        digest.update(b"\0")
        try:
            payload = candidate.read_bytes()
        except FileNotFoundError:
            payload = b""
        except OSError as exc:
            raise MaintenanceIdentityError(
                "maintenance identity could not read the encrypted store family"
            ) from exc
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return digest.hexdigest()


def _required_snapshot_field(snapshot: dict[str, object], name: str) -> object:
    if name not in snapshot:
        raise MaintenanceIdentityError(
            f"encrypted store identity omitted {name.replace('_', ' ')}"
        )
    return snapshot[name]


def _raw_jsonl_store_snapshot(
    records_path: Path,
    events_path: object,
    edges_path: object,
) -> StoreIdentitySnapshot:
    """Byte-stability fallback digest over the three JSONL surfaces.

    Shared by the live capture's semantic-read failure branch and the
    journal-target computation in maintenance continuation, so both sides
    of a reopen verification degrade with exactly the same formula.
    """
    digest = hashlib.sha256()
    record_count = 0
    for label, path in (
        ("records", records_path),
        ("events", events_path),
        ("edges", edges_path),
    ):
        digest.update(label.encode("ascii"))
        digest.update(b"\0")
        if isinstance(path, Path) and path.exists():
            payload = path.read_bytes()
        else:
            payload = b""
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
        if label == "records":
            record_count = sum(
                1 for line in payload.splitlines() if line.strip()
            )
    return StoreIdentitySnapshot(
        semantic_sha256=digest.hexdigest(),
        schema_version="unreadable",
        record_count=record_count,
        projection_outbox_count=0,
        projection_outbox_max_seq=0,
    )


def jsonl_store_identity_snapshot(memory_dir: Path) -> StoreIdentitySnapshot:
    """Store identity for a bare JSONL directory, semantic-first.

    Mirrors `_capture_store_identity`'s degradation contract exactly: a
    parseable store yields the semantic snapshot; an unreadable one yields
    the raw byte digest. Maintenance continuation uses this to compute the
    identity a pending backend journal's target state will present at
    reopen verification.
    """
    from types import SimpleNamespace

    from daecore.memory.jsonl_backend import JsonlBackend

    backend = JsonlBackend(SimpleNamespace(memory_root=memory_dir))
    try:
        raw = backend.read_identity_snapshot()
        return StoreIdentitySnapshot(
            semantic_sha256=str(raw["semantic_sha256"]),
            schema_version=str(raw["schema_version"]),
            record_count=int(raw["record_count"]),
            projection_outbox_count=int(raw["projection_outbox_count"]),
            projection_outbox_max_seq=int(raw["projection_outbox_max_seq"]),
        )
    except Exception:
        return _raw_jsonl_store_snapshot(
            backend.records_path,
            backend.events_path,
            backend.edges_path,
        )


def _capture_store_identity(config: Any) -> StoreIdentitySnapshot:
    from daecore.memory.store import (
        EcsRequiredButUnavailableError,
        MemoryStore,
        StoreNotProvisionedError,
    )

    def absent() -> StoreIdentitySnapshot:
        return StoreIdentitySnapshot(
            semantic_sha256=hashlib.sha256(b"daecore:absent-store:v1").hexdigest(),
            schema_version="absent",
            record_count=0,
            projection_outbox_count=0,
            projection_outbox_max_seq=0,
        )

    if (
        getattr(config, "memory_root", None) is None
        and getattr(config, "repo_root", None) is None
    ):
        return absent()

    try:
        store = MemoryStore(config, create=False, recovery_ro=True)
    except StoreNotProvisionedError:
        return absent()
    except EcsRequiredButUnavailableError as exc:
        from daecore.memory.store import GLOBAL_MEMORY_STORE_ID
        from daecore.security.keys import encrypted_artifacts_present

        # `or "."`: memory_root can be present-but-None (repo_root-only
        # configs pass the guard above) and must degrade like an absent
        # attribute instead of raising from inside this handler.
        home = Path(getattr(config, "memory_root", None) or ".").parent
        if not encrypted_artifacts_present(home):
            return absent()
        store_path = home / "projects" / GLOBAL_MEMORY_STORE_ID / "store.enc"
        if store_path.is_file():
            from daecore.daemon.maintenance.events import emit_maintenance_event

            # Byte-stability attestation, not a health claim: the identity
            # degrades to raw file hashing so maintenance of a store whose
            # key plane is unavailable stays possible. Surface the
            # degradation — verification still proves only that bytes did
            # not change. `locked` (access-shaped: the artifact may be
            # healthy, this runtime just cannot decrypt it) is deliberately
            # distinct from `unreadable` (corruption-shaped: a readable
            # surface failed its semantic read) — reopen verification
            # refuses only the latter.
            emit_maintenance_event(
                "maintenance.identity.unreadable",
                level="warning",
                reason="encrypted store key plane unavailable; identity is a raw byte hash",
            )
            return StoreIdentitySnapshot(
                semantic_sha256=_raw_store_family_sha256(store_path),
                schema_version="locked",
                record_count=0,
                projection_outbox_count=0,
                projection_outbox_max_seq=0,
            )
        raise MaintenanceIdentityError(
            "maintenance identity could not locate the encrypted store"
        ) from exc
    except Exception as exc:
        raise MaintenanceIdentityError(
            "maintenance identity could not open the canonical store read-only"
        ) from exc
    try:
        raw = store.read_identity_snapshot()
    except Exception as exc:
        backend = store.backend
        records_path = getattr(backend, "records_path", None)
        store_path = getattr(backend, "store_path", None)
        from daecore.daemon.maintenance.events import emit_maintenance_event

        if isinstance(records_path, Path):
            # Same degradation contract as the key-plane fallback above.
            emit_maintenance_event(
                "maintenance.identity.unreadable",
                level="warning",
                reason=f"semantic store read failed ({type(exc).__name__}); identity is a raw byte hash",
            )
            return _raw_jsonl_store_snapshot(
                records_path,
                getattr(backend, "events_path", None),
                getattr(backend, "edges_path", None),
            )
        if isinstance(store_path, Path) and store_path.is_file():
            # A corrupt encrypted store must still admit the fence: refusing
            # here would strand `store restore` — the verb that repairs
            # exactly this state. Corruption-shaped (`unreadable`, not
            # `locked`): the key plane worked and the semantic read failed,
            # so reopen verification refuses to present this state as
            # verified unless entry was already degraded.
            emit_maintenance_event(
                "maintenance.identity.unreadable",
                level="warning",
                reason=f"encrypted store semantic read failed ({type(exc).__name__}); identity is a raw byte hash",
            )
            return StoreIdentitySnapshot(
                semantic_sha256=_raw_store_family_sha256(store_path),
                schema_version="unreadable",
                record_count=0,
                projection_outbox_count=0,
                projection_outbox_max_seq=0,
            )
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
    try:
        row = conn.execute(
            "SELECT value FROM daecore_meta WHERE key = ?",
            (key,),
        ).fetchone()
    except Exception as exc:
        if "no such table" in str(exc).lower():
            return None
        raise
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
    if snapshot.generation is None and not snapshot.path.exists():
        return IndexIdentitySnapshot(-1, None, None, None, None, 0, None)
    legacy = snapshot.generation is None
    pointer = pointer_path(index_path)
    pointer_sha256 = None if legacy else _sha256_file(pointer)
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
        if generation_token(index_path) == snapshot.token:
            from daecore.security.sqlcipher_keystore import (
                KeystoreUnavailableError,
            )

            # Same locked-vs-unreadable distinction as the store capture: a
            # missing key plane attests bytes on a possibly healthy index,
            # while any other read failure is corruption-shaped evidence.
            return IndexIdentitySnapshot(
                generation=0 if legacy else int(snapshot.generation),
                pointer_sha256=pointer_sha256,
                semantic_sha256=_raw_index_family_sha256(snapshot.path),
                schema_version=(
                    "locked"
                    if isinstance(exc, KeystoreUnavailableError)
                    else "unreadable"
                ),
                config_hash=None,
                chunk_count=0,
                indexed_at_micro=None,
            )
        raise MaintenanceIdentityError(
            "maintenance identity could not read the serving index"
        ) from exc
    if generation_token(index_path) != snapshot.token:
        raise MaintenanceIdentityError(
            "serving index changed during maintenance identity capture"
        )
    if not legacy and _sha256_file(pointer) != pointer_sha256:
        raise MaintenanceIdentityError(
            "serving index pointer changed during maintenance identity capture"
        )
    return IndexIdentitySnapshot(
        generation=0 if legacy else snapshot.generation,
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
    index_path = getattr(config, "index_path", None)
    index = (
        _capture_index_identity(Path(index_path))
        if index_path is not None
        else IndexIdentitySnapshot(-1, None, None, None, None, 0, None)
    )
    config_path = getattr(config, "config_path", None)
    config_sha256 = (
        None if config_path is None else _sha256_file(Path(config_path))
    )
    config_signature = getattr(config, "registry_signature", None)
    if not config_signature:
        signature = getattr(config, "index_signature", None)
        if callable(signature):
            config_signature = signature()
        else:
            fallback = "\n".join(
                str(getattr(config, name, ""))
                for name in ("repo_root", "memory_root", "index_path")
            )
            config_signature = hashlib.sha256(fallback.encode("utf-8")).hexdigest()[:16]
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
    "jsonl_store_identity_snapshot",
]
