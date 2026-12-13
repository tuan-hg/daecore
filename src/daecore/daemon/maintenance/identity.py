"""Stable installation identity captured under an offline maintenance fence."""

from __future__ import annotations

import hashlib
import os
import stat
from contextlib import ExitStack, closing
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from daecore import exception_text, file_probe
from daecore.daemon.maintenance.records import InstallationIdentity
from daecore.file_hash import sha256_file
from daecore.time_utils import format_time, utc_now

if TYPE_CHECKING:
    from daecore.memory.canonical.store_schema import StoreRead


class MaintenanceIdentityError(RuntimeError):
    """The installation could not be represented by one stable identity."""


@dataclass(frozen=True)
class StoreIdentitySnapshot:
    semantic_sha256: str
    schema_version: str
    record_count: int
    projection_outbox_count: int
    projection_outbox_max_seq: int
    read: StoreRead | None = None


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
        return sha256_file(path)
    except OSError as exc:
        raise MaintenanceIdentityError(
            f"maintenance identity could not read {path.name}"
        ) from exc


def raw_family_sha256(path: Path, resource: str) -> str:
    """Stream the persisted filename/NUL/uint64-length/bytes framing unchanged."""
    digest = hashlib.sha256()
    for candidate in (
        path,
        path.with_name(path.name + "-wal"),
        path.with_name(path.name + "-shm"),
    ):
        digest.update(candidate.name.encode("utf-8"))
        digest.update(b"\0")
        try:
            with candidate.open('rb') as stream:
                length = os.fstat(stream.fileno()).st_size
                member = digest.copy()
                member.update(length.to_bytes(8, 'big'))
                consumed = 0
                while block := stream.read(1024 * 1024):
                    member.update(block)
                    consumed += len(block)
                if consumed != length:
                    raise MaintenanceIdentityError(
                        f'maintenance identity {resource} family changed during capture'
                    )
        except FileNotFoundError:
            digest.update((0).to_bytes(8, 'big'))
        except OSError as exc:
            raise MaintenanceIdentityError(
                f'maintenance identity could not read the {resource} family'
            ) from exc
        else:
            digest = member
    return digest.hexdigest()


def _required_snapshot_field(snapshot: dict[str, object], name: str) -> object:
    if name not in snapshot:
        raise MaintenanceIdentityError(
            f"encrypted store identity omitted {name.replace('_', ' ')}"
        )
    return snapshot[name]


def _capture_store_identity(config: Any) -> StoreIdentitySnapshot:
    from daecore.memory.canonical.location import resolve_memory_store_location
    from daecore.memory.canonical.store_schema import StoreRead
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

    try:
        store = MemoryStore(config, create=False, recovery_ro=True)
    except StoreNotProvisionedError:
        return absent()
    except EcsRequiredButUnavailableError as exc:
        from daecore.memory.store import GLOBAL_MEMORY_STORE_ID
        from daecore.security.key_material import encrypted_artifacts_present

        home = Path(config.memory_root).parent
        if not encrypted_artifacts_present(home):
            return absent()
        store_path = home / "projects" / GLOBAL_MEMORY_STORE_ID / "store.enc"
        if file_probe.path_is_file(store_path):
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
                level="warn",
                reason="encrypted store key plane unavailable; identity is a raw byte hash",
            )
            return StoreIdentitySnapshot(
                semantic_sha256=raw_family_sha256(store_path, 'encrypted store'),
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
        database = store.database
        store_path = getattr(database, "store_path", None)
        from daecore.daemon.maintenance.events import emit_maintenance_event

        if isinstance(store_path, Path) and file_probe.path_is_file(store_path):
            # A corrupt encrypted store must still admit the fence: refusing
            # here would strand `memory restore` — the verb that repairs
            # exactly this state. Corruption-shaped (`unreadable`, not
            # `locked`): the key plane worked and the semantic read failed,
            # so reopen verification refuses to present this state as
            # verified unless entry was already degraded.
            emit_maintenance_event(
                "maintenance.identity.unreadable",
                level="warn",
                reason=f"encrypted store semantic read failed ({exception_text.type_name(exc)}); identity is a raw byte hash",
            )
            return StoreIdentitySnapshot(
                semantic_sha256=raw_family_sha256(store_path, 'encrypted store'),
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
            read=StoreRead(resolve_memory_store_location(config).store_dir / "store.enc", raw),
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


def _standalone_stamp(path: Path) -> tuple[int, int, int, int] | None:
    """Reject uncertain files and any database whose latest pages may be in a journal."""
    from daecore.file_read import regular_file_stamp

    try:
        for suffix in ('-wal', '-journal'):
            info = file_probe.path_stat(Path(str(path) + suffix), follow_symlinks=False)
            if info is not None and (not stat.S_ISREG(info.st_mode) or info.st_size
                                     or getattr(info, 'st_file_attributes', 0) & 0x400):
                return None
        info = path.lstat()
        if (stat.S_ISREG(info.st_mode) and info.st_size and info.st_ino
                and not getattr(info, 'st_file_attributes', 0) & 0x400):
            return regular_file_stamp(info)
    except OSError:
        pass  # Only the extra evidence is unavailable. The ordinary SQL read still decides.
    return None


@dataclass(frozen=True)
class _IndexBytes:
    path: Path
    pointer_sha256: str
    stamp: tuple[int, int, int, int]
    database_sha256: str


def _index_bytes(path, pointer_sha256, stamp, streams: ExitStack) -> _IndexBytes | None:
    """Hash inside the pinned SQL read. Close the stream only after SQLite
    is done, since closing a second descriptor can release its locks on Unix.
    """
    from daecore.file_read import regular_file_stamp

    if stamp is None or _standalone_stamp(path) != stamp:
        return None
    try:
        stream = streams.enter_context(path.open('rb'))
        if regular_file_stamp(os.fstat(stream.fileno())) != stamp:
            return None
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if regular_file_stamp(os.fstat(stream.fileno())) == stamp and _standalone_stamp(path) == stamp:
            return _IndexBytes(path, pointer_sha256, stamp, digest)
    except OSError:
        pass  # A failed optional hash falls back to the ordinary row digest.
    return None


class IndexProof:
    """One fenced search can use its first index digest for its second read."""

    def __init__(self) -> None:
        self._first: tuple[_IndexBytes, str] | None = None

    def previous(self, evidence: _IndexBytes | None) -> str | None:
        if evidence is not None and self._first is not None and self._first[0] == evidence:
            return self._first[1]
        return None

    def remember(self, evidence: _IndexBytes, digest: str) -> None:
        if self._first is None:
            self._first = evidence, digest


def _capture_index_identity(index_path: Path, *, proof: IndexProof | None = None) -> IndexIdentitySnapshot:
    from daecore.sqlite_identity import (
        read_snapshot,
        require_database_integrity,
        semantic_database_digest,
    )
    from daecore.storage.index import connections
    from daecore.storage.index.generations import capture_generation_snapshot, generation_token
    from daecore.storage.index.pointer import pointer_path

    try:
        snapshot = capture_generation_snapshot(index_path)
    except Exception as exc:
        raise MaintenanceIdentityError(
            "maintenance identity could not capture the serving generation"
        ) from exc
    if snapshot.generation is None:
        if file_probe.path_exists(snapshot.path):
            # Every build publishes a generation, so a bare base file is
            # an index this version never wrote.
            raise MaintenanceIdentityError(
                "the serving index has no generation pointer"
            )
        return IndexIdentitySnapshot(-1, None, None, None, None, 0, None)
    pointer = pointer_path(index_path)
    pointer_sha256 = _sha256_file(pointer)
    stamp = _standalone_stamp(snapshot.path) if proof else None
    try:
        with (
            ExitStack() as streams,
            closing(connections.open_db_readonly(snapshot.path, allow_wal=True)) as conn,
            read_snapshot(conn),
        ):
            require_database_integrity(conn)
            schema_version = _read_index_meta(conn, "schema_version")
            config_hash = _read_index_meta(conn, "config_hash")
            indexed_at_micro = _read_index_meta(conn, "indexed_at_micro")
            chunk_count = int(
                conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            )
            # Payload hashes belong to the semantic snapshot. Root leases,
            # descriptor locations and reclaimable work do not: a restored
            # snapshot earns independent protection for the same exact bytes.
            evidence = _index_bytes(snapshot.path, pointer_sha256, stamp, streams) if proof else None
            previous = proof.previous(evidence) if proof else None
            semantic_sha256 = previous or semantic_database_digest(
                conn, exclude_tables=('shared_payloads', 'payload_withdrawals'),
            )
    except Exception as exc:
        if generation_token(index_path) == snapshot.token:
            from daecore.security.key_material import (
                KeyMaterialUnavailableError,
            )

            # Same locked-vs-unreadable distinction as the store capture: a
            # missing key plane attests bytes on a possibly healthy index,
            # while any other read failure is corruption-shaped evidence.
            return IndexIdentitySnapshot(
                generation=int(snapshot.generation),
                pointer_sha256=pointer_sha256,
                semantic_sha256=raw_family_sha256(snapshot.path, 'index'),
                schema_version=(
                    "locked"
                    if isinstance(exc, KeyMaterialUnavailableError)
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
    if _sha256_file(pointer) != pointer_sha256:
        raise MaintenanceIdentityError(
            "serving index pointer changed during maintenance identity capture"
        )
    if proof and evidence is not None:
        if _standalone_stamp(snapshot.path) == evidence.stamp:
            proof.remember(evidence, semantic_sha256)
        elif previous is not None:
            # The evidence became uncertain during close. Retry once without reuse.
            return _capture_index_identity(index_path)
    return IndexIdentitySnapshot(
        generation=snapshot.generation,
        pointer_sha256=pointer_sha256,
        semantic_sha256=semantic_sha256,
        schema_version=schema_version,
        config_hash=config_hash,
        chunk_count=chunk_count,
        indexed_at_micro=indexed_at_micro,
    )


def capture_held_identity(config: Any, *, proof: IndexProof | None = None) -> tuple[InstallationIdentity, StoreRead | None]:
    """Capture the identity, with the store read behind it for a caller holding the store.

    There is no read when the identity rests on none: an absent store, or the
    raw byte hash of one that could not be read.
    """
    store = _capture_store_identity(config)
    index_path = getattr(config, "index_path", None)
    index = (
        _capture_index_identity(Path(index_path), proof=proof)
        if index_path is not None
        else IndexIdentitySnapshot(-1, None, None, None, None, 0, None)
    )
    config_path = getattr(config, "config_path", None)
    config_sha256 = None if config_path is None else _sha256_file(Path(config_path))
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
    identity = InstallationIdentity(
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
    return identity, store.read


def capture_installation_identity(config: Any) -> InstallationIdentity:
    """Capture path-free runtime, store, index, and configuration identity."""
    return capture_held_identity(config)[0]


def frozen_read_sources(config: Any) -> dict[str, object]:
    """Bind a retained daemon to the sources the fenced coordinator captured.

    This is an authenticated, ephemeral handshake value, not a saved identity.
    Exclusive admission and daemon quiescence keep these sources unchanged
    between the manifest's semantic capture and reader pinning. No database
    scan is repeated. Paths matter: a daemon can retain an older Config even
    though both Config objects name the same, subsequently edited TOML file.
    """
    from daecore.memory.canonical.location import resolve_memory_store_location
    from daecore.storage.index.generations import capture_generation_snapshot

    base = Path(config.index_path).resolve()
    snapshot = capture_generation_snapshot(base)
    present = file_probe.path_exists(snapshot.path)
    store = resolve_memory_store_location(config).store_dir / 'store.enc'
    return {
        'index_base': str(base),
        'index_file': str(snapshot.path.resolve()) if present else None,
        'index_generation': (snapshot.generation or 0) if present else -1,
        'store_file': str(store.resolve()) if file_probe.path_exists(store) else None,
        'config_signature': str(config.registry_signature or config.index_signature()),
    }


__all__ = [
    "IndexIdentitySnapshot",
    "IndexProof",
    "MaintenanceIdentityError",
    "StoreIdentitySnapshot",
    "capture_held_identity",
    "capture_installation_identity",
    "frozen_read_sources",
    "raw_family_sha256",
]
