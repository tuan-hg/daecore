"""Stable installation identity captured under an offline maintenance fence."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from daecore import exception_text, file_probe
from daecore.daemon.maintenance.records import InstallationIdentity
from daecore.file_hash import sha256_file
from daecore.time_utils import format_time, utc_now

if TYPE_CHECKING:
    from collections.abc import Mapping

    from daecore.memory.canonical.store_schema import StoreRead


class MaintenanceIdentityError(RuntimeError):
    """The installation could not be represented by one stable identity."""


class UnreadableIndexError(MaintenanceIdentityError):
    """The record that selects the search index cannot be read.

    ``repair`` stays out of the text, because a pending maintenance recovery refuses the commands it names.
    """

    def __init__(self, repair: str) -> None:
        super().__init__("the record that selects the search index cannot be read")
        self.repair = repair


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


def _required_snapshot_field(snapshot: Mapping[str, object], name: str) -> object:
    if name not in snapshot:
        raise MaintenanceIdentityError(
            f"encrypted store identity omitted {name.replace('_', ' ')}"
        )
    return snapshot[name]


def _absent_store() -> StoreIdentitySnapshot:
    return StoreIdentitySnapshot(
        semantic_sha256=hashlib.sha256(b"daecore:absent-store:v1").hexdigest(),
        schema_version="absent",
        record_count=0,
        projection_outbox_count=0,
        projection_outbox_max_seq=0,
    )


def _raw_store_identity(store_path: Path, *, schema_version: str, reason: str) -> StoreIdentitySnapshot:
    """Attest an unread store's bytes, which keeps its maintenance possible, and record the degradation.

    `locked` means this runtime cannot decrypt a store that may be healthy. `unreadable` means the key worked and
    the read failed, so the store is likely corrupt. Reopen verification refuses only `unreadable`, unless the store
    was already degraded at entry.
    """
    from daecore.daemon.maintenance.events import emit_maintenance_event

    emit_maintenance_event("maintenance.identity.unreadable", level="warn", reason=f"{reason}; identity is a raw byte hash")
    return StoreIdentitySnapshot(
        semantic_sha256=raw_family_sha256(store_path, 'encrypted store'),
        schema_version=schema_version,
        record_count=0,
        projection_outbox_count=0,
        projection_outbox_max_seq=0,
    )


def _locked_store(config: Any, cause: Exception) -> StoreIdentitySnapshot:
    from daecore.memory.store import GLOBAL_MEMORY_STORE_ID
    from daecore.security.key_material import encrypted_artifacts_present

    home = Path(config.memory_root).parent
    if not encrypted_artifacts_present(home):
        return _absent_store()
    store_path = home / "projects" / GLOBAL_MEMORY_STORE_ID / "store.enc"
    if file_probe.path_is_file(store_path):
        return _raw_store_identity(
            store_path, schema_version="locked", reason="encrypted store key plane unavailable")
    raise MaintenanceIdentityError(
        "maintenance identity could not locate the encrypted store"
    ) from cause


def _unreadable_store(store: Any, cause: Exception) -> StoreIdentitySnapshot:
    store_path = getattr(store.database, "store_path", None)
    if isinstance(store_path, Path) and file_probe.path_is_file(store_path):
        # Refusing a corrupt store here would strand `memory restore`, the command that repairs it.
        return _raw_store_identity(
            store_path, schema_version="unreadable",
            reason=f"encrypted store semantic read failed ({exception_text.type_name(cause)})")
    raise MaintenanceIdentityError(
        "maintenance identity could not read the canonical store"
    ) from cause


def _store_snapshot(config: Any, raw: Mapping[str, object]) -> StoreIdentitySnapshot:
    from daecore.memory.canonical.location import resolve_memory_store_location
    from daecore.memory.canonical.store_schema import StoreRead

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


def _capture_store_identity(config: Any, read: _FileRead) -> StoreIdentitySnapshot:
    from daecore.memory.store import (
        EcsRequiredButUnavailableError,
        MemoryStore,
        StoreNotProvisionedError,
    )

    try:
        store = MemoryStore(config, create=False, recovery_ro=True)
    except StoreNotProvisionedError:
        return _absent_store()
    except EcsRequiredButUnavailableError as exc:
        return _locked_store(config, exc)
    except Exception as exc:
        raise MaintenanceIdentityError(
            "maintenance identity could not open the canonical store read-only"
        ) from exc
    try:
        raw = store.read_identity_snapshot(known=lambda: read.known(store.database.store_path))
    except Exception as exc:  # noqa: BLE001 - any failed read is attested by its bytes
        return _unreadable_store(store, exc)
    finally:
        store.close()
    snapshot = _store_snapshot(config, raw)
    read.complete(raw)
    return snapshot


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
    from daecore.storage.index.exact_copy import is_plain_file, journal_may_hold_pages

    try:
        if journal_may_hold_pages(path):
            return None
        info = path.lstat()
        if is_plain_file(info) and info.st_size and info.st_ino:
            return regular_file_stamp(info)
    except OSError:
        pass  # Only the extra evidence is unavailable. The ordinary SQL read still decides.
    return None


@dataclass(frozen=True)
class _FileBytes:
    """A database file that holds all its latest pages: where it is, its stamp and its exact bytes."""

    path: Path
    stamp: tuple[int, int, int, int]
    sha256: str
    pointer_sha256: str | None  # The index's generation pointer; a store has none.


class HeldReads:
    """Full reads of the stored data that one operation may use again while it holds its fence.

    An answer is used again only for the same file with exactly the same bytes, so it is what
    reading every row again would give. It is never saved or passed to a recovery, which reads
    everything itself.
    """

    def __init__(self) -> None:
        self._kept: dict[_FileBytes, Any] = {}

    def answer(self, evidence: _FileBytes | None) -> Any:
        return None if evidence is None else self._kept.get(evidence)

    def keep(self, evidence: _FileBytes, answer: Any) -> None:
        self._kept[evidence] = answer


class _FileRead:
    """One capture of one database file, tied to the bytes it read when ``held`` is given."""

    def __init__(self, held: HeldReads | None, streams: ExitStack) -> None:
        self._held = held
        self._streams = streams
        self._evidence: _FileBytes | None = None
        self._reused = False
        self._answer: Any = None

    def known(self, path: Path, *, pointer_sha256: str | None = None) -> Any:
        """The answer already read from exactly these bytes, if any; ask it inside the pinned SQL read."""
        if self._held is None:
            return None
        self._evidence = _file_bytes(path, pointer_sha256, self._streams)
        known = self._held.answer(self._evidence)
        self._reused = known is not None
        return known

    def complete(self, answer: Any) -> None:
        """Note a healthy answer; a raw byte hash of an unreadable file is never kept."""
        self._answer = answer

    def settle(self) -> bool:
        """Once the file is closed: keep the answer if the file stayed put. False when a reused one no longer holds."""
        if self._evidence is None or self._answer is None:
            return True
        if _standalone_stamp(self._evidence.path) == self._evidence.stamp:
            self._held.keep(self._evidence, self._answer)
            return True
        return not self._reused


def _settled(capture, held: HeldReads | None):
    """Run ``capture`` with one file read; read again in full if a reused answer became uncertain."""
    with ExitStack() as streams:
        read = _FileRead(held, streams)
        snapshot = capture(read)
    if read.settle():
        return snapshot
    with ExitStack() as streams:
        return capture(_FileRead(None, streams))


def _file_bytes(path: Path, pointer_sha256: str | None, streams: ExitStack) -> _FileBytes | None:
    """Hash inside the pinned SQL read. ``streams`` closes the file only after SQLite
    is done, since closing a second descriptor can release its locks on Unix.
    :meth:`_FileRead.settle` then proves the file did not move while it was hashed and read.
    """
    from daecore.file_read import regular_file_stamp

    stamp = _standalone_stamp(path)
    if stamp is None:
        return None
    try:
        stream = streams.enter_context(path.open('rb'))
        if regular_file_stamp(os.fstat(stream.fileno())) == stamp:
            return _FileBytes(path, stamp, hashlib.file_digest(stream, 'sha256').hexdigest(), pointer_sha256)
    except OSError:
        pass  # Without a hash the ordinary full read still decides.
    return None


def _raw_index_identity(snapshot: Any, pointer_sha256: str, cause: Exception) -> IndexIdentitySnapshot:
    """Attest an unread index's bytes, `locked` or `unreadable` as for the store."""
    from daecore.security.key_material import KeyMaterialUnavailableError

    return IndexIdentitySnapshot(
        generation=int(snapshot.generation),
        pointer_sha256=pointer_sha256,
        semantic_sha256=raw_family_sha256(snapshot.path, 'index'),
        schema_version="locked" if isinstance(cause, KeyMaterialUnavailableError) else "unreadable",
        config_hash=None,
        chunk_count=0,
        indexed_at_micro=None,
    )


def _capture_index_identity(index_path: Path, read: _FileRead) -> IndexIdentitySnapshot:
    from daecore.sqlite_identity import read_snapshot
    from daecore.storage.index import connections
    from daecore.storage.index.pointer import (
        GenerationActivationError,
        GenerationSchemaError,
        capture_generation_snapshot,
        generation_token,
        pointer_path,
    )

    try:
        snapshot = capture_generation_snapshot(index_path)
    except GenerationActivationError as exc:
        raise UnreadableIndexError("run `daecore refresh --all`, then try again") from exc
    except GenerationSchemaError as exc:
        # A refresh refuses a record that another version may have written.
        raise UnreadableIndexError("run `daecore doctor`, which names the repair") from exc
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
    try:
        with (
            closing(connections.open_db_readonly(snapshot.path, allow_wal=True)) as conn,
            read_snapshot(conn),
        ):
            schema_version = _read_index_meta(conn, "schema_version")
            identity = read.known(snapshot.path, pointer_sha256=pointer_sha256)
            if identity is None:
                with _checking_integrity(snapshot.path):
                    identity = _read_index_rows(conn, snapshot.generation, pointer_sha256, schema_version)
    except Exception as exc:
        if generation_token(index_path) == snapshot.token:
            return _raw_index_identity(snapshot, pointer_sha256, exc)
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
    read.complete(identity)
    return identity


@contextmanager
def _checking_integrity(path: Path) -> Iterator[None]:
    """Check the file's structure on a connection of its own while the caller reads its rows.

    Each of the two reads the whole file and takes about as long. Maintenance keeps writers out, so both see the
    same state.
    """
    from daecore.sqlite_identity import require_database_integrity
    from daecore.storage.index.connections import open_db_readonly

    with (closing(open_db_readonly(path, allow_wal=True, metadata_only=True)) as conn,
          ThreadPoolExecutor(1, thread_name_prefix='daecore-index-check') as worker):
        checked = worker.submit(require_database_integrity, conn)
        try:
            yield
        except BaseException:
            conn.interrupt()
            raise
        checked.result()


def _read_index_rows(conn: Any, generation: int, pointer_sha256: str, schema_version: str | None) -> IndexIdentitySnapshot:
    from daecore.sqlite_identity import semantic_database_digest

    return IndexIdentitySnapshot(
        generation=generation,
        pointer_sha256=pointer_sha256,
        # Payload hashes belong to the semantic snapshot. Root leases,
        # descriptor locations and reclaimable work do not: a restored
        # snapshot earns independent protection for the same exact bytes.
        semantic_sha256=semantic_database_digest(conn, exclude_tables=('shared_payloads', 'payload_withdrawals')),
        schema_version=schema_version,
        config_hash=_read_index_meta(conn, "config_hash"),
        chunk_count=int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]),
        indexed_at_micro=_read_index_meta(conn, "indexed_at_micro"),
    )


def empty_index_log(config: Any) -> None:
    """Move what the index's write log holds into its file, so that a later check can recognize the same bytes.

    A log in use or an index that cannot be opened stays as it is, and every check then reads all rows.
    """
    from daecore.storage.index.index_copy import fold_in_log
    from daecore.storage.index.pointer import resolve_index_path

    index_path = getattr(config, 'index_path', None)
    if index_path is not None:
        try:
            fold_in_log(resolve_index_path(index_path))
        except Exception:  # noqa: BLE001 - the capture that follows reports what is wrong with the index
            return


def capture_held_identity(config: Any, *, held: HeldReads | None = None) -> tuple[InstallationIdentity, StoreRead | None]:
    """Capture the identity, with the store read behind it for a caller holding the store.

    With ``held``, a file whose bytes an earlier read already answered for is hashed instead of read by row.

    There is no read when the identity rests on none: an absent store, or the
    raw byte hash of one that could not be read.
    """
    store = _settled(lambda read: _capture_store_identity(config, read), held)
    index_path = getattr(config, "index_path", None)
    index = (
        _settled(lambda read: _capture_index_identity(Path(index_path), read), held)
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


def capture_installation_identity(config: Any, *, held: HeldReads | None = None) -> InstallationIdentity:
    """Capture path-free runtime, store, index, and configuration identity."""
    return capture_held_identity(config, held=held)[0]


def frozen_read_sources(config: Any) -> dict[str, object]:
    """Bind a retained daemon to the sources the fenced coordinator captured.

    This is an authenticated, ephemeral handshake value, not a saved identity.
    Exclusive admission and daemon quiescence keep these sources unchanged
    between the manifest's semantic capture and reader pinning. No database
    scan is repeated. Paths matter: a daemon can retain an older Config even
    though both Config objects name the same, subsequently edited TOML file.
    """
    from daecore.memory.canonical.location import resolve_memory_store_location
    from daecore.storage.index.pointer import capture_generation_snapshot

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
    "HeldReads",
    "IndexIdentitySnapshot",
    "MaintenanceIdentityError",
    "StoreIdentitySnapshot",
    "capture_held_identity",
    "capture_installation_identity",
    "frozen_read_sources",
    "raw_family_sha256",
]
