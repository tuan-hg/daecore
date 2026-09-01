"""Source-side snapshot capture into bounded encrypted staging.

The source store is opened read-only and read inside one transaction. Members
are serialized into an encrypted staging database under the source's own
transfer key, validated with the shared member validator, packed into chunks,
and described by one deterministic manifest. Nothing plaintext touches disk
and the source store is never mutated.
"""
from __future__ import annotations

import hashlib
import shutil
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from daecore.transfer.contracts import (
    DISK_SAFETY_MARGIN_BYTES,
    MAX_CHUNKS,
    MAX_TOTAL_BYTES,
    ChunkEntry,
    ReceiveRequest,
    TransferManifest,
    TransferRefusal,
    sha256_hex,
)
from daecore.transfer.members import (
    MEMBER_EDGE,
    MEMBER_EVENT,
    MEMBER_RECORD,
    MEMBER_SOURCE_FAMILY,
    REPAIR_DOCTOR,
    REPAIR_SYNC_STATUS,
    ChunkPacker,
    MemberValidator,
    decode_member,
    encode_member,
    rekey_imported_record,
    rewrite_transferred_references,
    strip_host_fields,
)

_STAGING_DDL = (
    'CREATE TABLE IF NOT EXISTS members (seq INTEGER PRIMARY KEY, line BLOB NOT NULL)',
    'CREATE TABLE IF NOT EXISTS chunks ('
    'idx INTEGER PRIMARY KEY, sha256 TEXT NOT NULL, bytes INTEGER NOT NULL, '
    'payload BLOB NOT NULL)',
)

_TRANSFERABLE_FAMILY_LIFECYCLES = frozenset({'current', 'pending', 'transferred'})
TRANSFERRED_FAMILY_IDENTITY_DOMAIN = 'daecore.transfer.source-family.v1'


class SenderStaging:
    """Encrypted, bounded staging for serialized members and packed chunks."""

    def __init__(self, path: Path, key: bytes) -> None:
        from daecore.storage.encrypted import open_encrypted_db

        self.path = Path(path)
        self._conn = open_encrypted_db(self.path, key)
        for statement in _STAGING_DDL:
            self._conn.execute(statement)
        self._conn.commit()

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def remove(self) -> tuple[str, ...]:
        self.close()
        failures: list[str] = []
        for candidate in (self.path, Path(str(self.path) + '-wal'), Path(str(self.path) + '-shm')):
            try:
                candidate.unlink()
            except FileNotFoundError:
                pass
            except OSError:
                failures.append(str(candidate))
        return tuple(failures)

    def append_member(self, line: bytes) -> None:
        self._conn.execute('INSERT INTO members(line) VALUES (?)', (line,))

    def commit(self) -> None:
        self._conn.commit()

    def iter_members(self) -> Iterator[bytes]:
        cursor = self._conn.execute('SELECT line FROM members ORDER BY seq')
        while True:
            row = cursor.fetchone()
            if row is None:
                return
            yield bytes(row[0])

    def store_chunk(self, index: int, payload: bytes) -> ChunkEntry:
        digest = sha256_hex(payload)
        self._conn.execute(
            'INSERT INTO chunks(idx, sha256, bytes, payload) VALUES (?, ?, ?, ?)',
            (int(index), digest, len(payload), payload),
        )
        return ChunkEntry(int(index), len(payload), digest)

    def discard_members(self) -> None:
        self._conn.execute('DELETE FROM members')
        self._conn.commit()

    def iter_chunks(self, start: int = 0) -> Iterator[tuple[int, bytes]]:
        cursor = self._conn.execute(
            'SELECT idx, payload FROM chunks WHERE idx >= ? ORDER BY idx', (int(start),),
        )
        while True:
            row = cursor.fetchone()
            if row is None:
                return
            yield int(row[0]), bytes(row[1])


def _staging_refusal(exc: BaseException) -> TransferRefusal | None:
    """Translate only expected filesystem/database staging failures."""
    from daecore.storage import is_database_error
    from daecore.storage.encrypted import EncryptedDbUnavailable

    if isinstance(exc, OSError | EncryptedDbUnavailable) or is_database_error(exc):
        return TransferRefusal(
            'source_not_ready',
            f'the encrypted source snapshot could not be read or staged '
            f'({type(exc).__name__})',
            repair=REPAIR_DOCTOR,
        )
    return None


@dataclass(frozen=True)
class SourceSnapshot:
    manifest: TransferManifest
    digest: str
    staging: SenderStaging
    incarnations: dict[str, str]


def _family_member(
    entry: dict[str, Any],
    *,
    identity: dict[str, str],
    imported_count: int,
) -> dict[str, Any]:
    return {
        **identity,
        'kind': str(entry['kind']),
        'consented_at': str(entry['consented_at']),
        'last_indexed_at': (
            str(entry['last_indexed_at'])
            if entry.get('last_indexed_at') is not None
            else None
        ),
        'imported_count': int(imported_count),
    }


REPAIR_FORGET_STATUS = 'daecore forget status'


def _refuse_scheduled_erasure(config: Any) -> None:
    """An erasure the operator already ordered must not outlive the source.

    Export opens the source read-only and never converges erasure itself, so
    a scheduled or executing request refuses the transfer until it has run
    or been undone.
    """
    from daecore.memory.forget import ForgetError, unresolved_forget_requests

    try:
        unresolved = unresolved_forget_requests(config)
    except ForgetError as exc:
        raise TransferRefusal(
            'source_state_inconsistent',
            f'the source erasure authority cannot be read: {exc}',
            repair=REPAIR_DOCTOR,
        ) from exc
    if unresolved:
        raise TransferRefusal(
            'source_erasure_pending',
            f'{len(unresolved)} scheduled erasure request(s) have not run on this '
            'source; wait for them or undo them, then export again',
            repair=REPAIR_FORGET_STATUS,
        )


def _refuse_unapplied_erasure(config: Any, store: Any) -> None:
    """Sealed markers the store has not applied yet would travel as live rows."""
    from daecore.memory.forget import ForgetError, erasure_convergence_required

    try:
        owed = erasure_convergence_required(config, store=store)
    except ForgetError as exc:
        raise TransferRefusal(
            'source_state_inconsistent',
            f'the source erasure authority cannot be read: {exc}',
            repair=REPAIR_DOCTOR,
        ) from exc
    if owed:
        raise TransferRefusal(
            'source_erasure_pending',
            'permanent erasure markers have not been applied to the source store '
            'yet; open it normally (for example `daecore status`) so it converges, '
            'then export again',
            repair=REPAIR_FORGET_STATUS,
        )


def capture_source_snapshot(
    config: Any,
    *,
    request: ReceiveRequest,
    staging_path: Path,
    transfer_key: bytes,
) -> SourceSnapshot:
    """Read one coherent snapshot into encrypted staging and describe it.

    Refuses, before any byte leaves the machine, when the store holds held or
    malformed rows, when an imported record names a family that is missing,
    disconnecting, or disconnected, or when references do not close.
    """
    from daecore.memory.backend_errors import MemoryStoreIntegrityError
    from daecore.memory.native_import import NativeConsentError, consent_state
    from daecore.memory.store import MemoryStore, StoreNotProvisionedError
    from daecore.schema_versions import MEMORY_SCHEMA_VERSION
    from daecore.storage.encrypted_schema import ENCRYPTED_SCHEMA_VERSION

    try:
        ledger = consent_state()
    except NativeConsentError as exc:
        raise TransferRefusal(
            'source_state_inconsistent',
            f'native-source consent cannot be read: {exc}',
            repair=REPAIR_SYNC_STATUS,
        ) from exc

    _refuse_scheduled_erasure(config)
    staging_path = Path(staging_path)
    if staging_path.exists():
        raise TransferRefusal(
            'source_busy',
            'the source staging path is already in use; retry after the other export finishes',
        )
    _require_source_staging_space(config, staging_path.parent)
    try:
        staging = SenderStaging(staging_path, transfer_key)
    except Exception as exc:
        refusal = _staging_refusal(exc)
        if refusal is not None:
            raise refusal from exc
        raise
    try:
        family_counts: dict[str, int] = {}
        family_identities = _transferred_family_identities(
            ledger,
            request_id=request.request_id,
        )
        try:
            store = MemoryStore(config, create=False, recovery_ro=True)
        except StoreNotProvisionedError:
            store = None
        try:
            if store is not None:
                _refuse_unapplied_erasure(config, store)
                reference_mapping = _stage_body_members(
                    store,
                    staging,
                    ledger,
                    family_counts,
                    family_identities,
                )
                # An erasure sealed while the snapshot was read would have
                # travelled as live rows; the read is one transaction, so a
                # second look after it closes the window.
                _refuse_unapplied_erasure(config, store)
                _refuse_scheduled_erasure(config)
        except MemoryStoreIntegrityError as exc:
            raise TransferRefusal(
                'source_state_inconsistent',
                f'the source memory store cannot be read completely: {exc}',
                repair=REPAIR_DOCTOR,
            ) from exc
        finally:
            if store is not None:
                store.close()
        staging.commit()

        validator = MemberValidator()
        packer = ChunkPacker()
        chunks: list[ChunkEntry] = []
        payload_hash = hashlib.sha256()
        payload_bytes = 0

        def _emit(chunk_body: bytes) -> None:
            nonlocal payload_bytes
            if len(chunks) >= MAX_CHUNKS:
                raise TransferRefusal('limit_exceeded', 'source snapshot exceeds the chunk-count limit')
            payload_bytes += len(chunk_body)
            if payload_bytes > MAX_TOTAL_BYTES:
                raise TransferRefusal('limit_exceeded', 'source snapshot exceeds the total-byte limit')
            entry = staging.store_chunk(len(chunks), chunk_body)
            chunks.append(entry)
            payload_hash.update(chunk_body)

        for consent_key in sorted(family_counts):
            member = _family_member(
                ledger[consent_key],
                identity=family_identities[consent_key],
                imported_count=family_counts[consent_key],
            )
            validator.observe(MEMBER_SOURCE_FAMILY, member)
            emitted = packer.add(encode_member(MEMBER_SOURCE_FAMILY, member))
            if emitted is not None:
                _emit(emitted)
        for line in staging.iter_members():
            kind, data = decode_member(line)
            data = rewrite_transferred_references(data, reference_mapping)
            line = encode_member(kind, data)
            validator.observe(kind, data)
            emitted = packer.add(line)
            if emitted is not None:
                _emit(emitted)
        tail = packer.flush()
        if tail is not None:
            _emit(tail)
        validator.finish()
        staging.discard_members()
        manifest = TransferManifest(
            request_id=request.request_id,
            recipient_fingerprint=request.recipient_fingerprint,
            memory_schema_version=MEMORY_SCHEMA_VERSION,
            encrypted_schema_version=ENCRYPTED_SCHEMA_VERSION,
            counts=validator.counts(),
            chunks=tuple(chunks),
            payload_sha256=payload_hash.hexdigest(),
        )
        # The source and destination must enforce the same public limits. The
        # constructor is intentionally light; canonical parsing is the shared
        # contract validator.
        manifest = TransferManifest.from_dict(manifest.as_dict())
        return SourceSnapshot(
            manifest=manifest,
            digest=manifest.digest(),
            staging=staging,
            incarnations=dict(validator.incarnations),
        )
    except RecursionError as exc:
        staging.remove()
        raise TransferRefusal(
            'source_state_inconsistent',
            'a source payload is nested too deeply to transfer safely',
            repair=REPAIR_DOCTOR,
        ) from exc
    except TransferRefusal:
        staging.remove()
        raise
    except Exception as exc:
        staging.remove()
        refusal = _staging_refusal(exc)
        if refusal is not None:
            raise refusal from exc
        raise
    except BaseException:
        staging.remove()
        raise


def _require_source_staging_space(config: Any, parent: Path) -> None:
    """Bound the temporary encrypted copy before reading the canonical store."""
    from daecore.memory.location import resolve_memory_store_location

    location = resolve_memory_store_location(config)
    source_bytes = 0
    try:
        if location.store_dir.is_dir():
            for candidate in location.store_dir.rglob('*'):
                if candidate.is_file():
                    source_bytes += candidate.stat().st_size
        free = shutil.disk_usage(parent).free
    except OSError as exc:
        raise TransferRefusal(
            'source_not_ready',
            f'the source staging space cannot be measured ({type(exc).__name__})',
            repair=REPAIR_DOCTOR,
        ) from exc
    needed = source_bytes * 2 + DISK_SAFETY_MARGIN_BYTES
    if free < needed:
        raise TransferRefusal(
            'insufficient_space',
            f'the source needs {needed} free byte(s) for encrypted staging and has {free}',
        )


def refuse_erasure_after_snapshot(
    config: Any,
    snapshot: SourceSnapshot,
    *,
    master_key: bytes,
) -> None:
    """Refuse if source erasure authority advanced after staging.

    This check runs immediately before streaming and again before the complete
    frame. It prevents an approval delay or a slow sender from transmitting a
    record whose permanent erasure was ordered after the snapshot read.
    """
    from daecore.evidence_identity import EvidenceKind
    from daecore.memory.erasure_ledger import (
        ErasureAuthorityError,
        daecore_home_for,
        erasure_admission,
    )
    from daecore.memory.store import MemoryStore, StoreNotProvisionedError

    _refuse_scheduled_erasure(config)
    try:
        store = MemoryStore(config, create=False, recovery_ro=True)
    except StoreNotProvisionedError as exc:
        raise TransferRefusal(
            'source_state_inconsistent',
            'the source store disappeared after its snapshot was prepared',
            repair=REPAIR_DOCTOR,
        ) from exc
    try:
        floor = store.backend.erasure_generation_floor()
        admission = erasure_admission(
            daecore_home_for(config),
            generation_floor=floor,
            master_key=master_key,
        )
        refused = [
            record_id
            for record_id, incarnation_id in snapshot.incarnations.items()
            if record_id.startswith(EvidenceKind.MEMORY.prefix)
            and admission.is_refused(record_id, incarnation_id)
        ]
        if refused or admission.generation > floor:
            raise TransferRefusal(
                'source_erasure_pending',
                'permanent erasure advanced after the source snapshot was prepared; '
                'create a new receive request and export the current source state',
                repair=REPAIR_FORGET_STATUS,
            )
    except ErasureAuthorityError as exc:
        raise TransferRefusal(
            'source_state_inconsistent',
            f'the source erasure authority cannot be rechecked: {exc}',
            repair=REPAIR_DOCTOR,
        ) from exc
    finally:
        store.close()


def _stage_body_members(
    store: Any,
    staging: SenderStaging,
    ledger: dict[str, dict[str, Any]],
    family_counts: dict[str, int],
    family_identities: dict[str, dict[str, str]],
) -> dict[str, str]:
    from daecore.memory.coordinates import Origin

    imported_records: dict[str, str] = {}
    reference_mapping: dict[str, str] = {}

    for kind, item in store.backend.iter_transfer_snapshot():
        if kind == 'meta':
            continue
        if kind == 'record':
            data = item.to_dict()
            if item.origin is Origin.IMPORTED:
                consent_key = (item.metadata or {}).get('_daecore_source_consent_key')
                family = ledger.get(consent_key) if isinstance(consent_key, str) else None
                if family is None:
                    raise TransferRefusal(
                        'source_state_inconsistent',
                        f'imported record {item.id} names a source family this '
                        'installation does not know',
                        repair=REPAIR_SYNC_STATUS,
                    )
                lifecycle = str(family.get('lifecycle'))
                if lifecycle not in _TRANSFERABLE_FAMILY_LIFECYCLES:
                    raise TransferRefusal(
                        'source_state_inconsistent',
                        f'imported record {item.id} belongs to a source family that is '
                        f'{lifecycle}; finish that transition before transferring',
                        repair=f'daecore sync disconnect {family.get("source_ref")}',
                    )
                family_counts[consent_key] = family_counts.get(consent_key, 0) + 1
                transferred_identity = family_identities[consent_key]
                transferred_key = transferred_identity['consent_key']
                data, old_id, new_id = rekey_imported_record(
                    data,
                    source_id=transferred_identity['source_id'],
                    transferred_consent_key=transferred_key,
                )
                imported_records[old_id] = transferred_key
                reference_mapping[old_id] = new_id
            staging.append_member(encode_member(MEMBER_RECORD, data))
        elif kind == 'event':
            data = item.to_dict()
            transferred_key = imported_records.get(item.record_id)
            if transferred_key is not None:
                data = strip_host_fields(
                    data,
                    transferred_consent_key=transferred_key,
                )
            staging.append_member(encode_member(MEMBER_EVENT, data))
        elif kind == 'edge':
            from daecore.memory.schema import memory_edge_id

            data = item.to_dict()
            source_id = reference_mapping.get(item.source_id, item.source_id)
            target_id = reference_mapping.get(item.target_id, item.target_id)
            if source_id != item.source_id or target_id != item.target_id:
                new_edge_id = memory_edge_id(source_id, target_id, item.edge_type)
                reference_mapping[item.id] = new_edge_id
                data.update({
                    'id': new_edge_id,
                    'source_id': source_id,
                    'target_id': target_id,
                })
            staging.append_member(encode_member(MEMBER_EDGE, data))
    return reference_mapping


def _transferred_family_identities(
    ledger: dict[str, dict[str, Any]],
    *,
    request_id: str,
) -> dict[str, dict[str, str]]:
    """Mint opaque historical families without binding them to destination files.

    A live provider identity such as Codex is deliberately reusable on every
    machine. A request-specific namespace prevents the old machine's mirror
    from colliding with the new machine's independent mirror. Families that
    are already historical retain their existing identity on later moves.
    """
    from daecore.sync.identity import (
        is_transferred_family_key,
        transferred_family_identity,
        validate_transferred_family_identity,
    )

    identities: dict[str, dict[str, str]] = {}
    for consent_key, entry in ledger.items():
        if is_transferred_family_key(consent_key):
            identity = {
                'consent_key': str(consent_key),
                'source_id': str(entry.get('source_id') or ''),
                'source_ref': str(entry.get('source_ref') or ''),
            }
            try:
                validate_transferred_family_identity(
                    kind=str(entry.get('kind') or ''),
                    **identity,
                )
            except ValueError as exc:
                raise TransferRefusal(
                    'source_state_inconsistent',
                    f'a transferred source family is malformed: {exc}',
                    repair=REPAIR_SYNC_STATUS,
                ) from exc
        else:
            material = (
                f'{TRANSFERRED_FAMILY_IDENTITY_DOMAIN}\n'
                f'{request_id}\n{entry.get("kind")}\n{entry.get("source_id")}'
            ).encode()
            historical_source_id = 'src_' + hashlib.sha256(material).hexdigest()[:32]
            identity = transferred_family_identity(
                kind=str(entry.get('kind') or ''),
                source_id=historical_source_id,
            )
        identities[str(consent_key)] = identity
    return identities


__all__ = [
    'SenderStaging',
    'SourceSnapshot',
    'capture_source_snapshot',
    'refuse_erasure_after_snapshot',
]
