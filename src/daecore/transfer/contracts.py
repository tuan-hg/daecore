"""Versioned contracts, limits, and typed results for continuity transfer.

Three independently serialized contracts carry their own version: the public
receive-request file, the encrypted wire and its manifest, and the machine
result envelope. Each has one current writer and one current reader; an
unknown version is refused rather than translated. Every value here is
content-free by construction so it can appear in receipts and error output.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from functools import cached_property
from typing import Any

from daecore.digests import is_sha256

RECEIVE_REQUEST_FORMAT = 'daecore.transfer.receive-request'
RECEIVE_REQUEST_VERSION = 1
"""Public receive-request file contract."""

TRANSFER_WIRE_VERSION = 3
"""Encrypted transfer wire, framing, and manifest contract."""

TRANSFER_STATE_SCHEMA = 7
"""Persisted stamp of the destination's private request state."""

PUBLICATION_RECEIPT_SCHEMA_VERSION = 3
"""Encrypted publication record and derived plaintext receipt."""

PUBLICATION_JOURNAL_KIND = 'continuity-transfer-publication-v1'
"""Maintenance journal kind owned by destination publication recovery."""

PUBLICATION_OPERATION_TYPE = 'daecore.internal.continuity.transfer.publication'
"""The offline operation that owns transfer publication and completion."""

CONVERTED_CREATION_DOMAIN = 'daecore.transfer.converted-creation.v1'
"""Domain for the one owned creation event each converted memory receives."""

ABSORBED_NATIVE_DOMAIN = 'daecore.transfer.absorbed-native.v1'
"""Domain for the non-qualifying event an owned record gets when it absorbs history."""

REQUEST_LIFETIME = timedelta(hours=1)
"""How long a receive request waits for its source to connect. A connection that starts in
time runs to the end; one that drops after this starts over with a new request."""

CERTIFICATE_BACKDATE = timedelta(minutes=5)
"""How long before its request a request certificate becomes valid, for small clock differences."""

MAX_FRAME_BYTES = 8 * 1024 * 1024
MAX_CHUNK_BYTES = 1024 * 1024
MAX_MEMBER_BYTES = 1024 * 1024
MAX_JSON_NESTING = 128
MAX_CHUNKS = 1_048_576
MAX_TOTAL_BYTES = 64 * 1024 * 1024 * 1024
MAX_VALIDATION_FACTS = 1_000_000
"""Hard bound on identities and references retained during validation."""
SEND_WINDOW = 4
DISK_SAFETY_MARGIN_BYTES = 256 * 1024 * 1024



class TransferRefusal(Exception):
    """A typed, content-free refusal that ends one transfer attempt."""

    def __init__(self, code: str, reason: str, *, repair: str | None = None) -> None:
        super().__init__(reason)
        self.code = str(code)
        self.reason = str(reason)
        self.repair = repair


class TransferError(RuntimeError):
    """The transfer engine could not complete safely; nothing canonical changed."""


class TransferRecoveryRequired(TransferError):
    """Publication failed and its journal-bound rollback could not complete."""


def converted_creation_event_id(
    request_id: str,
    target_id: str,
    native_records: int,
) -> str:
    """Stable identity for this request's synthesized creation occurrence."""

    from daecore.evidence_identity import EvidenceKind, derive

    return derive(
        EvidenceKind.EVENT,
        f'{CONVERTED_CREATION_DOMAIN}\n{request_id}\n{target_id}\n'
        f'{int(native_records)}',
    )


def absorbed_native_event_id(
    request_id: str,
    target_id: str,
    native_records: int,
) -> str:
    """One identity per absorption, not per absorbing record.

    An owned memory can absorb native duplicates on every move it makes. The
    receive-request identity separates those transfer occurrences without
    assuming that a new device has the same native sources or paths. The
    target and request-local native-record count bind the event to the exact
    absorption. A retry reproduces the identity exactly. Source identities do
    not travel merely to prove an accounting value.
    """
    from daecore.evidence_identity import EvidenceKind, derive

    framed = '\n'.join([
        ABSORBED_NATIVE_DOMAIN,
        request_id,
        target_id,
        str(int(native_records)),
    ])
    return derive(EvidenceKind.EVENT, framed)


def canonical_json(value: Any) -> bytes:
    """Deterministic UTF-8 JSON for digests and wire headers."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(',', ':'),
        ensure_ascii=False,
    ).encode('utf-8')


def bounded_json_loads(
    encoded: bytes,
    *,
    code: str,
    subject: str,
) -> Any:
    """Decode hostile JSON under one stable nesting bound.

    The standard decoder's recursion behavior varies across Python versions,
    so every transfer boundary applies this scanner first. Brackets inside a
    JSON string do not contribute to nesting.
    """
    depth = 0
    in_string = False
    escaped = False
    for byte in encoded:
        if in_string:
            if escaped:
                escaped = False
            elif byte == ord('\\'):
                escaped = True
            elif byte == ord('"'):
                in_string = False
            continue
        if byte == ord('"'):
            in_string = True
        elif byte in (ord('{'), ord('[')):
            depth += 1
            if depth > MAX_JSON_NESTING:
                raise TransferRefusal(
                    code,
                    f'{subject} is nested too deeply to validate safely',
                )
        elif byte in (ord('}'), ord(']')):
            depth -= 1
            if depth < 0:
                raise TransferRefusal(code, f'{subject} is not valid JSON')
    try:
        return json.loads(encoded.decode('utf-8'))
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise TransferRefusal(code, f'{subject} is not valid JSON') from exc


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def render_fingerprint(digest_hex: str) -> str:
    """Render a 64-hex digest's first sixteen characters as four groups of four, the part both
    operators compare side by side. Machine output keeps the whole digest."""
    if not is_sha256(digest_hex):
        raise ValueError('fingerprint must be a 64-character lowercase hex digest')
    return ' '.join(digest_hex[index:index + 4] for index in range(0, 16, 4))


def format_utc(value: datetime) -> str:
    return value.astimezone(UTC).isoformat(timespec='seconds').replace('+00:00', 'Z')


def parse_utc(value: object) -> datetime | None:
    if not isinstance(value, str) or not value.endswith('Z'):
        return None
    try:
        parsed = datetime.fromisoformat(value[:-1] + '+00:00')
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(UTC)


@dataclass(frozen=True)
class Endpoint:
    host: str
    port: int

    def as_dict(self) -> dict[str, Any]:
        return {'host': self.host, 'port': self.port}

    def __str__(self) -> str:
        return f'[{self.host}]:{self.port}' if ':' in self.host else f'{self.host}:{self.port}'


@dataclass(frozen=True)
class ReceiveRequest:
    """The public half of one receive request, exactly as published."""

    request_id: str
    expires_at: datetime
    endpoint: Endpoint
    certificate_der: bytes
    certificate_sha256: str
    recipient_fingerprint: str

    @cached_property
    def created_at(self) -> datetime:
        """When the destination made this request, read from its signed certificate.

        An in-memory request and the same request read on another process must bind
        identical state, and a request made under another lifetime keeps its true instant.
        """
        from cryptography import x509

        certificate = x509.load_der_x509_certificate(self.certificate_der)
        return certificate.not_valid_before_utc + CERTIFICATE_BACKDATE

    def fingerprint_material(self) -> dict[str, Any]:
        return {
            'format': RECEIVE_REQUEST_FORMAT,
            'version': RECEIVE_REQUEST_VERSION,
            'request_id': self.request_id,
            'expires_at': format_utc(self.expires_at),
            'endpoint': self.endpoint.as_dict(),
            'certificate_sha256': self.certificate_sha256,
        }

    def expected_fingerprint(self) -> str:
        return sha256_hex(canonical_json(self.fingerprint_material()))

    def is_expired(self, *, now: datetime | None = None) -> bool:
        current = now or datetime.now(tz=UTC)
        return current >= self.expires_at


def transfer_fingerprint(request_id: str, session_tag: str, manifest_digest: str) -> str:
    """The value both terminals render after the manifest is exchanged."""
    return sha256_hex(
        canonical_json({
            'domain': 'daecore.transfer.session.v1',
            'request_id': request_id,
            'session_tag': session_tag,
            'manifest_digest': manifest_digest,
        })
    )


TRANSFER_COUNT_KEYS = (
    'records',
    'preserved_records',
    'converted_native_records',
    'combined_native_duplicates',
    'events',
    'exclusion_families',
    'exclusion_markers',
    'cancellations',
)
"""What one snapshot offers.

``records`` is the final owned population. ``preserved_records`` counts the
memory the source already owned, whose identity and history are unchanged;
``converted_native_records`` counts the old device's native records this move
converts; ``combined_native_duplicates`` counts how many of those folded onto
an identity already being published. The three always reconcile, so a
destination can check the arithmetic without knowing the source's population.
"""

PUBLICATION_COUNT_KEYS = (
    'records',
    'converted_records',
    'events',
)
"""What the destination published and can read back from its own store."""


def require_manifest_counts(counts: dict[str, int], *, code: str, subject: str) -> None:
    """Refuse counts that cannot describe one coherent conversion."""
    if (
        counts['preserved_records']
        + counts['converted_native_records']
        - counts['combined_native_duplicates']
        != counts['records']
    ):
        raise TransferRefusal(
            code,
            f'{subject} preserved, converted, and combined counts do not add up '
            'to its record count',
        )
    if counts['combined_native_duplicates'] > counts['converted_native_records']:
        raise TransferRefusal(
            code,
            f'{subject} combines more native records than it converted',
        )


@dataclass(frozen=True)
class ChunkEntry:
    index: int
    bytes: int
    sha256: str

    def as_dict(self) -> dict[str, Any]:
        return {'index': self.index, 'bytes': self.bytes, 'sha256': self.sha256}


@dataclass(frozen=True)
class TransferManifest:
    """Deterministic description of one serialized snapshot."""

    request_id: str
    recipient_fingerprint: str
    memory_schema_version: int
    encrypted_schema_version: int
    counts: dict[str, int]
    chunks: tuple[ChunkEntry, ...]
    payload_sha256: str

    @property
    def chunk_count(self) -> int:
        return len(self.chunks)

    @property
    def total_bytes(self) -> int:
        return sum(entry.bytes for entry in self.chunks)

    def as_dict(self) -> dict[str, Any]:
        return {
            'wire_version': TRANSFER_WIRE_VERSION,
            'request_id': self.request_id,
            'recipient_fingerprint': self.recipient_fingerprint,
            'memory_schema_version': self.memory_schema_version,
            'encrypted_schema_version': self.encrypted_schema_version,
            'counts': {key: int(self.counts[key]) for key in TRANSFER_COUNT_KEYS},
            'chunk_count': self.chunk_count,
            'total_bytes': self.total_bytes,
            'chunks': [entry.as_dict() for entry in self.chunks],
            'payload_sha256': self.payload_sha256,
        }

    def digest(self) -> str:
        return sha256_hex(canonical_json(self.as_dict()))

    @classmethod
    def from_dict(cls, value: object) -> TransferManifest:
        if not isinstance(value, dict):
            raise TransferRefusal('manifest_invalid', 'manifest is not an object')
        # Version first: a manifest from another wire version may legitimately
        # have another shape, and the operator should hear "version", not
        # "malformed".
        if value.get('wire_version') != TRANSFER_WIRE_VERSION:
            raise TransferRefusal(
                'protocol_version_unsupported',
                f'transfer wire version {value.get("wire_version")!r} is not supported',
            )
        expected_keys = {
            'wire_version', 'request_id', 'recipient_fingerprint',
            'memory_schema_version', 'encrypted_schema_version', 'counts',
            'chunk_count', 'total_bytes', 'chunks', 'payload_sha256',
        }
        if set(value) != expected_keys:
            raise TransferRefusal('manifest_invalid', 'manifest fields do not match the contract')
        if not is_sha256(value['request_id']) or not is_sha256(value['recipient_fingerprint']):
            raise TransferRefusal('manifest_invalid', 'manifest identities are malformed')
        if not is_sha256(value['payload_sha256']):
            raise TransferRefusal('manifest_invalid', 'manifest payload digest is malformed')
        for key in ('memory_schema_version', 'encrypted_schema_version', 'chunk_count', 'total_bytes'):
            if type(value[key]) is not int or value[key] < 0:
                raise TransferRefusal('manifest_invalid', f'manifest {key} is invalid')
        counts = value['counts']
        if not isinstance(counts, dict) or set(counts) != set(TRANSFER_COUNT_KEYS):
            raise TransferRefusal('manifest_invalid', 'manifest counts are invalid')
        for key in TRANSFER_COUNT_KEYS:
            if type(counts[key]) is not int or counts[key] < 0:
                raise TransferRefusal('manifest_invalid', f'manifest count {key} is invalid')
        require_manifest_counts(counts, code='manifest_invalid', subject='manifest')
        validation_facts = (
            counts['records'] * 2
            + counts['events']
            + counts['exclusion_families'] + counts['exclusion_markers'] + counts['cancellations']
        )
        if validation_facts > MAX_VALIDATION_FACTS:
            raise TransferRefusal(
                'limit_exceeded',
                'manifest contains too many identities to validate safely',
            )
        raw_chunks = value['chunks']
        if not isinstance(raw_chunks, list) or len(raw_chunks) != value['chunk_count']:
            raise TransferRefusal('manifest_invalid', 'manifest chunk table does not match its count')
        if len(raw_chunks) > MAX_CHUNKS:
            raise TransferRefusal('limit_exceeded', 'manifest exceeds the chunk-count limit')
        chunks: list[ChunkEntry] = []
        total = 0
        for position, raw in enumerate(raw_chunks):
            if (
                not isinstance(raw, dict)
                or set(raw) != {'index', 'bytes', 'sha256'}
                or type(raw['index']) is not int
                or raw['index'] != position
                or type(raw['bytes']) is not int
                or raw['bytes'] < 1
                or not is_sha256(raw['sha256'])
            ):
                raise TransferRefusal('manifest_invalid', f'manifest chunk {position} is invalid')
            if raw['bytes'] > MAX_CHUNK_BYTES:
                raise TransferRefusal('limit_exceeded', f'manifest chunk {position} exceeds the chunk size limit')
            chunks.append(ChunkEntry(raw['index'], raw['bytes'], raw['sha256']))
            total += raw['bytes']
        if total != value['total_bytes']:
            raise TransferRefusal('manifest_invalid', 'manifest total bytes do not match its chunks')
        if total > MAX_TOTAL_BYTES:
            raise TransferRefusal('limit_exceeded', 'manifest exceeds the total-byte limit')
        manifest = cls(
            request_id=value['request_id'],
            recipient_fingerprint=value['recipient_fingerprint'],
            memory_schema_version=value['memory_schema_version'],
            encrypted_schema_version=value['encrypted_schema_version'],
            counts={key: int(counts[key]) for key in TRANSFER_COUNT_KEYS},
            chunks=tuple(chunks),
            payload_sha256=value['payload_sha256'],
        )
        if manifest.as_dict() != value:
            raise TransferRefusal('manifest_invalid', 'manifest is not canonical')
        return manifest


@dataclass(frozen=True)
class TransferOutcome:
    """Everything both the human and machine renderings derive from."""

    ok: bool
    role: str
    detail: str
    request_id: str | None = None
    refusal_code: str | None = None
    endpoint: str | None = None
    receive_file: str | None = None
    recipient_fingerprint: str | None = None
    transfer_fingerprint: str | None = None
    manifest_digest: str | None = None
    offered_counts: dict[str, int] | None = None
    counts: dict[str, int] | None = None
    chunk_count: int | None = None
    total_bytes: int | None = None
    erasure_withheld: int = 0
    # Source role only: native records kept back because this installation
    # permanently forgot that memory, so the move did not re-own it.
    withheld_native_records: int = 0
    index_chunk_count: int | None = None
    verified: bool = False
    request_consumed: bool = False
    cleanup_incomplete: tuple[str, ...] = field(default_factory=tuple)
    timings_ms: dict[str, float] | None = None
    recovery_command: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            'ok': self.ok,
            'role': self.role,
            'detail': self.detail,
            'request_id': self.request_id,
            'refusal_code': self.refusal_code,
            'endpoint': self.endpoint,
            'receive_file': self.receive_file,
            'recipient_fingerprint': self.recipient_fingerprint,
            'transfer_fingerprint': self.transfer_fingerprint,
            'manifest_digest': self.manifest_digest,
            'offered_counts': (
                dict(self.offered_counts) if self.offered_counts is not None else None
            ),
            'counts': dict(self.counts) if self.counts is not None else None,
            'chunk_count': self.chunk_count,
            'total_bytes': self.total_bytes,
            'erasure_withheld': self.erasure_withheld,
            'withheld_native_records': self.withheld_native_records,
            'index_chunk_count': self.index_chunk_count,
            'verified': self.verified,
            'request_consumed': self.request_consumed,
            'cleanup_incomplete': list(self.cleanup_incomplete),
            'timings_ms': dict(self.timings_ms) if self.timings_ms is not None else None,
            'recovery_command': self.recovery_command,
        }


__all__ = [
    'ABSORBED_NATIVE_DOMAIN',
    'CERTIFICATE_BACKDATE',
    'CONVERTED_CREATION_DOMAIN',
    'DISK_SAFETY_MARGIN_BYTES',
    'MAX_CHUNKS',
    'MAX_CHUNK_BYTES',
    'MAX_FRAME_BYTES',
    'MAX_JSON_NESTING',
    'MAX_MEMBER_BYTES',
    'MAX_TOTAL_BYTES',
    'MAX_VALIDATION_FACTS',
    'PUBLICATION_JOURNAL_KIND',
    'PUBLICATION_COUNT_KEYS',
    'PUBLICATION_RECEIPT_SCHEMA_VERSION',
    'PUBLICATION_OPERATION_TYPE',
    'RECEIVE_REQUEST_FORMAT',
    'RECEIVE_REQUEST_VERSION',
    'REQUEST_LIFETIME',
    'SEND_WINDOW',
    'TRANSFER_COUNT_KEYS',
    'TRANSFER_STATE_SCHEMA',
    'TRANSFER_WIRE_VERSION',
    'ChunkEntry',
    'Endpoint',
    'ReceiveRequest',
    'TransferError',
    'TransferManifest',
    'TransferOutcome',
    'TransferRecoveryRequired',
    'TransferRefusal',
    'absorbed_native_event_id',
    'bounded_json_loads',
    'canonical_json',
    'converted_creation_event_id',
    'format_utc',
    'parse_utc',
    'render_fingerprint',
    'require_manifest_counts',
    'sha256_hex',
    'transfer_fingerprint',
]
