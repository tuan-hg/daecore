"""Exact publication identity and receipt contracts for continuity transfer."""
from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from daecore.transfer.contracts import (
    PUBLICATION_RECEIPT_SCHEMA_VERSION,
    TRANSFER_COUNT_KEYS,
    TransferRefusal,
    canonical_json,
    is_hex64,
)

_IDENTITY_FIELDS = frozenset({
    'schema_version',
    'counts',
    'current_count',
    'record_ids_sha256',
    'current_ids_sha256',
    'record_payloads_sha256',
    'event_payloads_sha256',
    'edge_payloads_sha256',
    'families',
    'families_sha256',
    'index_memory_count',
    'index_memory_ids_sha256',
})
_RECEIPT_FIELDS = frozenset({
    'schema_version',
    'request_id',
    'manifest_digest',
    'publication_identity',
    'erasure_withheld',
    'index_chunk_count',
    'verified',
    'source_families',
})


def identity_sha256(values: Iterable[str]) -> str:
    digest = hashlib.sha256()
    for value in sorted(str(item) for item in values):
        digest.update(value.encode('utf-8'))
        digest.update(b'\n')
    return digest.hexdigest()


def json_rows_sha256(rows: Iterable[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for row in rows:
        update_json_digest(digest, row)
    return digest.hexdigest()


def update_json_digest(digest: Any, row: dict[str, Any]) -> None:
    encoded = canonical_json(row)
    digest.update(len(encoded).to_bytes(8, 'big'))
    digest.update(encoded)


def publication_identity_sha256(identity: dict[str, Any]) -> str:
    validated = validate_publication_identity(identity)
    return hashlib.sha256(canonical_json(validated)).hexdigest()


def _expected_family_refs(families: dict[str, str]) -> tuple[str, ...]:
    from daecore.sync.identity import transferred_family_identity

    refs: list[str] = []
    for consent_key, source_id in sorted(families.items()):
        parts = consent_key.split(':', 2)
        if len(parts) != 3 or parts[0] != 'transferred':
            raise TransferRefusal('receipt_invalid', 'publication source-family identity is invalid')
        try:
            identity = transferred_family_identity(kind=parts[1], source_id=source_id)
        except ValueError as exc:
            raise TransferRefusal(
                'receipt_invalid',
                'publication source-family identity is invalid',
            ) from exc
        if identity['consent_key'] != consent_key:
            raise TransferRefusal('receipt_invalid', 'publication source-family identity is invalid')
        refs.append(identity['source_ref'])
    return tuple(refs)


def validate_publication_identity(value: object) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != _IDENTITY_FIELDS:
        raise TransferRefusal('receipt_invalid', 'publication identity fields are invalid')
    if value.get('schema_version') != PUBLICATION_RECEIPT_SCHEMA_VERSION:
        raise TransferRefusal(
            'receipt_version_unsupported',
            f'publication identity schema {value.get("schema_version")!r} is not supported',
        )
    counts = value.get('counts')
    if not isinstance(counts, dict) or set(counts) != set(TRANSFER_COUNT_KEYS):
        raise TransferRefusal('receipt_invalid', 'publication counts are invalid')
    if any(type(counts[key]) is not int or counts[key] < 0 for key in TRANSFER_COUNT_KEYS):
        raise TransferRefusal('receipt_invalid', 'publication counts are invalid')
    if counts['owned_records'] + counts['imported_records'] != counts['records']:
        raise TransferRefusal(
            'receipt_invalid',
            'publication owned and imported counts do not add up to its record count',
        )
    for field in ('current_count', 'index_memory_count'):
        if type(value.get(field)) is not int or value[field] < 0:
            raise TransferRefusal('receipt_invalid', f'publication {field} is invalid')
    if value['current_count'] > counts['records']:
        raise TransferRefusal('receipt_invalid', 'publication current count exceeds record count')
    if value['index_memory_count'] != value['current_count']:
        raise TransferRefusal('receipt_invalid', 'served index count differs from current memory count')
    digest_fields = (
        'record_ids_sha256', 'current_ids_sha256', 'record_payloads_sha256',
        'event_payloads_sha256', 'edge_payloads_sha256', 'families_sha256',
        'index_memory_ids_sha256',
    )
    if any(not is_hex64(value.get(field)) for field in digest_fields):
        raise TransferRefusal('receipt_invalid', 'publication digest is malformed')
    if value['index_memory_ids_sha256'] != value['current_ids_sha256']:
        raise TransferRefusal('receipt_invalid', 'served index identities differ from current memory')
    families = value.get('families')
    if not isinstance(families, dict) or len(families) != counts['source_families']:
        raise TransferRefusal('receipt_invalid', 'publication source-family identity is invalid')
    if any(
        not isinstance(key, str) or not key or not isinstance(source_id, str) or not source_id
        for key, source_id in families.items()
    ):
        raise TransferRefusal('receipt_invalid', 'publication source-family identity is invalid')
    _expected_family_refs(families)
    return value


@dataclass(frozen=True)
class PublicationReceipt:
    request_id: str
    manifest_digest: str
    publication_identity: dict[str, Any]
    erasure_withheld: int
    index_chunk_count: int
    verified: bool
    family_refs: tuple[str, ...]
    timings_ms: dict[str, float]

    @property
    def counts(self) -> dict[str, int]:
        return dict(self.publication_identity['counts'])


def receipt_document(receipt: PublicationReceipt) -> dict[str, Any]:
    validate_publication_identity(receipt.publication_identity)
    return {
        'schema_version': PUBLICATION_RECEIPT_SCHEMA_VERSION,
        'request_id': receipt.request_id,
        'manifest_digest': receipt.manifest_digest,
        'publication_identity': receipt.publication_identity,
        'erasure_withheld': receipt.erasure_withheld,
        'index_chunk_count': receipt.index_chunk_count,
        'verified': receipt.verified,
        'source_families': list(receipt.family_refs),
    }


def parse_receipt_document(
    value: object,
    *,
    request_id: str,
    manifest_digest: str,
) -> PublicationReceipt:
    if not isinstance(value, dict) or set(value) != _RECEIPT_FIELDS:
        raise TransferRefusal('receipt_invalid', 'publication receipt fields are invalid')
    if value.get('schema_version') != PUBLICATION_RECEIPT_SCHEMA_VERSION:
        raise TransferRefusal(
            'receipt_version_unsupported',
            f'publication receipt schema {value.get("schema_version")!r} is not supported',
        )
    if value.get('request_id') != request_id or value.get('manifest_digest') != manifest_digest:
        raise TransferRefusal('receipt_invalid', 'publication receipt names another transfer')
    identity = validate_publication_identity(value.get('publication_identity'))
    if type(value.get('erasure_withheld')) is not int or value['erasure_withheld'] < 0:
        raise TransferRefusal('receipt_invalid', 'publication erasure count is invalid')
    if type(value.get('index_chunk_count')) is not int or value['index_chunk_count'] < 0:
        raise TransferRefusal('receipt_invalid', 'publication index count is invalid')
    if value.get('verified') is not True:
        raise TransferRefusal('receipt_invalid', 'destination did not verify the publication')
    refs = value.get('source_families')
    if (
        not isinstance(refs, list)
        or any(not isinstance(ref, str) or not ref for ref in refs)
        or len(refs) != len(set(refs))
        or len(refs) != identity['counts']['source_families']
        or set(refs) != set(_expected_family_refs(identity['families']))
    ):
        raise TransferRefusal('receipt_invalid', 'publication source references are invalid')
    return PublicationReceipt(
        request_id=request_id,
        manifest_digest=manifest_digest,
        publication_identity=identity,
        erasure_withheld=value['erasure_withheld'],
        index_chunk_count=value['index_chunk_count'],
        verified=True,
        family_refs=tuple(refs),
        timings_ms={},
    )


@dataclass(frozen=True)
class WireReceipt:
    receipt: PublicationReceipt
    request_consumed: bool
    cleanup_incomplete: tuple[str, ...]


def wire_receipt_document(
    document: dict[str, Any],
    *,
    request_consumed: bool,
    cleanup_incomplete: tuple[str, ...],
) -> dict[str, Any]:
    return {
        **document,
        'request_consumed': bool(request_consumed),
        'cleanup_incomplete': list(cleanup_incomplete),
    }


def parse_wire_receipt(
    value: object,
    *,
    request_id: str,
    manifest_digest: str,
) -> WireReceipt:
    expected = _RECEIPT_FIELDS | {'request_consumed', 'cleanup_incomplete'}
    if not isinstance(value, dict) or set(value) != expected:
        raise TransferRefusal('frame_invalid', 'receipt frame fields are invalid')
    receipt = parse_receipt_document(
        {key: value[key] for key in _RECEIPT_FIELDS},
        request_id=request_id,
        manifest_digest=manifest_digest,
    )
    if type(value.get('request_consumed')) is not bool:
        raise TransferRefusal('frame_invalid', 'receipt consumption state is invalid')
    cleanup = value.get('cleanup_incomplete')
    if (
        not isinstance(cleanup, list)
        or any(not isinstance(item, str) or not item for item in cleanup)
        or len(cleanup) != len(set(cleanup))
    ):
        raise TransferRefusal('frame_invalid', 'receipt cleanup state is invalid')
    return WireReceipt(receipt, value['request_consumed'], tuple(cleanup))


__all__ = [
    'PublicationReceipt',
    'WireReceipt',
    'identity_sha256',
    'json_rows_sha256',
    'parse_receipt_document',
    'parse_wire_receipt',
    'publication_identity_sha256',
    'receipt_document',
    'validate_publication_identity',
    'update_json_digest',
    'wire_receipt_document',
]
