"""Exact publication identity and receipt contracts for continuity transfer."""
from __future__ import annotations

import base64
import binascii
import hashlib
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from daecore.digests import is_sha256
from daecore.transfer.contracts import (
    PUBLICATION_COUNT_KEYS,
    PUBLICATION_RECEIPT_SCHEMA_VERSION,
    TransferRefusal,
    canonical_json,
)

_IDENTITY_FIELDS = frozenset({
    'schema_version',
    'counts',
    'current_count',
    'record_ids_sha256',
    'current_ids_sha256',
    'record_payloads_sha256',
    'event_payloads_sha256',
    'index_memory_count',
    'index_memory_ids_sha256',
    'exclusion_authority',
    'accepted_exclusions',
    'cancellation_recovery',
})
_RECEIPT_FIELDS = frozenset({
    'schema_version',
    'request_id',
    'manifest_digest',
    'publication_identity',
    'erasure_withheld',
    'index_chunk_count',
    'verified',
})


def identity_sha256(values: Iterable[str]) -> str:
    digest = hashlib.sha256()
    for value in sorted(str(item) for item in values):
        digest.update(value.encode('utf-8'))
        digest.update(b'\n')
    return digest.hexdigest()


def encode_withheld_bitmap(
    record_ids: Iterable[str],
    withheld: set[str],
) -> str:
    """Encode destination-erasure decisions as one bit per offered record."""

    ordered = tuple(record_ids)
    bits = bytearray((len(ordered) + 7) // 8)
    for index, record_id in enumerate(ordered):
        if record_id in withheld:
            bits[index // 8] |= 1 << (index % 8)
    return base64.b64encode(bytes(bits)).decode('ascii')


def update_json_digest(digest: Any, row: dict[str, Any]) -> None:
    encoded = canonical_json(row)
    digest.update(len(encoded).to_bytes(8, 'big'))
    digest.update(encoded)


def publication_identity_sha256(identity: dict[str, Any]) -> str:
    validated = validate_publication_identity(identity)
    return hashlib.sha256(canonical_json(validated)).hexdigest()


def validate_publication_identity(value: object) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != _IDENTITY_FIELDS:
        raise TransferRefusal('receipt_invalid', 'publication identity fields are invalid')
    if value.get('schema_version') != PUBLICATION_RECEIPT_SCHEMA_VERSION:
        raise TransferRefusal(
            'receipt_version_unsupported',
            f'publication identity schema {value.get("schema_version")!r} is not supported',
        )
    counts = value.get('counts')
    if not isinstance(counts, dict) or set(counts) != set(PUBLICATION_COUNT_KEYS):
        raise TransferRefusal('receipt_invalid', 'publication counts are invalid')
    if any(type(counts[key]) is not int or counts[key] < 0 for key in PUBLICATION_COUNT_KEYS):
        raise TransferRefusal('receipt_invalid', 'publication counts are invalid')
    if counts['converted_records'] > counts['records']:
        raise TransferRefusal(
            'receipt_invalid',
            'publication counts more converted memory than it published',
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
        'event_payloads_sha256',
        'index_memory_ids_sha256',
    )
    if any(not is_sha256(value.get(field)) for field in digest_fields):
        raise TransferRefusal('receipt_invalid', 'publication digest is malformed')
    if value['index_memory_ids_sha256'] != value['current_ids_sha256']:
        raise TransferRefusal('receipt_invalid', 'served index identities differ from current memory')
    for key in ('exclusion_authority', 'accepted_exclusions'):
        inventory = value[key]
        if (not isinstance(inventory, dict) or set(inventory) != {'families', 'markers', 'cancellations', 'sha256'}
                or any(type(inventory[field]) is not int or inventory[field] < 0 for field in ('families', 'markers', 'cancellations'))
                or inventory['families'] > inventory['markers'] or not is_sha256(inventory['sha256'])):
            raise TransferRefusal('receipt_invalid', 'publication exclusion inventory is invalid')
    if any(value['accepted_exclusions'][field] > value['exclusion_authority'][field]
           for field in ('families', 'markers', 'cancellations')):
        raise TransferRefusal('receipt_invalid', 'publication did not retain all accepted exclusions')
    recovered = value['cancellation_recovery']
    if (not isinstance(recovered, dict) or set(recovered) != {'events', 'event_ids_sha256'}
            or type(recovered['events']) is not int or not 0 <= recovered['events'] <= counts['events']
            or not is_sha256(recovered['event_ids_sha256'])
            or recovered['events'] == 0 and recovered['event_ids_sha256'] != identity_sha256(())
            or recovered['events'] > 0 and value['exclusion_authority']['cancellations'] == 0):
        raise TransferRefusal('receipt_invalid', 'publication cancellation recovery accounting is invalid')
    return value


@dataclass(frozen=True)
class PublicationReceipt:
    request_id: str
    manifest_digest: str
    publication_identity: dict[str, Any]
    erasure_withheld: int
    index_chunk_count: int
    verified: bool
    timings_ms: dict[str, float]
    # Live-wire only: the durable receipt must not retain the identities that
    # this destination's permanent-erasure authority withheld.
    wire_withheld_bitmap: str = ''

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
    return PublicationReceipt(
        request_id=request_id,
        manifest_digest=manifest_digest,
        publication_identity=identity,
        erasure_withheld=value['erasure_withheld'],
        index_chunk_count=value['index_chunk_count'],
        verified=True,
        timings_ms={},
    )


@dataclass(frozen=True)
class WireReceipt:
    receipt: PublicationReceipt
    withheld_record_bitmap: bytes
    request_consumed: bool
    cleanup_incomplete: tuple[str, ...]


def wire_receipt_document(
    document: dict[str, Any],
    *,
    withheld_record_bitmap: str,
    request_consumed: bool,
    cleanup_incomplete: tuple[str, ...],
) -> dict[str, Any]:
    return {
        **document,
        'withheld_record_bitmap': withheld_record_bitmap,
        'request_consumed': bool(request_consumed),
        'cleanup_incomplete': list(cleanup_incomplete),
    }


def parse_wire_receipt(
    value: object,
    *,
    request_id: str,
    manifest_digest: str,
) -> WireReceipt:
    expected = _RECEIPT_FIELDS | {
        'withheld_record_bitmap', 'request_consumed', 'cleanup_incomplete',
    }
    if not isinstance(value, dict) or set(value) != expected:
        raise TransferRefusal('frame_invalid', 'receipt frame fields are invalid')
    receipt = parse_receipt_document(
        {key: value[key] for key in _RECEIPT_FIELDS},
        request_id=request_id,
        manifest_digest=manifest_digest,
    )
    encoded_bitmap = value.get('withheld_record_bitmap')
    if not isinstance(encoded_bitmap, str):
        raise TransferRefusal('frame_invalid', 'receipt erasure bitmap is invalid')
    try:
        withheld_bitmap = base64.b64decode(encoded_bitmap, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise TransferRefusal('frame_invalid', 'receipt erasure bitmap is invalid') from exc
    if sum(byte.bit_count() for byte in withheld_bitmap) != receipt.erasure_withheld:
        raise TransferRefusal('frame_invalid', 'receipt erasure bitmap is invalid')
    if type(value.get('request_consumed')) is not bool:
        raise TransferRefusal('frame_invalid', 'receipt consumption state is invalid')
    cleanup = value.get('cleanup_incomplete')
    if (
        not isinstance(cleanup, list)
        or any(not isinstance(item, str) or not item for item in cleanup)
        or len(cleanup) != len(set(cleanup))
    ):
        raise TransferRefusal('frame_invalid', 'receipt cleanup state is invalid')
    return WireReceipt(
        receipt,
        withheld_bitmap,
        value['request_consumed'],
        tuple(cleanup),
    )


__all__ = [
    'PublicationReceipt',
    'WireReceipt',
    'encode_withheld_bitmap',
    'identity_sha256',
    'parse_receipt_document',
    'parse_wire_receipt',
    'publication_identity_sha256',
    'receipt_document',
    'validate_publication_identity',
    'update_json_digest',
    'wire_receipt_document',
]
