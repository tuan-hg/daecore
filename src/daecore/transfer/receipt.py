"""Exact publication identity and receipt contracts for adding saved memories."""
from __future__ import annotations

import hashlib
from collections.abc import Iterable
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
    'correction_payloads_sha256',
    'index_memory_count',
    'index_memory_ids_sha256',
    'exclusion_authority',
    'cancellation_recovery',
})
def identity_sha256(values: Iterable[str]) -> str:
    digest = hashlib.sha256()
    for value in sorted(str(item) for item in values):
        digest.update(value.encode('utf-8'))
        digest.update(b'\n')
    return digest.hexdigest()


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
        'event_payloads_sha256', 'correction_payloads_sha256',
        'index_memory_ids_sha256',
    )
    if any(not is_sha256(value.get(field)) for field in digest_fields):
        raise TransferRefusal('receipt_invalid', 'publication digest is malformed')
    if value['index_memory_ids_sha256'] != value['current_ids_sha256']:
        raise TransferRefusal('receipt_invalid', 'served index identities differ from current memory')
    inventory = value['exclusion_authority']
    if (not isinstance(inventory, dict) or set(inventory) != {'families', 'markers', 'cancellations', 'sha256'}
            or any(type(inventory[field]) is not int or inventory[field] < 0 for field in ('families', 'markers', 'cancellations'))
            or inventory['families'] > inventory['markers'] or not is_sha256(inventory['sha256'])):
        raise TransferRefusal('receipt_invalid', 'publication exclusion inventory is invalid')
    recovered = value['cancellation_recovery']
    if (not isinstance(recovered, dict) or set(recovered) != {'events', 'event_ids_sha256'}
            or type(recovered['events']) is not int or not 0 <= recovered['events'] <= counts['events']
            or not is_sha256(recovered['event_ids_sha256'])
            or recovered['events'] == 0 and recovered['event_ids_sha256'] != identity_sha256(())
            or recovered['events'] > 0 and value['exclusion_authority']['cancellations'] == 0):
        raise TransferRefusal('receipt_invalid', 'publication cancellation recovery accounting is invalid')
    return value
