"""Body-free exclusion identities shared by local authority and device transfer."""
from __future__ import annotations

import hashlib
import hmac
import re

from daecore.evidence_identity import EvidenceKind, require_canonical_kind

_LEGACY_INSTANCE_DOMAIN = b'daecore-owned-erasure-incarnation-v1:'
_LEGACY_IDENTITY_DOMAIN = b'daecore-owned-erasure-identity-v1:'
_PORTABLE_INSTANCE_DOMAIN = b'daecore-exact-instance-exclusion-v1\0'
_FAMILY_DOMAIN = b'daecore-exclusion-comparison-family-v1\0'


def _reference(record_id: str) -> bytes:
    return require_canonical_kind(record_id, EvidenceKind.MEMORY, operation='permanent erasure').text.encode('ascii')


def _instance(incarnation_id: str) -> bytes:
    if not isinstance(incarnation_id, str) or re.fullmatch(r'[0-9a-f]{64}', incarnation_id) is None:
        raise ValueError('erasure marker incarnation must be 64 lowercase hex characters')
    return bytes.fromhex(incarnation_id)


def _comparison_key(key: bytes) -> bytes:
    if not isinstance(key, bytes) or len(key) != 32:
        raise ValueError('exclusion comparison authority requires a 256-bit key')
    return key


def comparison_family_id(key: bytes) -> str:
    """Identify one legacy comparison namespace without disclosing its key."""
    return hashlib.sha256(_FAMILY_DOMAIN + _comparison_key(key)).hexdigest()


def instance_commitment(record_id: str, incarnation_id: str) -> str:
    """Commit to the saved instance; its random incarnation prevents text guessing."""
    reference = _reference(record_id)
    framed = _PORTABLE_INSTANCE_DOMAIN + len(reference).to_bytes(4, 'big') + reference + _instance(incarnation_id)
    return hashlib.sha256(framed).hexdigest()


def legacy_instance_fingerprint(key: bytes, record_id: str, incarnation_id: str) -> str:
    """Preserve the established keyed recipe for every completed historical forget."""
    reference = _reference(record_id)
    _instance(incarnation_id)
    framed = _LEGACY_INSTANCE_DOMAIN + reference + b':' + incarnation_id.encode('ascii')
    return hmac.new(_comparison_key(key), framed, 'sha256').hexdigest()


def legacy_identity_fingerprint(key: bytes, record_id: str) -> str:
    """The narrower automatic-recreation check; deliberate saves do not use it."""
    return hmac.new(_comparison_key(key), _LEGACY_IDENTITY_DOMAIN + _reference(record_id), 'sha256').hexdigest()
