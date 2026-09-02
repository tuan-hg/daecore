"""Stable source identity and human source_ref minting.

Workspace corpus identity is the minted workspace_id. Native-memory identity
is derived once from the consent key. Human source_ref values are minted once,
persisted with that identity, and never aliased on rename or reattachment.
"""
from __future__ import annotations

import hashlib
from typing import Any

from daecore.memory.native_import.providers import validate_provider_identity

SOURCE_ID_PREFIX = 'src_'
_NATIVE_IDENTITY_DOMAIN = 'daecore.native-source.v1'


class SourceIdentityError(ValueError):
    """A source reference or identity cannot be minted or resolved safely."""


def native_source_id(consent_key: str) -> str:
    """Opaque canonical identity for one native-memory consent unit."""
    if not consent_key:
        raise SourceIdentityError('native source identity requires a consent key')
    digest = hashlib.sha256(
        f'{_NATIVE_IDENTITY_DOMAIN}\n{consent_key}'.encode()
    ).hexdigest()
    return SOURCE_ID_PREFIX + digest[:32]


def mint_native_source_ref(
    *,
    kind: str,
    consent_key: str,
    workspace_display: str | None = None,
    workspace_id: str | None = None,
) -> str:
    """Human, copyable native source_ref. Mint once; persist thereafter."""
    try:
        provider = validate_provider_identity(kind, consent_key)
        return provider.source_ref(
            consent_key=consent_key,
            source_id=native_source_id(consent_key),
            workspace_display=workspace_display,
            workspace_id=workspace_id,
        )
    except ValueError as exc:
        raise SourceIdentityError(str(exc)) from exc


def consent_identity_fields(
    *,
    kind: str,
    consent_key: str,
    workspace_display: str | None = None,
    workspace_id: str | None = None,
    existing: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Return persisted identity fields, preserving any already-minted values."""
    previous = existing or {}
    source_id = previous.get('source_id')
    source_ref = previous.get('source_ref')
    if not isinstance(source_id, str) or not source_id:
        source_id = native_source_id(consent_key)
    if not isinstance(source_ref, str) or not source_ref:
        source_ref = mint_native_source_ref(
            kind=kind,
            consent_key=consent_key,
            workspace_display=workspace_display,
            workspace_id=workspace_id,
        )
    return {'source_id': source_id, 'source_ref': source_ref}


__all__ = [
    'SOURCE_ID_PREFIX',
    'SourceIdentityError',
    'consent_identity_fields',
    'mint_native_source_ref',
    'native_source_id',
]
