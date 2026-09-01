"""Stable source identity and human source_ref minting.

Workspace corpus identity is the minted workspace_id. Native-memory identity
is derived once from the consent key. Human source_ref values are minted once,
persisted with that identity, and never aliased on rename or reattachment.
"""
from __future__ import annotations

import hashlib
import re
from typing import Any

from daecore.memory.native_import.providers import (
    provider_for_kind,
    validate_provider_identity,
)

SOURCE_ID_PREFIX = 'src_'
_NATIVE_IDENTITY_DOMAIN = 'daecore.native-source.v1'
_SOURCE_ID = re.compile(r'^src_[0-9a-f]{32}$')
_TRANSFERRED_KEY = re.compile(
    r'^transferred:(?P<kind>[a-z0-9-]+):(?P<source_id>src_[0-9a-f]{32})$'
)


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


def transferred_family_identity(*, kind: str, source_id: str) -> dict[str, str]:
    """Opaque identity for a transferred historical native-memory family.

    A live consent key may encode a source-machine path. It therefore never
    crosses the transfer boundary. The transferred family is deliberately not
    reconnectable: a native source discovered on the destination is a new
    consent unit with its own identity and mirror.
    """
    provider = provider_for_kind(kind)
    if _SOURCE_ID.fullmatch(source_id) is None:
        raise SourceIdentityError('transferred native source identity is malformed')
    suffix = source_id.removeprefix(SOURCE_ID_PREFIX)[:8]
    return {
        'consent_key': f'transferred:{kind}:{source_id}',
        'source_id': source_id,
        'source_ref': f'{provider.family}-history@{suffix}',
    }


def is_transferred_family_key(consent_key: object) -> bool:
    return isinstance(consent_key, str) and _TRANSFERRED_KEY.fullmatch(consent_key) is not None


def validate_transferred_family_identity(
    *,
    kind: str,
    consent_key: str,
    source_id: str,
    source_ref: str,
) -> None:
    """Refuse a transferred-family spelling not derived by this authority."""
    expected = transferred_family_identity(kind=kind, source_id=source_id)
    if consent_key != expected['consent_key'] or source_ref != expected['source_ref']:
        raise SourceIdentityError('transferred native family identity is inconsistent')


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
    'is_transferred_family_key',
    'mint_native_source_ref',
    'native_source_id',
    'transferred_family_identity',
    'validate_transferred_family_identity',
]
