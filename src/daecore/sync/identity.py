"""Stable source identity and human source_ref minting.

Workspace corpus identity is the minted workspace_id. Native-memory identity
is minted locally and retained by discovery and consent. Human source_ref values are minted once,
persisted with that identity, and never aliased on rename or reattachment.
"""
from __future__ import annotations

import secrets
from typing import Any

from daecore.memory.native_providers import validate_provider_identity
from daecore.source_identity import SOURCE_ID_PREFIX, is_native_source_id


class SourceIdentityError(ValueError):
    """A source reference or identity cannot be minted or resolved safely."""


def mint_native_source_ref(
    *,
    kind: str,
    consent_key: str,
    source_id: str,
    workspace_display: str | None = None,
    workspace_id: str | None = None,
) -> str:
    """Human, copyable native source_ref. Mint once; persist thereafter."""
    try:
        if not is_native_source_id(source_id):
            raise SourceIdentityError('native source reference requires its minted source identity')
        provider = validate_provider_identity(kind, consent_key)
        return provider.source_ref(
            consent_key=consent_key,
            source_id=source_id,
            workspace_display=workspace_display,
            workspace_id=workspace_id,
        )
    except ValueError as exc:
        raise SourceIdentityError(str(exc)) from exc


def carried_identity(row: Any, workspace_id: str | None) -> dict[str, str]:
    """The identity a scan gave a source nobody decided about, for its workspace now. A reference that names another
    workspace is left out, so the source is named afresh."""
    if row is None:
        return {}
    provider = validate_provider_identity(row.kind, row.consent_key)
    named = provider.valid_source_ref(row.source_ref, source_id=row.source_id, workspace_id=workspace_id)
    return {'source_id': row.source_id, **({'source_ref': row.source_ref} if named else {})}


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
    if source_id is None:
        source_id = SOURCE_ID_PREFIX + secrets.token_hex(16)
    elif not is_native_source_id(source_id):
        raise SourceIdentityError('the persisted native source identity is invalid')
    if not isinstance(source_ref, str) or not source_ref:
        source_ref = mint_native_source_ref(
            kind=kind,
            consent_key=consent_key,
            source_id=source_id,
            workspace_display=workspace_display,
            workspace_id=workspace_id,
        )
    return {'source_id': source_id, 'source_ref': source_ref}


__all__ = [
    'SourceIdentityError',
    'carried_identity',
    'consent_identity_fields',
    'mint_native_source_ref',
]
