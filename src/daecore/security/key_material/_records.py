"""Durable, content-free custody records for one Daecore home.

Two records live under ``<home>/.keystore``:

``home-id.json``
    The immutable identity of this home. It namespaces every credential entry
    so two homes on one machine never share key material.

``provider.json``
    Which key provider owns this home's master. It is written once, before the
    first encrypted artifact on a fresh home, and consulted on every later
    start so resolution never falls through to a second provider.

Neither record contains key bytes, ciphertext, or user content. Both are
published atomically under a no-clobber link so a crash mid-write can never
expose a partial record: the final name appears fully formed or not at all.
"""
from __future__ import annotations

import json
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from daecore import exception_text
from daecore.security.key_material._errors import KeyMaterialUnavailableError

HOME_ID_FILENAME = 'home-id.json'
PROVIDER_RECORD_FILENAME = 'provider.json'
KEYSTORE_SUBDIR = '.keystore'

_HOME_ID_RE = re.compile(r'^[0-9a-f]{32}$')


class HomeIdentityError(KeyMaterialUnavailableError):
    """Raised when an existing home identity cannot be trusted."""


class ProviderRecordError(KeyMaterialUnavailableError):
    """Raised when an existing provider-selection record cannot be trusted."""


class RecordPublicationError(KeyMaterialUnavailableError):
    """Raised when a custody record cannot be published atomically."""


def keystore_dir(home: Path | None = None) -> Path:
    """Return ``<home>/.keystore`` without creating it."""
    if home is None:
        from daecore.paths import home as system_home

        home = system_home()
    return Path(home) / KEYSTORE_SUBDIR


def home_id_path(home: Path | None = None) -> Path:
    return keystore_dir(home) / HOME_ID_FILENAME


def provider_record_path(home: Path | None = None) -> Path:
    return keystore_dir(home) / PROVIDER_RECORD_FILENAME


def _publish_bytes_no_clobber(path: Path, body: bytes, *, label: str) -> bool:
    """Publish complete ``body`` without ever replacing an existing file.

    Returns True when this call created the file and False when a concurrent
    writer published first. The complete body is written and fsynced to a
    private leased temporary before the final name exists, so a crash never
    leaves a truncated record behind.
    """
    from daecore._atomic_file import publish_bytes

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        return publish_bytes(path, body, overwrite=False, owner_home=path.parent.parent)
    except OSError as exc:
        # A record that cannot be staged is custody that cannot be
        # established, which is what RecordPublicationError means. A bare
        # PermissionError would escape every boundary that catches
        # KeyMaterialUnavailableError and crash the caller instead of
        # putting it into its locked posture.
        raise RecordPublicationError(
            f'cannot publish the Daecore {label} at {path}: {exc}'
        ) from exc


def _publish_no_clobber(path: Path, payload: dict[str, Any], *, label: str) -> bool:
    """Publish one JSON record without replacing an existing record."""
    body = (json.dumps(payload, sort_keys=True) + '\n').encode('utf-8')
    return _publish_bytes_no_clobber(path, body, label=label)


def _read_home_id(path: Path) -> str:
    try:
        payload: Any = json.loads(path.read_text(encoding='utf-8'))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise HomeIdentityError(
            f'Invalid Daecore home identity at {path}; restore this file '
            'from a backup of the Daecore home instead of regenerating it.'
        ) from exc
    home_id = payload.get('home_id') if isinstance(payload, dict) else None
    if (
        not isinstance(payload, dict)
        or payload.get('version') != 1
        or not isinstance(home_id, str)
        or _HOME_ID_RE.fullmatch(home_id) is None
    ):
        raise HomeIdentityError(
            f'Invalid Daecore home identity at {path}; restore this file '
            'from a backup of the Daecore home instead of regenerating it.'
        )
    return home_id


def load_home_id(*, create: bool = False, home: Path | None = None) -> str | None:
    """Load the immutable home id, creating it only when explicitly allowed."""
    path = home_id_path(home)
    try:
        return _read_home_id(path)
    except FileNotFoundError:
        if not create:
            return None
    except OSError as exc:
        # An identity that cannot be read is custody that cannot be
        # established, which is what HomeIdentityError means. A bare
        # PermissionError would escape every boundary that catches
        # KeyMaterialUnavailableError and crash the caller instead.
        raise HomeIdentityError(
            f'this Daecore home has an identity file that cannot be read: '
            f'{exc}'
        ) from exc
    home_id = uuid.uuid4().hex
    published = _publish_no_clobber(
        path,
        {
            'version': 1,
            'home_id': home_id,
            'created_at': datetime.now(UTC).isoformat().replace('+00:00', 'Z'),
        },
        label='home identity',
    )
    if not published:
        # A concurrent creator published first; adopt its id so the identity
        # stays immutable.
        try:
            return _read_home_id(path)
        except OSError as exc:
            raise HomeIdentityError(
                f'a concurrent creator published the home identity but it '
                f'cannot be read back: {exc}'
            ) from exc
    return home_id


def read_provider_record(home: Path | None = None) -> dict[str, str] | None:
    """Return the provider-selection record, or None when this home has none.

    Raises :class:`ProviderRecordError` when a record exists but cannot be
    trusted. A damaged record is never treated as absence: silently falling
    back to provider discovery is how an installation adopts the wrong key.
    """
    path = provider_record_path(home)
    try:
        raw = path.read_text(encoding='utf-8')
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise ProviderRecordError(
            f'Cannot read the Daecore key-provider record at {path} '
            f'({exception_text.reason(exc)}).'
        ) from exc
    try:
        payload: Any = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ProviderRecordError(
            f'Invalid Daecore key-provider record at {path}; restore this '
            'file from a backup of the Daecore home.'
        ) from exc
    provider = payload.get('provider') if isinstance(payload, dict) else None
    record_home_id = payload.get('home_id') if isinstance(payload, dict) else None
    if (
        not isinstance(payload, dict)
        or payload.get('version') != 1
        or not isinstance(provider, str)
        or not provider
        or not isinstance(record_home_id, str)
        or _HOME_ID_RE.fullmatch(record_home_id) is None
    ):
        raise ProviderRecordError(
            f'Invalid Daecore key-provider record at {path}; restore this '
            'file from a backup of the Daecore home.'
        )
    return {'provider': provider, 'home_id': record_home_id}


def write_provider_record(
    provider: str, home_id: str, *, home: Path | None = None,
) -> bool:
    """Publish this home's provider selection. Never replaces an existing one.

    Returns True when this call published the record. False means a record was
    already present — the caller must read it and honour the existing choice
    rather than assuming its own.
    """
    return _publish_no_clobber(
        provider_record_path(home),
        {
            'version': 1,
            'provider': provider,
            'home_id': home_id,
            'selected_at': datetime.now(UTC).isoformat().replace('+00:00', 'Z'),
        },
        label='key-provider record',
    )


__all__ = [
    'HOME_ID_FILENAME',
    'KEYSTORE_SUBDIR',
    'PROVIDER_RECORD_FILENAME',
    'HomeIdentityError',
    'RecordPublicationError',
    'ProviderRecordError',
    'home_id_path',
    'keystore_dir',
    'load_home_id',
    'provider_record_path',
    'read_provider_record',
    'write_provider_record',
    '_publish_bytes_no_clobber',
]
