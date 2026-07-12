"""Immutable identity for one Daecore system home."""
from __future__ import annotations

import json
import os
import re
import tempfile
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_HOME_ID_RE = re.compile(r'^[0-9a-f]{32}$')


class HomeIdentityError(RuntimeError):
    """Raised when an existing home identity cannot be trusted."""


def home_id_path() -> Path:
    """Return ``<system_home>/.keystore/home-id.json``."""
    from daecore.paths import home

    return home() / '.keystore' / 'home-id.json'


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


def _write_fsync_close(fd: int, body: bytes) -> None:
    """Write ``body`` to the open descriptor ``fd``, fsync, then close.

    If ``fdopen`` itself raises before the descriptor has an owner, ``fd``
    is closed here instead of leaking.
    """
    raw_fd: int | None = fd
    try:
        stream = os.fdopen(fd, 'wb')
        raw_fd = None
        with stream:
            stream.write(body)
            stream.flush()
            os.fsync(stream.fileno())
    except Exception:
        if raw_fd is not None:
            try:
                os.close(raw_fd)
            except OSError:
                pass
        raise


def load_home_id(*, create: bool = False) -> str | None:
    """Load the immutable home id, creating it only when explicitly allowed."""
    path = home_id_path()
    try:
        return _read_home_id(path)
    except FileNotFoundError:
        if not create:
            return None

    path.parent.mkdir(parents=True, exist_ok=True)
    home_id = uuid.uuid4().hex
    payload = {
        'version': 1,
        'home_id': home_id,
        'created_at': datetime.now(UTC).isoformat().replace('+00:00', 'Z'),
    }
    body = (json.dumps(payload, sort_keys=True) + '\n').encode('utf-8')

    # Write the full payload to a private temp file in the same directory
    # first, fsync it, and only then publish it under the final name with
    # a no-clobber hard link. A crash, or a write/fsync failure, between
    # here and a completed link never touches ``path`` -- the final
    # appears fully formed or not at all, never empty or truncated.
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent, prefix='.home-id-', suffix='.tmp',
    )
    tmp_path = Path(tmp_name)
    try:
        _write_fsync_close(fd, body)

        try:
            os.link(tmp_path, path)
        except FileExistsError:
            # A concurrent creator already published first; adopt its id
            # instead of clobbering it so the identity stays immutable.
            return _read_home_id(path)
        except OSError as link_exc:
            # Windows rename is an atomic, no-replace publication: unlike
            # POSIX rename, it raises FileExistsError when the destination
            # already exists. The temp is already complete and fsynced, so
            # the final name never exposes a partial payload. On platforms
            # without either hard-link or no-replace rename semantics, fail
            # closed instead of publishing a visible partial identity.
            if os.name != 'nt':
                raise HomeIdentityError(
                    f'Cannot atomically create Daecore home identity at {path}; '
                    'this filesystem supports neither hard-link publication nor '
                    'an atomic no-replace rename.'
                ) from link_exc
            try:
                os.rename(tmp_path, path)
            except FileExistsError:
                return _read_home_id(path)
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass

    try:
        parent_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(parent_fd)
        finally:
            os.close(parent_fd)
    except OSError:
        pass
    return home_id


__all__ = ['HomeIdentityError', 'home_id_path', 'load_home_id']
