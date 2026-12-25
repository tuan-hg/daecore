"""Which folders outside the home hold its work, and the proof that each such folder keeps of its owner."""
from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ._identity import directory_identity
from ._layout import OWNER, REGISTRY, external_folder_name
from ._records import MAX_CONTROL_BYTES, exactly, path_of, read_json, require_fields, write_whole
from .results import WorkError

_PUBLICATION_SCHEMA_VERSION = 1
MAX_REGISTRY_BYTES = 65536
MAX_EXTERNAL_FOLDERS = 64

# A folder's name and its identity; None until the folder exists.
type Registered = dict[str, list[int] | None]


def read_registry(folder: Path, home: Path, *, read: Callable[[Path], bytes] | None = None) -> Registered:
    """The registered folders, never a path that a payload supplies."""
    try:
        record = read_json(folder / REGISTRY, 'publication registry', max_bytes=MAX_REGISTRY_BYTES, read=read)
    except FileNotFoundError:
        return {}
    require_fields(record, {
        'schema': exactly(_PUBLICATION_SCHEMA_VERSION), 'home': _is_absolute,
        'roots': lambda folders: isinstance(folders, dict) and len(folders) <= MAX_EXTERNAL_FOLDERS,
    }, 'publication registry does not belong to this home')
    folders = record['roots']
    # An empty registry carries no authority outside and can move with an idle home. Any recorded folder binds it.
    if folders and Path(record['home']) != home:
        raise WorkError('publication registry does not belong to this home')
    for name, identity in folders.items():
        if not _is_boundary(Path(name), home) or not _is_identity(identity):
            raise WorkError('publication registry contains an invalid boundary')
    return folders


def _is_absolute(value: Any) -> bool:
    return isinstance(value, str) and Path(value).is_absolute()


def _is_boundary(folder: Path, home: Path) -> bool:
    return folder.is_absolute() and folder.name == external_folder_name(home) and '..' not in folder.parts


def _is_identity(value: Any) -> bool:
    if value is None:
        return True
    return isinstance(value, list) and len(value) == 2 and all(type(part) is int and part >= 0 for part in value)


def write_registry(folder: Path, home: Path, folders: Registered) -> None:
    payload = json.dumps({'schema': _PUBLICATION_SCHEMA_VERSION, 'home': str(home), 'roots': folders},
                         sort_keys=True).encode('utf-8')
    if len(payload) > MAX_REGISTRY_BYTES:
        raise WorkError('publication registry could not be persisted')
    try:
        write_whole(folder / REGISTRY, payload)
    except OSError as exc:
        raise WorkError(f'publication registry could not be persisted: {exc}') from exc


def require_owner(folder: Path, home: Path, *, create: bool = False) -> None:
    """Bind a known folder to its home, independently of the registry that finds it."""
    identity = list(directory_identity(folder))
    try:
        record = read_json(folder / OWNER, 'publication directory ownership', max_bytes=MAX_CONTROL_BYTES)
    except FileNotFoundError:
        if not create:
            raise WorkError('unregistered publication directory needs its owner') from None
        _write_owner(folder, {'schema': _PUBLICATION_SCHEMA_VERSION, 'home': str(home), 'identity': identity})
        return
    require_fields(record, {
        'schema': exactly(_PUBLICATION_SCHEMA_VERSION), 'home': path_of(home), 'identity': exactly(identity),
    }, 'publication directory ownership does not match its identity')


def _write_owner(folder: Path, record: dict) -> None:
    try:
        write_whole(folder / OWNER, json.dumps(record, sort_keys=True).encode('utf-8'))
    except OSError as exc:
        raise WorkError(f'publication directory ownership could not be persisted: {exc}') from exc
