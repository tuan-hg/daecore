"""The small records of a work folder: who owns a group, when its payload may go, and where cleanup stopped."""
from __future__ import annotations

import contextlib
import json
import math
import os
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from daecore.file_replace import replace_file, sync_parent

from ._identity import directory_identity, single_file
from ._layout import CONTROL, CURSOR, GROUP, PAYLOAD, STAGED
from .results import WorkError

_WORK_SCHEMA_VERSION = 1
_STATES = frozenset({'resumable', 'retained', 'ready'})
MAX_CONTROL_BYTES = 8192


def write_whole(path: Path, payload: bytes) -> None:
    """Replace a small record through a temporary beside it, whose name cleanup recognizes."""
    descriptor, name = tempfile.mkstemp(dir=path.parent, prefix=f'.{path.name}.', suffix='.tmp')
    temporary = Path(name)
    try:
        try:
            stream = os.fdopen(descriptor, 'wb')
        except OSError:
            os.close(descriptor)
            raise
        with stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        replace_file(temporary, path)
        sync_parent(path)
    except OSError:
        with contextlib.suppress(OSError):
            temporary.unlink(missing_ok=True)
        raise


def read_json(path: Path, what: str, *, max_bytes: int, read: Callable[[Path], bytes] | None = None) -> Any:
    """Read one bounded record. ``read`` replaces the plain read for an observer with a budget of its own."""
    single_file(path, what, max_bytes=max_bytes)
    try:
        return json.loads(path.read_bytes() if read is None else read(path))
    except (ValueError, RecursionError) as exc:
        raise WorkError(f'{what} is unreadable') from exc


def require_fields(record: Any, fields: Mapping[str, Callable[[Any], bool]], refusal: str) -> None:
    """Refuse a record that lacks a field, holds another one, or a value that its field does not allow."""
    if not isinstance(record, dict) or record.keys() != fields.keys():
        raise WorkError(refusal)
    if not all(allows(record[name]) for name, allows in fields.items()):
        raise WorkError(refusal)


def exactly(expected: Any) -> Callable[[Any], bool]:
    """The same value of the same type; JSON's ``true`` is no 1."""
    return lambda value: type(value) is type(expected) and value == expected


def path_of(expected: Path) -> Callable[[Any], bool]:
    """The same path in any spelling that the system treats as one."""
    return lambda value: isinstance(value, str) and Path(value) == expected


def _is_reason(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_reference(value: Any) -> bool:
    return value is None or isinstance(value, str)


def _is_deadline(value: Any) -> bool:
    return value is None or isinstance(value, float | int) and math.isfinite(value)


def new_record(path: Path, home: Path, *, state: str, reason: str, reference: str | None) -> dict:
    """The first control record of the group at ``path``."""
    name = GROUP.fullmatch(path.name)
    if name is None:
        raise WorkError('invalid work ownership or retention record')
    record = {
        'schema': _WORK_SCHEMA_VERSION, 'home': str(home), 'kind': name[1], 'id': name[2], 'payload': PAYLOAD,
        'state': state, 'reason': reason, 'reference': reference,
        'deadline': None,  # Never set and never obeyed: age releases nothing. The stored format still has it.
    }
    validate_record(path, record, home)
    return record


def validate_record(path: Path, record: Any, home: Path) -> None:
    name = GROUP.fullmatch(path.name)
    if name is None:
        raise WorkError('invalid work ownership or retention record')
    require_fields(record, {
        'schema': exactly(_WORK_SCHEMA_VERSION), 'home': path_of(home), 'kind': exactly(name[1]), 'id': exactly(name[2]),
        'payload': exactly(PAYLOAD), 'state': lambda state: isinstance(state, str) and state in _STATES,
        'reason': _is_reason, 'reference': _is_reference, 'deadline': _is_deadline,
    }, 'invalid work ownership or retention record')


def read_record(path: Path, home: Path, *, read: Callable[[Path], bytes] | None = None) -> dict:
    """The control record of the group at ``path``; FileNotFoundError without a group or a record."""
    directory_identity(path)
    record = read_json(path / CONTROL, 'work control record', max_bytes=MAX_CONTROL_BYTES, read=read)
    validate_record(path, record, home)
    return record


def write_record(path: Path, record: dict) -> None:
    payload = json.dumps(record, sort_keys=True, allow_nan=False).encode('utf-8')
    if len(payload) > MAX_CONTROL_BYTES:
        raise WorkError('work control record is oversized')
    try:
        write_whole(path / CONTROL, payload)
    except OSError as exc:
        raise WorkError(f'work control record could not be published: {exc}') from exc


def read_cursor(folder: Path) -> str:
    """The name that the last cleanup pass reached. Losing it only makes a pass start over."""
    path = folder / CURSOR
    try:
        single_file(path, 'collection cursor', max_bytes=128)
        name = path.read_text(encoding='ascii').strip()
    except (OSError, UnicodeError):
        return ''
    return name if GROUP.fullmatch(name) or STAGED.fullmatch(name) else ''


def write_cursor(folder: Path, name: str) -> None:
    path = folder / CURSOR
    with contextlib.suppress(FileNotFoundError):
        single_file(path, 'collection cursor', max_bytes=128)
    path.write_text(name, encoding='ascii')
