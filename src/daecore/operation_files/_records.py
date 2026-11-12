"""The bounded work and publication record formats, with one reader and writer."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
from pathlib import Path

from ._files import _directory_identity, _linked, _write_bytes
from ._types import WorkError

_WORK_SCHEMA_VERSION = 1
_PUBLICATION_SCHEMA_VERSION = 1
_GROUP = re.compile(r"([a-z][a-z0-9-]{0,31})-([0-9a-f]{32}|[0-9a-f]{64})\Z")
_ATOMIC = re.compile(r'(?:atomic-file|publication-lock)-[0-9a-f]{32}\.tmp\Z')
_CONTROL = "control.json"
_STATES = {"resumable", "retained", "ready"}
# Every kind of work this release creates. Work of any other kind was left by a
# one-time tool or another release, so nothing here will resume or release it.
# tests/architecture/test_work_kinds.py keeps this list equal to what the source creates.
WORK_KINDS = frozenset({
    "checkpoint", "checkpoint-prune", "checkpoint-read", "checkpoint-source", "checkpoint-verify",
    "discovery", "document-admission", "document-extraction", "encrypted-snapshot", "index-rollback",
    "install-refresh", "maintenance-release", "parser-input", "profile-packages", "relocation",
    "relocation-metadata", "relocation-prune", "restore-rollback", "restore-stage", "runtime-pointer",
    "runtime-prune", "runtime-update-rollback", "transfer-candidate", "transfer-invitation",
    "transfer-receive", "transfer-rollback", "transfer-send", "transfer-tls", "update-preimage",
    "update-result",
})
_MAX_CONTROL_BYTES = 8192
_MAX_GROUPS = 4096
_PUBLICATIONS = '.publication-roots.json'
_PUBLICATION_OWNER = '.publication-owner.json'
_MAX_PUBLICATION_ROOTS = 64


def _control_temporary(path: Path) -> bool:
    return path.name.startswith(f".{_CONTROL}.") and path.name.endswith(".tmp")


def publication_name(home: Path) -> str:
    identity = os.path.normcase(str(home.resolve())).encode('utf-8')
    return '.daecore-work-' + hashlib.sha256(identity).hexdigest()[:16]


def read_publications(root: Path, home: Path, *, read_metadata=None) -> dict[str, list[int] | None]:
    """Read the bounded directory registry, never a payload-supplied path."""
    path = root / _PUBLICATIONS
    try:
        info = path.lstat()
    except FileNotFoundError:
        return {}
    if _linked(info) or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > 65536:
        raise WorkError('publication registry was replaced or is oversized')
    try:
        record = json.loads(path.read_bytes() if read_metadata is None else read_metadata(path))
    except (ValueError, UnicodeError) as exc:
        raise WorkError('publication registry is unreadable') from exc
    _require_registry(record, home)
    for name, identity in record['roots'].items():
        _require_registered_root(name, identity, home)
    return record['roots']


def _require_registry(record, home: Path) -> None:
    """An empty registry is portable; recorded external authority stays home-bound."""
    if (
        not isinstance(record, dict) or set(record) != {'schema', 'home', 'roots'}
        or type(record['schema']) is not int or record['schema'] != _PUBLICATION_SCHEMA_VERSION
        or not isinstance(record['home'], str) or not Path(record['home']).is_absolute()
        or not isinstance(record['roots'], dict)
        or len(record['roots']) > _MAX_PUBLICATION_ROOTS
        # An empty registry carries no external authority and can move
        # with an idle home. Any recorded root remains home-bound.
        or record['roots'] and Path(record['home']) != home
    ):
        raise WorkError('publication registry does not belong to this home')


def _require_registered_root(name, identity, home: Path) -> None:
    root = Path(name)
    if (
        not root.is_absolute() or root.name != publication_name(home)
        or root != root.absolute() or '..' in root.parts
        or (identity is not None and (
            not isinstance(identity, list) or len(identity) != 2
            or any(type(value) is not int or value < 0 for value in identity)
        ))
    ):
        raise WorkError('publication registry contains an invalid boundary')


def write_publications(root: Path, home: Path, roots: dict[str, list[int] | None]) -> None:
    payload = json.dumps({'schema': _PUBLICATION_SCHEMA_VERSION, 'home': str(home), 'roots': roots}, sort_keys=True).encode('utf-8')
    if len(payload) > 65536 or not _write_bytes(root / _PUBLICATIONS, payload):
        raise WorkError('publication registry could not be persisted')


def require_publication_owner(root: Path, home: Path, *, create: bool = False) -> None:
    """Bind a known publication directory independently of its lookup index."""
    path = root / _PUBLICATION_OWNER
    expected = {'schema': _PUBLICATION_SCHEMA_VERSION, 'home': str(home),
                'identity': list(_directory_identity(root))}
    try:
        info = path.lstat()
    except FileNotFoundError:
        if not create:
            raise WorkError('unregistered publication directory needs its owner') from None
        if not _write_bytes(path, json.dumps(expected, sort_keys=True).encode('utf-8')):
            raise WorkError('publication directory ownership could not be persisted') from None
        return
    if _linked(info) or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > _MAX_CONTROL_BYTES:
        raise WorkError('publication directory ownership was replaced')
    try:
        record = json.loads(path.read_bytes())
    except (ValueError, UnicodeError) as exc:
        raise WorkError('publication directory ownership is unreadable') from exc
    _require_owner_record(record, expected, home)


def _require_owner_record(record, expected, home: Path) -> None:
    if (not isinstance(record, dict) or set(record) != set(expected)
            or type(record['schema']) is not int or record['schema'] != expected['schema']
            or not isinstance(record['home'], str) or Path(record['home']) != home
            or not isinstance(record['identity'], list) or len(record['identity']) != 2
            or any(type(value) is not int for value in record['identity'])
            or record['identity'] != expected['identity']):
        raise WorkError('publication directory ownership does not match its identity')


def validate_record(path: Path, record: dict, home: Path) -> None:
    match = _GROUP.fullmatch(path.name)
    expected = {
        "schema",
        "home",
        "kind",
        "id",
        "payload",
        "state",
        "reason",
        "reference",
        "deadline",
    }
    if (
        match is None
        or not isinstance(record, dict)
        or set(record) != expected
        or type(record["schema"]) is not int
        or record["schema"] != _WORK_SCHEMA_VERSION
        or not isinstance(record["home"], str) or Path(record["home"]) != home
        or record["kind"] != match[1]
        or record["id"] != match[2]
        or record["payload"] != "payload"
    ):
        raise WorkError("invalid work ownership or retention record")
    _require_retention(record)


def _require_retention(record: dict) -> None:
    if (
        not isinstance(record["state"], str)
        or record["state"] not in _STATES
        or not isinstance(record["reason"], str)
        or not record["reason"].strip()
        or (record["reference"] is not None and not isinstance(record["reference"], str))
        or (
            record["deadline"] is not None
            and (
                not isinstance(record["deadline"], float | int)
                or not math.isfinite(record["deadline"])
            )
        )
    ):
        raise WorkError("invalid work ownership or retention record")


def read_record(path: Path, home: Path, *, read_metadata=None) -> dict:
    _directory_identity(path)
    control = path / _CONTROL
    info = control.lstat()
    if (
        _linked(info)
        or not stat.S_ISREG(info.st_mode)
        or info.st_nlink != 1
        or info.st_size > _MAX_CONTROL_BYTES
    ):
        raise WorkError("work control record is linked, replaced, or oversized")
    try:
        record = json.loads(control.read_bytes() if read_metadata is None else read_metadata(control))
    except (ValueError, UnicodeError) as exc:
        raise WorkError("work control record is unreadable") from exc
    validate_record(path, record, home)
    return record


def write_record(path: Path, record: dict) -> None:
    payload = json.dumps(record, sort_keys=True, allow_nan=False).encode("utf-8")
    if len(payload) > _MAX_CONTROL_BYTES:
        raise WorkError("work control record is oversized")
    if not _write_bytes(path / _CONTROL, payload):
        raise WorkError("work control record could not be published")
