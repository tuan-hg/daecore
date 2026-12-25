"""Owned failed-index records, format validation and checked metadata storage."""
from __future__ import annotations

import hashlib
import json
import math
import re
import stat
from dataclasses import dataclass
from pathlib import Path

from daecore import _atomic_file
from daecore.file_read import read_bounded_regular
from daecore.operation_files.results import WorkError
from daecore.private_files import control_directory

SCHEMA = 1
RETENTION_SECONDS = 7 * 86400.0
_MAX_RECORD_BYTES = 16 * 1024
_SUFFIXES = ('-wal', '-shm', '')
_CURSOR_NAME = 'cleanup-cursor.json'
_ENROLLMENT_NAME = 'enrollment.json'
_REPLACEMENTS_NAME = 'replacements'


def record_directory(base: Path) -> Path:
    return base.with_name(base.name + '.diagnostics')


def finite(value):
    # Check magnitude before converting a JSON integer to a C double.
    # Calendar observations must also fit datetime's supported UTC range.
    return type(value) in (int, float) and 0 <= value <= 253402300799 and math.isfinite(value)


def valid_uuid(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{32}', value) is not None


def valid_clock(clock):
    return (isinstance(clock, dict) and set(clock) == {'process', 'wall', 'monotonic'}
            and valid_uuid(clock['process']) and finite(clock['wall']) and finite(clock['monotonic']))


def valid_replacement(replacement, clock):
    return (isinstance(replacement, dict) and set(replacement) == {'generation', 'schema_version', 'verified_at', 'deadline'}
            and type(replacement['generation']) is int and replacement['generation'] >= 1
            and type(replacement['schema_version']) is int and replacement['schema_version'] >= 1
            and finite(replacement['verified_at']) and finite(replacement['deadline'])
            and replacement['deadline'] >= replacement['verified_at'] + RETENTION_SECONDS
            and valid_clock(clock))


def read_bytes(path: Path, *, max_bytes=_MAX_RECORD_BYTES):
    with control_directory(path.parent, trusted=True):
        if path.lstat().st_nlink != 1:
            raise WorkError('diagnostic control metadata is shared with another file')
        return read_bounded_regular(path, max_bytes=max_bytes, root=path.parent)


def other_version(value) -> bool:
    """Whether a control file was written by another Daecore version."""
    return isinstance(value, dict) and type(value.get('schema')) is int and value['schema'] != SCHEMA


def file_identity(path: Path) -> tuple[int, int, int, int] | None:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if (not stat.S_ISREG(info.st_mode) or not info.st_ino
            or getattr(info, 'st_file_attributes', 0) & 0x400):
        raise WorkError(f'diagnostic member is linked or has no stable file identity: {path}')
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


@dataclass(frozen=True)
class Diagnostic:
    path: Path
    value: dict
    digest: str
    evidence: dict | None = None
    retention: dict | None = None

    @property
    def replacement(self):
        if self.evidence is None:
            return None
        replacement = self.evidence['replacement']
        minimum = self.retention['minimum_until'] if self.retention else 0
        return {**replacement, 'deadline': max(replacement['deadline'], minimum)}

    @property
    def clock(self):
        return self.retention['clock'] if self.retention is not None else None

    @property
    def clock_extended(self):
        return bool(self.retention and self.retention['clock_extended'])

    @property
    def base(self):
        return self.path.parent.parent / self.value['base']

    @property
    def primary(self):
        return self.base.parent / self.value['quarantine']

    @property
    def members(self):
        return tuple((Path(str(self.primary) + item['suffix']), tuple(item['identity']))
                     for item in self.value['members'])


def validate_record(base: Path, path: Path, value):
    if not _valid_envelope(value) or not _valid_binding(base, value) or not _valid_failure(value):
        raise WorkError('diagnostic ownership metadata is invalid or unsupported')
    _validate_phase_name(path, value)
    _validate_members(value['members'])
    return value


def _valid_envelope(value) -> bool:
    return (isinstance(value, dict) and set(value) == {
        'schema', 'id', 'base', 'source', 'quarantine', 'reason', 'created_at', 'members',
        'state', 'replacement_epoch', 'closed_at',
    } and type(value['schema']) is int and value['schema'] == SCHEMA
            and valid_uuid(value['id']) and valid_uuid(value['replacement_epoch']))


def _valid_binding(base: Path, value: dict) -> bool:
    return (value['base'] == base.name and value['state'] in {'moving', 'retained', 'removed'}
            and isinstance(value['source'], str)
            and re.fullmatch(re.escape(base.name) + r'\.gen-\d+', value['source']) is not None
            and value['quarantine'] == value['source'] + '.quarantined-' + value['id'])


def _valid_failure(value: dict) -> bool:
    return (isinstance(value['reason'], str) and 1 <= len(value['reason']) <= 512
            and finite(value['created_at'])
            and (finite(value['closed_at']) if value['state'] == 'removed' else value['closed_at'] is None))


def _validate_phase_name(path: Path, value: dict) -> None:
    allowed_states = {
        value['source'] + '.pending.json': {'moving', 'retained'},
        f"{value['source']}-{value['id']}.json": {'retained', 'removed'},
        f"{value['source']}-{value['id']}.closed.json": {'removed'},
    }
    if value['state'] not in allowed_states.get(path.name, ()):
        raise WorkError('diagnostic record name differs from its lifecycle phase')


def _validate_members(members) -> None:
    if not isinstance(members, list) or not 1 <= len(members) <= 3:
        raise WorkError('diagnostic file family is invalid')
    suffixes = [_member_suffix(item) for item in members]
    if len(set(suffixes)) != len(suffixes) or '' not in suffixes:
        raise WorkError('diagnostic file family has no unique primary')


def _member_suffix(item) -> str:
    if (not isinstance(item, dict) or set(item) != {'suffix', 'identity'} or item['suffix'] not in _SUFFIXES
            or not _valid_member_identity(item['identity'])):
        raise WorkError('diagnostic member identity is invalid')
    return item['suffix']


def _valid_member_identity(value) -> bool:
    return (isinstance(value, list) and len(value) == 4
            and all(type(part) is int and part >= 0 for part in value)
            and bool(value[1]))


def read_ownership(base: Path, path: Path) -> Diagnostic:
    if path.parent != record_directory(base):
        raise WorkError('diagnostic record is outside its index owner')
    raw = read_bytes(path)
    try:
        value = validate_record(base, path, json.loads(raw))
    except (ValueError, TypeError, KeyError, RecursionError) as exc:
        raise WorkError('diagnostic ownership metadata is invalid or unsupported') from exc
    return Diagnostic(path, value, hashlib.sha256(raw).hexdigest())


def save(base: Path, path: Path, value: dict, *, previous: Diagnostic | None = None) -> Diagnostic:
    value = validate_record(base, path, value)
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')
    with control_directory(path.parent, create=True, trusted=True):
        if not _atomic_file.publish_bytes(path, raw, overwrite=previous is not None,
                                          replaces=previous.digest if previous is not None else None):
            raise WorkError('diagnostic identity already belongs to another record')
    return Diagnostic(path, value, hashlib.sha256(raw).hexdigest())


def validate_enrollment_record(value) -> None:
    if (not isinstance(value, dict) or set(value) != {'schema', 'epoch', 'clock', 'minimum_until', 'clock_extended'}
            or type(value['schema']) is not int or not valid_uuid(value['epoch'])
            or not valid_clock(value['clock']) or not finite(value['minimum_until'])
            or type(value['clock_extended']) is not bool):
        raise ValueError('invalid enrollment')


def validate_replacement_record(value, epoch) -> None:
    if (not isinstance(value, dict) or set(value) != {'schema', 'epoch', 'replacement', 'clock'}
            or type(value['schema']) is not int or value['epoch'] != epoch
            or not valid_replacement(value['replacement'], value['clock'])):
        raise ValueError('invalid replacement observation')
