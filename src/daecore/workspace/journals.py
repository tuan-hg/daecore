"""The crash record of an unfinished workspace change: written whole, and read back only when nothing altered it."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from daecore.workspace.registry import WorkspaceEntry

_ENTRY_KEYS = frozenset({
    'workspace_id',
    'display_name',
    'root_path',
    'git_remote',
    'added_at',
    'disabled',
    'source_ref',
})
_OBSERVATION_KEYS = frozenset({'availability', 'missing_since', 'root_identity', 'availability_revision'})


@dataclass(frozen=True)
class JournalFormat:
    """What one kind of change records: its name in messages, its version and its exact fields."""

    label: str
    schema_version: int
    keys: frozenset[str]

    def write(self, path: Path, record: dict) -> None:
        """Durably write one record, stamped with its own digest."""
        from daecore._atomic_file import atomic_write_bytes

        record = {key: value for key, value in record.items() if key != 'record_sha256'}
        if set(record) != self.keys:
            raise ValueError(f'{self.label} journal fields do not match the current schema')
        if record.get('schema_version') != self.schema_version:
            raise ValueError(f'{self.label} journal has the wrong schema version')
        record['record_sha256'] = record_sha256(record)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not atomic_write_bytes(path, _canonical(record)):
            raise OSError(f'could not persist the {self.label} journal at {path}')

    def read(self, path: Path) -> dict | None:
        """The record at ``path``, or None without one. Raises for a record this version did not write as it is."""
        try:
            payload = path.read_bytes()
        except FileNotFoundError:
            return None
        record = json.loads(payload.decode('utf-8'))
        if problem := self._problem(record):
            raise ValueError(f'{path}: {problem}')
        return record

    def _problem(self, record: object) -> str | None:
        if not isinstance(record, dict):
            return f'{self.label} journal is not a record'
        if set(record) != self.keys | {'record_sha256'}:
            return f'{self.label} journal fields do not match the current schema'
        if type(record['schema_version']) is not int or record['schema_version'] != self.schema_version:
            return f'unsupported {self.label} journal schema'
        if record['record_sha256'] != record_sha256(record):
            return f'{self.label} journal integrity check failed'
        return None


def record_sha256(record: dict) -> str:
    return hashlib.sha256(_canonical({k: v for k, v in record.items() if k != 'record_sha256'})).hexdigest()


def _canonical(record: dict) -> bytes:
    return json.dumps(record, sort_keys=True, separators=(',', ':')).encode('utf-8')


def entry_payload(entry: WorkspaceEntry) -> dict:
    return asdict(entry)


def entry_from_payload(payload: object) -> WorkspaceEntry:
    if problem := _entry_problem(payload):
        raise ValueError(f'workspace journal entry {problem}')
    return WorkspaceEntry(**payload)


def _entry_problem(payload: object) -> str | None:
    if (not isinstance(payload, dict) or not _ENTRY_KEYS <= set(payload)
            or set(payload) - (_ENTRY_KEYS | _OBSERVATION_KEYS)):
        return 'fields do not match the current schema'
    for field in ('workspace_id', 'display_name', 'root_path', 'source_ref'):
        if not isinstance(payload[field], str) or not payload[field]:
            return f'requires a non-empty {field}'
    if not isinstance(payload['added_at'], str):
        return 'requires a string added_at'
    if not isinstance(payload['git_remote'], str | None):
        return 'git_remote must be a string or null'
    if type(payload['disabled']) is not bool:
        return 'disabled must be true or false'
    return None


__all__ = ['JournalFormat', 'entry_from_payload', 'entry_payload', 'record_sha256']
