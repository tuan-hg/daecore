"""Portable generated-memory archive helpers."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from daecore.memory.schema import MemoryRecord
from daecore.memory.store import MemoryStore
from daecore.paths import home

APP_WAL_NAME = 'write_queue.wal.jsonl'
APP_WAL_TOMBSTONE_NAME = 'write_queue.wal.tombstone'


@dataclass(frozen=True)
class PortableExportResult:
    archive: Path
    records_exported: int


@dataclass(frozen=True)
class PortableImportResult:
    archive: Path
    records_imported: int
    replaced_existing: bool


class PortableImportError(ValueError):
    """Raised when a portable generated-memory archive cannot be imported."""


def _path_variants(path: Path) -> set[str]:
    variants = {str(path), path.as_posix()}
    try:
        resolved = path.expanduser().resolve()
    except OSError:
        resolved = path.expanduser()
    variants.update({str(resolved), resolved.as_posix()})
    return {variant for variant in variants if variant not in {'', '.', '/'}}


def _replacement_tokens(config) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []

    def add(path_value: object, token: str) -> None:
        if path_value is None:
            return
        for variant in _path_variants(Path(path_value)):
            tokens.append((variant, token))

    add(getattr(config, 'repo_root', None), '${REPO_ROOT}')
    add(getattr(config, 'memory_root', None), '${DAECORE_MEMORY_HOME}')
    add(home(), '${DAECORE_HOME}')
    # Longest first so a memory_root nested under DAECORE_HOME becomes the
    # more precise token instead of the generic home token.
    return sorted(set(tokens), key=lambda item: len(item[0]), reverse=True)


def _restore_tokens(config) -> list[tuple[str, str]]:
    return [
        ('${DAECORE_MEMORY_HOME}', str(Path(config.memory_root))),
        ('${REPO_ROOT}', str(Path(config.repo_root))),
        ('${DAECORE_HOME}', str(home())),
    ]


def _daecore_home(config) -> Path:
    memory_root = getattr(config, 'memory_root', None)
    if memory_root is not None:
        return Path(memory_root).parent
    return home()


def _app_wal_paths(config) -> tuple[Path, Path]:
    root = _daecore_home(config)
    return root / APP_WAL_NAME, root / APP_WAL_TOMBSTONE_NAME


def _read_tombstoned_ids(path: Path) -> set[str]:
    try:
        return {
            line.strip()
            for line in path.read_text(encoding='utf-8').splitlines()
            if line.strip()
        }
    except FileNotFoundError:
        return set()


def _has_pending_app_wal(config) -> bool:
    wal_path, tombstone_path = _app_wal_paths(config)
    tombstoned = _read_tombstoned_ids(tombstone_path)
    try:
        raw = wal_path.read_bytes()
    except FileNotFoundError:
        return False
    for raw_line in raw.splitlines():
        line = raw_line.decode('utf-8', errors='replace').strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict):
            continue
        record_id = payload.get('id')
        if record_id and record_id not in tombstoned:
            return True
    return False


def _clear_app_wal(config) -> None:
    for path in _app_wal_paths(config):
        path.unlink(missing_ok=True)


def _normalize_value(value: Any, tokens: list[tuple[str, str]]) -> Any:
    if isinstance(value, str):
        normalized = value
        for needle, token in tokens:
            normalized = normalized.replace(needle, token)
        return normalized
    if isinstance(value, list):
        return [_normalize_value(item, tokens) for item in value]
    if isinstance(value, dict):
        return {
            key: _normalize_value(item, tokens)
            for key, item in value.items()
        }
    return value


def _restore_value(value: Any, tokens: list[tuple[str, str]]) -> Any:
    if isinstance(value, str):
        restored = value
        for token, replacement in tokens:
            restored = restored.replace(token, replacement)
        return restored
    if isinstance(value, list):
        return [_restore_value(item, tokens) for item in value]
    if isinstance(value, dict):
        return {
            key: _restore_value(item, tokens)
            for key, item in value.items()
        }
    return value


def export_portable_archive(config, archive: str | Path) -> PortableExportResult:
    """Write generated-memory records as portable JSONL.

    The portable archive intentionally contains records only: no events, graph
    edges, SQLite index, pidfiles, daemon state, or model-cache paths.
    """
    archive_path = Path(archive)
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    store = MemoryStore(config)
    tokens = _replacement_tokens(config)
    records = store.list_records(include_inactive=True)
    with archive_path.open('w', encoding='utf-8', newline='\n') as fh:
        for record in sorted(records, key=lambda item: (item.created_at, item.id)):
            payload = _normalize_value(record.to_dict(), tokens)
            fh.write(json.dumps(payload, sort_keys=True) + '\n')
    return PortableExportResult(
        archive=archive_path,
        records_exported=len(records),
    )


def _read_portable_records(config, archive_path: Path) -> list[MemoryRecord]:
    if not archive_path.exists():
        raise PortableImportError(f'portable archive not found: {archive_path}')
    tokens = _restore_tokens(config)
    records: list[MemoryRecord] = []
    seen_ids: set[str] = set()
    for lineno, line in enumerate(archive_path.read_text(encoding='utf-8').splitlines(), start=1):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise PortableImportError(
                f'portable archive line {lineno} is not valid JSON: {exc}'
            ) from exc
        if not isinstance(payload, dict):
            raise PortableImportError(
                f'portable archive line {lineno} must be a memory record object'
            )
        restored = _restore_value(payload, tokens)
        try:
            record = MemoryRecord.from_dict(restored)
        except (KeyError, TypeError, ValueError) as exc:
            raise PortableImportError(
                f'portable archive line {lineno} is not a supported memory record: {exc}'
            ) from exc
        if record.id in seen_ids:
            raise PortableImportError(
                f'portable archive contains duplicate memory id {record.id!r}'
            )
        seen_ids.add(record.id)
        records.append(record)
    return records


def import_portable_archive(
    config,
    archive: str | Path,
    *,
    force: bool = False,
) -> PortableImportResult:
    """Restore generated-memory records from a portable JSONL archive."""
    archive_path = Path(archive)
    records = _read_portable_records(config, archive_path)
    store = MemoryStore(config)
    with store._locked():
        existing = store._backend._read_records()
        pending_app_wal = _has_pending_app_wal(config)
        if (existing or pending_app_wal) and not force:
            raise PortableImportError(
                'memory store or pending write queue is non-empty; '
                'pass --force to replace it'
            )
        store._backend._write_records({record.id: record for record in records})
        store._backend._atomic_write_text(store.events_path, '')
        store._backend._write_edges({})
        if force:
            _clear_app_wal(config)
    return PortableImportResult(
        archive=archive_path,
        records_imported=len(records),
        replaced_existing=bool(existing),
    )
