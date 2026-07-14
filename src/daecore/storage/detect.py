"""Detect an existing Daecore memory store at install time.

`daecore install` auto-detects a pre-existing
`$DAECORE_HOME/memory/records.jsonl` and refuses to overwrite a survivor
from a newer version. Behavior matrix:

| Detected schema vs. package | Action |
|---|---|
| same                        | continue install, register as live |
| older                       | continue install, mark for migration |
| newer than package          | REFUSE install (no downgrade) |
| no store                    | continue install, store will be created |

Why `daecore uninstall && daecore install` should be lossless: by default
uninstall preserves `~/.daecore/` (memory store + ledger + queries log).
A subsequent install must recognise the survivor and not silently
overwrite or corrupt it.

Lives under `storage/` (not `memory/`) because the helper inspects on-disk
store shape + schema_version. Zero `MemoryStore` import; the only runtime
caller is `install.py`.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from daecore.memory.schema import MEMORY_SCHEMA_VERSION

VerdictKind = Literal['no-store', 'same', 'older', 'newer', 'unreadable']


@dataclass(frozen=True)
class DetectedStore:
    """Snapshot of an existing memory store seen by `daecore install`."""

    present: bool
    store_path: Path
    records_path: Path
    record_count: int
    schema_version: int | None
    verdict: VerdictKind
    detail: str = ''

    @property
    def install_should_refuse(self) -> bool:
        """Refuse when existing records cannot be proved safe to adopt."""
        return self.verdict in ('newer', 'unreadable')

    @property
    def needs_forward_migration(self) -> bool:
        return self.verdict == 'older'


def _resolve_daecore_home(daecore_home: Path | None) -> Path:
    if daecore_home is not None:
        return daecore_home.expanduser().resolve()
    from daecore.paths import home
    return home().resolve()


def _read_first_jsonl_record(path: Path) -> dict | None:
    """Return the first non-empty parsed JSONL object, or None.

    Robust to leading blank lines, BOM, and partial-write tails.
    """
    try:
        with path.open('r', encoding='utf-8') as fh:
            for line in fh:
                line = line.strip().lstrip('﻿')
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict):
                    return obj
        return None
    except OSError:
        return None


def _count_jsonl_records(path: Path) -> int:
    """Cheap line count; skips blank lines + the rare malformed tail."""
    n = 0
    try:
        with path.open('r', encoding='utf-8') as fh:
            for line in fh:
                if line.strip():
                    n += 1
    except OSError:
        return 0
    return n


def detect_existing_store(daecore_home: Path | None = None) -> DetectedStore:
    """Inspect `$DAECORE_HOME/memory/records.jsonl` and report status.

    Always returns a DetectedStore — the `present` flag and the
    `verdict` are how callers branch. Never raises on missing-store;
    that's the `no-store` verdict.
    """
    home = _resolve_daecore_home(daecore_home)
    store_dir = home / 'memory'
    records = store_dir / 'records.jsonl'

    if not records.exists():
        return DetectedStore(
            present=False,
            store_path=store_dir,
            records_path=records,
            record_count=0,
            schema_version=None,
            verdict='no-store',
            detail='no records.jsonl present',
        )

    count = _count_jsonl_records(records)
    head = _read_first_jsonl_record(records)
    if head is None:
        return DetectedStore(
            present=True,
            store_path=store_dir,
            records_path=records,
            record_count=count,
            schema_version=None,
            verdict='unreadable',
            detail=(
                'records.jsonl present but the first line is not a valid '
                'JSON object — refusing to infer schema'
            ),
        )

    raw_version = head.get('schema_version')
    if raw_version is None:
        # Pre-versioning era — treat as v1 and continue. The legacy
        # record loader's coercion path will tolerate this.
        schema_version = 1
    else:
        try:
            schema_version = int(raw_version)
        except (TypeError, ValueError):
            return DetectedStore(
                present=True,
                store_path=store_dir,
                records_path=records,
                record_count=count,
                schema_version=None,
                verdict='unreadable',
                detail=f'records.jsonl line 1 has non-integer schema_version: {raw_version!r}',
            )

    if schema_version == MEMORY_SCHEMA_VERSION:
        verdict: VerdictKind = 'same'
        detail = ''
    elif schema_version < MEMORY_SCHEMA_VERSION:
        verdict = 'older'
        detail = (
            f'store schema_version={schema_version} is older than '
            f'package={MEMORY_SCHEMA_VERSION}; forward-migration required'
        )
    else:
        verdict = 'newer'
        detail = (
            f'store schema_version={schema_version} is newer than '
            f'package={MEMORY_SCHEMA_VERSION}; downgrade not supported'
        )

    return DetectedStore(
        present=True,
        store_path=store_dir,
        records_path=records,
        record_count=count,
        schema_version=schema_version,
        verdict=verdict,
        detail=detail,
    )


def render_install_notice(detected: DetectedStore) -> str:
    """One-line `[daecore install]` prefix banner used by run_install()."""
    if not detected.present:
        return '[daecore install] no existing memory store — a fresh store will be created on first write.'
    if detected.verdict == 'unreadable':
        return f'[daecore install] memory store at {detected.records_path} is unreadable: {detected.detail}'
    if detected.verdict == 'newer':
        return (
            f'[daecore install] memory store is from a newer Daecore version '
            f'(schema v{detected.schema_version} vs package v{MEMORY_SCHEMA_VERSION}); '
            f'downgrade not supported. Refusing install.'
        )
    if detected.verdict == 'older':
        return (
            f'[daecore install] memory store detected — {detected.record_count} records, '
            f'schema v{detected.schema_version}, forward-migration required to v{MEMORY_SCHEMA_VERSION}, '
            f'continuing.'
        )
    return (
        f'[daecore install] memory store detected — {detected.record_count} records, '
        f'schema v{detected.schema_version}, continuing.'
    )


__all__ = [
    'DetectedStore',
    'VerdictKind',
    'detect_existing_store',
    'render_install_notice',
]
