"""Shared utility helpers for the Daecore MCP server.

Covers file-context term extraction, path validation, and memory health
rendering. No dependency on daecore.server.__init__
so these can be imported without triggering a circular import.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from daecore.config import Config


def _collect_terms(content: str, config: Config) -> list[str]:
    meaningful: list[str] = []
    desc_match = re.search(r'^description:\s*(.+)$', content, re.M)
    if desc_match:
        meaningful.append(desc_match.group(1))
    meaningful.extend(m.group(1) for m in re.finditer(r'^#{1,3}\s+(.+)$', content, re.M))
    return meaningful


def _resolve_context_path(file_path: str, config: Config) -> Path | str:
    full = Path(file_path)
    if not full.is_absolute():
        full = config.repo_root / file_path
    # Use `os.path.realpath` — it follows symlinks AND Windows junctions /
    # reparse points. Re-check containment AFTER the follow so a malicious
    # junction inside `repo_root` can't escape.
    try:
        resolved = Path(os.path.realpath(full))
    except OSError as exc:
        return f'File path could not be resolved: {exc}'
    try:
        resolved.relative_to(Path(os.path.realpath(config.repo_root)))
    except ValueError:
        return f'File path must be inside the repo: {file_path}'
    if not resolved.exists():
        return f'File not found: {resolved}'
    return resolved


def _count_lifecycle(records: list, derive) -> dict[str, int]:
    """Tally one derived lifecycle coordinate over records.

    ``derive`` returns the coordinate or None. Mirrored records carry no
    Daecore lifecycle, so None is skipped rather than tallied under a
    default state that would misreport imported memory as owned.
    """
    counts: dict[str, int] = {}
    for record in records:
        value = derive(record)
        if value is None:
            continue
        key = getattr(value, 'value', str(value))
        counts[key] = counts.get(key, 0) + 1
    return counts


def _resource_json(payload: dict, *, compact: bool = False) -> str:
    if compact:
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)


@dataclass(frozen=True, slots=True)
class MemoryHealth:
    """Canonical availability and counts from one database snapshot."""
    posture: str
    counts: dict = field(default_factory=dict)
    error: str | None = None


def _memory_health_block() -> MemoryHealth:
    try:
        import daecore.server as server

        return MemoryHealth(posture='ready', counts=server._get_memory_store().backend.health_counts())
    except Exception as exc:  # Health remains useful when memory is unavailable.
        return MemoryHealth(posture='unavailable', error=f'{type(exc).__name__}: {exc}')
