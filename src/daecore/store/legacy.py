"""Read-only inventory of retired application write-queue artifacts."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

LEGACY_WAL_NAME = 'write_queue.wal.jsonl'


@dataclass(frozen=True)
class LegacyQueueArtifact:
    root: Path
    wal: Path
    tombstones: tuple[Path, ...]
    deadletters: tuple[Path, ...]


def legacy_queue_artifacts(home: str | Path) -> list[LegacyQueueArtifact]:
    """Return the two production queue roots and their derived sidecars."""
    base = Path(home)
    out: list[LegacyQueueArtifact] = []
    for root in (base, base / 'projects'):
        wal = root / LEGACY_WAL_NAME
        out.append(LegacyQueueArtifact(
            root=root,
            wal=wal,
            tombstones=(wal.with_suffix('.wal.tombstone'),),
            deadletters=(wal.with_suffix('.wal.deadletter'),),
        ))
    return out


def _line_set(paths: tuple[Path, ...]) -> set[str]:
    values: set[str] = set()
    for path in paths:
        try:
            values.update(
                line.strip()
                for line in path.read_text(encoding='utf-8').splitlines()
                if line.strip()
            )
        except FileNotFoundError:
            continue
    return values


def _json_rows(path: Path) -> list[dict[str, Any]]:
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return []
    lines = raw.splitlines()
    terminated = raw.endswith((b'\n', b'\r'))
    rows: list[dict[str, Any]] = []
    for lineno, raw_line in enumerate(lines, start=1):
        partial_tail = lineno == len(lines) and not terminated
        try:
            line = raw_line.decode('utf-8')
        except UnicodeDecodeError as exc:
            if partial_tail:
                continue
            raise ValueError(f'{path}:{lineno}: invalid UTF-8: {exc}') from exc
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            if partial_tail:
                continue
            raise ValueError(f'{path}:{lineno}: invalid JSON: {exc}') from exc
        if not isinstance(row, dict):
            raise ValueError(f'{path}:{lineno}: expected a JSON object')
        rows.append(row)
    return rows


def pending_legacy_entries(home: str | Path) -> list[tuple[Path, dict[str, Any]]]:
    """Return non-tombstoned, latest-by-id WAL rows from both queue roots."""
    pending: list[tuple[Path, dict[str, Any]]] = []
    for artifact in legacy_queue_artifacts(home):
        tombstoned = _line_set(artifact.tombstones)
        latest: dict[str, dict[str, Any]] = {}
        for row in _json_rows(artifact.wal):
            record_id = str(row.get('id') or '').strip()
            if record_id and record_id not in tombstoned:
                latest[record_id] = row
        pending.extend((artifact.wal, row) for row in latest.values())
    return pending


def legacy_deadletter_entries(
    home: str | Path,
) -> list[tuple[Path, dict[str, Any]]]:
    out: list[tuple[Path, dict[str, Any]]] = []
    for artifact in legacy_queue_artifacts(home):
        for path in artifact.deadletters:
            out.extend((path, row) for row in _json_rows(path))
    return out


def legacy_queue_residues(home: str | Path) -> list[Path]:
    """Every extant retired queue artifact, including id-only tombstones."""
    out: list[Path] = []
    for artifact in legacy_queue_artifacts(home):
        for path in (artifact.wal, *artifact.tombstones, *artifact.deadletters):
            if path.exists() and path not in out:
                out.append(path)
    return out


__all__ = [
    'LEGACY_WAL_NAME',
    'LegacyQueueArtifact',
    'legacy_deadletter_entries',
    'legacy_queue_artifacts',
    'legacy_queue_residues',
    'pending_legacy_entries',
]
