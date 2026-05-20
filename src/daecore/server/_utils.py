"""Shared utility helpers for the Daecore MCP server.

Covers file-context term extraction, path validation, memory health
rendering, and JSONL counting. No dependency on daecore.server.__init__
so these can be imported without triggering a circular import.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from daecore.config import Config
from daecore.memory.schema import MemoryState
from daecore.memory.store import MemoryStore


def _collect_terms(content: str, config: Config) -> list[str]:
    meaningful: list[str] = []
    desc_match = re.search(r'^description:\s*(.+)$', content, re.M)
    if desc_match:
        meaningful.append(desc_match.group(1))
    meaningful.extend(m.group(1) for m in re.finditer(r'^#{1,3}\s+(.+)$', content, re.M))
    for raw_pattern in config.prepare_context_patterns:
        try:
            pat = re.compile(raw_pattern)
        except re.error:
            continue
        for match in pat.findall(content):
            # `re.findall` returns strings for 0-or-1 capture groups but
            # tuples for 2+ groups. Take the most-specific (last) non-empty group.
            if isinstance(match, tuple):
                term = next((g for g in reversed(match) if g), "")
            else:
                term = match
            if term:
                tail = term.rsplit('/', 1)[-1] if '/' in term else term
                if tail:
                    meaningful.append(tail)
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


def _count_jsonl_lines(path: Path) -> int:
    if not path.exists():
        return 0
    count = 0
    with path.open('r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                count += 1
    return count


def _count_attr(records: list, attr: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for record in records:
        value = getattr(record, attr)
        key = getattr(value, 'value', str(value))
        counts[key] = counts.get(key, 0) + 1
    return counts


def _format_counts(counts: dict[str, int]) -> str:
    return ', '.join(f'{key}={counts[key]}' for key in sorted(counts))


def _resource_json(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)


def _memory_health_block(config: Config) -> str:
    """Render generated-memory store stats for the `health` tool.

    Generated memory lives outside the SQLite retrieval index. These stats
    are kept separate from `chunk_count` so health does not imply memory
    records are indexed corpus chunks.
    """
    try:
        store = MemoryStore(config)
        records = store.list_records(include_inactive=True)
        events = _count_jsonl_lines(store.events_path)
        edges = _count_jsonl_lines(store.edges_path)
        by_state = _count_attr(records, 'state')
        by_tier = _count_attr(records, 'tier')
        active = sum(
            n for state, n in by_state.items()
            if state not in {
                MemoryState.EXPIRED.value,
                MemoryState.ARCHIVED.value,
                MemoryState.SUPERSEDED.value,
                MemoryState.QUARANTINED.value,
            }
        )
        state_summary = _format_counts(by_state)
        tier_summary = _format_counts(by_tier)
        return (
            f"  memory_path:   {store.memory_dir}\n"
            f"  memories:      {len(records)} records ({active} active), "
            f"{events} events, {edges} edges\n"
            f"  memory_state:  {state_summary or '-'}\n"
            f"  memory_tiers:  {tier_summary or '-'}"
        )
    except Exception as exc:  # noqa: BLE001 — health should not fail on memory stats.
        return f"  memory:       unavailable ({type(exc).__name__}: {exc})"
