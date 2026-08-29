"""Shared utility helpers for the Daecore MCP server.

Covers file-context term extraction, path validation, and memory health
rendering. No dependency on daecore.server.__init__
so these can be imported without triggering a circular import.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from daecore.config import Config
from daecore.memory.coordinates import Attention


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


def _format_counts(counts: dict[str, int]) -> str:
    return ', '.join(f'{key}={counts[key]}' for key in sorted(counts))


def _resource_json(payload: dict, *, compact: bool = False) -> str:
    if compact:
        return json.dumps(
            payload,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)


@dataclass(frozen=True, slots=True)
class MemoryHealth:
    """One memory observation, rendered for people and typed for machines.

    Both halves come from this single read. Install decides readiness from
    ``posture``; a second probe could observe a different store and disagree
    with the text a person is looking at.
    """

    text: str
    posture: str


def _memory_health_block(config: Config) -> MemoryHealth:
    """Observe the generated-memory store once for the `health` tool.

    Generated memory lives outside the SQLite retrieval index. These stats
    are kept separate from `chunk_count` so health does not imply memory
    records are indexed corpus chunks.
    """
    try:
        import daecore.server as _server
        from daecore.time_utils import utc_now

        at = utc_now()
        store = _server._get_memory_store()
        records = store.list_records(include_inactive=True)
        events = len(store.list_events())
        edges = len(store.list_edges())
        from daecore.memory.projection_outbox import (
            MAX_PROJECTION_ATTEMPTS,
            summarize_pending,
        )

        pending = store.backend.pending_projection(limit=None)
        backlog = summarize_pending(pending)
        by_attention = _count_lifecycle(
            records, lambda record: record.attention_state(at)
        )
        by_tier = _count_lifecycle(
            records, lambda record: record.effective_tier(at)
        )
        current = sum(record.is_current for record in records)
        active = sum(
            record.is_current
            and record.attention_state(at) is Attention.ACTIVE
            for record in records
        )
        attention_summary = _format_counts(by_attention)
        tier_summary = _format_counts(by_tier)
        return MemoryHealth(
            text=(
                f"  memory_path:   {store.memory_dir}\n"
                f"  memories:      {len(records)} records ({current} current, "
                f"{active} active), "
                f"{events} events, {edges} edges\n"
                f"  attention:     {attention_summary or '-'}\n"
                f"  memory_tiers:  {tier_summary or '-'}\n"
                f"  outbox_pending: {backlog.count} "
                f"(failed>={MAX_PROJECTION_ATTEMPTS}: {backlog.failed_at_cap}, "
                f"oldest: {backlog.oldest_enqueued_at or '-'})"
            ),
            posture='ready',
        )
    except Exception as exc:  # noqa: BLE001 — health should not fail on memory stats.
        return MemoryHealth(
            text=f"  memory:       unavailable ({type(exc).__name__}: {exc})",
            posture='unavailable',
        )
