"""Operator inspection helpers for generated-memory records."""
from __future__ import annotations

import getpass
import json
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from daecore.memory.store import MemoryStore
from daecore.observability.rotate import serialized_path
from daecore.observability.semconv import validate_event_record
from daecore.paths import home as default_home

INSPECTION_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class MemoryInspectionError(RuntimeError):
    message: str

    def __str__(self) -> str:
        return self.message


def _utc_now_text() -> str:
    return datetime.now(UTC).isoformat().replace('+00:00', 'Z')


def _daecore_home(config) -> Path:
    memory_root = getattr(config, 'memory_root', None)
    if memory_root is not None:
        return Path(memory_root).parent
    return default_home()


def _related_events(store: MemoryStore, memory_id: str) -> list[dict[str, Any]]:
    events = [
        event for event in store.list_events()
        if event.record_id == memory_id or memory_id in event.coactivated_ids
    ]
    events.sort(key=lambda event: (event.created_at, event.event_type.value))
    return [event.to_dict() for event in events]


def _related_edges(store: MemoryStore, memory_id: str) -> list[dict[str, Any]]:
    edges = [
        edge for edge in store.list_edges()
        if edge.source_id == memory_id or edge.target_id == memory_id
    ]
    edges.sort(key=lambda edge: (edge.created_at, edge.id))
    return [edge.to_dict() for edge in edges]


def _linked_records(store: MemoryStore, memory_id: str, record, edges: list[dict[str, Any]]) -> list[dict[str, Any]]:
    linked_ids = set(record.linked_memory_ids)
    for edge in edges:
        if edge['source_id'] == memory_id:
            linked_ids.add(edge['target_id'])
        if edge['target_id'] == memory_id:
            linked_ids.add(edge['source_id'])
    linked: list[dict[str, Any]] = []
    for linked_id in sorted(linked_ids):
        other = store.get(linked_id)
        if other is None:
            linked.append({'id': linked_id, 'missing': True})
            continue
        payload = other.to_dict()
        linked.append({
            'id': payload['id'],
            'tier': payload['tier'],
            'attention': payload['attention'],
            'current': other.is_current,
            'content_types': payload['content_types'],
            'content': payload['content'],
            'missing': False,
        })
    return linked


def write_inspection_audit(
    config,
    *,
    subcommand: str,
    args: dict[str, Any],
) -> Path:
    """Append an operator inspection audit event to ``archon.jsonl``."""
    log_path = _daecore_home(config) / 'archon.jsonl'
    log_path.parent.mkdir(parents=True, exist_ok=True)
    event = {
        'schema_version': INSPECTION_SCHEMA_VERSION,
        'kind': 'inspect_invoked',
        'created_at': _utc_now_text(),
        'subcommand': subcommand,
        'args': dict(args),
        'operator': getpass.getuser(),
        'cwd': str(Path.cwd()),
    }
    if validate_event_record('archon', event, file=log_path.name):
        return log_path
    line = json.dumps(event, sort_keys=True) + '\n'
    with serialized_path(log_path):
        with log_path.open('a', encoding='utf-8', newline='\n') as fh:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())
    return log_path


def inspect_memory_record(
    config,
    memory_id: str,
    *,
    audit: bool = True,
) -> dict[str, Any]:
    """Build a record inspection payload for operator CLI output."""
    store = MemoryStore(config)
    record = store.get(memory_id)
    if record is None:
        raise MemoryInspectionError(f'memory record not found: {memory_id}')
    edges = _related_edges(store, memory_id)
    payload = {
        'schema_version': INSPECTION_SCHEMA_VERSION,
        'kind': 'memory_record_inspection',
        'memory_id': memory_id,
        'record': record.to_dict(),
        'events': _related_events(store, memory_id),
        'edges': edges,
        'linked_records': _linked_records(store, memory_id, record, edges),
    }
    if audit:
        payload['audit_log'] = str(write_inspection_audit(
            config,
            subcommand='record',
            args={'memory_id': memory_id},
        ))
    return payload


def record_safety_counts() -> tuple[int, int]:
    """Return scanner-flagged/unavailable counts from the canonical store."""
    store = None
    try:
        from daecore.config import load_config

        store = MemoryStore(load_config(), create=False)
        records = store.list_records(include_inactive=True)
        return (
            sum(r.metadata.get('scanner_flagged') is True for r in records),
            sum(r.metadata.get('scanner_unavailable') is True for r in records),
        )
    except Exception:  # noqa: BLE001 — install/doctor reporting stays best-effort
        return 0, 0
    finally:
        if store is not None:
            close = getattr(store.backend, 'close', None)
            if callable(close):
                close()
