"""Operator inspection CLI commands."""
from __future__ import annotations

import json
import sys

from daecore.cli.common import _load_config
from daecore.memory.inspection import MemoryInspectionError, inspect_memory_record


def _record_memory_id(args) -> str:
    if args.inspect_target == 'record':
        if not args.memory_id:
            raise MemoryInspectionError('usage: daecore inspect record <memory_id>')
        return args.memory_id
    if args.memory_id:
        raise MemoryInspectionError(
            'usage: daecore inspect record <memory_id> or daecore inspect <memory_id>'
        )
    return args.inspect_target


def _render_record_markdown(payload: dict) -> str:
    record = payload['record']
    lines = [
        f"# Memory record {payload['memory_id']}",
        '',
        f"- tier: `{record['tier']}`",
        f"- state: `{record['state']}`",
        f"- types: `{', '.join(record['types'])}`",
        f"- source: `{record['source']}` ({record.get('source_origin', 'unknown')})",
        f"- scope: `{record.get('scope') or ''}`",
        f"- confidence: `{record['confidence']:.3f}`",
        f"- strength: `{record['strength']:.3f}`",
        f"- created_at: `{record['created_at']}`",
        f"- updated_at: `{record['updated_at']}`",
        '',
        '## Content',
        '',
        record['content'],
        '',
        '## Metadata',
        '',
        '```json',
        json.dumps({
            'tags': record.get('tags') or [],
            'evidence': record.get('evidence') or {},
            'metadata': record.get('metadata') or {},
            'linked_memory_ids': record.get('linked_memory_ids') or [],
            'distinct_recall_queries': record.get('distinct_recall_queries') or [],
            'superseded_by': record.get('superseded_by'),
        }, indent=2, sort_keys=True),
        '```',
        '',
        '## Provenance',
        '',
        f"- events: `{len(payload['events'])}`",
        f"- edges: `{len(payload['edges'])}`",
        f"- linked_records: `{len(payload['linked_records'])}`",
    ]
    if payload.get('audit_log'):
        lines.append(f"- audit_log: `{payload['audit_log']}`")
    if payload['events']:
        lines.append('')
        for event in payload['events']:
            reason = event.get('reason') or ''
            lines.append(
                f"- `{event['created_at']}` `{event['event_type']}` {reason}".rstrip()
            )
    if payload['linked_records']:
        lines.extend(['', '## Linked Records', ''])
        for linked in payload['linked_records']:
            if linked.get('missing'):
                lines.append(f"- `{linked['id']}` missing")
            else:
                lines.append(
                    f"- `{linked['id']}` ({linked['tier']}, {linked['state']}): "
                    f"{linked['content']}"
                )
    return '\n'.join(lines) + '\n'


def cmd_inspect(args) -> int:
    try:
        memory_id = _record_memory_id(args)
        payload = inspect_memory_record(_load_config(args), memory_id)
    except MemoryInspectionError as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 1
    if args.format == 'json':
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(_render_record_markdown(payload), end='')
    return 0
