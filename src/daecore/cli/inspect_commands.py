"""Operator inspection CLI commands."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from daecore import term
from daecore.cli import data, exit_codes
from daecore.cli.common import _load_config
from daecore.memory.inspection import MemoryInspectionError, inspect_memory_record

RECONCILER_SNAPSHOT_RELATIVE = '.archon/reconciler_state.json'


def _record_memory_id(args) -> str:
    if args.inspect_target == 'record':
        if not args.memory_id:
            raise MemoryInspectionError('usage: daecore reports inspect record <memory_id>')
        return args.memory_id
    if args.memory_id:
        raise MemoryInspectionError(
            'usage: daecore reports inspect record <memory_id> or daecore reports inspect <memory_id>'
        )
    return args.inspect_target


def _render_record_markdown(payload: dict) -> str:
    record = payload['record']
    lines = [
        f"# Memory record {payload['memory_id']}",
        '',
        f"- tier: `{record['tier']}`",
        f"- attention: `{record['attention']}`",
        f"- content_types: `{', '.join(record['content_types'])}`",
        f"- origin: `{record['origin']}`"
        + (
            f" (`{record['origin_subtype']}`)"
            if record.get('origin_subtype') else ''
        ),
        f"- workspace: `{record.get('workspace_id') or ''}`",
        '- facet_confidence: `'
        + (
            f"{record['facet_confidence']:.3f}"
            if record.get('facet_confidence') is not None else 'null'
        )
        + '`',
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
                    f"- `{linked['id']}` ({linked['tier']}, "
                    f"attention={linked['attention']}, "
                    f"{'current' if linked['current'] else 'historical'}): "
                    f"{linked['content']}"
                )
    return '\n'.join(lines) + '\n'


def _resolve_inspect_home(args) -> Path:
    """Resolve the Daecore home for inspect commands.

    Precedence: ``--home`` arg → memory_root parent from config →
    ``DAECORE_HOME`` env → ``~/.daecore``.
    """
    if getattr(args, 'home', None):
        return Path(args.home).expanduser()
    try:
        config = _load_config(args)
        memory_root = getattr(config, 'memory_root', None)
        if memory_root is not None:
            return Path(memory_root).parent
    except Exception:
        pass
    from daecore.paths import home as _home
    return _home()


def _load_reconciler_snapshot(home: Path) -> dict | None:
    path = home / RECONCILER_SNAPSHOT_RELATIVE
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def _render_reconciler_markdown(snapshot: dict) -> str:
    lines = [
        '# Reconciler state',
        '',
        f"- snapshot_at: `{snapshot.get('snapshot_at', '?')}`",
        f"- reconcilers: `{len(snapshot.get('reconcilers') or {})}`",
        '',
        '| reconciler | state | evaluated_at | detail |',
        '|---|---|---|---|',
    ]
    reconcilers = snapshot.get('reconcilers') or {}
    for rid in sorted(reconcilers):
        rec = reconcilers[rid]
        detail = (rec.get('detail') or '').replace('|', '\\|').replace('\n', ' ')
        lines.append(
            f"| `{rid}` | `{rec.get('state', '?')}` | "
            f"`{rec.get('evaluated_at') or '—'}` | {detail} |"
        )
    return '\n'.join(lines) + '\n'


def _cmd_inspect_reconcilers(args) -> int:
    """Show the live state of every registered reconciler.

    Reads ``<home>/.archon/reconciler_state.json``, written by the
    daemon reconciler loop after each iteration. Operators get the
    current per-reconciler state without crossing a process boundary
    (the daemon-side registry is in-process; the snapshot file is the
    cross-process read surface).

    When the snapshot file is missing or stale, the command surfaces
    that explicitly — operators can spot a missing reconciler loop
    instead of seeing silent emptiness.
    """
    home = _resolve_inspect_home(args)
    snapshot = _load_reconciler_snapshot(home)
    if snapshot is None:
        msg = (
            f'no reconciler snapshot at {home / RECONCILER_SNAPSHOT_RELATIVE}; '
            f'either the daemon is not running, the reconciler loop has not '
            f'completed its first iteration yet, or the snapshot file is '
            f'unreadable.'
        )
        if getattr(args, 'format', None) == 'json':
            data.emit_json({'ok': False, 'error': msg})
        else:
            term.step('fail', 'no reconciler snapshot', detail=msg, stream=sys.stderr)
            term.fix_hint('daecore restart', stream=sys.stderr)
        return exit_codes.FAILED
    if getattr(args, 'format', None) == 'json':
        data.emit_json(snapshot)
    else:
        data.emit(_render_reconciler_markdown(snapshot), end='')
    return exit_codes.OK


def cmd_inspect(args) -> int:
    if args.inspect_target == 'reconcilers':
        return _cmd_inspect_reconcilers(args)
    if args.inspect_target == 'salience':
        from daecore.cli.salience_commands import cmd_inspect_salience
        return cmd_inspect_salience(args)
    try:
        memory_id = _record_memory_id(args)
        payload = inspect_memory_record(_load_config(args), memory_id)
    except MemoryInspectionError as exc:
        term.step('fail', 'memory record unavailable', detail=str(exc), stream=sys.stderr)
        term.fix_hint('daecore memory search <query>', stream=sys.stderr)
        return exit_codes.FAILED
    if args.format == 'json':
        data.emit_json(payload)
    else:
        data.emit(_render_record_markdown(payload), end='')
    return exit_codes.OK
