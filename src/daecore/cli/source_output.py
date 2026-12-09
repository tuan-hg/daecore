"""Output that sources, sync and status share: source names and content-free watcher evidence."""
from __future__ import annotations

import sys
from typing import Any

from daecore import term


def source_app(row) -> str:
    """The agent app whose memory a source holds."""
    from daecore.memory.native_providers import NATIVE_MEMORY_PROVIDERS

    return next((provider.display_name for provider in NATIVE_MEMORY_PROVIDERS
                 if provider.family == row['family']), row['family'])


def source_name(row, dot) -> str:
    """What a person calls a source; its id stays in JSON and in the commands that act on it."""
    if row['kind'] != 'native':
        return row['display_attribution']
    app = source_app(row)
    return app if row['display_attribution'] == app else f"{app} {dot} {row['display_attribution']}"


def render_watcher(watcher, *, pending_unknown, title=None, stream=None):
    """The live update rows, under ``title`` when given and there is something to show."""
    stream = stream or sys.stdout
    rows = [*_pending_rows(watcher, pending_unknown=pending_unknown, stream=stream), *_skipped_rows(watcher)]
    if rows and title:
        term.section(title, stream=stream)
    for status, label, detail in rows:
        term.step(status, label, detail=detail, stream=stream)


def _pending_rows(
    watcher: dict[str, Any] | None,
    *,
    pending_unknown: bool,
    stream,
) -> list[tuple[str, str, str]]:
    """Bounded queue evidence, without pretending it is per-source."""
    rows = []
    for family, label in (
        ('corpus', 'Workspace file updates'),
        ('native_memory', 'Agent memory updates'),
    ):
        evidence = watcher.get(family) if isinstance(watcher, dict) else None
        if not isinstance(evidence, dict) or evidence.get('state') != 'active':
            continue
        counters = {
            field: value
            for field in (
                'queue_depth', 'inflight', 'dirty_scopes', 'blocked_scopes',
            )
            if type(value := evidence.get(field)) is int and value > 0
        }
        if not counters:
            continue
        counter_labels = {
            'queue_depth': 'queued',
            'inflight': 'in progress',
            'blocked_scopes': 'blocked',
        }
        detail = f' {term.glyph("·", stream)} '.join(
            f'{term.count(value, "full rescan")} due' if field == 'dirty_scopes'
            else f'{value:,} {counter_labels[field]}'
            for field, value in counters.items()
        )
        rows.append(('warn' if counters.get('blocked_scopes', 0) else 'info', label, detail))
    if pending_unknown:
        rows.append(('info', 'Pending updates', 'the background service did not report the number yet'))
    return rows


def _skipped_rows(watcher: dict[str, Any] | None) -> list[tuple[str, str, str]]:
    """The agent memory items the running service found too large to mirror."""
    native = watcher.get('native_memory') if isinstance(watcher, dict) else None
    if not isinstance(native, dict):
        return []
    shown = native.get('skipped') if isinstance(native.get('skipped'), list) else []
    rows = [('warn', 'Agent memory item skipped', str(item)) for item in shown]
    total = native.get('skipped_count')
    if type(total) is int and total > len(shown):
        rows.append(('warn', 'Agent memory items skipped', f'{total - len(shown)} more not shown'))
    return rows
