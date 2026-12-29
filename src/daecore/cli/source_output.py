"""Output that sources, sync and status share: source names and content-free watcher evidence."""
from __future__ import annotations

import sys
from collections import Counter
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


def source_names(rows, dot) -> dict[str, str]:
    """What a person calls each source, by its id. Names that would read alike get what tells them apart in a command:
    a workspace its suffix, as `add` prints it, and agent memory its reference."""
    from daecore.workspace.identity import qualified_name

    names = {row['source_id']: source_name(row, dot) for row in rows}
    taken = Counter(names.values())
    for row in rows:
        name = names[row['source_id']]
        if taken[name] > 1:
            names[row['source_id']] = (f"{name} {dot} {row['source_ref']}" if row['kind'] == 'native'
                                       else qualified_name(name, row['workspace_id']))
    return names


def render_watcher(watcher, *, pending_unknown, title=None, stream=None):
    """The live update rows, under ``title`` when given and there is something to show."""
    stream = stream or sys.stdout
    rows = [*_pending_rows(watcher, pending_unknown=pending_unknown, stream=stream), *_agent_memory_rows(watcher)]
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


def _agent_memory_rows(watcher: dict[str, Any] | None) -> list[tuple[str, str, str]]:
    """The running service's bounded report, separate from any manual sync."""
    native = watcher.get('native_memory') if isinstance(watcher, dict) else None
    if not isinstance(native, dict):
        return []
    rows = []
    for items, count, label, remainder in (
        ('failures', 'failure_count', 'Agent memory sync failed in the service', 'Agent memory sync failures'),
        ('skipped', 'skipped_count', 'Agent memory item skipped', 'Agent memory items skipped'),
    ):
        shown = native.get(items) if isinstance(native.get(items), list) else []
        rows.extend(('warn', label, str(item)) for item in shown)
        total = native.get(count)
        if type(total) is int and total > len(shown):
            rows.append(('warn', remainder, f'{total - len(shown)} more not shown'))
    return rows
