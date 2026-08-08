"""`daecore use [workspace]` — set (or show) the active workspace for scoped recall.

The active workspace is the target of `workspaces='active'`
corpus recalls. Under the shipped `[recall.cross_workspace] default = "global"`
a bare recall is NOT narrowed to it — every workspace stays visible and the
active one is only a soft relevance prior. It is stored in
`~/.daecore/last_active.json`, deliberately separate from the registry so
switching it never invalidates the global index.

With no argument, prints the current active workspace and the registered set so
the operator can see what is available without guessing.
"""
from __future__ import annotations

import sys

from daecore.cli import exit_codes


def cmd_use(args) -> int:
    """Set the active workspace (by id or display name), or show the current one."""
    from daecore import term
    from daecore.workspace.registry import (
        load_registry,
        read_active_workspace,
        write_active_workspace,
    )

    try:
        registry = load_registry()
    except ValueError as e:
        term.step('fail', 'workspace registry unreadable', detail=str(e), stream=sys.stderr)
        term.fix_hint('daecore doctor', stream=sys.stderr)
        term.summary('workspace selection failed', ok=False, stream=sys.stderr)
        return exit_codes.FAILED
    if registry is None or not registry.workspaces:
        term.step('fail', 'no workspace registered', stream=sys.stderr)
        term.fix_hint('daecore absorb <path>', stream=sys.stderr)
        term.summary('workspace selection failed', ok=False, stream=sys.stderr)
        return exit_codes.FAILED

    active = read_active_workspace()
    target = getattr(args, 'workspace', None)

    # No argument: show the active workspace + the registered set (read live).
    if not target:
        rows = [
            (
                (f"* {w.display_name}" if w.workspace_id == active else w.display_name)
                + (" [disabled]" if w.disabled else ""),
                w.workspace_id,
            )
            for w in sorted(registry.workspaces, key=lambda e: e.display_name.lower())
        ]
        term.panel(
            'registered workspaces (* = active)', rows, stream=sys.stderr,
        )
        if active is None:
            term.step(
                'info',
                'no active workspace set',
                detail='recall spans all workspaces (merged); '
                       'run `daecore use <id-or-name>` to scope the corpus',
                stream=sys.stderr,
            )
        term.summary('workspace list ready', stream=sys.stderr)
        return exit_codes.OK

    # Resolve by id first, then by display name. The available-set is read from
    # the live registry, never hardcoded.
    target = target.strip()
    entry = registry.get(target)
    if entry is None:
        matches = [w for w in registry.workspaces if w.display_name == target]
        entry = matches[0] if len(matches) == 1 else None
    if entry is None:
        available = ", ".join(
            f"{w.workspace_id} ({w.display_name})" for w in registry.workspaces
        )
        term.step(
            'fail', f'unknown workspace {target!r}',
            detail=f'registered: {available}', stream=sys.stderr,
        )
        term.fix_hint('daecore use <id-or-name>', stream=sys.stderr)
        term.summary('workspace selection failed', ok=False, stream=sys.stderr)
        return exit_codes.FAILED

    if entry.disabled:
        term.state_notice(
            'Workspace is disabled',
            detail=f'{entry.display_name} cannot become the active workspace',
            action_label='enable',
            action=f'daecore enable {entry.display_name}',
            stream=sys.stderr,
        )
        term.summary('workspace selection failed', ok=False, stream=sys.stderr)
        return exit_codes.DISABLED

    write_active_workspace(entry.workspace_id)
    term.step(
        'ok',
        f"active workspace -> {entry.display_name} ({entry.workspace_id})",
        detail="workspaces='active' recalls now narrow the corpus to this workspace",
        stream=sys.stderr,
    )
    term.summary('active workspace updated', stream=sys.stderr)
    return exit_codes.OK


__all__ = ['cmd_use']
