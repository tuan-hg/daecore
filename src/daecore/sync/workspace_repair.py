"""What clears each state that keeps a workspace from syncing."""
from __future__ import annotations

from typing import Any


def workspace_repair(state: str, entry: Any, registry: Any) -> str | None:
    """The fix a person is shown for one workspace: a sync again only where one can help."""
    from daecore.workspace.scope import display_label

    if state == 'current':
        return None
    if state in {'index-fault', 'contract'}:
        return 'daecore refresh --all'
    if state == 'missing':
        return 'restore its folder, or run `daecore add <new folder>` if it moved'
    if state == 'inaccessible':
        return 'give your account access to its folder, then run `daecore sync`'
    if state == 'removing':
        return f'daecore remove {display_label(entry, registry)}'
    if state == 'incomplete':
        return 'daecore sources -v'
    return 'daecore sync'


__all__ = ['workspace_repair']
