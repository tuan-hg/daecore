"""Resolve the workspace a refresh names and enforce its existing registration."""
from __future__ import annotations

import sys
from pathlib import Path

from daecore import exit_codes, term

from . import refresh_reporting as report


def workspace_root(args) -> Path:
    """The folder a refresh acts on: the one an internal caller names, else the current one."""
    explicit_root = getattr(args, 'workspace_root', None)
    if explicit_root is not None:
        return Path(explicit_root).expanduser().resolve()
    workspace_id = getattr(args, '_workspace_id', None)
    if workspace_id:
        from daecore.workspace.registry import load_registry

        registry = load_registry()
        entry = registry.get(workspace_id) if registry is not None else None
        if entry is not None and entry.root_path:
            return Path(entry.root_path)
    return Path.cwd().resolve()


def title(args) -> str:
    """The flow header names what a refresh rebuilds."""
    if getattr(args, 'rebuild_global', False):
        return 'Rebuilding every workspace from scratch' if getattr(args, 'cold', False) else 'Refreshing every workspace'
    return f'Refreshing {workspace_root(args)}'


def require_registered(args):
    """The workspace a refresh works on, or the exit code of its refusal, already told.

    A refresh indexes only what `daecore add` added: a folder it merely runs in is never added.
    """
    from daecore.workspace.registry import load_registry
    from daecore.workspace.scope import (
        display_label,
        selector_argument,
        workspace_owning_path,
    )

    root = workspace_root(args)
    reg = load_registry()
    if reg is None or not reg.workspaces:
        report.no_workspace_registered(stream=sys.stderr)
        return exit_codes.FAILED
    registered = workspace_owning_path(reg, root)
    if registered is not None:
        if registered.disabled:
            label = display_label(registered, reg)
            token = selector_argument(registered, reg)
            term.state_notice(
                'Workspace is disabled',
                detail=f'{label} is excluded from indexing',
                action_label='enable',
                action=f'daecore enable {token}',
                stream=sys.stderr,
            )
            return exit_codes.DISABLED
        return registered

    term.step('fail', 'This folder is not a workspace', path=root, fix='daecore add', stream=sys.stderr)
    return exit_codes.FAILED
