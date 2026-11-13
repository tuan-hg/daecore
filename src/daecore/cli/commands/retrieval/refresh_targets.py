"""Resolve the workspace a refresh names and enforce its existing registration."""
from __future__ import annotations

import sys
from pathlib import Path

from daecore import exit_codes, term

from . import refresh_reporting as report


def workspace_root(args) -> Path:
    """Resolve the workspace root `refresh` acts on: an explicit internal
    override (the daemon convergence pass), else the invocation directory.
    Workspace policy itself comes from the configuration authority; the root
    only selects WHICH registered workspace the scoped refresh targets."""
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
    """Intake gate for `refresh`: refuse an unregistered or disabled workspace.

    A workspace daecore has never absorbed is not silently intaken into the
    shared global memory — nor built into a throwaway per-repo index — just
    because `refresh` ran in it. `absorb` is the deliberate, trust-gated intake
    verb (its confirm panel is the trust gate); `refresh` only re-indexes what
    has already been intaken.

    Returns the registered workspace entry to proceed, or the exit code to
    abort with (guidance already printed). Returning the entry rather than
    ``None`` is what keeps the scoped build's target and the header's name one
    resolved fact instead of two lookups that can disagree.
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
        # No registered workspace at all. `refresh` re-indexes what `absorb` (or
        # the confirm-gated `install`) has deliberately intaken; it does NOT
        # silently absorb the current directory. Refuse and point the operator
        # at the intake verb rather than building a throwaway per-repo index.
        report.no_workspace_registered(stream=sys.stderr)
        return exit_codes.FAILED
    # Running from a subdirectory carries the same workspace evidence as every
    # other request-local resolver. The deepest registered root owns it.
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

    from daecore.workspace.identity import default_display_name

    term.panel(
        'Workspace',
        [
            ('workspace', default_display_name(root)),
            ('root', str(root)),
        ],
        stream=sys.stderr,
    )
    term.step('fail', 'Workspace is not registered', stream=sys.stderr)
    term.fix_hint('daecore add <path>', stream=sys.stderr)
    return exit_codes.FAILED
