"""Multi-workspace support: stable per-root identity, registry, request scope.

A *workspace* is one registered local root — a checkout, a linked worktree, or
a plain directory. `identity` mints its immutable `ws-<base32>` handle once and
collects Git facts as provenance; `registry` records every registered workspace
in `~/.daecore/config.toml`; `scope` answers which workspace a single request
belongs to. One `~/.daecore/index.db` holds every workspace's corpus, tagged by
`workspace_id`.

Nothing here remembers a "current" workspace between requests. Scope is a
property of the request that asked, not of the installation.
"""
from __future__ import annotations

from daecore.workspace.identity import (
    RootProvenance,
    WorkspaceIdentity,
    default_display_name,
    describe_root,
    is_workspace_id,
    mint_workspace_id,
    normalize_root,
    qualified_name,
    root_key,
    short_suffix,
)
from daecore.workspace.registry import (
    Registry,
    WorkspaceEntry,
    load_registry,
    register_workspace,
    registry_exists,
    registry_path,
    save_registry,
    set_workspace_disabled,
)
from daecore.workspace.scope import (
    AmbiguousWorkspaceError,
    WorkspaceScope,
    WorkspaceSelectorError,
    WorkspaceSuffixCollision,
    ambiguity_rows,
    command_argument,
    current_process_scope,
    display_label,
    resolve_request_scope,
    resolve_selector,
    selector_argument,
    workspace_at_root,
    workspace_owning_path,
    workspaces_under_root,
)

__all__ = [
    "AmbiguousWorkspaceError",
    "Registry",
    "RootProvenance",
    "WorkspaceEntry",
    "WorkspaceIdentity",
    "WorkspaceScope",
    "WorkspaceSelectorError",
    "WorkspaceSuffixCollision",
    "ambiguity_rows",
    "command_argument",
    "current_process_scope",
    "default_display_name",
    "describe_root",
    "display_label",
    "is_workspace_id",
    "load_registry",
    "mint_workspace_id",
    "normalize_root",
    "qualified_name",
    "register_workspace",
    "registry_exists",
    "registry_path",
    "resolve_request_scope",
    "resolve_selector",
    "selector_argument",
    "root_key",
    "save_registry",
    "set_workspace_disabled",
    "short_suffix",
    "workspace_at_root",
    "workspace_owning_path",
    "workspaces_under_root",
]
