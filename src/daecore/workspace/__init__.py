"""Multi-workspace support: stable workspace identity + the global registry.

A *workspace* is one absorbed workspace. `identity` derives a content-stable
`ws-<base32>` handle for a workspace root; `registry` records every
absorbed workspace in `~/.daecore/config.toml` and flips daecore into
global-index mode (one `~/.daecore/index.db` tagged by `workspace_id`).
"""
from __future__ import annotations

from daecore.workspace.identity import (
    WorkspaceIdentity,
    default_display_name,
    derive_workspace_id,
    identify_workspace,
)
from daecore.workspace.registry import (
    Registry,
    WorkspaceEntry,
    active_workspace_path,
    clear_active_workspace,
    load_registry,
    read_active_workspace,
    register_workspace,
    registry_exists,
    registry_path,
    save_registry,
    set_workspace_disabled,
    write_active_workspace,
)

__all__ = [
    "WorkspaceEntry",
    "WorkspaceIdentity",
    "Registry",
    "default_display_name",
    "derive_workspace_id",
    "identify_workspace",
    "load_registry",
    "register_workspace",
    "registry_exists",
    "registry_path",
    "save_registry",
    "set_workspace_disabled",
    "active_workspace_path",
    "read_active_workspace",
    "write_active_workspace",
    "clear_active_workspace",
]
