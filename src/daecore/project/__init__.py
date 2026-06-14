"""Multi-project support: stable project identity + the global registry.

A *project* is one absorbed workspace. `identity` derives a content-stable
`proj-<base32>` handle for a workspace root; `registry` records every
absorbed project in `~/.daecore/config.toml` and flips daecore into
global-index mode (one `~/.daecore/index.db` tagged by `project_id`).
"""
from __future__ import annotations

from daecore.project.identity import (
    ProjectIdentity,
    default_display_name,
    derive_project_id,
    identify_project,
)
from daecore.project.registry import (
    ProjectEntry,
    Registry,
    load_registry,
    registry_path,
)

__all__ = [
    "ProjectEntry",
    "ProjectIdentity",
    "Registry",
    "default_display_name",
    "derive_project_id",
    "identify_project",
    "load_registry",
    "registry_path",
]
