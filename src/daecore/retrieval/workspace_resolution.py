"""Workspace declarations for refresh diagnostics and registration checks for served file turns."""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import TYPE_CHECKING

from daecore.config import Config, SourceConfig

if TYPE_CHECKING:
    pass

@dataclasses.dataclass(frozen=True)
class ConfiguredSource:
    """One effective source rule with its workspace provenance."""

    workspace_id: str
    workspace_name: str
    root_path: Path
    source: SourceConfig


def configured_source_entries(config: Config) -> tuple[ConfiguredSource, ...]:
    """The declarations currently configured for a refresh, for its empty-result diagnostic."""
    from daecore.config import load_authority_document, resolve_workspace_policy
    from daecore.workspace.registry import load_registry

    if not config.is_global:
        root = Path(config.repo_root)
        return tuple(ConfiguredSource(config.workspace_id or '', config.workspace_id or root.name, root, source)
                     for source in config.sources)
    document = load_authority_document()
    return tuple(ConfiguredSource(entry.workspace_id, entry.display_name, Path(entry.root_path), source)
                 for entry in load_registry().enabled_workspaces()
                 for source in resolve_workspace_policy(document, entry.workspace_id).sources)


def serving_workspace_ids() -> tuple[str, ...]:
    """The registry's current serving membership for observations of the index."""
    from daecore.workspace.registry import load_registry_cached

    return tuple(entry.workspace_id for entry in load_registry_cached().serving_workspaces())


def available_workspace_policy(config: Config):
    """Read the current corpus policy only while this registration still serves the caller's root."""
    from daecore.config import load_authority_document, resolve_workspace_policy
    from daecore.workspace.identity import root_key
    from daecore.workspace.registry import load_registry

    entry = load_registry().get(config.workspace_id)
    if (entry is None or entry.disabled or entry.availability != 'available'
            or root_key(entry.root_path) != root_key(config.repo_root)):
        return None
    return resolve_workspace_policy(load_authority_document(), entry.workspace_id)


def policy_inputs(config: Config) -> tuple | None:
    """What :func:`available_workspace_policy` reads, to compare with an earlier read without reading it again: the
    caller's configuration and both files' identity, size and times. None while a file is missing."""
    from daecore.config import authority_config_path
    from daecore.workspace.registry import registry_path

    try:
        found = [path.stat() for path in (registry_path(), authority_config_path())]
    except OSError:
        return None
    return config, *((info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns) for info in found)
