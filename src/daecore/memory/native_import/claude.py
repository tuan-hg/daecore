"""Find Claude Code's memory folders."""
from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from daecore import file_probe, file_read
from daecore.memory.consent import consent_state
from daecore.memory.native_import.claude_connections import place_folders
from daecore.memory.native_import.claude_projects import WorkspaceRoots
from daecore.memory.native_import.contracts import NativeMemorySource
from daecore.memory.native_import.folder_scan import (
    DiscoveryBudget,
    refresh_native_memory_source,
    safe_resolve,
)
from daecore.paths import claude_config_home
from daecore.workspace.identity import root_key

_MAX_CLAUDE_SETTINGS_BYTES = 4 * 1024 * 1024


def discover_claude(
    root: Path,
    *,
    include_empty: bool,
    registry: object | None = None,
    connections: Mapping[str, Mapping[str, Any]] | None = None,
    budget: DiscoveryBudget | None = None,
) -> list[NativeMemorySource]:
    claude_home = claude_config_home(root)
    budget = budget or DiscoveryBudget.production()
    folders = _memory_folders(claude_home / 'projects', budget)
    custom = _claude_custom_folder(claude_home, root)
    if custom is not None and root_key(custom) not in map(root_key, folders):
        folders.append(custom)
    connections = consent_state() if connections is None else connections
    placed = place_folders(folders, WorkspaceRoots.registered(registry), connections, shared=custom)
    sources = [refresh_native_memory_source(source, budget=budget) for source in placed]
    return [source for source in sources if source.files or include_empty]


def _claude_custom_folder(claude_home: Path, user_home: Path) -> Path | None:
    """Where user settings point Claude's memory, under the rules Claude applies to the value.

    The result is the real folder, so a linked one gives the same identities and
    file events as a plain one, and None when it is unset, invalid or out of reach.
    A dotfile manager often links the settings file itself, so that resolves too.
    """
    settings_path = safe_resolve(claude_home / 'settings.json')
    if settings_path is None:
        return None
    try:
        settings = json.loads(file_read.read_bounded_regular(
            settings_path, max_bytes=_MAX_CLAUDE_SETTINGS_BYTES,
        ))
    except (OSError, ValueError, RecursionError):
        return None
    value = settings.get('autoMemoryDirectory') if isinstance(settings, dict) else None
    if not isinstance(value, str) or not value or '\0' in value:
        return None
    if value.startswith(('~/', '~\\')):
        below = os.path.normpath(value[2:] or os.curdir)
        if below == os.curdir or below.split(os.sep)[0] == os.pardir:
            return None
        value = os.path.join(user_home, value[2:])
    folder = os.path.normpath(value).rstrip('/\\')
    if not os.path.isabs(folder) or len(folder) < 3 or folder.startswith('\\\\'):
        return None
    resolved = safe_resolve(Path(folder))
    try:
        return resolved if resolved is not None and file_probe.path_is_dir(resolved) else None
    except OSError:
        return None


def _memory_folders(projects_root: Path, budget: DiscoveryBudget) -> list[Path]:
    """The memory folder of each project Claude keeps one for."""
    if not file_probe.path_is_dir(projects_root):
        return []
    folders = [project_dir / 'memory' for project_dir in _project_dirs(projects_root, budget)]
    return [folder for folder in folders if file_probe.path_is_dir(folder)]


def _project_dirs(projects_root: Path, budget: DiscoveryBudget) -> list[Path]:
    budget.consume(projects_root, directories=1)
    folders = []
    with os.scandir(projects_root) as entries:
        for entry in entries:
            if entry.is_dir():
                budget.consume(projects_root, directories=1)
                folders.append(Path(entry.path))
            else:
                budget.consume(projects_root, files=1)
    return sorted(folders)
