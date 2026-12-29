"""Find Codex's memory folders, one for each store layout it keeps."""
from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from daecore import file_probe
from daecore.memory.native_import.contracts import NativeMemorySource
from daecore.memory.native_import.folder_scan import (
    DiscoveryBudget,
    refresh_native_memory_source,
)
from daecore.memory.native_import.store_rules import CODEX_STORES
from daecore.memory.native_providers import SOURCE_CODEX


def discover_codex(
    root: Path,
    *,
    include_empty: bool,
    registry: object | None = None,
    connections: Mapping[str, Mapping[str, Any]] | None = None,
    budget: DiscoveryBudget | None = None,
) -> list[NativeMemorySource]:
    # Codex keeps one store for every project, so there is nothing to place.
    del registry, connections
    override = os.environ.get('CODEX_HOME')
    codex_home = Path(override).expanduser() if override else root / '.codex'
    # Codex versions its store by folder, so a new sibling is a new layout.
    folders = sorted(path.name for path in file_probe.path_glob(codex_home, 'memories*/'))
    sources = []
    for name in folders:
        if name not in CODEX_STORES:
            continue
        source = refresh_native_memory_source(_codex_source(codex_home, name), budget=budget)
        if source.files or include_empty:
            sources.append(source)
    unknown = tuple(f'{name}/' for name in folders if name not in CODEX_STORES)
    if not unknown:
        return sources
    if sources:
        first = sources[0]
        sources[0] = replace(first, unrecognized=tuple(sorted({*first.unrecognized, *unknown})))
        return sources
    # Codex keeps nothing Daecore can read, which is the case most worth naming.
    return [replace(_codex_source(codex_home, unknown[0].rstrip('/')), unrecognized=unknown)]


def _codex_source(codex_home: Path, name: str) -> NativeMemorySource:
    return NativeMemorySource(
        kind=SOURCE_CODEX,
        path=codex_home / name,
        files=(),
        workspace_id=None,
        consent_key=f'imported:{SOURCE_CODEX}',
        # The first store's records predate segments and keep their identity.
        segment_key='' if name == 'memories' else name,
    )
