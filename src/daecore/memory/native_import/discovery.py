"""Discover every catalogued provider's native-memory folders in one bounded pass."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol

from daecore.memory.native_import.claude import discover_claude
from daecore.memory.native_import.codex import discover_codex
from daecore.memory.native_import.contracts import NativeMemorySource
from daecore.memory.native_import.folder_scan import DiscoveryBudget
from daecore.memory.native_import.store_rules import STORE_RESOLVERS
from daecore.memory.native_providers import (
    NATIVE_MEMORY_PROVIDERS,
    SOURCE_CLAUDE,
    SOURCE_CODEX,
)


class _Discoverer(Protocol):
    def __call__(
        self,
        root: Path,
        *,
        include_empty: bool,
        registry: object | None,
        connections: Mapping[str, Mapping[str, Any]] | None,
        budget: DiscoveryBudget,
    ) -> list[NativeMemorySource]: ...


def discover_native_memory_sources(
    home_dir: Path | None = None,
    *,
    include_empty: bool = False,
    registry: object | None = None,
    connections: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[NativeMemorySource]:
    """Discover native-memory directories for every catalogued provider.

    ``connections`` says which source each known folder belongs to, for a caller that cannot use the saved ones.
    """
    root = home_dir or Path.home()
    sources: list[NativeMemorySource] = []
    budget = DiscoveryBudget.production()
    for provider in NATIVE_MEMORY_PROVIDERS:
        sources.extend(_DISCOVERERS[provider.kind](
            root,
            include_empty=include_empty,
            registry=registry,
            connections=connections,
            budget=budget,
        ))
    if include_empty:
        return sources
    return [source for source in sources if source.files]


# Where each catalog provider's storage is found. With the store rules, this
# registers exactly the providers the catalog lists.
_DISCOVERERS: dict[str, _Discoverer] = {
    SOURCE_CLAUDE: discover_claude,
    SOURCE_CODEX: discover_codex,
}
if not set(_DISCOVERERS) == set(STORE_RESOLVERS) == {provider.kind for provider in NATIVE_MEMORY_PROVIDERS}:
    raise RuntimeError('native-memory discovery must register exactly the catalog providers')
