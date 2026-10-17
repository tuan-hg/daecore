"""Canonical location resolution for the installation-global memory store."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

GLOBAL_MEMORY_STORE_ID = "default"


@dataclass(frozen=True)
class MemoryStoreLocation:
    """Resolved home, repository provenance, and canonical store directory."""

    home: Path
    store_dir: Path
    repo_root: Path | None


def memory_store_location_for_home(
    home: Path | str,
    *,
    repo_root: Path | None = None,
) -> MemoryStoreLocation:
    """Resolve the canonical store beneath an already-resolved Daecore home."""

    resolved_home = Path(home)
    return MemoryStoreLocation(
        home=resolved_home,
        store_dir=resolved_home / "projects" / GLOBAL_MEMORY_STORE_ID,
        repo_root=repo_root,
    )


def resolve_memory_store_location(config) -> MemoryStoreLocation:
    """Resolve the one canonical store from the config's memory root.

    The store lives beside that root under its home; neither the working
    directory nor a project id takes part.
    """

    memory_root = getattr(config, "memory_root", None)
    if memory_root is None:
        raise TypeError("MemoryStore requires a config with memory_root")
    repo_root = getattr(config, "repo_root", None)
    return memory_store_location_for_home(
        Path(memory_root).parent,
        repo_root=Path(repo_root) if repo_root is not None else None,
    )


__all__ = [
    "GLOBAL_MEMORY_STORE_ID",
    "MemoryStoreLocation",
    "memory_store_location_for_home",
    "resolve_memory_store_location",
]
