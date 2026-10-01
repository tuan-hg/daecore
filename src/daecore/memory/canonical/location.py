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


def resolve_memory_store_location(config_or_root) -> MemoryStoreLocation:
    """Resolve the one canonical store without consulting cwd or project ids."""

    memory_root = getattr(config_or_root, "memory_root", None)
    repo_root_value = getattr(config_or_root, "repo_root", None)
    if memory_root is not None:
        home = Path(memory_root).parent
        repo_root = Path(repo_root_value) if repo_root_value is not None else None
    else:
        if repo_root_value is None and not hasattr(config_or_root, "memory_root"):
            repo_root_value = config_or_root
        if repo_root_value is None:
            raise TypeError(
                "MemoryStore requires either memory_root or repo_root on the config"
            )
        repo_root = Path(repo_root_value)
        home = repo_root / ".daecore"
    return memory_store_location_for_home(
        home,
        repo_root=repo_root,
    )


__all__ = [
    "GLOBAL_MEMORY_STORE_ID",
    "MemoryStoreLocation",
    "memory_store_location_for_home",
    "resolve_memory_store_location",
]
