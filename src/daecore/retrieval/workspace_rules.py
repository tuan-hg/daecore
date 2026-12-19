"""A workspace as one policy describes it, as a sweep, a file's turn and a build all see it."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from daecore.config import SourceConfig


@dataclass(frozen=True)
class WorkspaceRules:
    """Where a workspace lies, its policy's digest, and the source each lane reads its files under: each declaration
    by its name, discovery under None."""

    workspace_id: str
    root: Path
    policy_sha256: str
    sources: Mapping[str | None, SourceConfig]

    @classmethod
    def under(cls, workspace_id: str, root: Path, policy) -> WorkspaceRules:
        return cls(workspace_id, Path(root), policy.policy_hash, workspace_sources(policy))


def workspace_sources(policy) -> dict[str | None, SourceConfig]:
    """The source each lane reads a workspace's files under: each declaration by its name, discovery under None."""
    sources = {source.name: source for source in policy.sources}
    if policy.discovery.enabled:
        sources[None] = SourceConfig('discovered', '.', origin='discovered', origin_subtype='convention')
    return sources


__all__ = ['WorkspaceRules', 'workspace_sources']
