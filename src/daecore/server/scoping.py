"""Workspace scoping for the MCP server's recall and memory surfaces.

Resolves WHERE a request's corpus reads are scoped. The answer comes from the
request itself — the working directory its transport stamped, or a selector the
caller passed — and from nowhere else. There is no installation-wide current
workspace, so two hosts talking to one daemon from two checkouts stay
independently scoped no matter which arrives first, retries, or reconnects.

Store-owned memory is installation-global under every corpus selection. A
workspace on a memory record is provenance, never containment and never ranking
evidence.

Singleton accessors (`_get_config`, `_get_searcher`, ...) and sibling scoping
helpers resolve through `daecore.server` at call time, so test-side assignments
patch the live binding these functions observe.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from daecore.workspace.scope import WorkspaceScope


@dataclass(frozen=True)
class CorpusWorkspaceSelection:
    """Discriminated corpus-membership selection.

    ``pinned`` carries the exact enabled registry membership, including an
    explicitly empty registry under ``all``. ``unresolved`` excludes corpus
    and carries its cause for the response notice. Global memory stays enabled.
    """

    state: Literal['pinned', 'unresolved']
    workspace_ids: tuple[str, ...] = ()
    reason: str | None = None
    # Named only when the reason is about one workspace in particular (a
    # disabled workspace the request landed inside), so the notice can say
    # which one to enable.
    display_name: str | None = None

    def __post_init__(self) -> None:
        if self.state not in ('pinned', 'unresolved'):
            raise ValueError('invalid corpus selection state')
        if self.state != 'pinned' and self.workspace_ids:
            raise ValueError(f'{self.state} corpus selection cannot carry ids')
        if self.state != 'unresolved' and self.reason is not None:
            raise ValueError(f'{self.state} corpus selection cannot carry a reason')
        if self.state != 'unresolved' and self.display_name is not None:
            raise ValueError(f'{self.state} corpus selection cannot carry a name')

    @classmethod
    def pinned(cls, *workspace_ids: str) -> CorpusWorkspaceSelection:
        return cls('pinned', tuple(workspace_ids))

    @classmethod
    def unresolved(
        cls, reason: str | None = None, display_name: str | None = None,
    ) -> CorpusWorkspaceSelection:
        return cls('unresolved', (), reason or 'no_request_root', display_name)


def _load_registry_or_none():
    from daecore.workspace.registry import load_registry_cached

    try:
        return load_registry_cached()
    except (OSError, ValueError):
        return None


def _resolve_request_workspace(cwd: str | None = None) -> WorkspaceScope:
    """The workspace this request belongs to, as a typed outcome.

    ``cwd`` is the working directory the transport stamped on the request
    (``params._meta.cwd`` for MCP, the process directory for a CLI call). A
    directory inside a registered root resolves to that workspace, deepest root
    first, so a call issued from a subdirectory still resolves. Anything else —
    absent, unreadable, outside every registered root, or inside a disabled
    workspace — is unresolved, and says which.

    Nothing else is consulted. A request that carries no usable root evidence
    is honestly unresolved rather than borrowed from another request, from the
    daemon's own directory, or from whatever was scoped last.
    """
    from daecore.workspace.scope import resolve_request_scope

    return resolve_request_scope(_load_registry_or_none(), cwd)


def _workspace_selection_for(workspace_ids, config):
    """Compile corpus scope without materializing one ID per indexed chunk."""
    from daecore.retrieval.selection import ChunkSelection

    if isinstance(workspace_ids, CorpusWorkspaceSelection):
        if workspace_ids.state == 'unresolved':
            return ChunkSelection.none()
        return ChunkSelection.workspaces(workspace_ids.workspace_ids)
    raise TypeError('corpus eligibility requires a resolved workspace selection')


def _resolve_workspace_ids(config, workspaces='current', *, cwd=None) -> CorpusWorkspaceSelection:
    """Resolve exact public names; current/all never borrow another request's scope."""
    import daecore.server as _s
    from daecore.workspace.scope import display_label

    if workspaces == 'current':
        scope = _s._resolve_request_workspace(cwd)
        if not scope.resolved:
            return CorpusWorkspaceSelection.unresolved(scope.reason, scope.display_name)
        return CorpusWorkspaceSelection.pinned(scope.workspace_id)
    if not (workspaces == 'all' or isinstance(workspaces, list | tuple) and workspaces
            and all(isinstance(name, str) and name.strip() for name in workspaces)):
        raise ValueError("workspaces must be 'current', 'all', or a nonempty list of exact public names")
    registry = _load_registry_or_none()
    if registry is None:
        raise ValueError('the workspace registry could not be read; run `daecore doctor`')
    if workspaces == 'all':
        return CorpusWorkspaceSelection.pinned(*(sorted(w.workspace_id for w in registry.enabled_workspaces())))
    if len(set(workspaces)) != len(workspaces):
        raise ValueError('workspace names must not repeat')
    ids = []
    for name in workspaces:
        matches = [entry for entry in registry.workspaces
                   if entry.display_name == name or display_label(entry, registry) == name]
        if len(matches) > 1:
            raise ValueError(f'ambiguous workspace {name!r}; use its exact public name from `daecore workspaces`')
        if not matches:
            raise ValueError(f'unknown workspace {name!r}; use its exact public name from `daecore workspaces`')
        if matches[0].disabled:
            raise ValueError(f'workspace {name!r} is disabled')
        ids.append(matches[0].workspace_id)
    return CorpusWorkspaceSelection.pinned(*sorted(set(ids)))
