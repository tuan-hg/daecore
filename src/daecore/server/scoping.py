"""Workspace scoping for the MCP server's recall and memory surfaces.

Resolves WHERE a request's corpus reads are scoped. The answer comes from the
request itself — the working directory its transport stamped, or a selector the
caller passed — and from nowhere else. There is no installation-wide current
workspace, so two hosts talking to one daemon from two checkouts stay
independently scoped no matter which arrives first, retries, or reconnects.

Store-owned memory is installation-global under every corpus selection. A
workspace on a memory record is provenance, never containment and never ranking
evidence.

"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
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
    # A disabled or unavailable workspace named by a refusal.
    display_name: str | None = None
    # A successful current selection through a linked worktree.
    checkout_name: str | None = None

    def __post_init__(self) -> None:
        if self.state not in ('pinned', 'unresolved'):
            raise ValueError('invalid corpus selection state')
        if self.state != 'pinned' and self.workspace_ids:
            raise ValueError(f'{self.state} corpus selection cannot carry ids')
        if self.state != 'unresolved' and self.reason is not None:
            raise ValueError(f'{self.state} corpus selection cannot carry a reason')
        if self.state != 'unresolved' and self.display_name is not None:
            raise ValueError(f'{self.state} corpus selection cannot carry a name')
        if self.checkout_name is not None and len(self.workspace_ids) != 1:
            raise ValueError('a worktree selects exactly one checkout')

    @classmethod
    def pinned(cls, *workspace_ids: str) -> CorpusWorkspaceSelection:
        return cls('pinned', tuple(workspace_ids))

    @classmethod
    def unresolved(
        cls, reason: str | None = None, display_name: str | None = None,
    ) -> CorpusWorkspaceSelection:
        return cls('unresolved', (), reason or 'no_request_root', display_name)

    def predicate(self):
        """Compile membership without materializing one ID per indexed chunk."""
        from daecore.retrieval.selection import ChunkSelection

        if self.state == 'unresolved':
            return ChunkSelection.none()
        return ChunkSelection.workspaces(self.workspace_ids)


def load_registry_or_none():
    from daecore.workspace.registry import RegistryRenameRequiredError, load_registry_cached

    try:
        return load_registry_cached()
    except RegistryRenameRequiredError:
        raise  # an unrenamed registry refuses; it must never read as "no workspace"
    except (OSError, ValueError):
        return None


def memory_only_home() -> bool:
    """Whether the workspace registry was read and holds no workspace.

    Memory alone is the normal setup there. A registry that cannot be read,
    or one that must be renamed first, is not known to be empty.
    """
    try:
        registry = load_registry_or_none()
    except Exception:  # noqa: BLE001 - an unread registry is not known to be empty
        return False
    return registry is not None and not registry.workspaces


def resolve_request_workspace(cwd: str | None = None) -> WorkspaceScope:
    """The workspace this request belongs to, as a typed outcome.

    ``cwd`` is the working directory the transport stamped on the request
    (``params._meta.cwd`` for MCP, the process directory for a CLI call). A
    directory selects the deepest registered workspace or a verified linked
    worktree below it. Otherwise the request is unresolved, and says why.

    Nothing else is consulted. A request that carries no usable root evidence
    is honestly unresolved rather than borrowed from another request, from the
    daemon's own directory, or from whatever was scoped last.
    """
    from daecore.workspace.scope import resolve_request_scope

    return resolve_request_scope(load_registry_or_none(), cwd)


class WorkspaceRegistryUnavailable(ValueError):
    """The workspace registry cannot be read: Daecore's fault, not the request's."""

    code = 'workspace_registry_unavailable'

    def __init__(self, message: str = 'the workspace registry could not be read; run `daecore doctor`') -> None:
        super().__init__(message)


def require_registry():
    """The workspace registry, for a read that cannot answer without it."""
    registry = load_registry_or_none()
    if registry is None:
        raise WorkspaceRegistryUnavailable()
    return registry


def current_selection(scope: WorkspaceScope) -> CorpusWorkspaceSelection:
    """The corpus a request's own workspace selects.

    A readable, empty registry is a memory-only setup, not a request that
    missed its workspace, so it selects no workspace without a cause to report.
    """
    if scope.reason == 'no_workspaces_registered':
        return CorpusWorkspaceSelection.pinned()
    if not scope.resolved:
        return CorpusWorkspaceSelection.unresolved(scope.reason, scope.display_name)
    if scope.from_worktree:
        return CorpusWorkspaceSelection('pinned', (scope.workspace_id,), checkout_name=scope.display_name)
    return CorpusWorkspaceSelection.pinned(scope.workspace_id)


def enabled_workspace_names(registry) -> tuple[str, ...]:
    """The public names a request can select, sorted."""
    from daecore.workspace.scope import display_label

    return tuple(sorted(display_label(entry, registry) for entry in registry.serving_workspaces()))


def resolve_workspace_selection(workspaces='current', *, cwd=None) -> CorpusWorkspaceSelection:
    """Resolve exact public names; current/all never borrow another request's scope."""

    from daecore.server.refusals import InvalidField
    from daecore.workspace.scope import display_label, named_workspaces

    if workspaces == 'current':
        return current_selection(resolve_request_workspace(cwd))
    if not (workspaces == 'all' or isinstance(workspaces, list | tuple) and workspaces
            and all(isinstance(name, str) and name.strip() for name in workspaces)):
        raise InvalidField('workspaces', "workspaces must be 'current', 'all', or a nonempty list of exact public names")
    registry = require_registry()
    if workspaces == 'all':
        return CorpusWorkspaceSelection.pinned(*(sorted(w.workspace_id for w in registry.serving_workspaces())))
    if len(set(workspaces)) != len(workspaces):
        raise InvalidField('workspaces', 'workspace names must not repeat')
    ids = []
    # A refusal names the list position, never the text sent, and the names that would work.
    enabled = named_workspaces(enabled_workspace_names(registry))
    for index, name in enumerate(workspaces):
        field = f'workspaces[{index}]'
        matches = [entry for entry in registry.workspaces
                   if entry.display_name == name or display_label(entry, registry) == name]
        if len(matches) > 1:
            exact = named_workspaces(tuple(sorted(display_label(entry, registry) for entry in matches)))
            raise InvalidField(field, f'{field} names more than one workspace; use an exact public name: {exact}')
        if not matches:
            raise InvalidField(field, f'{field} names no workspace; enabled workspaces: {enabled}')
        if matches[0].disabled:
            raise InvalidField(field, f'{field} names a disabled workspace; enabled workspaces: {enabled}')
        if matches[0].availability != 'available':
            raise InvalidField(field, f'{field} names a workspace that is unavailable or waiting for refresh')
        ids.append(matches[0].workspace_id)
    return CorpusWorkspaceSelection.pinned(*sorted(set(ids)))


def workspace_names() -> dict[str, str]:
    """Name registered folders without acquiring a canonical reader."""
    from daecore.workspace.project_links import ProjectView

    return ProjectView(load_registry_or_none()).labels


def workspace_name(workspace_id: str | None, names: Mapping[str, str]) -> str | None:
    from daecore.workspace.project_links import project_label

    return project_label(workspace_id, names)


def workspace_label(workspace_id: str) -> str:
    from daecore.workspace.project_links import UNKNOWN_PROJECT
    from daecore.workspace.registry import RegistryRenameRequiredError

    try:
        return workspace_name(workspace_id, workspace_names()) or UNKNOWN_PROJECT
    except RegistryRenameRequiredError:
        return UNKNOWN_PROJECT


def origin_workspace_names(origin_ids: Iterable[str | None], names: Mapping[str, str], *, include_single=False) -> list[str]:
    """Sorted origin labels; include a single label when no primary origin is known."""
    # Known aliases share one qualified label. Different lost origins still count separately.
    known = set()
    unknown = []
    for origin in set(origin_ids):
        label = workspace_name(origin, names)
        if label is not None:
            if origin in names:
                known.add(label)
            else:
                unknown.append(label)
    shown = sorted((*known, *unknown))
    return shown if len(shown) > 1 or include_single else []
