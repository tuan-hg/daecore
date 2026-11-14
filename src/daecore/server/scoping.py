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
    # Named only when the reason is about one workspace in particular (a
    # disabled workspace the request landed inside, or the workspace a linked
    # worktree came from), so the notice can say which one to act on.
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
    directory inside a registered root resolves to that workspace, deepest root
    first, so a call issued from a subdirectory still resolves. Anything else —
    absent, unreadable, outside every registered root, or inside a disabled
    workspace — is unresolved, and says which.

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
    """Every registered workspace's public name by id; empty when the registry cannot be read."""
    from daecore.workspace.scope import display_label

    registry = load_registry_or_none()
    if registry is None:
        return {}
    return {entry.workspace_id: display_label(entry, registry) for entry in registry.workspaces}


def workspace_name(workspace_id: str | None, names: Mapping[str, str]) -> str | None:
    """How a reply names a workspace: by its public name, never its internal id.

    A removed workspace's id is the one name that still selects its retained
    memory, so it stands for itself; any other scope, such as an import
    source's, is no workspace.
    """
    from daecore.workspace.identity import is_workspace_id

    if workspace_id is None:
        return None
    if workspace_id in names:
        return names[workspace_id]
    return workspace_id if is_workspace_id(workspace_id) else None


def workspace_label(workspace_id: str) -> str:
    """How a message names one workspace: its public name, or its id when the registry cannot name it.

    A registry that waits for its rename refuses to be read; naming never fails the message.
    """
    from daecore.workspace.registry import RegistryRenameRequiredError

    try:
        names = workspace_names()
    except RegistryRenameRequiredError:
        return workspace_id
    return workspace_name(workspace_id, names) or workspace_id


def origin_workspace_names(origin_ids: Iterable[str | None], names: Mapping[str, str], *, include_single=False) -> list[str]:
    """Sorted origin labels; include a single label when no primary origin is known."""
    shown = sorted({name for origin in origin_ids if (name := workspace_name(origin, names)) is not None})
    return shown if len(shown) > 1 or include_single else []
