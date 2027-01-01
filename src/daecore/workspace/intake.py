"""What ``daecore add`` is about to do with a folder: register it, resume it, move a workspace there, or nothing.

Add previews the exact plan for approval. Applying it composes the workspace's settings again under the registry
and settings writer locks (``intake_settings``).
"""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path, PurePath
from typing import Any, Literal

from daecore import file_probe
from daecore.time_utils import utc_now
from daecore.workspace.intake_settings import (
    ReviewLines,
    prospective_workspace_policy,
    settings_change,
    settings_sha256,
)


@dataclass(frozen=True)
class WorkspaceIntakePlan:
    """Immutable workspace-registration and indexing action plan. ``approval`` holds the files it indexes."""

    entry: Any
    target_index: Path
    is_update: bool
    workspace_config: Any
    approval: Any
    authority_path: Path
    authority_hash: str | None
    registry: Any
    review: ReviewLines | None = None

    @property
    def document_count(self) -> int:
        return len(self.approval.selection.files)

    @property
    def source_count(self) -> int:
        """How many sources hold those files: each declaration, and discovery."""
        return len({(lane, name) for lane, name, _, _ in self.approval.selection.files.values()})

    @property
    def unread(self) -> tuple:
        """The folders and names the listing could not read, which the build leaves out."""
        return self.approval.selection.unread

    @property
    def documents(self) -> list[str]:
        """The files' paths in the workspace, folder by folder."""
        return sorted(self.approval.selection.files, key=PurePath)

    def excluding(self, patterns, flagged) -> WorkspaceIntakePlan | None:
        """Bind the preview's narrower policy and listing to the same new registration."""
        from daecore.config import load_authority
        from daecore.retrieval.build.workspaces import WorkspaceApproval

        if self.is_update:
            raise ValueError('review lines belong to a new workspace stanza')
        review = ReviewLines(tuple(patterns), self.entry.added_at[:10])
        authority = load_authority('exact')
        workspace = _candidate(self.workspace_config, self.entry, authority, review.patterns)
        approval = WorkspaceApproval.listed(workspace)
        current = WorkspaceApproval.listed(_candidate(self.workspace_config, self.entry, authority))
        if {current.root_identity, approval.root_identity} != {self.approval.root_identity}:
            raise ValueError('workspace directory changed during the document review')
        kept, listed = approval.selection.files, self.approval.selection.files
        if current.selection.files.keys() - kept.keys() != flagged or listed.keys() - kept.keys() != flagged:
            return None
        # A concurrent arrival was never in the original offer. Leave it for the next sync.
        selection = replace(approval.selection, files={key: kept[key] for key in kept if key in listed})
        return replace(self, workspace_config=workspace.config, approval=replace(approval, selection=selection),
                       review=review)


@dataclass(frozen=True)
class UnchangedIntake:
    entry: Any
    detail: str
    complete: bool = True
    nothing_to_index: bool = False


class WorkspaceIntakeDisabled(ValueError):
    """A registered root cannot be indexed until it is enabled."""


def _require_enabled(entry, registry) -> None:
    from daecore.workspace.scope import selector_argument

    if entry.disabled:
        raise WorkspaceIntakeDisabled(f'Workspace is disabled: {entry.display_name}; run daecore enable {selector_argument(entry, registry)}')


def resolve_intake(path=None, *, separate=False):
    """Resolve the registration, file list and policy covered by one intake approval.

    A folder that is or looks like a registered workspace's own, moved, resolves to that move. A plan with a
    ``likeness`` needs a person's answer, and ``separate`` is the answer that it is another folder.
    """
    from daecore.config import load_config
    from daecore.workspace.filesystem import root_identity
    from daecore.workspace.identity import normalize_root
    from daecore.workspace.reattach import plan_reattach
    from daecore.workspace.recovery import require_settled_configuration
    from daecore.workspace.registry import load_registry
    from daecore.workspace.scope import workspace_at_root

    require_settled_configuration()
    registry = load_registry()
    root = normalize_root(path or Path.cwd())
    registered = workspace_at_root(registry, root)
    present = file_probe.path_is_dir(root)
    if registered and registered.root_identity and present and root_identity(root) != registered.root_identity:
        return plan_reattach(registry, registered.workspace_id, str(root))
    if not present:
        raise ValueError(f'{root} is not a directory; choose an existing workspace directory')
    if registered:
        return _registered_folder(registry, registered)
    if move := _moved_here(registry, root, separate=separate):
        return move
    config = load_config()
    return _plan(registry, _new_entry(registry, root, config), config, is_update=False)


def _registered_folder(registry, entry) -> UnchangedIntake | WorkspaceIntakePlan:
    """Finish the first indexing of a folder that is already added, when it still has any to do."""
    from daecore.config import load_config
    from daecore.workspace.scope import display_label

    _require_enabled(entry, registry)
    publication = workspace_publication(entry)
    if publication == 'complete':
        # An older publication does not make a workspace that is still catching up complete.
        complete = entry.availability == 'available'
        return UnchangedIntake(
            entry,
            f'{display_label(entry, registry)} is already registered' if complete else 'corpus catch-up is pending',
            complete,
        )
    plan = _plan(registry, entry, load_config(), is_update=True)
    # Even an empty selection must replace an interrupted first publication.
    if publication is None and not plan.document_count:
        return UnchangedIntake(entry, f'{entry.display_name} is already registered; there is still nothing to index',
                               nothing_to_index=True)
    return plan


def _moved_here(registry, root: Path, *, separate: bool):
    """The move this unregistered folder is evidence of, if any. Refuses a folder inside or around a workspace."""
    from daecore.workspace.identity import normalize_root
    from daecore.workspace.moved_folder import moved_workspace
    from daecore.workspace.reattach import plan_reattach
    from daecore.workspace.scope import (
        display_label,
        workspace_owning_path,
        workspaces_under_root,
    )

    container = workspace_owning_path(registry, root)
    if container is not None:
        raise ValueError(f'this path is inside a registered workspace: {display_label(container, registry)} ({normalize_root(container.root_path)}); '
                         'use its registered root or move this directory outside it')
    moved = None if separate else moved_workspace(registry, root)
    if moved is not None:
        workspace_id, likeness = moved
        _require_enabled(registry.get(workspace_id), registry)
        return replace(plan_reattach(registry, workspace_id, str(root)), likeness=likeness)
    if swallowed := workspaces_under_root(registry, root):
        raise ValueError('this path contains registered workspaces: ' + ', '.join(display_label(w, registry) for w in swallowed))
    return None


def _new_entry(registry, root: Path, config):
    from daecore.workspace.filesystem import root_identity
    from daecore.workspace.identity import (
        default_display_name,
        describe_root,
        mint_workspace_id,
    )
    from daecore.workspace.project_membership import read_projects
    from daecore.workspace.registry import WorkspaceEntry

    retained = read_projects(registry, config=config)
    return WorkspaceEntry(
        workspace_id=mint_workspace_id(retained.registered.keys() | retained.descriptors.keys()),
        display_name=default_display_name(root), root_path=str(root), git_remote=describe_root(root).git_remote,
        added_at=utc_now().strftime('%Y-%m-%dT%H:%M:%SZ'), root_identity=root_identity(root),
    )


def _plan(registry, entry, config, *, is_update: bool) -> WorkspaceIntakePlan:
    """List the folder's files under the rules its settings give it."""
    from daecore.config import authority_config_path, load_authority
    from daecore.retrieval.build.workspaces import WorkspaceApproval
    from daecore.workspace.config_transaction import read_if_present

    authority_path = authority_config_path()
    payload = read_if_present(authority_path)
    workspace = _candidate(config, entry, load_authority('exact'))
    return WorkspaceIntakePlan(
        entry=entry, target_index=Path(config.index_path), is_update=is_update, workspace_config=workspace.config,
        approval=WorkspaceApproval.listed(workspace), authority_path=authority_path,
        authority_hash=settings_sha256(payload), registry=registry,
    )


def _candidate(config, entry, document, ignore_patterns: tuple[str, ...] = ()):
    from daecore.retrieval.build.workspaces import CandidateWorkspace

    policy = prospective_workspace_policy(document, entry.workspace_id, ignore_patterns)
    return CandidateWorkspace.from_policy(config, entry, policy)


def workspace_publication(entry: Any) -> Literal['queued', 'partial', 'complete'] | None:
    """Distinguish an interrupted first indexing from an empty registration: ``queued`` before any of its files can be
    searched, ``partial`` after.

    A missing or unreadable publication is deliberately treated as unfinished:
    repeating ``add`` must retry the build instead of reporting a false
    success. The index build remains the authority that explains any real
    failure once the operator approves that retry.
    """
    try:
        from daecore.config import load_config
        from daecore.retrieval.due_files import has_passages
        from daecore.storage.index import connections, file_ledger

        with closing(connections.open_db_readonly(load_config().index_path, require_current_schema=True,
                                                  allow_wal=True, metadata_only=True)) as conn:
            row = file_ledger.read_workspace(conn, entry.workspace_id)
            if row is None or row.policy_sha256 is None:
                return None
            if not file_ledger.initial_indexing(conn, (entry.workspace_id,)):
                return 'complete'
            return 'partial' if has_passages(conn, entry.workspace_id) else 'queued'
    except Exception:  # noqa: BLE001 - uncertainty must resume, never skip, repair
        return None


def validate_intake_plan(plan: WorkspaceIntakePlan) -> str | None:
    """Revalidate the identity, registry and config the approval covered.

    The approved list bounds this build. Its selected files are read at build time.
    """
    from daecore.config import authority_config_path
    from daecore.workspace.config_transaction import read_if_present
    from daecore.workspace.filesystem import root_identity
    from daecore.workspace.registry import load_registry

    if authority_config_path().resolve() != plan.authority_path.resolve():
        return "Daecore's folder moved since the review"
    if plan.entry.root_identity and root_identity(Path(plan.entry.root_path)) != plan.entry.root_identity:
        return 'the folder was replaced since the review'
    if changed := _ownership_change(plan):
        return changed
    try:
        payload = read_if_present(plan.authority_path)
    except OSError as exc:
        return f'could not validate workspace config: {exc}'
    if changed := settings_change(payload, plan.authority_hash):
        return changed
    try:
        return None if load_registry() == plan.registry else 'the workspace list changed since the review'
    except (OSError, ValueError) as exc:
        return f'could not revalidate workspace registry: {exc}'


def _ownership_change(plan: WorkspaceIntakePlan) -> str | None:
    """Identity is never re-derived: it was minted for this root (new intake) or read from the registry (repeat
    intake). What must still hold is that the root's ownership has not changed under the plan."""
    from daecore.workspace.scope import workspace_at_root

    owner = workspace_at_root(plan.registry, plan.entry.root_path)
    if plan.is_update:
        same = owner is not None and owner.workspace_id == plan.entry.workspace_id
        return None if same else "this folder's registration changed since the review"
    return None if owner is None else 'another command added this folder since the review'


def rebuild_registered_workspace(workspace_id: str) -> dict:
    """Build a moved workspace against its newly registered root."""
    from daecore.config import load_config
    from daecore.retrieval.rebuild import rebuild_index
    from daecore.workspace.registry import load_registry

    return rebuild_index(load_config(), load_registry(), workspace_id=workspace_id)


__all__ = [
    'UnchangedIntake',
    'WorkspaceIntakeDisabled',
    'WorkspaceIntakePlan',
    'rebuild_registered_workspace',
    'resolve_intake',
    'validate_intake_plan',
    'workspace_publication',
]
