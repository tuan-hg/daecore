"""One added workspace as the workspace list holds it, and all of them as one value."""
from __future__ import annotations

import hashlib
import math
import os
from dataclasses import dataclass, replace
from pathlib import Path

from daecore.workspace.filesystem import parse_root_identity, root_identity
from daecore.workspace.identity import (
    mint_workspace_source_ref,
    reject_workspace_source_ref_collisions,
    reject_workspace_suffix_collisions,
    root_key,
    short_suffix,
    validate_workspace_source_ref,
)
from daecore.workspace.scope import workspace_owning_path

REGISTRY_VERSION = 3
REGISTRY_SIGNATURE_VERSION = 1
_AVAILABILITY = ('available', 'missing', 'inaccessible', 'catchup', 'removing')


@dataclass(frozen=True)
class WorkspaceEntry:
    """One added workspace.

    ``root_path`` is held as it is stored, with a forward slash for this platform's separator, so an entry read back
    equals the one that was saved. Every check for a change since a plan was approved relies on that. A backslash
    that separates nothing here is an ordinary character of a name and stays.
    """

    workspace_id: str
    display_name: str
    root_path: str
    git_remote: str | None = None
    added_at: str = ''
    # A disabled workspace acts as if it were not added: no search, watch or refresh covers it. Outside signature(),
    # because the switch changes neither which workspaces there are nor what was indexed.
    disabled: bool = False
    # Minted once with the identity. A rename or a move changes only the display name.
    source_ref: str = ''
    # The last look at the folder. It is independent of the switch above and outside signature(). An older entry gets
    # its folder's identity at the first good look.
    availability: str = 'available'
    missing_since: float = 0.0
    root_identity: str = ''
    availability_revision: int = 0

    def __post_init__(self) -> None:
        self._check_observation()
        if self.root_path:
            object.__setattr__(self, 'root_path', str(Path(self.root_path)).replace(os.sep, '/'))
        if not self.source_ref and self.workspace_id and self.display_name:
            object.__setattr__(self, 'source_ref', mint_workspace_source_ref(self.display_name, self.workspace_id))
        if self.source_ref:
            validate_workspace_source_ref(self.source_ref, self.workspace_id)

    def _check_observation(self) -> None:
        if self.availability not in _AVAILABILITY:
            raise ValueError('workspace availability is invalid')
        if not _counts(self.missing_since, int, float) or not math.isfinite(self.missing_since):
            raise ValueError('workspace missing_since must be a finite nonnegative timestamp')
        if not isinstance(self.root_identity, str):
            raise ValueError('workspace root_identity must be a string')
        if self.root_identity:
            parse_root_identity(self.root_identity)
        if not _counts(self.availability_revision, int):
            raise ValueError('workspace availability_revision must be a nonnegative integer')

    def root_identity_matches(self) -> bool:
        """Whether the folder at the registered path is still the recorded one, if that is known."""
        return not self.root_identity or (
            parse_root_identity(root_identity(Path(self.root_path))) == parse_root_identity(self.root_identity))


def _counts(value: object, *kinds: type) -> bool:
    """Whether this is a number from zero up of exactly one of these types, so never a bool."""
    return type(value) in kinds and value >= 0


@dataclass(frozen=True)
class Registry:
    """Every added workspace, ordered by ``workspace_id`` as the list is written, so equal lists are equal values."""

    workspaces: tuple[WorkspaceEntry, ...] = ()
    registry_version: int = REGISTRY_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, 'workspaces', tuple(sorted(self.workspaces, key=lambda entry: entry.workspace_id)))

    def get(self, workspace_id: str) -> WorkspaceEntry | None:
        return next((entry for entry in self.workspaces if entry.workspace_id == workspace_id), None)

    def same_registrations(self, other: Registry) -> bool:
        """Whether both hold the same registrations, whatever was seen of the folders meanwhile."""
        if self.registry_version != other.registry_version or len(self.workspaces) != len(other.workspaces):
            return False
        return all(map(_same_registration, self.workspaces, other.workspaces))

    def workspace_for_path(self, abs_path: str | Path) -> WorkspaceEntry | None:
        """The workspace whose folder holds ``abs_path``, the deepest one when workspaces are nested. A disabled one
        still owns its files."""
        return workspace_owning_path(self, abs_path)

    def enabled_workspaces(self) -> tuple[WorkspaceEntry, ...]:
        """The workspaces that search, watching and indexing cover."""
        return tuple(entry for entry in self.workspaces if not entry.disabled)

    def serving_workspaces(self) -> tuple[WorkspaceEntry, ...]:
        """The enabled workspaces whose folder was there at the last look. This never looks again."""
        return tuple(entry for entry in self.enabled_workspaces() if entry.availability == 'available')

    def signature(self) -> str:
        """Identify which workspaces there are and where, as part of the index's ``config_hash``.

        The rules for a workspace's files have hashes of their own. The Git remote is left out: pointing ``origin``
        elsewhere changes nothing that was indexed.
        """
        material = '|'.join(f'{entry.workspace_id}::{root_key(entry.root_path)}' for entry in self.workspaces)
        return hashlib.sha256(f'v{REGISTRY_SIGNATURE_VERSION}|{material}'.encode()).hexdigest()[:16]


def _same_registration(one: WorkspaceEntry, other: WorkspaceEntry) -> bool:
    """A folder identity that both entries know must agree. A first look may have filled in one that was empty."""
    if one.root_identity and other.root_identity and one.root_identity != other.root_identity:
        return False
    return _as_observed(one, other) == other


def _as_observed(entry: WorkspaceEntry, seen: WorkspaceEntry) -> WorkspaceEntry:
    """``entry`` with what ``seen`` holds of the folder."""
    return replace(entry, availability=seen.availability, missing_since=seen.missing_since,
                   root_identity=seen.root_identity, availability_revision=seen.availability_revision)


def workspace_entries_equivalent(left: WorkspaceEntry, right: WorkspaceEntry) -> bool:
    """Compare two entries, their folders as the platform compares paths."""
    if root_key(left.root_path) != root_key(right.root_path):
        return False
    return (replace(left, root_path=right.root_path, git_remote=left.git_remote or None)
            == replace(right, git_remote=right.git_remote or None))


def project_registry_with_entry(current: Registry, entry: WorkspaceEntry) -> tuple[Registry, WorkspaceEntry]:
    """The list once ``entry`` is added or replaced, and the entry as that list holds it.

    A workspace that is already there keeps what was seen of its folder, because only a finished build may open it to
    search again. It also stays disabled: only ``daecore enable`` brings it back.
    """
    existing = current.get(entry.workspace_id)
    if existing is not None:
        entry = replace(_as_observed(entry, existing), disabled=existing.disabled or entry.disabled)
    kept = tuple(item for item in current.workspaces if item.workspace_id != entry.workspace_id)
    return replace(current, workspaces=(*kept, entry)), entry


def validate_registry_integrity(registry: Registry) -> None:
    """Refuse incomplete or colliding entries. No folder is contacted: one that is offline can hang."""
    if registry.registry_version != REGISTRY_VERSION:
        raise ValueError(f'workspace registry writes require version {REGISTRY_VERSION}, not {registry.registry_version}')
    entries = registry.workspaces
    if len({entry.workspace_id for entry in entries}) != len(entries):
        raise ValueError('workspace registry contains a duplicate workspace identity')
    owners: dict[str, str] = {}
    for entry in entries:
        _check_complete(entry)
        _claim_root(entry, owners)
    reject_workspace_source_ref_collisions([(entry.source_ref, entry.workspace_id) for entry in entries])
    reject_workspace_suffix_collisions([(short_suffix(entry.workspace_id), entry.workspace_id) for entry in entries])


def is_text(value: object) -> bool:
    return isinstance(value, str) and bool(value)


def _claim_root(entry: WorkspaceEntry, owners: dict[str, str]) -> None:
    owner = owners.setdefault(root_key(entry.root_path), entry.workspace_id)
    if owner != entry.workspace_id:
        raise ValueError(f'workspace root {entry.root_path!r} belongs to both {owner!r} and {entry.workspace_id!r}')


def _check_complete(entry: WorkspaceEntry) -> None:
    for field in ('workspace_id', 'display_name', 'root_path', 'source_ref'):
        if not is_text(getattr(entry, field)):
            raise ValueError(f'workspace registry entry requires a non-empty {field}')
    if not isinstance(entry.git_remote, str | None):
        raise ValueError('workspace registry git_remote must be a string or null')
    if not isinstance(entry.added_at, str):
        raise ValueError('workspace registry added_at must be a string')
    if type(entry.disabled) is not bool:
        raise ValueError('workspace registry disabled must be true or false')


__all__ = [
    'REGISTRY_SIGNATURE_VERSION',
    'REGISTRY_VERSION',
    'Registry',
    'WorkspaceEntry',
    'is_text',
    'project_registry_with_entry',
    'validate_registry_integrity',
    'workspace_entries_equivalent',
]
