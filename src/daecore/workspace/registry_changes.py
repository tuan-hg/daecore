"""Changes to one registered workspace that leave the settings file alone."""
from __future__ import annotations

from dataclasses import replace

from daecore.workspace.config_transaction import (
    config_transaction_path,
    configuration_change,
    configuration_writer_locks,
)
from daecore.workspace.registry import (
    Registry,
    WorkspaceEntry,
    load_registry,
    save_registry_unlocked,
)


def refresh_registered(entry, descriptor, accepted=()) -> None:
    """Save the project details and links a person reviewed for a registered folder."""
    from daecore.workspace.project_membership import apply_project

    with configuration_writer_locks(recover=True):
        registry = load_registry()
        if registry.get(entry.workspace_id) != entry:
            raise ValueError('the registered folder changed; review it again')
        apply_project(registry, descriptor, accepted=accepted)


def set_workspace_disabled(workspace_id: str, disabled: bool) -> WorkspaceEntry:
    """Flip one registered workspace's availability and persist the registry.

    Returns the updated entry. Raises ValueError for an unknown workspace id.
    The flag is outside `Registry.signature()`, so the toggle never reads as a
    membership change to index or config identity.
    """
    with configuration_change(recover=True):
        current = load_registry()
        existing = current.get(workspace_id)
        if existing is None:
            raise ValueError(
                f'workspace {workspace_id!r} is not registered'
            )
        if existing.availability == 'removing' and not existing.missing_since:
            raise ValueError('workspace removal is already in progress')
        if existing.disabled == disabled:
            return existing
        # Disable cancels expiry; enable cannot revive an old deadline.
        updated = replace(
            existing, disabled=disabled, missing_since=0.0,
            availability_revision=existing.availability_revision + 1,
            availability=_availability_after(existing, disabled),
        )
        save_registry_unlocked(with_entry(current, updated))
    return updated


def _availability_after(entry: WorkspaceEntry, disabled: bool) -> str:
    if entry.availability == 'removing':
        return 'missing'
    return 'catchup' if not disabled and entry.availability == 'available' else entry.availability


def replace_workspace_if_current(expected: WorkspaceEntry, replacement: WorkspaceEntry, *, recover: bool = True) -> bool:
    """Publish one observed transition without overwriting an operator or another probe."""
    from daecore import file_probe

    if replacement.workspace_id != expected.workspace_id:
        raise ValueError('a workspace transition cannot change identity')
    with configuration_change(recover=recover):
        if not recover and file_probe.path_exists(config_transaction_path()):
            return False
        registry = load_registry()
        if registry.get(expected.workspace_id) != expected:
            return False
        save_registry_unlocked(with_entry(registry, replacement))
    return True


def with_entry(registry: Registry, entry: WorkspaceEntry) -> Registry:
    """The registry with this workspace's entry in place of the one it holds."""
    return replace(registry, workspaces=tuple(
        entry if item.workspace_id == entry.workspace_id else item for item in registry.workspaces
    ))


__all__ = ['refresh_registered', 'replace_workspace_if_current', 'set_workspace_disabled', 'with_entry']
