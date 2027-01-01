"""Register fixture workspaces with the same authority and lock as product writers."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

from daecore.operations.contract import Authority, Effect
from daecore.operations.registry import INTERNAL_OPERATION_TYPES
from daecore.operations.runtime import domain_authority_scope
from daecore.workspace import registry as storage
from daecore.workspace.identity import normalize_root


def present_root(entry):
    """A ready observation for watcher tests that control when checks complete."""
    from daecore.workspace.filesystem import RootObservation, parse_root_identity, root_identity

    path = Path(entry.root_path).resolve(strict=True)
    token = root_identity(path)
    if entry.root_identity:
        assert parse_root_identity(token) == parse_root_identity(entry.root_identity)
    return RootObservation('present', str(path), token)


@contextmanager
def _registry_writer():
    with domain_authority_scope(
        internal_operation_type=INTERNAL_OPERATION_TYPES['configuration-mutation'],
        authority=Authority.CONFIGURATION, effect=Effect.MUTATE,
    ), storage.registry_writer_lock():
        yield


def save_registry(registry: storage.Registry) -> Path:
    """Replace the fixture registry, checking every root for physical aliases."""
    with _registry_writer():
        storage.validate_registry_integrity(registry)
        physical = tuple(replace(entry, root_path=str(normalize_root(entry.root_path))) for entry in registry.workspaces)
        storage.validate_registry_integrity(replace(registry, workspaces=physical))
        return storage.save_registry_unlocked(registry)


def forget_workspaces() -> None:
    """Leave the home as one where no folder was ever added."""
    for path in (storage.registry_path(), storage.registry_copy_path()):
        path.unlink(missing_ok=True)


def damage_beyond_repair(payload: bytes = b'registry_version = \n') -> None:
    """Damage the workspace list with no copy to stand in for it."""
    storage.registry_copy_path().unlink(missing_ok=True)
    storage.registry_path().write_bytes(payload)


def register_workspace(
    entry: storage.WorkspaceEntry, *, expected_registry: storage.Registry | None = None,
) -> storage.Registry:
    """Publish one fixture entry against the latest registry while holding the writer lock."""
    with _registry_writer():
        current = storage.load_registry()
        if expected_registry is not None and current != expected_registry:
            raise ValueError('workspace registry changed after action-plan resolution; '
                             'refusing to overwrite concurrent operator state')
        updated, _ = storage.project_registry_with_entry(current, entry)
        storage.save_registry_unlocked(updated)
        return updated
