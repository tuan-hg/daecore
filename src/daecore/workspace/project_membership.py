"""Coordinate project attribution with the registered folder's durable membership."""
from __future__ import annotations

from contextlib import closing

from daecore.workspace.project_links import ProjectDescriptor, ProjectView


def read_projects(registry, *, config=None):
    """Read retained identities for a folder registration or link offer."""
    from daecore.config import load_config
    from daecore.memory.store import MemoryStore, StoreNotProvisionedError

    try:
        with closing(MemoryStore(config if config is not None else load_config(), create=False, recovery_ro=True)) as reader:
            return reader.database.project_view(registry)
    except StoreNotProvisionedError:
        return ProjectView(registry)


def local_descriptor(entry):
    from daecore.workspace.identity import describe_root

    return ProjectDescriptor.local(entry, describe_root(entry.root_path).portable_remote)


def apply_project(registry, descriptor, *, removed=False, accepted=(), config=None):
    from daecore.config import load_config
    from daecore.memory.store import MemoryStore
    from daecore.testing.crashpoints import crashpoint

    crashpoint('workspace-before-descriptor')
    with closing(MemoryStore(config if config is not None else load_config())) as store:
        store.update_project(registry, descriptor, removed=removed, accepted=accepted)
    crashpoint('workspace-descriptor-committed')
