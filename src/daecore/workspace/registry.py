"""The workspace list, `~/.daecore/workspaces.toml`: one entry for each folder that `daecore add` took in.

It is the only record of which workspaces exist and where they are. Without the file no folder was added yet. No
"current" workspace is recorded: a scope belongs to a request (`daecore.workspace.scope`).
"""
from __future__ import annotations

import time
import tomllib
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

from daecore import file_probe, file_read, read_posture
from daecore.paths import home
from daecore.workspace._registry_entries import (
    REGISTRY_SIGNATURE_VERSION,
    REGISTRY_VERSION,
    Registry,
    WorkspaceEntry,
    project_registry_with_entry,
    validate_registry_integrity,
    workspace_entries_equivalent,
)
from daecore.workspace._registry_text import registry_from_toml, registry_text
from daecore.workspace.identity import normalize_root, root_key
from daecore.workspace.scope import WorkspaceScope, resolve_request_scope

_REGISTRY_LOCK_TIMEOUT_SECONDS = 10.0
_REGISTRY_LOCK_POLL_SECONDS = 0.01
# The last list `load_registry_cached` read, with the identity its file had then.
_memo: tuple[tuple, Registry] | None = None


def registry_path(home_dir: Path | None = None) -> Path:
    """The workspace list of this home, or of the one in ``home_dir``."""
    return (home() if home_dir is None else Path(home_dir)) / 'workspaces.toml'


def registry_writer_lock_path() -> Path:
    """The lock of every writer, outside the home so that moving or removing the home cannot make a second one."""
    from daecore.lifecycle_gate import lifecycle_state_dir

    return lifecycle_state_dir() / 'workspace-registry.lock'


@contextmanager
def registry_writer_lock():
    """One writer at a time, across processes, from reading the list to publishing it."""
    from daecore.held_lock import acquire_held_lock

    deadline = time.monotonic() + _REGISTRY_LOCK_TIMEOUT_SECONDS
    lock = acquire_held_lock(registry_writer_lock_path())
    while lock is None and time.monotonic() < deadline:
        time.sleep(_REGISTRY_LOCK_POLL_SECONDS)
        lock = acquire_held_lock(registry_writer_lock_path())
    if lock is None:
        raise TimeoutError('timed out waiting for the workspace registry writer lock')
    try:
        yield
    finally:
        lock.release()


def load_registry(home_dir: Path | None = None) -> Registry:
    """The workspace list, empty without a file. A damaged file raises ValueError, so workspaces never seem gone."""
    path = registry_path(home_dir)
    if not file_probe.path_exists(path):
        return Registry()
    try:
        with file_read.open_shared_read(path) as stream:
            data = tomllib.load(stream)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ValueError(f'daecore registry at {path} is unreadable: {exc}') from exc
    return registry_from_toml(data, path)


def load_registry_cached() -> Registry:
    """`load_registry` for code that asks on every request: the file is read again only once it was replaced.

    A frozen read gets the list it captured, and stays without one if the list could not be read when it began.
    """
    global _memo
    view = read_posture.current()
    if view is not None:
        if view.registry is None:
            raise ValueError('the workspace registry could not be read when this read began')
        return view.registry
    # Taken before the read, so that a change made during it is seen next time.
    identity = _identity(registry_path())
    if _memo is not None and _memo[0] == identity:
        return _memo[1]
    registry = load_registry()
    if identity is not None:
        _memo = identity, registry
    return registry


def _identity(path: Path) -> tuple | None:
    """Tell one published file from the next. None without a file: that a list is missing is never remembered."""
    try:
        info = path.stat()
    except OSError:
        return None
    return str(path), info.st_dev, info.st_ino, info.st_mtime_ns, info.st_size


def save_registry_unlocked(registry: Registry) -> Path:
    """Publish the list. The caller holds the writer lock."""
    from daecore._atomic_file import atomic_write_bytes
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect

    require_operation_authority(Authority.CONFIGURATION, Effect.MUTATE)
    validate_registry_integrity(registry)
    _check_new_roots(registry, load_registry())
    path = registry_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    text = registry_text(registry)
    tomllib.loads(text)  # What cannot be read back is never published.
    if not atomic_write_bytes(path, text.encode('utf-8')):
        raise OSError(f'could not durably publish workspace registry {path}')
    return path


def _check_new_roots(registry: Registry, previous: Registry) -> None:
    """Refuse a new or moved folder that is another entry's under a different name, or that was not resolved.

    The other folders are not contacted: one that is offline can hang.
    """
    known = {entry.workspace_id: entry.root_path for entry in previous.workspaces}
    resolved = tuple(
        entry if known.get(entry.workspace_id) == entry.root_path
        else replace(entry, root_path=str(normalize_root(entry.root_path)))
        for entry in registry.workspaces)
    validate_registry_integrity(replace(registry, workspaces=resolved))
    for entry, real in zip(registry.workspaces, resolved, strict=True):
        if entry.root_path != real.root_path and root_key(Path(entry.root_path).absolute()) != root_key(real.root_path):
            raise ValueError('workspace root must be resolved before registration')


def current_process_scope() -> WorkspaceScope:
    """The workspace that holds this process's working directory, by the rules a request follows."""
    try:
        registry = load_registry()
    except (OSError, ValueError):
        return WorkspaceScope.unresolved('registry_unreadable')
    try:
        cwd = Path.cwd()
    except OSError:
        return WorkspaceScope.unresolved('unusable_request_root')
    return resolve_request_scope(registry, cwd)


__all__ = [
    'REGISTRY_SIGNATURE_VERSION',
    'REGISTRY_VERSION',
    'Registry',
    'WorkspaceEntry',
    'current_process_scope',
    'load_registry',
    'load_registry_cached',
    'project_registry_with_entry',
    'registry_path',
    'registry_writer_lock',
    'registry_writer_lock_path',
    'save_registry_unlocked',
    'validate_registry_integrity',
    'workspace_entries_equivalent',
]
