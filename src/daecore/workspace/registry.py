"""The workspace list, `~/.daecore/workspaces.toml`: one entry for each folder that `daecore add` took in.

It is the only record of which workspaces exist and where they are, so a last good copy stands beside it. A list that
is damaged or gone is read from that copy. Reading never writes: the next save puts the list back, or the running
service does (`daecore.daemon_process.workspace_list`).

Damaged means content that no Daecore wrote. A list from another version, or one that cannot be opened, is reported
as that and never replaced. Without either file no folder was added yet. No "current" workspace is recorded: a scope
belongs to a request (`daecore.workspace.scope`).
"""
from __future__ import annotations

import hashlib
import time
from contextlib import contextmanager, suppress
from dataclasses import dataclass, replace
from pathlib import Path

from daecore import exception_text, file_probe, file_read, read_posture
from daecore.file_replace import while_busy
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
from daecore.workspace._registry_text import OtherRegistryVersion, parse_registry, registry_bytes
from daecore.workspace.identity import normalize_root, root_key
from daecore.workspace.scope import WorkspaceScope, resolve_request_scope

REGISTRY_FILENAME = 'workspaces.toml'
REGISTRY_COPY_FILENAME = 'workspaces.toml.last-valid'
# A damaged list, kept for a person to look at once the copy has taken its place. Daecore never reads it.
DAMAGED_REGISTRY_FILENAME = 'workspaces.damaged.toml'
_REGISTRY_LOCK_TIMEOUT_SECONDS = 10.0
_REGISTRY_LOCK_POLL_SECONDS = 0.01
_CORRECT = 'correct that place in the file, or delete the file and add your folders again'
_RUN_THE_OTHER = 'run the Daecore version that wrote it, or delete the file and add your folders again'
_LET_IT_BE_READ = 'close the program that has it open, or give your account access to it'
# The last list `load_registry_cached` read, with the identity its file had then.
_memo: tuple[tuple, Registry] | None = None


class RegistryError(ValueError):
    """The workspace list cannot be used. ``repair`` says what a person can do, where something helps.

    A ``fault`` names a place or a key and never quotes a folder or another value, so ``brief`` can go into a record
    that outlives the repair.
    """

    def __init__(self, path: Path, fault: str, *, repair: str | None = None) -> None:
        self.problem, self.repair = f'the workspace list at {path} {fault}', repair
        help_text = '' if repair is None else f'; {repair}'
        self.brief = f'{path.name} {fault}{help_text}'
        super().__init__(f'{self.problem}{help_text}')


def registry_path(home_dir: Path | None = None) -> Path:
    """The workspace list of this home, or of the one in ``home_dir``."""
    return (home() if home_dir is None else Path(home_dir)) / REGISTRY_FILENAME


def registry_copy_path(home_dir: Path | None = None) -> Path:
    """The last list that Daecore could use."""
    return registry_path(home_dir).with_name(REGISTRY_COPY_FILENAME)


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


@dataclass(frozen=True)
class _Found:
    """What one of the two files holds: its bytes, None without a file, and the list in them or why there is none."""

    payload: bytes | None = None
    registry: Registry | None = None
    damage: RegistryError | None = None


def _look(path: Path) -> _Found:
    """Raises RegistryError for a file that another version wrote or that cannot be opened: neither is damaged."""
    try:
        payload = while_busy(lambda: _shared_bytes(path))
    except FileNotFoundError:
        return _Found()
    except OSError as exc:
        # The system's words alone: an error's own text repeats the folder.
        raise RegistryError(path, f'cannot be read: {exc.strerror or exception_text.error_kind(exc)}',
                            repair=_LET_IT_BE_READ) from exc
    try:
        return _Found(payload, parse_registry(payload))
    except OtherRegistryVersion as exc:
        raise RegistryError(path, str(exc), repair=_RUN_THE_OTHER) from exc
    except ValueError as exc:
        return _Found(payload, damage=RegistryError(path, f'is damaged: {exc}', repair=_CORRECT))


def _shared_bytes(path: Path) -> bytes:
    with file_read.open_shared_read(path) as stream:
        return stream.read()


def _last_good(home_dir: Path | None = None) -> _Found:
    """The copy. One that cannot be used in any way counts as damaged."""
    try:
        return _look(registry_copy_path(home_dir))
    except RegistryError as exc:
        return _Found(damage=exc)


def load_registry(home_dir: Path | None = None) -> Registry:
    """Every added workspace. Raises RegistryError when neither the list nor its copy can say, so that workspaces
    never seem gone."""
    found = _look(registry_path(home_dir))
    if found.registry is not None:
        return found.registry
    kept = _last_good(home_dir)
    if kept.registry is not None:
        return kept.registry
    # Only a copy tells a list that is gone from one that never was, so its damage counts even without a list.
    if (problem := found.damage or kept.damage) is not None:
        raise problem
    return Registry()


def load_registry_cached() -> Registry:
    """`load_registry` for code that asks on every request: the file is read again only once it was replaced.

    A frozen read gets the list it captured, and stays without one if the list could not be read when it began.
    """
    global _memo
    view = read_posture.current()
    if view is not None:
        if view.registry is None:
            raise RegistryError(registry_path(), 'could not be read when this read began')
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
    """Publish the list, then its copy. The caller holds the writer lock."""
    from daecore._atomic_file import atomic_write_bytes
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect

    require_operation_authority(Authority.CONFIGURATION, Effect.MUTATE)
    validate_registry_integrity(registry)
    _check_new_roots(registry, load_registry())
    path = registry_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = registry_bytes(registry)
    parse_registry(payload)  # What cannot be read back is never published.
    _set_aside(_look(path))
    if not atomic_write_bytes(path, payload):
        raise OSError(f'could not durably publish the workspace list {path}')
    keep_registry_copy(registry)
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


def _set_aside(found: _Found) -> None:
    """Keep a damaged list beside the one that takes its place."""
    from daecore._atomic_file import publish_bytes

    if found.damage is not None:
        publish_bytes(registry_path().with_name(DAMAGED_REGISTRY_FILENAME), found.payload)


def keep_registry_copy(registry: Registry) -> None:
    """Keep this list as the last good copy, unless this home has no list. The caller holds the writer lock.

    The list itself is saved, so a copy that cannot be written now waits for the next save or start of the service.
    """
    from daecore._atomic_file import publish_bytes

    with suppress(OSError):
        if not registry.workspaces and not file_probe.path_exists(registry_path()):
            return
        payload = registry_bytes(registry)
        if _last_good().payload != payload:
            publish_bytes(registry_copy_path(), payload)


def registry_is_lost() -> bool:
    """Whether the list is damaged or gone and its copy can take its place."""
    try:
        return _look(registry_path()).registry is None and _last_good().registry is not None
    except RegistryError:
        return False


def put_registry_back(held: bytes | None) -> bool:
    """Write the copy over a lost list. The caller holds the writer lock.

    ``held`` is what the file has held since an earlier look, None for no file. Anything else there now is a save in
    progress and stays.
    """
    from daecore._atomic_file import publish_bytes

    found, kept = _look(registry_path()), _last_good()
    if found.payload != held or found.registry is not None or kept.registry is None:
        return False
    _set_aside(found)
    return publish_bytes(registry_path(), kept.payload, overwrite=held is not None,
                         replaces=None if held is None else hashlib.sha256(held).hexdigest())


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
    'RegistryError',
    'WorkspaceEntry',
    'current_process_scope',
    'keep_registry_copy',
    'load_registry',
    'load_registry_cached',
    'project_registry_with_entry',
    'put_registry_back',
    'registry_copy_path',
    'registry_is_lost',
    'registry_path',
    'registry_writer_lock',
    'registry_writer_lock_path',
    'save_registry_unlocked',
    'validate_registry_integrity',
    'workspace_entries_equivalent',
]
