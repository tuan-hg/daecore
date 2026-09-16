"""Global multi-workspace registry at `~/.daecore/config.toml`.

Every workspace absorbed via `daecore absorb` is recorded here with its minted
identity and source reference, display attribution, root, provenance, and
registration time.
Daecore is always in global-index mode — one `~/.daecore/index.db` tagged by
`workspace_id`. An absent registry file means a fresh (un-absorbed) global
install with zero workspaces, not a per-repo single-repo mode. Once a workspace
is absorbed the file is written and grows with each subsequent `daecore absorb`.

Read uses stdlib `tomllib`; write uses a small escaped emitter so this
module carries no third-party dependency (the daemon, which only reads,
must work without `tomlkit`).

The registry is the only durable statement about which workspaces exist and
where they live. There is no companion pointer naming a current one: scope
belongs to a request, not to the installation (`daecore.workspace.scope`).
"""
from __future__ import annotations

import dataclasses
import hashlib
import math
import os
import threading
import time
import tomllib
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from daecore.paths import home
from daecore.workspace.identity import root_key

REGISTRY_VERSION = 3
REGISTRY_SIGNATURE_VERSION = 1
_REGISTRY_KEYS = frozenset({'registry_version', 'workspaces'})
_WORKSPACE_KEYS = frozenset({
    'workspace_id', 'display_name', 'root_path', 'git_remote', 'added_at',
    'disabled', 'source_ref',
    'availability', 'missing_since', 'root_identity', 'availability_revision',
})
_REGISTRY_LOCK_TIMEOUT_SECONDS = 10.0
_REGISTRY_LOCK_POLL_SECONDS = 0.01
_LOAD_MEMO_LOCK = threading.Lock()
_LOAD_MEMO: dict = {"identity": None, "registry": None}


@dataclass(frozen=True)
class WorkspaceEntry:
    """One absorbed workspace in the registry.

    ``root_path`` is held in the form it is stored in: this platform's own
    separator rendered as a forward slash. Callers build entries from native
    paths, so normalizing here rather than at the serializer is what makes a
    save/load round trip an identity. Without that, an entry built in memory
    never equals the same entry read back from disk, and every guard that asks
    "did the registry change since this plan was approved?" answers yes on a
    registry nothing touched. Only the separator is rewritten, because where a
    backslash is not one it is an ordinary filename character.
    """

    workspace_id: str
    display_name: str
    root_path: str
    git_remote: str | None = None
    added_at: str = ""
    # Registry-authoritative availability toggle. A disabled workspace behaves
    # as though it is not registered: no recall evidence, no watcher delivery,
    # no `refresh --all` membership, hooks stay silent (via the mirror file the
    # lifecycle verbs maintain in the workspace root). Deliberately EXCLUDED
    # from signature(): toggling availability is not a membership change and
    # must not invalidate index or config identity.
    disabled: bool = False
    # Minted once with the workspace identity. Rename and reattachment update
    # display attribution only; they never change or alias this reference.
    source_ref: str = ''
    # Observation is independent of the operator's disable switch. These
    # fields do not change corpus policy or Registry.signature(). Existing
    # registrations acquire a filesystem identity on their first good probe.
    availability: str = 'available'
    missing_since: float = 0.0
    root_identity: str = ''
    availability_revision: int = 0

    def __post_init__(self) -> None:
        if (not isinstance(self.availability, str)
                or self.availability not in {'available', 'missing', 'inaccessible', 'catchup', 'removing'}):
            raise ValueError('workspace availability is invalid')
        if (type(self.missing_since) not in {int, float}
                or not math.isfinite(self.missing_since) or self.missing_since < 0):
            raise ValueError('workspace missing_since must be a finite nonnegative timestamp')
        if not isinstance(self.root_identity, str):
            raise ValueError('workspace root_identity must be a string')
        if self.root_identity:
            from daecore.workspace.filesystem import parse_root_identity

            parse_root_identity(self.root_identity)
        if type(self.availability_revision) is not int or self.availability_revision < 0:
            raise ValueError('workspace availability_revision must be a nonnegative integer')
        if self.root_path:
            stored = str(Path(self.root_path)).replace(os.sep, '/')
            if stored != self.root_path:
                object.__setattr__(self, 'root_path', stored)
        if not self.source_ref and self.workspace_id and self.display_name:
            from daecore.workspace.identity import mint_workspace_source_ref

            object.__setattr__(
                self,
                'source_ref',
                mint_workspace_source_ref(self.display_name, self.workspace_id),
            )
        if self.source_ref:
            from daecore.workspace.identity import validate_workspace_source_ref

            validate_workspace_source_ref(self.source_ref, self.workspace_id)


@dataclass(frozen=True)
class Registry:
    """The set of registered workspaces + registry-format version.

    Membership is ordered by ``workspace_id`` because that is the order the
    file is written in; a projection built in memory and the same registry
    loaded back from disk have to be the same value for change detection to
    mean anything.
    """

    workspaces: tuple[WorkspaceEntry, ...] = ()
    registry_version: int = REGISTRY_VERSION

    def __post_init__(self) -> None:
        ordered = tuple(sorted(self.workspaces, key=lambda e: e.workspace_id))
        if ordered != self.workspaces:
            object.__setattr__(self, 'workspaces', ordered)

    def get(self, workspace_id: str) -> WorkspaceEntry | None:
        for p in self.workspaces:
            if p.workspace_id == workspace_id:
                return p
        return None

    def same_registrations(self, other: Registry) -> bool:
        """Compare registered intent while allowing independent root observations.

        Physical identities already known to both sides must agree. A first
        observation may fill an older registration's previously empty identity.
        """
        if self.registry_version != other.registry_version or len(self.workspaces) != len(other.workspaces):
            return False
        for current, expected in zip(self.workspaces, other.workspaces, strict=True):
            if current.root_identity and expected.root_identity and current.root_identity != expected.root_identity:
                return False
            if dataclasses.replace(current, availability=expected.availability,
                                   missing_since=expected.missing_since, root_identity=expected.root_identity,
                                   availability_revision=expected.availability_revision) != expected:
                return False
        return True

    def by_root(self, root_path: str) -> WorkspaceEntry | None:
        """The workspace registered at exactly this root, or None.

        Exact location, resolved on both sides, so a symlinked or short-form
        spelling of an already-registered root is recognized as that root
        rather than absorbed a second time.
        """
        from daecore.workspace.scope import workspace_at_root

        return workspace_at_root(self, root_path)

    def workspace_for_path(self, abs_path: str | Path) -> WorkspaceEntry | None:
        """The registered workspace that CONTAINS `abs_path`, deepest root wins.

        Maps a changed file (from the live watcher) back to its workspace so a
        per-chunk delta runs against the right workspace's config and
        `workspace_id` in the shared global index. When nested roots both
        contain the file (a workspace absorbed inside another), the deeper root
        owns it. Availability is not consulted: a disabled workspace still owns
        its files, it just does not serve them.
        """
        from daecore.workspace.scope import workspace_owning_path

        return workspace_owning_path(self, abs_path)

    def roots(self) -> tuple[Path, ...]:
        """Resolved registered root paths (containment checks consult these)."""
        return tuple(Path(p.root_path) for p in self.workspaces)

    def enabled_workspaces(self) -> tuple[WorkspaceEntry, ...]:
        """Registered workspaces that are not disabled — the membership every
        indexing, watching, and recall surface operates over."""
        return tuple(p for p in self.workspaces if not p.disabled)

    def disabled_workspaces(self) -> tuple[WorkspaceEntry, ...]:
        return tuple(p for p in self.workspaces if p.disabled)

    def serving_workspaces(self) -> tuple[WorkspaceEntry, ...]:
        """Corpus membership from durable observations; never probe disk on a read."""
        return tuple(p for p in self.workspaces if not p.disabled and p.availability == 'available')

    def signature(self) -> str:
        """Stable hash of registry membership (workspace ids + roots).

        Folded into the global index's `config_hash` (with embedder + schema
        version) so adding/removing a workspace invalidates the index and the
        next open rebuilds every registered workspace from the registry. Does
        NOT hash a workspace's resolved sources — corpus-policy identity is
        the configuration authority's job (per-workspace policy hashes in the
        loader's registry-signature fold) and the per-source mtime check
        covers file edits.

        The Git remote is deliberately absent. It is provenance: it explains a
        workspace without identifying, locating, or scoping it, so re-pointing
        an `origin` URL must not invalidate an index whose content did not
        change. Membership and location are what the corpus depends on.
        """
        material = "|".join(
            f"{p.workspace_id}::{_norm_path(p.root_path)}"
            for p in self.workspaces
        )
        return hashlib.sha256(
            f"v{REGISTRY_SIGNATURE_VERSION}|{material}".encode()
        ).hexdigest()[:16]


def _norm_path(p: str | Path) -> str:
    """Comparison form of a stored root, folded the way the platform folds.

    Delegates to the identity module so the registry, request scope, and the
    watcher all decide "same root" by one rule. Windows and default macOS
    volumes fold case; other POSIX systems preserve it.
    """
    return root_key(p)


def workspace_entries_equivalent(
    left: WorkspaceEntry,
    right: WorkspaceEntry,
) -> bool:
    """Compare registry meaning across its slash-normalizing serialization."""
    return (
        left.workspace_id == right.workspace_id
        and left.display_name == right.display_name
        and _norm_path(left.root_path) == _norm_path(right.root_path)
        and (left.git_remote or None) == (right.git_remote or None)
        and left.added_at == right.added_at
        and left.disabled == right.disabled
        and left.source_ref == right.source_ref
        and left.availability == right.availability
        and left.missing_since == right.missing_since
        and left.root_identity == right.root_identity
        and left.availability_revision == right.availability_revision
    )


def registry_path() -> Path:
    """Path to the global registry file (`$DAECORE_HOME/config.toml`)."""
    return home() / "config.toml"


def registry_exists() -> bool:
    """True when at least one workspace has been absorbed (registry file present)."""
    return registry_path().exists()


def registry_writer_lock_path() -> Path:
    """Stable user-wide writer lock outside the removable Daecore home."""
    from daecore.daemon.lifecycle_gate import lifecycle_state_dir

    return lifecycle_state_dir() / 'workspace-registry.lock'


@contextmanager
def _registry_writer_lock():
    """Serialize registry read/compare/merge/publication across processes."""
    from daecore.daemon.filelock import acquire_held_lock

    deadline = time.monotonic() + _REGISTRY_LOCK_TIMEOUT_SECONDS
    lock = acquire_held_lock(registry_writer_lock_path())
    while lock is None and time.monotonic() < deadline:
        time.sleep(_REGISTRY_LOCK_POLL_SECONDS)
        lock = acquire_held_lock(registry_writer_lock_path())
    if lock is None:
        raise TimeoutError(
            'timed out waiting for the workspace registry writer lock'
        )
    try:
        yield
    finally:
        lock.release()


def load_registry() -> Registry:
    """Load the registry, or an empty Registry when no registry file exists.

    An absent file means a fresh un-absorbed global install (zero workspaces),
    NOT single-repo mode — the caller always gets a Registry. A present-but-
    malformed registry raises `ValueError` rather than silently degrading to an
    empty registry — a corrupt registry must be visible, not swallowed into
    "your other workspaces vanished".
    """
    path = registry_path()
    if not path.exists():
        # Absent file = un-absorbed global install (zero workspaces), not single-repo.
        # Corrupt/legacy files still raise below.
        return Registry()
    try:
        with open(path, "rb") as f:
            data = tomllib.load(f)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ValueError(f"daecore registry at {path} is unreadable: {exc}") from exc
    unknown_top = sorted(set(data) - _REGISTRY_KEYS)
    if unknown_top:
        raise ValueError(
            f'daecore registry at {path} carries unsupported top-level key(s) '
            + ', '.join(unknown_top)
        )
    if 'registry_version' not in data:
        raise ValueError(
            f'daecore registry at {path} requires explicit registry_version='
            f'{REGISTRY_VERSION}'
        )
    raw_version = data['registry_version']
    if type(raw_version) is not int:
        raise ValueError(
            f'daecore registry at {path} requires registry_version to be an integer'
        )
    # The installed predecessor owns v2 registrations. Read those same core
    # fields into the current model; the next authorized write emits only v3.
    # Retire this bootstrap reader when v2 installations leave update support.
    if raw_version not in {2, REGISTRY_VERSION}:
        if raw_version == 1:
            raise ValueError(
                f'daecore registry at {path} uses registry_version=1; convert '
                'the installation native-source state before opening it with '
                'this runtime. The file was left unchanged'
            )
        raise ValueError(
            f'daecore registry at {path} has registry_version={raw_version}; '
            f'this Daecore expects {REGISTRY_VERSION}'
        )
    raw_workspaces = data.get('workspaces', [])
    if not isinstance(raw_workspaces, list):
        raise ValueError(
            f'daecore registry at {path} requires workspaces to be an array of tables'
        )
    workspaces: list[WorkspaceEntry] = []
    for index, raw in enumerate(raw_workspaces):
        if not isinstance(raw, dict):
            raise ValueError(
                f'daecore registry at {path} requires workspaces[{index}] to be a table'
            )
        allowed = _WORKSPACE_KEYS
        if raw_version == 2:
            allowed = allowed - {'availability', 'missing_since', 'root_identity', 'availability_revision'}
        unknown = sorted(set(raw) - allowed)
        if unknown:
            raise ValueError(
                f'daecore registry at {path} requires workspaces[{index}] to '
                'carry only current fields; unsupported key(s) '
                + ', '.join(unknown)
            )
        wsid = raw.get("workspace_id")
        root = raw.get("root_path")
        if not isinstance(wsid, str) or not wsid:
            raise ValueError(
                f'daecore registry at {path} requires '
                f'workspaces[{index}].workspace_id to be a non-empty string'
            )
        if not isinstance(root, str) or not root:
            raise ValueError(
                f'daecore registry at {path} requires '
                f'workspaces[{index}].root_path to be a non-empty string'
            )
        for field in ('display_name', 'git_remote', 'added_at', 'source_ref'):
            value = raw.get(field)
            if value is not None and not isinstance(value, str):
                raise ValueError(
                    f'daecore registry at {path} requires '
                    f'workspaces[{index}].{field} to be a string'
                )
        source_ref = raw.get('source_ref')
        if not isinstance(source_ref, str) or not source_ref:
            raise ValueError(
                f'daecore registry at {path} requires '
                f'workspaces[{index}].source_ref to be a non-empty string'
            )
        disabled = raw.get('disabled', False)
        if type(disabled) is not bool:
            raise ValueError(
                f'daecore registry at {path} requires '
                f'workspaces[{index}].disabled to be true or false'
            )
        workspaces.append(
            WorkspaceEntry(
                workspace_id=wsid,
                display_name=raw.get('display_name') or wsid,
                root_path=root,
                git_remote=raw.get('git_remote') or None,
                added_at=raw.get('added_at') or '',
                disabled=disabled,
                source_ref=source_ref,
                availability=raw.get('availability', 'available'),
                missing_since=raw.get('missing_since', 0.0),
                root_identity=raw.get('root_identity', ''),
                availability_revision=raw.get('availability_revision', 0),
            )
        )
    loaded = Registry(
        workspaces=tuple(workspaces),
        registry_version=REGISTRY_VERSION,
    )
    _validate_registry_integrity(loaded)
    return loaded


def load_registry_cached() -> Registry:
    """Stat-guarded `load_registry` for per-request hot paths.

    Recall's workspace selection consults the registry on every request; a
    fresh file read plus TOML parse per recall is avoidable I/O on the
    server's hottest path. The memo re-reads only when the file's
    path and file identity changes — writers publish atomically through
    `_save_registry_unlocked`, so a flipped identity is exactly a new
    registry. A missing or unstattable file bypasses the memo entirely so
    absence and corruption keep `load_registry`'s exact semantics.
    """
    path = registry_path()
    try:
        st = path.stat()
        identity: tuple[str, int, int, int, int] | None = (
            str(path.resolve(strict=False)),
            int(st.st_dev),
            int(st.st_ino),
            int(st.st_mtime_ns),
            int(st.st_size),
        )
    except OSError:
        identity = None
    if identity is not None:
        with _LOAD_MEMO_LOCK:
            if (
                identity == _LOAD_MEMO["identity"]
                and _LOAD_MEMO["registry"] is not None
            ):
                return _LOAD_MEMO["registry"]
    registry = load_registry()
    if identity is not None:
        with _LOAD_MEMO_LOCK:
            _LOAD_MEMO["identity"] = identity
            _LOAD_MEMO["registry"] = registry
    return registry


def _save_registry_unlocked(registry: Registry) -> Path:
    """Publish a registry while the caller owns the cross-process lock."""
    from daecore._atomic_file import atomic_write_bytes
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect
    from daecore.workspace.identity import normalize_root

    require_operation_authority(Authority.CONFIGURATION, Effect.MUTATE)
    _validate_registry_integrity(registry)
    previous = load_registry()
    # Observation-only writes never resolve foreign/offline roots. Every new
    # or relocated root still passes the physical alias check at publication.
    checked = dataclasses.replace(registry, workspaces=tuple(
        dataclasses.replace(entry, root_path=str(normalize_root(entry.root_path)))
        if (old := previous.get(entry.workspace_id)) is None or old.root_path != entry.root_path
        else entry
        for entry in registry.workspaces
    ))
    _validate_registry_integrity(checked)
    for entry, resolved in zip(registry.workspaces, checked.workspaces, strict=True):
        if (entry.root_path != resolved.root_path
                and root_key(Path(entry.root_path).absolute()) != root_key(resolved.root_path)):
            raise ValueError('workspace root must be resolved before registration')

    path = registry_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _emit_registry(registry).encode('utf-8')
    if not atomic_write_bytes(path, payload):
        raise OSError(f'could not durably publish workspace registry {path}')
    return path


def _validate_registry_integrity(registry: Registry, *, resolve_roots: bool = False) -> None:
    from daecore.workspace.identity import (
        normalize_root,
        reject_workspace_source_ref_collisions,
        reject_workspace_suffix_collisions,
        short_suffix,
    )

    if registry.registry_version != REGISTRY_VERSION:
        raise ValueError(
            f'workspace registry writes require version {REGISTRY_VERSION}, '
            f'not {registry.registry_version}'
        )
    workspace_ids = [entry.workspace_id for entry in registry.workspaces]
    if len(workspace_ids) != len(set(workspace_ids)):
        raise ValueError('workspace registry contains a duplicate workspace identity')
    roots: dict[str, str] = {}
    for entry in registry.workspaces:
        for field in ('workspace_id', 'display_name', 'root_path', 'source_ref'):
            value = getattr(entry, field)
            if not isinstance(value, str) or not value:
                raise ValueError(
                    f'workspace registry entry requires a non-empty {field}'
                )
        if entry.git_remote is not None and not isinstance(entry.git_remote, str):
            raise ValueError('workspace registry git_remote must be a string or null')
        if not isinstance(entry.added_at, str):
            raise ValueError('workspace registry added_at must be a string')
        if type(entry.disabled) is not bool:
            raise ValueError('workspace registry disabled must be true or false')
        # Registered paths are already resolved by intake. Loading or recording
        # an observation must not touch every root (an offline share can hang).
        key = root_key(normalize_root(entry.root_path) if resolve_roots else entry.root_path)
        prior = roots.get(key)
        if prior is not None and prior != entry.workspace_id:
            raise ValueError(
                f'workspace root {entry.root_path!r} belongs to both '
                f'{prior!r} and {entry.workspace_id!r}'
            )
        roots[key] = entry.workspace_id
    reject_workspace_source_ref_collisions([
        (entry.source_ref, entry.workspace_id)
        for entry in registry.workspaces
    ])
    reject_workspace_suffix_collisions([
        (short_suffix(entry.workspace_id), entry.workspace_id)
        for entry in registry.workspaces
    ])


def save_registry(registry: Registry) -> Path:
    """Atomically write the registry under the user-wide writer lock."""
    from daecore.operations.contract import Authority, Effect
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import domain_authority_scope

    with domain_authority_scope(
        internal_operation_type=INTERNAL_OPERATION_TYPES['configuration-mutation'],
        authority=Authority.CONFIGURATION,
        effect=Effect.MUTATE,
    ):
        with _registry_writer_lock():
            _validate_registry_integrity(registry, resolve_roots=True)
            return _save_registry_unlocked(registry)


def project_registry_with_entry(
    current: Registry,
    entry: WorkspaceEntry,
) -> tuple[Registry, WorkspaceEntry]:
    """Return the registry state produced by adding or replacing ``entry``."""
    existing = current.get(entry.workspace_id)
    if existing is not None:
        # Intake updates registration metadata, not the observation owner's
        # state. Re-absorption must complete a build before reopening corpus.
        entry = dataclasses.replace(
            entry, availability=existing.availability,
            missing_since=existing.missing_since, root_identity=existing.root_identity,
            availability_revision=existing.availability_revision,
        )
    if existing is not None and existing.disabled and not entry.disabled:
        # Re-absorbing a disabled workspace must not silently re-enable it:
        # `daecore enable <workspace>` is the only way back.
        entry = dataclasses.replace(entry, disabled=True)
    kept = tuple(
        item for item in current.workspaces
        if item.workspace_id != entry.workspace_id
    )
    return Registry(
        workspaces=(*kept, entry),
        registry_version=current.registry_version,
    ), entry


def register_workspace(
    entry: WorkspaceEntry,
    *,
    expected_registry: Registry | None = None,
) -> Registry:
    """Add or replace `entry` (matched by workspace_id) and persist. Returns the
    updated registry. Idempotent: re-absorbing a workspace updates its row in
    place rather than duplicating it."""
    from daecore.operations.contract import Authority, Effect
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import domain_authority_scope

    with domain_authority_scope(
        internal_operation_type=INTERNAL_OPERATION_TYPES['configuration-mutation'],
        authority=Authority.CONFIGURATION,
        effect=Effect.MUTATE,
    ):
        with _registry_writer_lock():
            current = load_registry()
            if expected_registry is not None and current != expected_registry:
                raise ValueError(
                    'workspace registry changed after action-plan resolution; '
                    'refusing to overwrite concurrent operator state'
                )
            updated, _ = project_registry_with_entry(current, entry)
            _save_registry_unlocked(updated)
    return updated


def set_workspace_disabled(workspace_id: str, disabled: bool) -> WorkspaceEntry:
    """Flip one registered workspace's availability and persist the registry.

    Returns the updated entry. Raises ValueError for an unknown workspace id.
    The flag is outside `Registry.signature()`, so the toggle never reads as a
    membership change to index or config identity.
    """
    from daecore.operations.contract import Authority, Effect
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import domain_authority_scope
    from daecore.workspace.config_transaction import configuration_writer_locks

    with domain_authority_scope(
        internal_operation_type=INTERNAL_OPERATION_TYPES['configuration-mutation'],
        authority=Authority.CONFIGURATION,
        effect=Effect.MUTATE,
    ):
        with configuration_writer_locks(recover=True):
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
            updated_entry = dataclasses.replace(
                existing, disabled=disabled, missing_since=0.0,
                availability_revision=existing.availability_revision + 1,
                availability=(
                    'missing' if existing.availability == 'removing'
                    else 'catchup' if not disabled and existing.availability == 'available'
                    else existing.availability
                ),
            )
            updated = Registry(
                workspaces=tuple(
                    updated_entry if p.workspace_id == workspace_id else p
                    for p in current.workspaces
                ),
                registry_version=current.registry_version,
            )
            _save_registry_unlocked(updated)
    return updated_entry


def replace_workspace_if_current(expected: WorkspaceEntry, replacement: WorkspaceEntry) -> bool:
    """Publish one observed transition without overwriting an operator or another probe."""
    from daecore.operations.contract import Authority, Effect
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import domain_authority_scope
    from daecore.workspace.config_transaction import configuration_writer_locks

    if replacement.workspace_id != expected.workspace_id:
        raise ValueError('a workspace transition cannot change identity')
    with domain_authority_scope(
        internal_operation_type=INTERNAL_OPERATION_TYPES['configuration-mutation'],
        authority=Authority.CONFIGURATION, effect=Effect.MUTATE,
    ):
        with configuration_writer_locks(recover=True):
            registry = load_registry()
            if registry.get(expected.workspace_id) != expected:
                return False
            _save_registry_unlocked(dataclasses.replace(registry, workspaces=tuple(
                replacement if entry.workspace_id == expected.workspace_id else entry
                for entry in registry.workspaces
            )))
    return True


def _toml_str(value: str) -> str:
    """Emit a TOML basic string with the two mandatory escapes (`\\` and `"`)."""
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _emit_registry(registry: Registry) -> str:
    lines = [
        "# daecore global workspace registry. Managed by `daecore absorb`.",
        "# Presence of this file enables global multi-workspace mode: one",
        "# ~/.daecore/index.db tagged by workspace_id across every absorbed repo.",
        "",
        f"registry_version = {int(registry.registry_version)}",
        "",
    ]
    # Membership order and the forward-slash root are already the entry's own
    # canonical form, so emitting is a straight write. Re-deriving either here
    # is what let the in-memory and on-disk values drift apart.
    for p in registry.workspaces:
        lines.append("[[workspaces]]")
        lines.append(f"workspace_id = {_toml_str(p.workspace_id)}")
        lines.append(f"display_name = {_toml_str(p.display_name)}")
        lines.append(f"root_path = {_toml_str(p.root_path)}")
        if p.git_remote:
            lines.append(f"git_remote = {_toml_str(p.git_remote)}")
        if p.added_at:
            lines.append(f"added_at = {_toml_str(p.added_at)}")
        if p.disabled:
            lines.append("disabled = true")
        lines.append(f"source_ref = {_toml_str(p.source_ref)}")
        if p.availability != 'available':
            lines.append(f"availability = {_toml_str(p.availability)}")
        if p.missing_since:
            lines.append(f"missing_since = {p.missing_since!r}")
        if p.root_identity:
            lines.append(f"root_identity = {_toml_str(p.root_identity)}")
        if p.availability_revision:
            lines.append(f"availability_revision = {p.availability_revision}")
        lines.append("")
    return "\n".join(lines)


__all__ = [
    "WorkspaceEntry",
    "Registry",
    "REGISTRY_VERSION",
    "REGISTRY_SIGNATURE_VERSION",
    "set_workspace_disabled",
    "replace_workspace_if_current",
    "load_registry",
    "load_registry_cached",
    "project_registry_with_entry",
    "register_workspace",
    "registry_exists",
    "registry_path",
    "registry_writer_lock_path",
    "save_registry",
]
