"""Global multi-workspace registry at `~/.daecore/config.toml`.

Every workspace absorbed via `daecore absorb` is recorded here:
`{workspace_id, display_name, root_path, git_remote, added_at}`.
Daecore is always in global-index mode — one `~/.daecore/index.db` tagged by
`workspace_id`. An absent registry file means a fresh (un-absorbed) global
install with zero workspaces, not a per-repo single-repo mode. Once a workspace
is absorbed the file is written and grows with each subsequent `daecore absorb`.

Read uses stdlib `tomllib`; write uses a small escaped emitter so this
module carries no third-party dependency (the daemon, which only reads,
must work without `tomlkit`).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import tempfile
import threading
import time
import tomllib
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from daecore.paths import home

REGISTRY_VERSION = 1
_ACTIVE_WORKSPACE_WRITE_LOCK = threading.Lock()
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

    def __post_init__(self) -> None:
        if not self.root_path:
            return
        stored = str(Path(self.root_path)).replace(os.sep, '/')
        if stored != self.root_path:
            object.__setattr__(self, 'root_path', stored)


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

    def by_root(self, root_path: str) -> WorkspaceEntry | None:
        target = _norm_path(root_path)
        for p in self.workspaces:
            if _norm_path(p.root_path) == target:
                return p
        return None

    def workspace_for_path(self, abs_path: str | Path) -> WorkspaceEntry | None:
        """The registered workspace that CONTAINS `abs_path`, longest-root-wins.

        Maps a changed file (from the live watcher) back to its workspace so a
        per-chunk delta runs against the right workspace's config + `workspace_id`
        in the shared global index. Containment is path-prefix on normalized
        roots; when nested roots both contain the file (a workspace absorbed
        inside another), the DEEPEST root wins so the more specific workspace
        owns the file. Exact-root match also counts as containment. Returns None
        when no registered root contains the path.
        """
        # Resolve both sides so a Windows 8.3 short path (YOU~1) or a symlink
        # in the event path still matches the long-form resolved root stored in
        # the registry. `Path.resolve()` canonicalizes case + short/long form on
        # Windows; falls back to the raw norm if resolution fails (e.g. a
        # deleted file on the delete path — its parent still resolves).
        def _canon(p: str | Path) -> str:
            try:
                return _norm_path(Path(p).resolve())
            except OSError:
                return _norm_path(p)

        target = _canon(abs_path)
        best: WorkspaceEntry | None = None
        best_len = -1
        for p in self.workspaces:
            root = _canon(p.root_path)
            if target == root or target.startswith(root + "/"):
                if len(root) > best_len:
                    best = p
                    best_len = len(root)
        return best

    def roots(self) -> tuple[Path, ...]:
        """Resolved registered root paths (containment checks consult these)."""
        return tuple(Path(p.root_path) for p in self.workspaces)

    def enabled_workspaces(self) -> tuple[WorkspaceEntry, ...]:
        """Registered workspaces that are not disabled — the membership every
        indexing, watching, and recall surface operates over."""
        return tuple(p for p in self.workspaces if not p.disabled)

    def disabled_workspaces(self) -> tuple[WorkspaceEntry, ...]:
        return tuple(p for p in self.workspaces if p.disabled)

    def signature(self) -> str:
        """Stable hash of registry membership (workspace ids + roots).

        Folded into the global index's `config_hash` (with embedder + schema
        version) so adding/removing a workspace invalidates the index and the
        next open rebuilds every registered workspace from the registry. Does
        NOT hash a workspace's resolved sources — corpus-policy identity is
        the configuration authority's job (per-workspace policy hashes in the
        loader's registry-signature fold) and the per-source mtime check
        covers file edits.
        """
        material = "|".join(
            f"{p.workspace_id}::{_norm_path(p.root_path)}::{p.git_remote or ''}"
            for p in self.workspaces
        )
        return hashlib.sha256(
            f"v{self.registry_version}|{material}".encode()
        ).hexdigest()[:16]


def _norm_path(p: str | Path) -> str:
    return str(Path(p)).replace("\\", "/").rstrip("/").lower()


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
    # Fail LOUD on a legacy registry written by pre-rename code: a `[[projects]]`
    # file is structurally valid TOML, so a silent `data.get("workspaces", [])`
    # would degrade to an empty registry (is_global True, zero workspaces — the
    # exact "your workspaces vanished" swallow this module forbids). Clean break,
    # but visible.
    if "projects" in data and "workspaces" not in data:
        raise ValueError(
            f"daecore registry at {path} uses the legacy [[projects]] schema "
            "(renamed to [[workspaces]]). Re-run `daecore absorb <path>` for each "
            "repo, or delete the file to reset."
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
    if raw_version != REGISTRY_VERSION:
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
        for field in ('display_name', 'git_remote', 'added_at'):
            value = raw.get(field)
            if value is not None and not isinstance(value, str):
                raise ValueError(
                    f'daecore registry at {path} requires '
                    f'workspaces[{index}].{field} to be a string'
                )
        disabled = raw.get('disabled', False)
        if type(disabled) is not bool:
            raise ValueError(
                f'daecore registry at {path} requires '
                f'workspaces[{index}].disabled to be true or false'
            )
        # `sources_origin` predates the single configuration authority (how a
        # workspace's sources resolve is now the authority document's job).
        # A pre-migration registry may still carry the key: tolerated on read,
        # never validated, never re-emitted.
        workspaces.append(
            WorkspaceEntry(
                workspace_id=wsid,
                display_name=raw.get('display_name') or wsid,
                root_path=root,
                git_remote=raw.get('git_remote') or None,
                added_at=raw.get('added_at') or '',
                disabled=disabled,
            )
        )
    return Registry(
        workspaces=tuple(workspaces),
        registry_version=raw_version,
    )


def load_registry_cached() -> Registry:
    """Stat-guarded `load_registry` for per-request hot paths.

    Recall's workspace selection consults the registry on every request; a
    fresh file read plus TOML parse per recall is avoidable I/O on the
    server's hottest path. The memo re-reads only when the file's
    (mtime_ns, size) identity changes — writers publish atomically through
    `_save_registry_unlocked`, so a flipped identity is exactly a new
    registry. A missing or unstattable file bypasses the memo entirely so
    absence and corruption keep `load_registry`'s exact semantics.
    """
    path = registry_path()
    try:
        st = path.stat()
        identity: tuple[int, int] | None = (st.st_mtime_ns, st.st_size)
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

    require_operation_authority(Authority.CONFIGURATION, Effect.MUTATE)

    path = registry_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _emit_registry(registry).encode('utf-8')
    if not atomic_write_bytes(path, payload):
        raise OSError(f'could not durably publish workspace registry {path}')
    return path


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
            return _save_registry_unlocked(registry)


def project_registry_with_entry(
    current: Registry,
    entry: WorkspaceEntry,
) -> tuple[Registry, WorkspaceEntry]:
    """Return the registry state produced by adding or replacing ``entry``."""
    existing = current.get(entry.workspace_id)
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

    with domain_authority_scope(
        internal_operation_type=INTERNAL_OPERATION_TYPES['configuration-mutation'],
        authority=Authority.CONFIGURATION,
        effect=Effect.MUTATE,
    ):
        with _registry_writer_lock():
            current = load_registry()
            existing = current.get(workspace_id)
            if existing is None:
                raise ValueError(
                    f'workspace {workspace_id!r} is not registered'
                )
            updated_entry = dataclasses.replace(existing, disabled=disabled)
            updated = Registry(
                workspaces=tuple(
                    updated_entry if p.workspace_id == workspace_id else p
                    for p in current.workspaces
                ),
                registry_version=current.registry_version,
            )
            _save_registry_unlocked(updated)
    return updated_entry


def active_workspace_path() -> Path:
    """Path to the active-workspace pointer (`$DAECORE_HOME/last_active.json`).

    A sidecar file, deliberately NOT part of the registry config.toml: the
    active workspace is a frequently-mutated read-time *view selector*. Folding
    it into the registry would change `Registry.signature()` and spuriously
    invalidate/rebuild the whole global index on every `daecore use`.
    """
    return home() / "last_active.json"


def read_active_workspace() -> str | None:
    """Return the active workspace id, or None when unset / unreadable.

    Tolerant by design — a missing or malformed pointer means "no active
    workspace" (recall falls back to the all-merged default), never an error.
    Read FRESH on every call so a `daecore use` from another process is seen by
    a long-lived daemon immediately (no in-process caching).
    """
    path = active_workspace_path()
    if not path.exists():
        return None
    try:
        with open(path, "rb") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    wsid = data.get("workspace_id") if isinstance(data, dict) else None
    return str(wsid) if wsid else None


def resolve_active_workspace() -> str | None:
    """The active workspace id, validated against the live registry, or None.

    Like `read_active_workspace` but also confirms the pointer names a CURRENTLY
    registered workspace — a stale/unknown/forgotten pointer resolves to None
    rather than a dangling id. Fail-soft: any read/parse error resolves to None
    so a write path that stamps the active workspace (or a recall that scopes to
    it) never breaks on a bad pointer.
    """
    try:
        wsid = read_active_workspace()
        if not wsid:
            return None
        reg = load_registry()
    except (OSError, ValueError):
        return None
    if reg.get(wsid) is None:
        return None
    return wsid


def write_active_workspace(workspace_id: str) -> Path:
    """Atomically set the active-workspace pointer.

    Validation that `workspace_id` is actually registered is the CALLER's
    responsibility (the `daecore use` CLI and the `set_active_workspace` MCP
    tool both reject unknown ids); this helper is pure persistence.
    """
    from daecore.operations.contract import Authority, Effect
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import domain_authority_scope

    with domain_authority_scope(
        internal_operation_type=INTERNAL_OPERATION_TYPES['configuration-mutation'],
        authority=Authority.CONFIGURATION,
        effect=Effect.MUTATE,
    ):
        return _write_active_workspace_unlocked(workspace_id)


def _write_active_workspace_unlocked(workspace_id: str) -> Path:
    """Publish the active-workspace pointer under admitted authority."""
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect

    require_operation_authority(Authority.CONFIGURATION, Effect.MUTATE)
    path = active_workspace_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        {
            "workspace_id": str(workspace_id),
            "set_at": datetime.now(UTC).isoformat(timespec="seconds"),
        },
        ensure_ascii=False,
    )
    # Windows can transiently reject two concurrent replacements of the same
    # destination even when each writer has its own temporary file. Serialize
    # the narrow publish window in-process; cross-process writers still rely on
    # the operating system's atomic same-directory replace.
    with _ACTIVE_WORKSPACE_WRITE_LOCK:
        tmp: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=path.parent,
                prefix=f".{path.name}.",
                suffix=".tmp",
                delete=False,
            ) as stream:
                tmp = Path(stream.name)
                stream.write(payload)
            tmp.replace(path)
        finally:
            if tmp is not None:
                try:
                    tmp.unlink()
                except FileNotFoundError:
                    pass
    return path


def clear_active_workspace() -> None:
    """Remove the active-workspace pointer (revert to the all-merged default)."""
    from daecore.operations.contract import Authority, Effect
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import domain_authority_scope

    with domain_authority_scope(
        internal_operation_type=INTERNAL_OPERATION_TYPES['configuration-mutation'],
        authority=Authority.CONFIGURATION,
        effect=Effect.MUTATE,
    ):
        _clear_active_workspace_unlocked()


def _clear_active_workspace_unlocked() -> None:
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect

    require_operation_authority(Authority.CONFIGURATION, Effect.MUTATE)
    path = active_workspace_path()
    try:
        path.unlink()
    except FileNotFoundError:
        pass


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
        lines.append("")
    return "\n".join(lines)


__all__ = [
    "WorkspaceEntry",
    "Registry",
    "REGISTRY_VERSION",
    "set_workspace_disabled",
    "load_registry",
    "load_registry_cached",
    "project_registry_with_entry",
    "register_workspace",
    "registry_exists",
    "registry_path",
    "registry_writer_lock_path",
    "save_registry",
    "active_workspace_path",
    "read_active_workspace",
    "resolve_active_workspace",
    "write_active_workspace",
    "clear_active_workspace",
]
