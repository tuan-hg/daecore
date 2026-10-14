"""Canonical home-dir resolution.

Every package consumer imports ``home()`` from here; no module re-implements
the env+fallback dance. The rule itself lives in
:func:`daecore.relay_support.identity.daecore_home`, because the stable
stdio relay must resolve the same directory while importing nothing from
this package.
"""
from __future__ import annotations

import os
import stat
from pathlib import Path

from daecore import exception_text
from daecore.relay_support.identity import daecore_home


def home() -> Path:
    """Resolve the Daecore home directory.

    ``DAECORE_HOME`` wins when set to a non-empty, non-whitespace value;
    otherwise ``~/.daecore``. The directory is NOT created here — callers
    create on demand (creating in this helper would couple read-only path
    resolution to a write effect).
    """
    return daecore_home()


def models_home() -> Path:
    """Resolve the model-asset directory independently from mutable state."""
    override = os.environ.get("DAECORE_MODELS_HOME", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return home() / "models"


def codex_config_home() -> Path:
    """The user-scope Codex config directory Codex itself would read.

    ``CODEX_HOME`` when set, else ``~/.codex``. Lives here for the same
    reason :func:`home` does: several surfaces need this answer, and one that
    hardcodes ``~/.codex`` looks past the file on a custom-home install.
    Doctor's host-templates scan did exactly that, so a broken config under
    a custom ``CODEX_HOME`` produced no finding at all — the live-wiring
    check detected it and deferred to a scan that never read that path.

    Not for project-scope ``<root>/.codex``: that is a different directory
    with a different fallback, and callers resolve it from their own root.
    """
    override = os.environ.get("CODEX_HOME", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".codex"


def claude_config_home() -> Path:
    """Claude Code's user configuration directory.

    ``CLAUDE_CONFIG_DIR`` relocates the whole ``~/.claude`` tree.  Keeping
    that resolution here prevents setup, repair, and cleanup from writing a
    default-profile file that the active Claude profile never reads.
    """
    override = os.environ.get("CLAUDE_CONFIG_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".claude"


def claude_user_mcp_config_path() -> Path:
    """Claude Code's user-scope MCP registry for the active profile.

    The default registry is the historical ``~/.claude.json`` sibling of
    ``~/.claude``.  A custom ``CLAUDE_CONFIG_DIR`` instead owns a
    ``.claude.json`` inside that directory, matching Claude Code's live CLI
    behavior.
    """
    if os.environ.get("CLAUDE_CONFIG_DIR", "").strip():
        return claude_config_home() / ".claude.json"
    return Path.home() / ".claude.json"


def copilot_config_home() -> Path:
    """The user-scope GitHub Copilot CLI directory.

    ``COPILOT_HOME`` when set, else ``~/.copilot``.  The VS Code Agent Host
    documents only the default ``~/.copilot/mcp-config.json`` location;
    setup mirrors the MCP registration there when the CLI home is relocated.
    """
    override = os.environ.get("COPILOT_HOME", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".copilot"


def relay_script_path(daecore_home: Path | None = None) -> Path:
    """Stable, version-independent path of the native-free MCP relay script.

    The relay (``daecore.relay``) is stdlib-only by design so it can
    be copied OUT of the versioned runtime and survive runtime GC. Host MCP
    configs point their launcher here — ``<home>/relay/mcp_relay.py`` — never
    into ``runtime/daecore-<ver>/…`` which ordinary runtime GC may sweep, so a host wired
    against a since-collected runtime never dangles. Setup writes this copy and
    the update transaction replaces it before each flip and restores it when
    the update rolls back. The published file keeps the
    ``mcp_relay.py`` name every existing host configuration points at even
    though the source module is ``daecore/relay.py``; the two names are
    deliberately independent.
    """
    root = daecore_home if daecore_home is not None else home()
    return root / "relay" / "mcp_relay.py"


def paths_equal(a: Path, b: Path, *, strict: bool = False) -> bool:
    """Platform-aware path equality.

    Windows NTFS is case-insensitive by default — ``Path("C:/Foo") == Path("c:/foo")``
    returns False but the two paths refer to the same file. Resolve both
    via the OS before comparing so the equality matches the filesystem
    semantics, not the textual representation.

    Falls back to direct comparison if either resolve() raises (e.g.,
    path does not exist on disk). With ``strict`` a failed resolution is
    "not the same": a gate that admits on equality must not admit two
    spellings it could not resolve.
    """
    try:
        return a.resolve() == b.resolve()
    except OSError:
        return False if strict else a == b


_RETIRED_PLAINTEXT_MEMORY_FILENAMES = (
    "records.jsonl",
    "events.jsonl",
    "edges.jsonl",
    "bindings.jsonl",
    "conversations.jsonl",
    "stamp_ledger.jsonl",
    "meta.json",
)


def memory_store_dirs(home: Path) -> list[Path]:
    """Conservatively enumerate encrypted store directories.

    Generated memory has one authority at ``projects/default/store.enc``.
    Unknown project directories may contain operator-owned encrypted artifacts;
    this conservative helper retains them during uninstall and integrity checks.

    Pure path probing — no decryption, key derivation, or store
    construction — so it is safe in the ``status`` hot path and cannot
    misread a key/backend error as absence.

    This is the single source of truth for "what encrypted store material must
    be preserved". :func:`memory_store_present` is a conservative bool over it,
    and the memory-preserving uninstall reducer consumes the same list
    so the presence probe and the destructive reducer cannot drift —
    a reducer that recognised fewer layouts than this probe would
    silently delete a store the probe calls present.
    """
    dirs: list[Path] = []
    projects_root = home / "projects"
    if projects_root.is_dir():
        for child in projects_root.iterdir():
            if child.is_dir() and (child / "store.enc").exists():
                dirs.append(child)
    return dirs


def memory_store_present(home: Path) -> bool:
    """True when the canonical generated-memory store exists under ``home``.

    Other ``projects/*/store.enc`` files are not the installation-global
    generated-memory authority.
    """
    return (home / "projects" / "default" / "store.enc").exists()


TRANSFER_WORK_KIND = 'transfer-receive'


def _transfer_directory(path: Path) -> bool:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400 or not stat.S_ISDIR(info.st_mode):
        raise OSError(f'transfer directory is linked or replaced: {path}')
    return True


def transfer_request_directory(home: Path, request_id: str) -> Path:
    """Resolve the current request group or its still-supported original path."""
    if len(request_id) != 64 or any(c not in '0123456789abcdef' for c in request_id):
        raise ValueError('transfer request id is invalid')
    home = Path(home).resolve()
    current_root, legacy_root = home / 'work', home / 'transfer'
    current = current_root / f'{TRANSFER_WORK_KIND}-{request_id}'
    legacy = legacy_root / request_id
    has_current = _transfer_directory(current_root) and _transfer_directory(current)
    if _transfer_directory(legacy_root) and _transfer_directory(legacy):
        if has_current:
            raise ValueError('transfer request has two conflicting storage locations')
        return legacy
    if has_current:
        _transfer_directory(current / 'payload')
    return current / 'payload'


def transfer_state_paths(home: Path, *, on_error=None) -> list[Path]:
    """Recognize request ciphertext without loading transfer code.

    Custody and resume require a complete census and raise on uncertainty.
    Cleanup may collect failures through on_error(path, reason), preserving
    damaged candidates while inspecting independent, valid requests.
    """
    home = Path(home).resolve()
    found: dict[str, Path] = {}
    seen: set[str] = set()

    def failed(path, exc):
        if on_error is None:
            raise exc
        on_error(path, str(exc))

    for root, prefix in ((home / 'transfer', ''), (home / 'work', f'{TRANSFER_WORK_KIND}-')):
        try:
            if not _transfer_directory(root):
                continue
            with os.scandir(root) as children:
                count = 0
                for child in children:
                    if prefix and not child.name.startswith(prefix):
                        continue
                    request_id = child.name.removeprefix(prefix) if prefix else child.name
                    if len(request_id) != 64 or any(c not in '0123456789abcdef' for c in request_id):
                        continue
                    # Unrelated work and fixed coordination do not use this cap.
                    if count >= 4096:
                        raise OSError(f'transfer inventory exceeds its bounded census: {root}')
                    count += 1
                    group = root / child.name
                    try:
                        if not _transfer_directory(group):
                            continue
                        payload = group / 'payload' if prefix else group
                        if prefix and not _transfer_directory(payload):
                            continue
                        path = payload / 'state.enc'
                        try:
                            info = path.lstat()
                        except FileNotFoundError:
                            continue
                        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                                or getattr(info, 'st_file_attributes', 0) & 0x400):
                            raise OSError(f'transfer ciphertext is linked or replaced: {path}')
                        if request_id in seen:
                            found.pop(request_id, None)
                            raise OSError(f'transfer request has two conflicting storage locations: {request_id}')
                        seen.add(request_id)
                        found[request_id] = path
                    except OSError as exc:
                        failed(group, exc)
        except OSError as exc:
            failed(root, exc)
    return list(found.values())


def retired_plaintext_memory_residues(home: Path) -> list[Path]:
    """Return active-store paths left by the retired plaintext backend.

    This is a negative security inventory, not a compatibility reader. The
    current runtime never opens these files. Callers use one shared exact-name
    set to refuse active use/install and to report residue without rendering
    record content.
    """
    roots: list[Path] = [home / "memory"]
    projects_root = home / "projects"
    if projects_root.is_dir():
        roots.extend(
            child for child in projects_root.iterdir() if child.is_dir()
        )
    return [
        root / filename
        for root in roots
        for filename in _RETIRED_PLAINTEXT_MEMORY_FILENAMES
        if (root / filename).exists()
    ]


def store_presence(config=None) -> tuple[str, str | None]:
    """``('present' | 'absent' | 'error', detail)`` for the generated-memory
    store of ``config`` — a loaded Config object, a project-root str/Path,
    or None for the global home.

    Pure path probing — never constructs a ``MemoryStore``, whose
    constructor lazily provisions the encrypted store and seals key
    material. Every read-only surface (doctor checks, reconcile planning,
    CLI preambles) gates on this before touching the store, so a probe on
    a fresh home creates nothing.

    ``error`` is a first-class state, not absence: a permissions or
    filesystem failure while probing a REAL store must reach the operator
    as something to diagnose — collapsing it into "no store" would make
    every store-gated doctor check skip precisely when it is needed.
    ``detail`` carries the failure for that surface.

    Only the canonical encrypted authority counts as present. Retired
    plaintext paths are reported separately by
    :func:`retired_plaintext_memory_residues`; treating them as a usable store
    would reintroduce a second storage truth.

    ``config`` is duck-typed (``memory_root`` attribute) so this leaf
    module never imports the config package.
    """
    try:
        if isinstance(config, str | Path):
            # MemoryStore also accepts a project-root Path.
            found = memory_store_present(Path(config) / ".daecore")
        else:
            found = memory_store_present(home())
    except OSError as exc:
        return ("error", exception_text.reason(exc))
    return ("present", None) if found else ("absent", None)


def store_on_disk(config=None) -> bool:
    """Planner-facing bool over :func:`store_presence`: True only when a
    store is provably present. A probe ``error`` reads as not-present here
    because planners (reconcile eligibility, update currency) must never
    act on a store they cannot read — surfacing the error is doctor's job,
    via :func:`store_presence` directly.
    """
    return store_presence(config)[0] == "present"


__all__ = [
    "home",
    "codex_config_home",
    "models_home",
    "relay_script_path",
    "paths_equal",
    "memory_store_present",
    "memory_store_dirs",
    "TRANSFER_WORK_KIND",
    "transfer_request_directory",
    "transfer_state_paths",
    "retired_plaintext_memory_residues",
    "store_on_disk",
    "store_presence",
]
