"""Canonical home-dir resolution.

Every package consumer imports ``home()`` from here; no module re-implements
the resolution order. The rule itself lives in
:func:`daecore.relay_support.home_location.daecore_home`, because the launcher
and the stable stdio relay must resolve the same directory while importing
nothing from this package.
"""
from __future__ import annotations

import os
import stat
from pathlib import Path

from daecore import exception_text, file_probe
from daecore.digests import is_sha256
from daecore.relay_support import home_location


def home() -> Path:
    """Resolve the Daecore home directory.

    ``DAECORE_HOME`` wins when set to a non-empty, non-whitespace value, then
    the home pointer in the per-user control directory, then ``~/.daecore``.
    The directory is NOT created here — callers create on demand (creating in
    this helper would couple read-only path resolution to a write effect).
    """
    return home_location.daecore_home()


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


def claude_config_home(user_home: Path | None = None) -> Path:
    """Claude Code's user configuration directory.

    ``CLAUDE_CONFIG_DIR`` relocates the whole ``~/.claude`` tree, memory
    included.  Keeping that resolution here prevents setup, repair, cleanup and
    import from using a default-profile path the active Claude profile never
    reads.
    """
    override = os.environ.get("CLAUDE_CONFIG_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    return (user_home or Path.home()) / ".claude"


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


def relay_script_path() -> Path:
    """Stable path of the native-free MCP relay script, outside every home and runtime.

    The relay (``daecore.relay``) is stdlib-only by design so it can be copied
    out of the versioned runtime. Host MCP configurations launch this copy,
    ``relay/mcp_relay.py`` beside the private Python, and never a file under
    ``runtime/daecore-<ver>/``, which ordinary runtime collection may sweep, or
    under the home, which a relocation moves. So moving the home changes no
    host configuration, and an account has one relay as it has one private
    Python. Setup writes this copy, the update transaction replaces it before
    each flip and restores it when the update rolls back, and a purge removes
    it with the private Python. The published file is named ``mcp_relay.py``
    although the source module is ``daecore/relay.py``; the two names are
    deliberately independent.
    """
    from _daecore_entry import managed_python_root

    return managed_python_root().parent / "relay" / "mcp_relay.py"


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
    if file_probe.path_is_dir(projects_root):
        for child in projects_root.iterdir():
            if file_probe.path_is_dir(child) and file_probe.path_exists(child / "store.enc"):
                dirs.append(child)
    return dirs


def memory_store_present(home: Path) -> bool:
    """True when the canonical generated-memory store exists under ``home``.

    Other ``projects/*/store.enc`` files are not the installation-global
    generated-memory authority.
    """
    return file_probe.path_exists(home / "projects" / "default" / "store.enc")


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
    """Resolve a receive request's payload inside its work group."""
    if not is_sha256(request_id):
        raise ValueError('transfer request id is invalid')
    root = Path(home).resolve() / 'work'
    group = root / f'{TRANSFER_WORK_KIND}-{request_id}'
    if _transfer_directory(root) and _transfer_directory(group):
        _transfer_directory(group / 'payload')
    return group / 'payload'


def transfer_state_paths(home: Path, *, on_error=None) -> list[Path]:
    """Recognize request ciphertext without loading transfer code.

    Custody and resume require a complete census and raise on uncertainty.
    Cleanup may collect failures through on_error(path, reason), preserving
    damaged candidates while inspecting independent, valid requests.
    """
    root = Path(home).resolve() / 'work'
    prefix = f'{TRANSFER_WORK_KIND}-'
    found: list[Path] = []

    def failed(path, exc):
        if on_error is None:
            raise exc
        on_error(path, str(exc))

    try:
        if not _transfer_directory(root):
            return found
        with os.scandir(root) as children:
            count = 0
            for child in children:
                if not child.name.startswith(prefix):
                    continue
                request_id = child.name.removeprefix(prefix)
                if not is_sha256(request_id):
                    continue
                # Unrelated work and fixed coordination do not use this cap.
                if count >= 4096:
                    raise OSError(f'transfer inventory exceeds its bounded census: {root}')
                count += 1
                group = root / child.name
                try:
                    if not _transfer_directory(group) or not _transfer_directory(group / 'payload'):
                        continue
                    path = group / 'payload' / 'state.enc'
                    try:
                        info = path.lstat()
                    except FileNotFoundError:
                        continue
                    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                            or getattr(info, 'st_file_attributes', 0) & 0x400):
                        raise OSError(f'transfer ciphertext is linked or replaced: {path}')
                    found.append(path)
                except OSError as exc:
                    failed(group, exc)
    except OSError as exc:
        failed(root, exc)
    return found


def store_presence() -> tuple[str, str | None]:
    """``('present' | 'absent' | 'error', detail)`` for the installation's
    generated-memory store.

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

    Only the canonical encrypted authority counts as present.
    """
    try:
        found = memory_store_present(home())
    except OSError as exc:
        return ("error", exception_text.reason(exc))
    return ("present", None) if found else ("absent", None)


def store_on_disk() -> bool:
    """Planner-facing bool over :func:`store_presence`: True only when a
    store is provably present. A probe ``error`` reads as not-present here
    because planners (reconcile eligibility, update currency) must never
    act on a store they cannot read — surfacing the error is doctor's job,
    via :func:`store_presence` directly.
    """
    return store_presence()[0] == "present"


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
    "store_on_disk",
    "store_presence",
]
