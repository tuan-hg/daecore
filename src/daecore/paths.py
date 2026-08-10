"""Canonical home-dir resolution.

Single source for ``DAECORE_HOME`` resolution. Every consumer imports
``home()`` from here; no module re-implements the env+fallback dance.

A change to home-dir resolution (XDG support, sandbox in tests) is a
one-file edit instead of 14+.
"""
from __future__ import annotations

import os
from pathlib import Path


def home() -> Path:
    """Resolve the Daecore home directory.

    Resolution order: ``DAECORE_HOME`` environment variable wins when
    set to a non-empty, non-whitespace value; otherwise falls back to
    ``~/.daecore``.

    The directory is NOT created here — callers create on demand
    (creating in this helper would couple read-only path resolution
    to a write effect).

    Whitespace-only env values fall through to the default — the
    previous ad-hoc implementations were inconsistent on this point.
    """
    override = os.environ.get("DAECORE_HOME", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return Path.home() / ".daecore"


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


def effective_home(config=None) -> Path:
    """The home that actually holds the store, honoring a relocated memory root.

    :func:`home` resolves ``DAECORE_HOME`` only. The store can be relocated via
    ``DAECORE_MEMORY_HOME`` (→ ``config.memory_root``), and then it lives under
    ``memory_root``'s parent, which can differ from :func:`home`. Resolution:

      1. an explicit ``config.memory_root`` (when a loaded config is supplied) →
         its parent — the caller already resolved the override, so it wins;
      2. else the ``DAECORE_MEMORY_HOME`` env override → its parent — a caller
         without a config still honors the relocation;
      3. else :func:`home` — the default store lives under ``home()/projects``.

    This is the single config-aware store-home resolver; surfaces that must act
    on the REAL store home (the ``--purge`` sweep, the encrypted-store presence
    probe) use it instead of re-deriving ``memory_root.parent`` inline. ``config``
    is duck-typed (``memory_root`` attribute) so this leaf module never imports
    the config package.
    """
    if config is not None:
        memory_root = getattr(config, "memory_root", None)
        if memory_root is not None:
            return Path(memory_root).parent
    override = os.environ.get("DAECORE_MEMORY_HOME", "").strip()
    if override:
        return Path(override).expanduser().parent
    return home()


def relay_script_path(daecore_home: Path | None = None) -> Path:
    """Stable, version-independent path of the native-free MCP relay script.

    The relay (``daecore.scripts.mcp_relay``) is stdlib-only by design so it can
    be copied OUT of the versioned runtime and survive runtime GC. Host MCP
    configs point their launcher here — ``<home>/relay/mcp_relay.py`` — never
    into ``runtime/daecore-<ver>/…`` which the keep-2 GC sweeps, so a host wired
    against a since-collected runtime never dangles. Setup writes this copy and
    ``daecore update`` refreshes it after each flip.
    """
    root = daecore_home if daecore_home is not None else home()
    return root / "relay" / "mcp_relay.py"


def paths_equal(a: Path, b: Path) -> bool:
    """Platform-aware path equality.

    Windows NTFS is case-insensitive by default — ``Path("C:/Foo") == Path("c:/foo")``
    returns False but the two paths refer to the same file. Resolve both
    via the OS before comparing so the equality matches the filesystem
    semantics, not the textual representation.

    Falls back to direct comparison if either resolve() raises (e.g.,
    path does not exist on disk).
    """
    try:
        return a.resolve() == b.resolve()
    except OSError:
        return a == b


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
    Other project directories can hold Archon audit stores; this conservative
    helper retains them because uninstall and integrity checks must not delete
    or overlook encrypted governance artifacts.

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

    Other ``projects/*/store.enc`` files may be project-scoped Archon stores,
    so they do not prove that the installation-global generated-memory
    authority has been provisioned.
    """
    return (home / "projects" / "default" / "store.enc").exists()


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
            memory_root = getattr(config, "memory_root", None)
            if memory_root:
                found = memory_store_present(Path(memory_root).parent)
            else:
                found = memory_store_present(effective_home())
    except OSError as exc:
        return ("error", f"{type(exc).__name__}: {exc}")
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
    "effective_home",
    "relay_script_path",
    "paths_equal",
    "memory_store_present",
    "memory_store_dirs",
    "retired_plaintext_memory_residues",
    "store_on_disk",
    "store_presence",
]
