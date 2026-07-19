"""Parser registry.

`auto` (parsers/auto.py) is the sole registered parser: it detects each
file's shape and dispatches to a per-shape extractor in `builtin.py`. A parser
is a callable taking (path, source_name, options, repo_root) and yielding chunk
dicts with the contract `storage.insert_chunk` expects: `source` (str),
`source_path` (str, repo-relative posix), `content` (str), and optional `date`,
`type`, `title`, `section_path`, `metadata`.

To support a new shape: add an extractor in `builtin.py`, a detection signal +
dispatch branch in `auto.py`, and a corpus fixture + label in `eval/parser/`.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from daecore import envconf

ChunkDict = dict[str, Any]
Parser = Callable[[Path, str, dict[str, Any], Path], list[ChunkDict]]
PARSER_CONTRACT_VERSION = 1

_REGISTRY: dict[str, Parser] = {}
_SOURCE_PATH_OVERRIDES: ContextVar[Mapping[Path, Path] | None] = ContextVar(
    'daecore_source_text_overrides',
    default=None,
)


@contextmanager
def source_text_overrides(mapping: Mapping[Path, Path]):
    """Make disk-backed discovery copies authoritative for one parse pass."""
    token = _SOURCE_PATH_OVERRIDES.set(mapping)
    try:
        yield
    finally:
        _SOURCE_PATH_OVERRIDES.reset(token)


def read_source_text(filepath: Path) -> str:
    """Read parser input, preferring an admission-frozen content snapshot."""
    overrides = _SOURCE_PATH_OVERRIDES.get()
    resolved = Path(filepath).resolve()
    if overrides is not None and resolved in overrides:
        resolved = overrides[resolved]
    return resolved.read_text(encoding='utf-8', errors='replace')


def register(name: str):
    """Decorator: register a parser under `name`.

    `auto` is the sole registered parser; the per-shape extractors in
    `builtin.py` are plain functions `auto` dispatches to, not registry entries.
    """
    def _decorator(fn: Parser) -> Parser:
        if name in _REGISTRY:
            raise ValueError(f"parser {name!r} already registered")
        _REGISTRY[name] = fn
        return fn
    return _decorator


def get(name: str) -> Parser:
    """Look up a parser by name. Raises KeyError if missing."""
    if name not in _REGISTRY:
        raise KeyError(
            f"parser {name!r} is not registered. Available: {sorted(_REGISTRY)}"
        )
    return _REGISTRY[name]


def names() -> list[str]:
    return sorted(_REGISTRY)


def relpath(filepath: Path, repo_root: Path) -> str:
    """Repo-relative posix path for chunk provenance.

    Preserves the existing chunk-id stability contract (chunk_id hashes
    content + source_path + section_path; same path → same id across runs).

    Note on cross-drive Windows: when `filepath` is on a different
    drive than `repo_root` the `relative_to` call raises and parsing falls
    through to the absolute-posix branch. That makes the chunk id
    machine-specific (absolute paths differ across machines) and breaks
    cross-machine cache reuse. The repo-root containment check in
    `_ensure_within_repo` catches this in practice, so the fallback
    branch should be unreachable — kept defensively.
    """
    p = Path(filepath).resolve()
    try:
        return p.relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def _ensure_within_repo(p: Path, repo_root: Path) -> Path:
    """Reject source paths that resolve outside `repo_root`.

    Without this fence, a `daecore.toml` with `path = "~/.ssh"` or
    `path = "/etc"` would be expanded as-is, indexed, and exposed via
    the fixed MCP recall tools.

    Escape hatch for power users: `DAECORE_ALLOW_OUTSIDE_REPO=1` disables
    the check — NOT recommended; whatever you index becomes recallable.
    """
    resolved = p.resolve()
    if bool(envconf.get('DAECORE_ALLOW_OUTSIDE_REPO')):
        return resolved
    rr = repo_root.resolve()
    try:
        resolved.relative_to(rr)
    except ValueError:
        raise ValueError(
            f"source path {p!s} resolves to {resolved!s} which is outside "
            f"repo_root {rr!s}. Daecore sources must live inside the repo. "
            f"Set DAECORE_ALLOW_OUTSIDE_REPO=1 to override (exposes arbitrary "
            f"files via MCP recall tools — only do this if you trust the "
            f"daecore.toml author)."
        ) from None
    return resolved


def expand_paths(
    source_path: str | None,
    source_path_glob: str | None,
    glob: str | None,
    recursive: bool,
    repo_root: Path,
    exclude_globs: tuple[str, ...] | list[str] | None = None,
) -> Iterable[Path]:
    """Resolve a SourceConfig's path/path_glob/glob into a sorted list of files.

    Centralized here so every parser sees the same resolution semantics.
    Every produced path is checked against `_ensure_within_repo`.

    Behavior:
      - `path_glob`: posix-style glob from `repo_root` (e.g. "docs/logs/*.md")
      - `path` + `glob` + recursive=True: rglob('glob') under path
      - `path` + `glob`: glob('glob') under path
      - `path` + recursive=True (no glob): all files under path
      - `path` without glob/recursive: that single file or all files in dir

    `exclude_globs` (POSIX-style, relative to `repo_root`) are applied as
    a final filter — paths matching any of the excludes are dropped. Used
    by catch-all sources (e.g. `path="docs"` + `glob="**/*.md"`) to avoid
    double-indexing files covered by narrower sibling sources.
    """
    out: list[Path] = []
    if source_path_glob:
        out.extend((repo_root / Path(p)) for p in repo_root.glob(source_path_glob))
    if source_path:
        sp = Path(source_path).expanduser()
        if not sp.is_absolute():
            sp = repo_root / sp
        # Enforce repo-root containment BEFORE any filesystem walk so a
        # malicious `path = "/etc"` can't even get a directory listing.
        sp = _ensure_within_repo(sp, repo_root)
        if sp.is_file():
            out.append(sp)
        elif sp.is_dir():
            if glob:
                out.extend(sp.rglob(glob) if recursive else sp.glob(glob))
            elif recursive:
                out.extend(p for p in sp.rglob('*') if p.is_file())
            else:
                out.extend(p for p in sp.iterdir() if p.is_file())
    # Final containment pass — covers symlinks/junctions inside repo_root
    # that could resolve outside, plus path_glob outputs.
    contained = sorted({_ensure_within_repo(p, repo_root) for p in out})

    if exclude_globs:
        import fnmatch as _fnmatch
        import os as _os
        import os.path as _osp
        # `os.path.realpath` (unlike `Path.resolve` on some Windows builds)
        # reliably expands 8.3 short names on Windows so the rel-path
        # below uses the same form whether the caller passed `tmpXYZ`
        # or `YOU~1\AppData\Local\Temp\tmpXYZ`.
        root_real = _osp.realpath(str(repo_root))
        kept = []
        for p in contained:
            p_real = _osp.realpath(str(p))
            try:
                rel = _osp.relpath(p_real, root_real)
            except ValueError:
                # Different drives — defensive only; containment already enforced.
                continue
            if rel.startswith('..'):
                continue
            rel_posix = rel.replace(_os.sep, '/')
            if not any(_fnmatch.fnmatch(rel_posix, pat) for pat in exclude_globs):
                kept.append(p)
        return kept
    return contained


# Import side-effect: `auto` registers itself as the sole parser. `builtin`
# holds the per-shape extractors `auto` dispatches to (no registration); it is
# imported here so both modules load when the registry is first touched.
from daecore.parsers import (  # noqa: E402
    auto,  # noqa: E402,F401
    builtin,  # noqa: E402,F401
)
