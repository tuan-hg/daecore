"""Parser registry — markdown shapes Daecore can chunk natively.

Each parser is a callable that takes (path, source_name, options, repo_root)
and yields chunk dicts. Chunk dicts have the contract `storage.insert_chunk`
expects: `source` (str), `source_path` (str, repo-relative posix), `content`
(str), and optional `date`, `type`, `title`, `section_path`, `metadata`.

To add a parser: implement the callable, register via `@register('name')`.
daecore.toml `[[sources]] parser = "<name>"` then routes to it.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any
from daecore import envconf

ChunkDict = dict[str, Any]
Parser = Callable[[Path, str, dict[str, Any], Path], list[ChunkDict]]

_REGISTRY: dict[str, Parser] = {}


def register(*names: str):
    """Decorator: register a parser under one or more names.

    First positional arg is the primary/canonical name; remaining args
    are aliases (typically the deprecated pre-rename names kept for
    back-compat with existing daecore.toml installs). Looked up identically
    via `get(name)`.

    Single-arg call (`@register('foo')`) keeps the original semantics.
    """
    def _decorator(fn: Parser) -> Parser:
        for name in names:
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
    drive than `repo_root` the `relative_to` call raises and we fall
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
    the MCP `recall_<source>` tools.

    Escape hatch for power users: `DAECORE_ALLOW_OUTSIDE_REPO=1` disables
    the check — NOT recommended; whatever you index becomes recallable.
    """
    import os as _os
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


# Import-side-effect: registers all built-in parsers.
from daecore.parsers import builtin  # noqa: E402,F401
# Import-side-effect: registers the `auto` parser (universal/dispatcher).
# Must come AFTER builtin import — `auto` dispatches into builtin extractors.
from daecore.parsers import auto  # noqa: E402,F401
