"""Parser registry.

`auto` (parsers/auto.py) is the sole registered parser: it detects each
file's shape and dispatches to a per-shape extractor in `builtin.py`. A parser
is a callable taking (path, source_name, options, repo_root) and returning a
parse outcome whose chunks follow the contract
`storage.index.chunk_projection.insert_chunk` expects: `source` (str),
`source_path` (str, repo-relative posix), `content` (str), and optional `date`,
`type`, `title`, `section_path`, `metadata`.

To support a new shape: add an extractor in `builtin.py`, an extension rule or
detection signal plus dispatch branch in `auto.py`, and representative contract
coverage. Markdown shape changes additionally require a labelled parser corpus
fixture because they alter confidence scoring.
"""
from __future__ import annotations

import fnmatch
import glob as globlib
import os
from collections.abc import Iterable
from functools import cache
from pathlib import Path, PurePosixPath

from daecore import file_probe
from daecore.filesystem_walk import (
    INTRINSIC_SKIP_DIRS,
    TraversalIncompleteError,
    logical_relative_path,
    physical_path,
    resolved_logical_path,
    usable_path,
    walk_files,
)

from ._registry import get, names, register
from ._source import (
    ChunkDict,
    ExtractionOutcome,
    ParseDisposition,
    Parser,
    extract_source_document,
    held_source_text,
    open_source_text,
    read_source_text,
    relpath,
    resolve_source_path,
    source_text_overrides,
)

PARSER_CONTRACT_VERSION = 10


def _ensure_within_repo(p: Path, repo_root: Path) -> Path:
    """Reject source paths that resolve outside `repo_root`.

    Without this fence, a configuration with `path = "~/.ssh"` or
    `path = "/etc"` would be expanded as-is, indexed, and exposed via
    the fixed MCP recall tools. Workspace containment is an intrinsic
    safety boundary: declared sources never bypass it, and no override
    exists.
    """
    resolved = resolved_logical_path(p)
    rr = resolved_logical_path(repo_root)
    try:
        resolved.relative_to(rr)
    except ValueError:
        raise ValueError(
            f"source path {p!s} resolves to {resolved!s} which is outside "
            f"repo_root {rr!s}. Daecore sources must live inside the "
            f"workspace root; containment is not configurable."
        ) from None
    return usable_path(resolved)


def _reject_intrinsic_source_anchor(anchor: Path, repo_root: Path) -> None:
    """A source may not point INTO an intrinsic tree (`.git`, `.daecore`, …).

    VCS metadata and Daecore's own mutable state are structural boundaries
    every intake lane shares; a declared source naming one is an operator
    error, not a preference.
    """
    try:
        rel = logical_relative_path(anchor, repo_root)
    except (OSError, ValueError):
        return
    components = PurePosixPath(rel).parts
    intrinsic = set(components) & INTRINSIC_SKIP_DIRS
    if intrinsic:
        raise ValueError(
            f"source path {rel!r} enters {sorted(intrinsic)!r}: VCS metadata "
            "and Daecore-internal state are never indexable"
        )


def matches_posix_glob(path: str, pattern: str, *, anchored: bool) -> bool:
    """Match POSIX path segments with ``**`` allowed to match zero levels."""

    normalized_path = path.replace('\\', '/')
    normalized_pattern = pattern.replace('\\', '/')
    if os.name == 'nt':
        normalized_path = normalized_path.casefold()
        normalized_pattern = normalized_pattern.casefold()
    path_parts = PurePosixPath(normalized_path).parts
    pattern_parts = PurePosixPath(normalized_pattern).parts
    if not anchored and (not pattern_parts or pattern_parts[0] != '**'):
        pattern_parts = ('**', *pattern_parts)

    @cache
    def _match(path_index: int, pattern_index: int) -> bool:
        if pattern_index == len(pattern_parts):
            return path_index == len(path_parts)
        current = pattern_parts[pattern_index]
        if current == '**':
            return _match(path_index, pattern_index + 1) or (
                path_index < len(path_parts)
                and _match(path_index + 1, pattern_index)
            )
        return (
            path_index < len(path_parts)
            and fnmatch.fnmatchcase(path_parts[path_index], current)
            and _match(path_index + 1, pattern_index + 1)
        )

    return _match(0, 0)


def matches_exclude_glob(path: str, pattern: str) -> bool:
    """Match a source exclusion with its established full-path semantics.

    ``exclude_globs`` historically used ``fnmatch`` against the complete
    workspace-relative path, where ``*`` can cross ``/``. Keep that contract
    separate from source ``glob`` and ``path_glob``, whose matching is
    segment-aware. Windows follows filesystem case behavior.
    """
    normalized_path = path.replace('\\', '/')
    normalized_pattern = pattern.replace('\\', '/')
    if os.name == 'nt':
        normalized_path = normalized_path.casefold()
        normalized_pattern = normalized_pattern.casefold()
    return fnmatch.fnmatchcase(normalized_path, normalized_pattern)


def _walk_declared(
    root: Path,
    *,
    recursive: bool,
    repo_root: Path,
    max_depth: int | None = None,
    should_descend=None,
):
    """Run the shared traversal and fail closed for declared sources."""

    result = walk_files(
        root,
        recursive=recursive,
        max_depth=max_depth,
        skip_dirs=INTRINSIC_SKIP_DIRS,
        containment_root=repo_root,
        should_descend=should_descend,
    )
    outside = next(
        (
            issue
            for issue in result.report.issues
            if issue.reason.startswith("resolves outside traversal boundary")
        ),
        None,
    )
    if outside is not None:
        raise ValueError(
            f"source path resolves outside repo_root: {outside.rel_path}"
        )
    if not result.report.complete:
        raise TraversalIncompleteError(result.report)
    return result.files


def _source_glob_anchor(pattern: str, repo_root: Path) -> tuple[Path, tuple[str, ...]]:
    """Return the literal prefix and remaining pattern components."""

    parts = PurePosixPath(pattern.replace('\\', '/')).parts
    prefix: list[str] = []
    for part in parts:
        if globlib.has_magic(part):
            break
        prefix.append(part)
    return repo_root.joinpath(*prefix), parts[len(prefix):]


def _path_prefix_can_match(path: str, pattern: str) -> bool:
    """Return whether a directory path can contain a match for ``pattern``."""

    normalized_path = path.replace('\\', '/')
    normalized_pattern = pattern.replace('\\', '/')
    if os.name == 'nt':
        normalized_path = normalized_path.casefold()
        normalized_pattern = normalized_pattern.casefold()
    path_parts = PurePosixPath(normalized_path).parts
    pattern_parts = PurePosixPath(normalized_pattern).parts

    @cache
    def _match(path_index: int, pattern_index: int) -> bool:
        if path_index == len(path_parts):
            return pattern_index < len(pattern_parts)
        if pattern_index == len(pattern_parts):
            return False
        current = pattern_parts[pattern_index]
        if current == '**':
            return _match(path_index, pattern_index + 1) or _match(
                path_index + 1,
                pattern_index,
            )
        return fnmatch.fnmatchcase(path_parts[path_index], current) and _match(
            path_index + 1,
            pattern_index + 1,
        )

    return _match(0, 0)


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
        pattern = source_path_glob.replace('\\', '/')
        anchor, remainder = _source_glob_anchor(pattern, repo_root)
        if not remainder:
            candidate = _ensure_within_repo(anchor, repo_root)
            _reject_intrinsic_source_anchor(candidate, repo_root)
            if file_probe.path_is_file(os.fspath(physical_path(candidate))):
                out.append(candidate)
        else:
            anchor = _ensure_within_repo(anchor, repo_root)
            _reject_intrinsic_source_anchor(anchor, repo_root)
            if file_probe.path_is_dir(os.fspath(physical_path(anchor))):
                unbounded = any(part == '**' for part in remainder)
                max_depth = None if unbounded else max(len(remainder) - 1, 0)
                anchor_parts = PurePosixPath(
                    logical_relative_path(anchor, repo_root)
                ).parts

                def _could_match(relative_directory: str) -> bool:
                    directory = PurePosixPath(
                        *anchor_parts,
                        *PurePosixPath(relative_directory).parts,
                    ).as_posix()
                    return _path_prefix_can_match(directory, pattern)

                for item in _walk_declared(
                    anchor,
                    recursive=unbounded or max_depth > 0,
                    max_depth=max_depth,
                    repo_root=repo_root,
                    should_descend=_could_match,
                ):
                    rel = logical_relative_path(item.path, repo_root)
                    if matches_posix_glob(rel, pattern, anchored=True):
                        out.append(item.path)
    if source_path:
        sp = Path(source_path).expanduser()
        if not sp.is_absolute():
            sp = repo_root / sp
        # Enforce repo-root containment BEFORE any filesystem walk so a
        # malicious `path = "/etc"` can't even get a directory listing.
        sp = _ensure_within_repo(sp, repo_root)
        _reject_intrinsic_source_anchor(sp, repo_root)
        if file_probe.path_is_file(os.fspath(physical_path(sp))):
            out.append(sp)
        elif file_probe.path_is_dir(os.fspath(physical_path(sp))):
            if glob:
                glob_parts = PurePosixPath(glob.replace('\\', '/')).parts
                explicit_recursive = any(part == '**' for part in glob_parts)
                walk_recursive = recursive or explicit_recursive or len(glob_parts) > 1
                walk_max_depth = (
                    None
                    if recursive or explicit_recursive
                    else max(len(glob_parts) - 1, 0)
                )
            else:
                walk_recursive = recursive
                walk_max_depth = None
            for item in _walk_declared(
                sp,
                recursive=walk_recursive,
                max_depth=walk_max_depth,
                repo_root=repo_root,
            ):
                if glob and not matches_posix_glob(
                    item.rel_path,
                    glob,
                    anchored=not recursive,
                ):
                    continue
                out.append(item.path)
    # Final containment pass — covers symlinks/junctions inside repo_root
    # that could resolve outside, plus path_glob outputs. Files that resolve
    # into an intrinsic tree (a symlink into `.git/`, a glob touching
    # `.daecore/`) drop structurally, the same way non-regular files do.
    contained_by_identity: dict[str, Path] = {}
    for path in out:
        contained = _ensure_within_repo(path, repo_root)
        try:
            rel_parts = PurePosixPath(
                logical_relative_path(contained, repo_root)
            ).parts
        except (OSError, ValueError):
            continue
        if set(rel_parts[:-1]) & INTRINSIC_SKIP_DIRS:
            continue
        identity = os.path.normcase(str(resolved_logical_path(contained)))
        contained_by_identity[identity] = contained
    contained = sorted(
        contained_by_identity.values(),
        key=lambda path: os.path.normcase(str(resolved_logical_path(path))),
    )

    if exclude_globs:
        kept = []
        for p in contained:
            try:
                rel_posix = logical_relative_path(p, repo_root)
            except (OSError, ValueError):
                # Different drives — defensive only; containment already enforced.
                continue
            if not any(
                matches_exclude_glob(rel_posix, pat)
                for pat in exclude_globs
            ):
                kept.append(p)
        return kept
    return contained


# Import side-effect: auto registers itself through the independent registry.
# builtin owns shape dispatch; format providers do not register parser keys.
from daecore.parsers import (  # noqa: E402
    auto,  # noqa: E402,F401
    builtin,  # noqa: E402,F401
)

__all__ = [
    'ChunkDict', 'ParseDisposition', 'Parser', 'source_text_overrides', 'extract_source_document',
    'ExtractionOutcome', 'resolve_source_path', 'held_source_text', 'read_source_text',
    'open_source_text', 'relpath', 'register', 'get', 'names', 'PARSER_CONTRACT_VERSION',
    'expand_paths', 'auto', 'builtin',
]
