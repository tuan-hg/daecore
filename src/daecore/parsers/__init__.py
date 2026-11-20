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

import os
from collections.abc import Callable, Sequence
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
from daecore.ignore_policy import IgnoreRules, PatternList, workspace_ignore_case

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


def visit_source_files(source_path: str, files: Sequence[str], repo_root: Path,
                       visitor: Callable[[Path], None], *,
                       cancelled: Callable[[], bool] | None = None,
                       preserve_aliases: bool = False) -> None:
    """Visit declared members under the parser's shared membership rules.

    Every visited path is checked for containment and intrinsic exclusions.
    A failed visit or traversal raises; earlier visits do not prove complete
    coverage. The visitor keeps lexical names; `expand_paths` resolves and
    deduplicates them for the document parser.

    `path` names one file or one folder relative to `repo_root`. A file is the
    source's only member and lists no `files`. A folder must list them, and
    they read as a .gitignore placed in that folder would, under the
    workspace's case rule: the last matching line decides, a `!` line drops a
    path again, and a matched folder takes everything inside it. The walk
    enters only the folders a line can reach.
    """
    sp = Path(source_path).expanduser()
    if not sp.is_absolute():
        sp = repo_root / sp
    # Enforce repo-root containment BEFORE any filesystem walk so a
    # malicious `path = "/etc"` can't even get a directory listing.
    contained_anchor = _ensure_within_repo(sp, repo_root)
    _reject_intrinsic_source_anchor(contained_anchor, repo_root)
    if not preserve_aliases:
        sp = contained_anchor

    def visit(path: Path) -> None:
        if cancelled is not None and cancelled():
            raise InterruptedError('declared source visit cancelled')
        contained = _ensure_within_repo(path, repo_root)
        rel_parts = PurePosixPath(logical_relative_path(contained, repo_root)).parts
        if not set(rel_parts[:-1]) & INTRINSIC_SKIP_DIRS:
            visitor(path)

    if file_probe.path_is_file(os.fspath(physical_path(sp))):
        if files:
            raise ValueError(
                f"source path {source_path!r} is a file; `files` selects "
                "inside a folder only"
            )
        visit(sp)
    elif file_probe.path_is_dir(os.fspath(physical_path(sp))):
        if not files:
            raise ValueError(
                f"source path {source_path!r} is a folder; list the files it "
                "takes with `files`"
            )
        lines = PatternList(
            '\n'.join(files), ignore_case=workspace_ignore_case(repo_root),
        )
        # A path the lines match, alone or through a folder above it, is
        # taken: exactly the paths git would ignore.
        taken = IgnoreRules((lines,))
        def keep_file(relative: str) -> bool:
            if taken.is_ignored(relative):
                visit(sp / relative)
            return False

        result = walk_files(
            sp,
            recursive=True,
            skip_dirs=INTRINSIC_SKIP_DIRS,
            containment_root=repo_root,
            should_descend=lambda folder: (
                taken.is_ignored(folder, is_dir=True)
                or lines.may_match_inside(folder)
            ),
            keep_file=keep_file,
            cancelled=cancelled,
            preserve_aliases=preserve_aliases,
        )
        # A cancelled walk is reported as cancelled, whatever else it met before it stopped.
        if result.report.error == 'TraversalCancelled':
            raise TraversalIncompleteError(result.report)
        outside = next((issue for issue in result.report.issues
                        if issue.reason.startswith('resolves outside traversal boundary')), None)
        if outside is not None:
            raise ValueError(f'source path resolves outside repo_root: {outside.rel_path}')
        if not result.report.complete:
            raise TraversalIncompleteError(result.report)


def expand_paths(source_path: str, files: Sequence[str], repo_root: Path) -> list[Path]:
    """Return sorted, resolved, unique members of a declared source."""
    contained_by_identity: dict[str, Path] = {}

    def collect(path: Path) -> None:
        contained = _ensure_within_repo(path, repo_root)
        identity = os.path.normcase(str(resolved_logical_path(contained)))
        contained_by_identity[identity] = contained

    visit_source_files(source_path, files, repo_root, collect)
    return sorted(
        contained_by_identity.values(),
        key=lambda path: os.path.normcase(str(resolved_logical_path(path))),
    )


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
    'expand_paths', 'visit_source_files', 'auto', 'builtin',
]
