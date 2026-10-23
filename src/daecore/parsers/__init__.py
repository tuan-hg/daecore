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
import io
import os
from collections.abc import Callable, Iterable, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import cache
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from daecore import file_probe
from daecore.file_read import lexical_path, open_checked_regular
from daecore.filesystem_walk import (
    INTRINSIC_SKIP_DIRS,
    TraversalIncompleteError,
    logical_relative_path,
    physical_path,
    resolved_logical_path,
    usable_path,
    walk_files,
)
from daecore.input_budget import DocumentLimitExceeded, OverLimitInput, bounded_text_lines, charge

ChunkDict = dict[str, Any]
ParseDisposition = Literal['parsed', 'empty', 'unreadable', 'malformed', 'unsupported']
Parser = Callable[[Path, str, dict[str, Any], Path], Any]
PARSER_CONTRACT_VERSION = 10

_REGISTRY: dict[str, Parser] = {}
_SOURCE_PATH_OVERRIDES: ContextVar[Mapping[Path, Path | OverLimitInput] | None] = ContextVar(
    'daecore_source_text_overrides',
    default=None,
)
_HELD_SOURCE_TEXT: ContextVar[tuple[Path, str] | None] = ContextVar(
    'daecore_held_source_text',
    default=None,
)
_EXTRACTION_SESSION: ContextVar = ContextVar('daecore_extraction_session', default=None)


@contextmanager
def source_text_overrides(mapping: Mapping[Path, Path | OverLimitInput] | None, *, extraction_session=None):
    """Make disk-backed discovery copies authoritative for one parse pass."""
    from daecore.document_extraction.session import ExtractionSession

    inherited = _EXTRACTION_SESSION.get() if extraction_session is None else None
    session = extraction_session or inherited or ExtractionSession()
    extraction_token = _EXTRACTION_SESSION.set(session)
    token = _SOURCE_PATH_OVERRIDES.set(
        {lexical_path(key): value for key, value in mapping.items()} if mapping is not None else None
    )
    primary: BaseException | None = None
    try:
        yield
    except BaseException as exc:
        primary = exc
        raise
    finally:
        _SOURCE_PATH_OVERRIDES.reset(token)
        _EXTRACTION_SESSION.reset(extraction_token)
        try:
            if extraction_session is None and inherited is None:
                session.close()
            elif inherited is None:
                session.stop_worker()
        except Exception as cleanup:  # noqa: BLE001 - preserve a failed parse
            if primary is None:
                raise
            primary.add_note(f'document extraction cleanup failed: {cleanup}')


def extract_source_document(filepath: Path, *, sha256: str):
    """Decode the frozen bytes, reusing this parse pass's verified projection."""
    from daecore.document_extraction import extract_document

    session = _EXTRACTION_SESSION.get()
    extract = session.extract if session is not None else extract_document
    return extract(resolve_source_path(filepath), suffix=filepath.suffix, sha256=sha256)


@dataclass(frozen=True)
class ExtractionOutcome:
    """Extractor result before the auto parser adds shape and byte evidence."""

    chunks: list[ChunkDict]
    disposition: ParseDisposition
    reason: str
    records_seen: int = 0
    records_emitted: int = 0
    skipped_records: int = 0
    malformed_records: int = 0


def resolve_source_path(filepath: Path) -> Path:
    """Resolve the bytes parsers must read for a logical source path.

    A planned file over its input limit has no frozen copy; it raises that
    limit without ever opening the live file.
    """
    overrides = _SOURCE_PATH_OVERRIDES.get()
    logical = lexical_path(filepath)
    if overrides is None:
        return logical
    try:
        resolved = overrides[logical]
    except KeyError:
        raise OSError(f'source is absent from the frozen input plan: {logical}') from None
    if isinstance(resolved, OverLimitInput):
        raise DocumentLimitExceeded(logical, resolved.reason)
    return resolved


@contextmanager
def held_source_text(filepath: Path, data: bytes):
    """Decode captured bytes once and share the text with whole-file extractors.

    The bytes that were hashed as the parser's input are then exactly the bytes
    each extractor decodes, and the text an index stores for the document is
    the text its passages came from.
    """
    with io.TextIOWrapper(io.BytesIO(data), encoding='utf-8', errors='replace') as handle:
        text = handle.read()
    token = _HELD_SOURCE_TEXT.set((lexical_path(filepath), text))
    try:
        yield text
    finally:
        _HELD_SOURCE_TEXT.reset(token)


def read_source_text(filepath: Path) -> str:
    """Read parser input, preferring an admission-frozen content snapshot."""
    held = _HELD_SOURCE_TEXT.get()
    if held is not None and held[0] == lexical_path(filepath):
        return held[1]
    resolved = resolve_source_path(filepath)
    with open_checked_regular(resolved) as fd:
        size = os.fstat(fd).st_size
        charge(allocation=size * 12)
        with os.fdopen(os.dup(fd), 'rb') as binary:
            with io.TextIOWrapper(binary, encoding='utf-8', errors='replace') as handle:
                return handle.read(size + 1)


@contextmanager
def open_source_text(filepath: Path, *, newline: str | None = None):
    """Stream parser text from the same frozen source used by whole-file reads."""
    resolved = resolve_source_path(filepath)
    with resolved.open(
        'r',
        encoding='utf-8',
        errors='replace',
        newline=newline,
    ) as handle:
        yield bounded_text_lines(handle)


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
    try:
        return lexical_path(filepath).relative_to(lexical_path(repo_root)).as_posix()
    except (OSError, ValueError):
        return lexical_path(filepath).as_posix()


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


# Import side-effect: `auto` registers itself as the sole parser. `builtin`
# holds the per-shape extractors `auto` dispatches to (no registration); it is
# imported here so both modules load when the registry is first touched.
from daecore.parsers import (  # noqa: E402
    auto,  # noqa: E402,F401
    builtin,  # noqa: E402,F401
)
