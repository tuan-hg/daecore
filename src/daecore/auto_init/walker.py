"""Filesystem discovery for convention-based corpus discovery.

Walks the repo looking for markdown files worth indexing. The corpus-admission
cascade downstream (`daecore.admission`) decides knowledge-vs-junk per file;
the walker's only job is finding plausibly-indexable markdown without dragging
in build artifacts, vendored deps, or rotation logs.

Discovery rules:
  - `docs/` if present (recursive)
  - root-level `*.md` files (README, CHANGELOG, CONTRIBUTING, etc.)
  - any directory containing ≥3 `.md` files within 2 levels of repo root
    (catches `notes/`, `wiki/`, `journal/`, `adr/`)
  - skip directory list (POSIX names): see DEFAULT_SKIP_DIRS
  - depth cap: 6 directory levels under repo_root
  - very large CHANGELOG.md (>100 KB) treated as rotation artifact
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

# Directories that should never be walked. Most are vendored deps or
# build artifacts; `.git` is special. Names match exact basenames, not
# globs — a project called `node-modules-tutorial` (with the hyphen) is
# safe.
DEFAULT_SKIP_DIRS: frozenset[str] = frozenset({
    '.git',
    'node_modules',
    '.venv',
    'venv',
    'env',
    'dist',
    'build',
    '__pycache__',
    '.pytest_cache',
    '.tox',
    '.mypy_cache',
    '.ruff_cache',
    '.next',
    '.nuxt',
    'target',
    'out',
    'vendor',
    'site-packages',
    '.cache',
    '.idea',
    '.vscode',
    # NOTE: `archive` / `_archive` are deliberately NOT skipped. Archived
    # knowledge (compacted-out log entries, superseded-but-historical docs) is
    # valuable temporal corpus memory, and the admission cascade already gates
    # it per-content (Stage-1 data-dump sniff + Stage-2 knowledge centroid) —
    # real prose is admitted, junk is rejected — so a blunt dir-name skip here
    # would pre-empt admission and silently drop recallable history. Archive
    # dirs under a build root (`build/archive/`, `dist/…`) are still skipped
    # via their parent's entry above.
    # `templates` and `fixtures` hold scaffolding/test inputs that look
    # docs-like but aren't load-bearing for retrieval.
    'templates',
    'fixtures',
    # Knowledge-SHAPED test inputs live under these. A fixture markdown that
    # is byte-identical to a real lesson log would clear the Stage-2
    # embedding gate (the centroid can't tell a real doc from a content-
    # identical fake) -- so they are rejected here BY PATH at Stage-1,
    # before the embedding gate ever sees them. This is the documented
    # closure of the separation probe's only blind spot.
    'eval',
    'tests',
    'test',
})

# Cap on directory levels under repo_root the walker will descend.
# 6 covers `docs/foo/bar/baz/qux/file.md`; deeper means a monorepo or
# unusual layout that should be configured manually.
WALK_DEPTH_CAP: int = 6

# CHANGELOG files larger than this are treated as rotation artifacts —
# their size hurts retrieval (tons of low-signal "bumped X to Y" lines)
# and they're rarely the docs an agent recalls. User can re-include one
# manually in a hand-authored daecore.toml override.
LARGE_CHANGELOG_BYTES: int = 100_000

# Extensions the walker considers indexable. The universal `auto` parser
# detects each file's shape (markdown variants / plain text / JSONL) at
# index time, so all three are discoverable; the data-dump sniff in the
# admission cascade (not the walker) is what rejects a junk .jsonl. The
# walker stays shape-agnostic: its only job is finding plausibly-indexable
# prose without dragging in build artifacts.
INDEXABLE_SUFFIXES: frozenset[str] = frozenset({'.md', '.txt', '.jsonl'})


ExcludeReason = str


@dataclass(frozen=True)
class Candidate:
    """One markdown file the walker considers worth indexing."""
    path: Path                 # absolute, resolved
    rel_path: str              # POSIX, repo-root-relative
    size_bytes: int


@dataclass(frozen=True)
class ExcludedPath:
    """A path the walker considered but rejected. Surfaces in the report."""
    rel_path: str              # POSIX
    reason: ExcludeReason      # human-readable, e.g. 'matched skip-dir node_modules'


def discover_candidates(
    repo_root: Path,
    *,
    extra_skip_dirs: Iterable[str] = (),
    extra_skip_globs: Iterable[str] = (),
) -> tuple[list[Candidate], list[ExcludedPath]]:
    """Walk `repo_root` and return (candidates, excluded).

    `extra_skip_dirs` extends the default skip-dir set; useful for
    repo-local conventions (e.g. a `_archive/` folder). `extra_skip_globs`
    is reserved for future use — currently unused by the walker, but
    accepted so the signature is stable when `.gitignore` co-detection
    lands in v0.3.
    """
    repo_root = repo_root.resolve()
    skip_dirs = DEFAULT_SKIP_DIRS | frozenset(extra_skip_dirs)
    candidates: list[Candidate] = []
    excluded: list[ExcludedPath] = []
    seen_paths: set[Path] = set()

    # Walk the repo root recursively. `_walk_root` already descends into
    # every non-skip subdirectory (`docs/`, `notes/`, `adr/`, ...) up to
    # WALK_DEPTH_CAP, so a single root suffices -- the old per-directory
    # walk-root "promotion" loop was a dead no-op (it appended nothing).
    _walk_root(
        root=repo_root,
        repo_root=repo_root,
        skip_dirs=skip_dirs,
        candidates=candidates,
        excluded=excluded,
        seen=seen_paths,
    )

    # Sort by rel_path so output is deterministic across OSes.
    candidates.sort(key=lambda c: c.rel_path)
    excluded.sort(key=lambda e: e.rel_path)
    return candidates, excluded


def _walk_root(
    *,
    root: Path,
    repo_root: Path,
    skip_dirs: frozenset[str],
    candidates: list[Candidate],
    excluded: list[ExcludedPath],
    seen: set[Path],
) -> None:
    """Recursively walk `root`, populating candidates + excluded.

    Honors WALK_DEPTH_CAP relative to repo_root. Skip-dir matches at any
    level halt descent into that subtree.
    """
    for path, depth in _iter_dir(root, repo_root, skip_dirs, excluded):
        if depth > WALK_DEPTH_CAP:
            try:
                rel = path.resolve().relative_to(repo_root).as_posix()
            except ValueError:
                rel = str(path)
            excluded.append(ExcludedPath(
                rel_path=rel,
                reason=f'depth {depth} exceeds cap {WALK_DEPTH_CAP}',
            ))
            continue

        if path.is_file() and path.suffix.lower() in INDEXABLE_SUFFIXES:
            if path in seen:
                continue
            seen.add(path)
            candidate = _consider_md_file(path, repo_root, excluded)
            if candidate is not None:
                candidates.append(candidate)


def _iter_dir(
    root: Path,
    repo_root: Path,
    skip_dirs: frozenset[str],
    excluded: list[ExcludedPath],
):
    """Yield (path, depth) pairs for files under `root`, pruning skip-dirs.

    `depth` is measured from repo_root, not `root`, so the depth cap
    behaves consistently regardless of which walk-root produced the item.
    """
    repo_root_resolved = repo_root.resolve()
    stack: list[tuple[Path, int]] = [(root, _depth_under(root, repo_root_resolved))]
    while stack:
        current, depth = stack.pop()
        if depth > WALK_DEPTH_CAP:
            try:
                rel = current.resolve().relative_to(repo_root_resolved).as_posix()
            except ValueError:
                rel = str(current)
            excluded.append(ExcludedPath(
                rel_path=rel,
                reason=f'depth {depth} exceeds cap {WALK_DEPTH_CAP}',
            ))
            continue
        try:
            entries = list(current.iterdir())
        except (PermissionError, OSError) as e:
            try:
                rel = current.resolve().relative_to(repo_root_resolved).as_posix()
            except ValueError:
                rel = str(current)
            excluded.append(ExcludedPath(
                rel_path=rel,
                reason=f'unreadable: {type(e).__name__}',
            ))
            continue
        for entry in entries:
            if entry.is_dir():
                if entry.name in skip_dirs:
                    try:
                        rel = entry.resolve().relative_to(repo_root_resolved).as_posix()
                    except ValueError:
                        rel = entry.name
                    excluded.append(ExcludedPath(
                        rel_path=rel,
                        reason=f'matched skip-dir {entry.name!r}',
                    ))
                    continue
                stack.append((entry, depth + 1))
            else:
                yield entry, depth


def _depth_under(path: Path, root: Path) -> int:
    """Levels of `path` below `root`. Equal paths → 0."""
    try:
        rel = path.resolve().relative_to(root)
    except ValueError:
        return 0
    return len(rel.parts)


def _consider_md_file(
    path: Path,
    repo_root: Path,
    excluded: list[ExcludedPath],
) -> Candidate | None:
    """Decide whether one `.md` file becomes a candidate."""
    try:
        rel_path = path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        # File resolved outside repo_root (junction/symlink). Drop it
        # rather than index a path that resolves outside repo_root.
        excluded.append(ExcludedPath(
            rel_path=str(path),
            reason='resolves outside repo_root (symlink/junction)',
        ))
        return None

    try:
        size = path.stat().st_size
    except OSError as e:
        excluded.append(ExcludedPath(
            rel_path=rel_path,
            reason=f'stat failed: {type(e).__name__}',
        ))
        return None

    # Drop oversize CHANGELOGs. The agent rarely needs to recall release
    # notes, and embedding 100 KB+ of "bumped X to Y" lines wastes both
    # build time and retrieval relevance.
    if path.name.upper() == 'CHANGELOG.MD' and size > LARGE_CHANGELOG_BYTES:
        excluded.append(ExcludedPath(
            rel_path=rel_path,
            reason=f'CHANGELOG.md too large ({size:,} bytes; cap {LARGE_CHANGELOG_BYTES:,})',
        ))
        return None

    # Empty files contribute nothing to retrieval. Quietly drop.
    if size == 0:
        excluded.append(ExcludedPath(
            rel_path=rel_path,
            reason='empty file',
        ))
        return None

    return Candidate(path=path.resolve(), rel_path=rel_path, size_bytes=size)
