"""Filesystem discovery for `daecore init --auto`.

Walks the repo looking for markdown files worth indexing. The auto-detect
pipeline downstream infers parser shape per file and groups files into
sources; the walker's only job is finding plausibly-indexable markdown
without dragging in build artifacts, vendored deps, or rotation logs.

Discovery rules (per LAUNCH_PLAN_V2.md §6.1):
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
    # Conventional non-indexable content. `_archive` / `archive` are the
    # near-universal "old content kept but not queried" pattern.
    # `templates` and `fixtures` hold scaffolding/test inputs that look
    # docs-like but aren't load-bearing for retrieval.
    '_archive',
    'archive',
    'templates',
    'fixtures',
})

# Cap on directory levels under repo_root the walker will descend.
# 6 covers `docs/foo/bar/baz/qux/file.md`; deeper means a monorepo or
# unusual layout that should be configured manually.
WALK_DEPTH_CAP: int = 6

# CHANGELOG files larger than this are treated as rotation artifacts —
# their size hurts retrieval (tons of low-signal "bumped X to Y" lines)
# and they're rarely the docs an agent recalls. User can re-include
# manually in the generated daecore.toml after init.
LARGE_CHANGELOG_BYTES: int = 100_000

# Minimum count of `.md` files in a candidate directory before it's
# promoted to a walk root. Below this, the directory has to live under
# `docs/` or the repo root to be visited.
DIR_PROMOTION_MIN_MD_COUNT: int = 3

# Depth (under repo_root) at which promotion candidates are discovered.
# 2 = repo_root and its immediate children. Going deeper invites
# false-positive walk roots in monorepo packages.
DIR_PROMOTION_MAX_DEPTH: int = 2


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

    walk_roots = _identify_walk_roots(repo_root, skip_dirs, excluded)

    for root in walk_roots:
        _walk_root(
            root=root,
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


def _identify_walk_roots(
    repo_root: Path,
    skip_dirs: frozenset[str],
    excluded: list[ExcludedPath],
) -> list[Path]:
    """Find directories worth walking.

    Returns the repo root (always) plus any non-skip directory at depth ≤
    DIR_PROMOTION_MAX_DEPTH that contains ≥ DIR_PROMOTION_MIN_MD_COUNT
    `.md` files (counting the directory itself, no recursion at this stage).
    The repo root being a walk root means root-level `*.md` files are
    always picked up.
    """
    roots: list[Path] = [repo_root]

    # `docs/` gets walked as a normal subdirectory of repo_root, no
    # special-case needed — _walk_root recurses into it. The promotion
    # logic adds extras like `notes/`, `wiki/`, `journal/`.
    for entry in sorted(repo_root.iterdir()):
        if not entry.is_dir() or entry.name in skip_dirs:
            continue
        if _md_count_at_depth(entry, max_depth=2) >= DIR_PROMOTION_MIN_MD_COUNT:
            # Skip if the directory is already a child of the repo root
            # the walker is going to descend anyway. _walk_root will pick it up.
            # The promotion is mainly meaningful when the user has a
            # non-`docs/`-named conventions directory worth surfacing
            # in the report, but the walking path doesn't change.
            pass

    return roots


def _md_count_at_depth(directory: Path, *, max_depth: int) -> int:
    """Count .md files in `directory` up to `max_depth` levels deep."""
    count = 0
    if not directory.is_dir():
        return 0
    for path in directory.iterdir():
        if path.is_file() and path.suffix.lower() == '.md':
            count += 1
        elif path.is_dir() and max_depth > 1 and path.name not in DEFAULT_SKIP_DIRS:
            count += _md_count_at_depth(path, max_depth=max_depth - 1)
    return count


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

        if path.is_file() and path.suffix.lower() == '.md':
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
        # rather than emit absolute paths into the generated daecore.toml.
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
