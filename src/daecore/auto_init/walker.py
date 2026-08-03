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

import hashlib
import os
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path


def _sha256_file(path: Path | str) -> str:
    """Canonical file hash. Lazy: the discovery walker runs early and must
    not pull the storage package in at module level (layering contract)."""
    from daecore.storage.schema import sha256_file

    return sha256_file(path)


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
    # Remaining VCS metadata dirs, siblings of `.git` above.
    '.svn',
    '.hg',
    '.bzr',
    '.jj',
    # Tool-generated working COPIES of the tree — the same blind spot as the
    # block above, and equally undecidable for a content gate. A mutation
    # sandbox (`.stryker-tmp/sandbox-*/`) holds a full copy of the repository,
    # editor local-history keeps a timestamped copy of every edited file, and
    # coverage HTML embeds whole annotated sources. Their markdown IS the real
    # markdown, so no centroid can separate `docs/README.md` from a byte-
    # identical copy of it: Stage-2 admitting the copy is the CORRECT answer to
    # the question it was asked, and the defect is that the question reaches it
    # at all. Left unskipped they also MULTIPLY — one document reappears once
    # per surviving sandbox or saved revision, competing with its own original.
    '.stryker-tmp',
    '.mutmut-cache',
    '.hypothesis',
    '.ipynb_checkpoints',
    '.history',
    '.vs',
    '.nyc_output',
    'htmlcov',
    # Vendored third-party payloads. Packages ship their own READMEs and
    # guides: real prose, but another project's knowledge, and it drowns a
    # small corpus. Same intent as `node_modules` / `vendor` / `site-packages`
    # above, extended to the other ecosystems' equivalents. `.terraform` and
    # `.yarn` are the sharpest cases — both materialize entire upstream
    # repositories, documentation included.
    'bower_components',
    'jspm_packages',
    '.yarn',
    '.pnpm-store',
    'Carthage',
    '.bundle',
    '.terraform',
    '.terragrunt-cache',
    # Framework build/cache outputs, alongside `dist` / `build` / `.next` /
    # `.nuxt` / `target` / `out` above. Ambiguous generic names such as
    # `_build`, `Pods`, `coverage`, and `lcov-report` are deliberately absent:
    # the basename alone cannot distinguish generated output from a real
    # content directory, and a global prune would silently bypass admission.
    '.turbo',
    '.parcel-cache',
    '.svelte-kit',
    '.angular',
    '.astro',
    '.docusaurus',
    '.vitepress',
    '.output',
    '.vercel',
    '.netlify',
    '.expo',
    '.serverless',
    '.gradle',
    '.dart_tool',
    '.stack-work',
    '.eggs',
    '.nox',
    'storybook-static',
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
# detects each convention-safe file's shape (markdown variants / plain text /
# JSONL) at index time. NDJSON, CSV, and ordinary JSON remain available to
# explicit declared sources through that parser, but are intentionally not
# swept by convention discovery: broad structured-data walking would pull
# alternate streams, configuration, and machine datasets into ordinary
# workspaces. The data-dump sniff in the
# admission cascade (not the walker) rejects junk among discovered forms. The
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
    # Admission-only bounded samples captured from the same sequential byte
    # stream as `snapshot_sha256`. The walker leaves these unset; the cascade
    # fills them before evaluating a verdict so receipt and decision cannot
    # observe different file versions.
    snapshot_sha256: str | None = None
    snapshot_sniff_sample: str | None = None
    snapshot_admission_sample: str | None = None
    snapshot_failed: bool = False


@dataclass(frozen=True)
class ExcludedPath:
    """A path the walker considered but rejected. Surfaces in the report."""
    rel_path: str              # POSIX
    reason: ExcludeReason      # human-readable, e.g. 'matched skip-dir node_modules'


@dataclass(frozen=True)
class CandidateFingerprint:
    """Content identity for one candidate observed by an admission pass."""

    rel_path: str
    sha256: str


@dataclass(frozen=True)
class DiscoveryInventory:
    """Immutable candidate snapshot captured at the admission boundary."""

    candidates: tuple[CandidateFingerprint, ...]
    ignore_sha256: str | None
    complete: bool = True
    error: str | None = None


class DiscoveryContentSnapshotStore:
    """Short-lived, disk-backed copies of one discovery walk's candidate bytes.

    Snapshot files are stored under an OS temporary directory and named by a
    hash of their repository-relative path.  Keeping the bytes off-heap avoids
    making peak Python memory proportional to the admitted corpus while still
    letting every later source consumer observe the exact stream admission
    hashed.  The owning build closes the store after source-derived facet
    planning; ``TemporaryDirectory`` remains a last-resort cleanup guard when a
    build aborts before that boundary.
    """

    def __init__(self) -> None:
        self._temporary_directory = tempfile.TemporaryDirectory(
            prefix='daecore-discovery-',
        )
        self._root = Path(self._temporary_directory.name)
        self._paths: dict[str, Path] = {}
        self._hashes: dict[str, str] = {}
        self._original_paths: dict[str, Path] = {}
        self._source_plan: dict[str, tuple[str, ...]] | None = None
        self._source_inventory: tuple[CandidateFingerprint, ...] = ()
        self._closed = False

    @classmethod
    def from_export(cls, root: Path, manifest: dict) -> DiscoveryContentSnapshotStore:
        """Rehydrate one trusted install-plan export without recopying live files."""
        store = cls.__new__(cls)
        store._temporary_directory = None
        store._root = Path(root)
        store._paths = {
            str(item['key']): store._root / str(item['snapshot'])
            for item in manifest['files']
        }
        store._hashes = {
            str(item['key']): str(item['sha256'])
            for item in manifest['files']
        }
        store._original_paths = {
            str(item['key']): Path(str(item['original_path']))
            for item in manifest['files']
        }
        store._source_plan = {
            str(name): tuple(str(key) for key in keys)
            for name, keys in manifest['source_plan'].items()
        }
        store._source_inventory = tuple(
            CandidateFingerprint(rel_path=str(item['key']), sha256=str(item['sha256']))
            for item in sorted(manifest['files'], key=lambda value: str(value['key']))
        )
        store._closed = False
        store.validate_snapshots()
        return store

    @property
    def closed(self) -> bool:
        return self._closed

    @staticmethod
    def _normalize_rel_path(rel_path: str) -> str:
        return rel_path.replace('\\', '/').lstrip('/')

    @staticmethod
    def source_key(repo_root: Path, source_path: Path) -> str:
        """Return a stable key for an in-repo or explicitly external path."""
        root = Path(os.path.realpath(str(repo_root.resolve())))
        absolute = Path(os.path.realpath(str(source_path.resolve())))
        try:
            return absolute.relative_to(root).as_posix()
        except ValueError:
            return f'@absolute:{absolute.as_posix()}'

    def destination_for(self, rel_path: str) -> Path:
        """Return the private destination for one candidate snapshot."""
        if self._closed:
            raise RuntimeError('discovery content snapshot store is closed')
        normalized = self._normalize_rel_path(rel_path)
        name = hashlib.sha256(normalized.encode('utf-8')).hexdigest()
        return self._root / f'{name}.snapshot'

    def register(
        self,
        rel_path: str,
        snapshot_path: Path,
        sha256: str,
        *,
        original_path: Path | None = None,
    ) -> None:
        """Publish a fully written candidate copy inside this private store."""
        if self._closed:
            raise RuntimeError('discovery content snapshot store is closed')
        normalized = self._normalize_rel_path(rel_path)
        self._paths[normalized] = snapshot_path
        self._hashes[normalized] = sha256
        if original_path is not None:
            self._original_paths[normalized] = original_path.resolve()

    def _capture_source(self, repo_root: Path, source_path: Path) -> str:
        """Add one declared source that the convention walker did not copy."""
        absolute = source_path.resolve()
        rel_path = self.source_key(repo_root, absolute)
        self._original_paths[rel_path] = absolute
        if rel_path in self._paths:
            return rel_path
        destination = self.destination_for(rel_path)
        digest = hashlib.sha256()
        try:
            with absolute.open('rb') as source, destination.open('xb') as target:
                before = os.fstat(source.fileno())
                position = 0
                while block := source.read(1024 * 1024):
                    digest.update(block)
                    target.write(block)
                    position += len(block)
                after = os.fstat(source.fileno())
            if (
                position != before.st_size
                or after.st_size != before.st_size
                or after.st_mtime_ns != before.st_mtime_ns
            ):
                raise OSError('source changed while build snapshot was being captured')
        except BaseException:
            destination.unlink(missing_ok=True)
            raise
        self.register(rel_path, destination, digest.hexdigest())
        return rel_path

    def freeze_source_plan(
        self,
        repo_root: Path,
        paths_by_source: dict[str, tuple[Path, ...]],
    ) -> None:
        """Freeze exact source membership and copy any non-walker inputs."""
        if self._closed:
            raise RuntimeError('discovery content snapshot store is closed')
        if self._source_plan is not None:
            return
        plan: dict[str, tuple[str, ...]] = {}
        all_paths: set[str] = set()
        for source_name, paths in paths_by_source.items():
            rel_paths = tuple(
                self._capture_source(repo_root, path)
                for path in paths
            )
            plan[source_name] = rel_paths
            all_paths.update(rel_paths)
        self._source_plan = plan
        self._source_inventory = tuple(
            CandidateFingerprint(rel_path=rel_path, sha256=self._hashes[rel_path])
            for rel_path in sorted(all_paths)
        )

    @property
    def has_source_plan(self) -> bool:
        return self._source_plan is not None

    @property
    def source_inventory(self) -> tuple[CandidateFingerprint, ...]:
        return self._source_inventory

    def source_inventory_for(self, source_name: str) -> tuple[CandidateFingerprint, ...]:
        """Return frozen path/hash membership for one configured source."""
        if self._closed:
            raise RuntimeError('discovery content snapshot store is closed')
        if self._source_plan is None:
            raise RuntimeError('discovery source plan is unavailable')
        try:
            rel_paths = self._source_plan[source_name]
        except KeyError as exc:
            raise KeyError(f'unknown frozen source {source_name!r}') from exc
        return tuple(
            CandidateFingerprint(rel_path=rel_path, sha256=self._hashes[rel_path])
            for rel_path in rel_paths
        )

    def planned_source_paths(self, repo_root: Path, source_name: str) -> tuple[Path, ...]:
        """Return one source's approved original paths without a live glob."""
        if self._closed:
            raise RuntimeError('discovery content snapshot store is closed')
        if self._source_plan is None:
            raise RuntimeError('discovery source plan is unavailable')
        root = repo_root.resolve()
        return tuple(
            self._original_paths.get(rel_path, root / rel_path)
            for rel_path in self._source_plan[source_name]
        )

    def source_mapping(self, repo_root: Path) -> dict[Path, Path]:
        """Map original absolute paths to their immutable snapshot copies."""
        if self._closed:
            return {}
        root = repo_root.resolve()
        return {
            self._original_paths.get(rel_path, (root / rel_path).resolve()): snapshot_path
            for rel_path, snapshot_path in self._paths.items()
        }

    def export_to(self, destination: Path) -> dict:
        """Copy this frozen plan into a process-independent private directory."""
        from daecore._atomic_file import atomic_copy_file

        if self._closed or self._source_plan is None:
            raise RuntimeError('discovery source plan is unavailable for export')
        destination = Path(destination)
        destination.mkdir(parents=True, exist_ok=False)
        files = []
        for index, key in enumerate(sorted(self._paths)):
            source = self._paths[key]
            name = f'{index:06d}.snapshot'
            target = destination / name
            if not atomic_copy_file(source, target):
                raise OSError(f'could not export approved source snapshot {source}')
            files.append({
                'key': key,
                'snapshot': name,
                'sha256': self._hashes[key],
                'original_path': str(self._original_paths.get(key, key)),
            })
        return {
            'files': files,
            'source_plan': {
                name: list(keys) for name, keys in self._source_plan.items()
            },
        }

    def validate_snapshots(self) -> None:
        """Fail closed if an exported/private source copy was altered."""
        if self._closed:
            raise RuntimeError('discovery content snapshot store is closed')
        for key, path in self._paths.items():
            if _sha256_file(path) != self._hashes[key]:
                raise OSError(f'approved source snapshot changed: {path}')

    def snapshot_for(self, repo_root: Path, source_path: str | Path) -> Path | None:
        """Return the frozen copy for a source path, when the walker saw it."""
        if self._closed:
            return None
        root = repo_root.resolve()
        candidate = Path(source_path)
        absolute = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()
        rel_path = self.source_key(root, absolute)
        return self._paths.get(rel_path)

    def close(self) -> None:
        """Delete every candidate copy. Safe to call more than once."""
        if self._closed:
            return
        self._closed = True
        self._paths.clear()
        self._hashes.clear()
        self._original_paths.clear()
        if self._temporary_directory is not None:
            self._temporary_directory.cleanup()


def fingerprint_discovery_candidates(
    repo_root: Path,
    candidates: Iterable[Candidate],
) -> DiscoveryInventory:
    """Fingerprint the exact candidate list supplied by one walker pass.

    Admission and publication use this snapshot as a unit.  An unreadable
    candidate or ignore file makes the snapshot incomplete rather than
    silently omitting an input.
    """
    root = repo_root.resolve()
    fingerprints: list[CandidateFingerprint] = []
    try:
        for candidate in candidates:
            fingerprints.append(CandidateFingerprint(
                rel_path=str(candidate.rel_path).replace('\\', '/'),
                sha256=_sha256_file(candidate.path),
            ))
        ignore_path = root / '.daecoreignore'
        ignore_sha256 = (
            _sha256_file(ignore_path)
            if ignore_path.is_file()
            else None
        )
    except OSError as exc:
        return DiscoveryInventory(
            candidates=tuple(fingerprints),
            ignore_sha256=None,
            complete=False,
            error=type(exc).__name__,
        )
    return DiscoveryInventory(
        candidates=tuple(sorted(fingerprints, key=lambda item: item.rel_path)),
        ignore_sha256=ignore_sha256,
    )


def capture_discovery_inventory(repo_root: Path) -> DiscoveryInventory:
    """Run a fresh walker pass and fingerprint every resulting candidate."""
    candidates, _excluded = discover_candidates(repo_root)
    return fingerprint_discovery_candidates(repo_root, candidates)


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
    seen_paths: set[str] = set()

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
    seen: set[str],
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
            identity = _path_identity(path)
            if identity in seen:
                continue
            seen.add(identity)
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
    visited_dirs: set[str] = set()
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
        identity = _path_identity(current)
        if identity in visited_dirs:
            continue
        visited_dirs.add(identity)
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


def _path_identity(path: Path) -> str:
    """Return one case-normalized identity across aliases and junctions."""
    try:
        resolved = path.resolve()
    except OSError:
        resolved = path.absolute()
    return os.path.normcase(str(resolved))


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
