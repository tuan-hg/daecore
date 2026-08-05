"""Convention-based corpus discovery.

The walker identifies supported files while the admission cascade decides
whether their content is useful knowledge.  Traversal is bounded and reports
whether enumeration completed; an incomplete walk may be inspected, but it is
never authoritative for index publication.
"""
from __future__ import annotations

import hashlib
import os
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath

from daecore.document_formats import (
    CONVENTION_DOCUMENT_SUFFIXES,
    EVALUATION_REPORT_SUFFIXES,
)
from daecore.filesystem_walk import (
    TraversalLimits,
    TraversalReport,
    logical_path,
    logical_relative_path,
    resolved_logical_path,
    usable_path,
    walk_files,
)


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
    # it per-content through the deterministic and semantic admission gates —
    # real prose is admitted, junk is rejected — so a blunt dir-name skip here
    # would pre-empt admission and silently drop recallable history. Archive
    # dirs under a build root (`build/archive/`, `dist/…`) are still skipped
    # via their parent's entry above.
    # `templates` and `fixtures` hold scaffolding/test inputs that look
    # docs-like but aren't load-bearing for retrieval.
    'templates',
    'fixtures',
    # Test inputs can be byte-identical to real documents, so a content
    # classifier cannot distinguish them. Evaluation trees use the narrower
    # policy below: reports remain eligible while inputs and copies are pruned.
    'tests',
    'test',
    # Remaining VCS metadata dirs, siblings of `.git` above.
    '.svn',
    '.hg',
    '.bzr',
    '.jj',
    # Tool-generated working copies of the tree are equally undecidable for a
    # content gate. A mutation
    # sandbox (`.stryker-tmp/sandbox-*/`) holds a full copy of the repository,
    # editor local-history keeps a timestamped copy of every edited file, and
    # coverage HTML embeds whole annotated sources. Their markdown IS the real
    # markdown, so no content classifier can separate `docs/README.md` from a
    # byte-identical copy: admitting the copy is the correct semantic answer to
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

# CHANGELOG files larger than this are treated as rotation artifacts —
# their size hurts retrieval (tons of low-signal "bumped X to Y" lines)
# and they're rarely the docs an agent recalls. User can re-include one
# manually in a hand-authored daecore.toml override.
LARGE_CHANGELOG_BYTES: int = 100_000

# Base extensions the walker considers indexable. The universal `auto` parser
# detects each convention-safe file's shape (markdown variants / plain text /
# JSONL) at index time. NDJSON, CSV, and ordinary JSON remain available to
# explicit declared sources through that parser, but are intentionally not
# swept by convention discovery: broad structured-data walking would pull
# alternate streams, configuration, and machine datasets into ordinary
# workspaces. Evaluation trees use the narrower report allowlist below. The
# data-dump sniff in the admission cascade rejects junk among discovered forms.
INDEXABLE_SUFFIXES: frozenset[str] = CONVENTION_DOCUMENT_SUFFIXES

# Evaluation directories mix durable findings with raw corpora, labels, model
# artifacts, and copied workspaces. Automatic discovery keeps human-readable
# findings narrow; structured evidence remains available through an explicit
# declared source when an operator intentionally wants it indexed.
EVALUATION_ROOT_NAMES: frozenset[str] = frozenset({
    'eval',
    'evals',
    'evaluation',
    'evaluations',
    'benchmark',
    'benchmarks',
})

# Names are normalized by case-folding and treating underscores like hyphens.
# These are provenance classes, not project-specific result directory names.
_EVALUATION_PROTECTED_DIRS: frozenset[str] = frozenset({
    # Private or sensitive evidence.
    'private',
    'sensitive',
    'secrets',
    # Raw evaluation inputs and labeling/training material.
    'raw',
    'corpus',
    'corpora',
    'dataset',
    'datasets',
    'batches',
    'pools',
    'qrels',
    'labels',
    'training',
    'training-data',
    'training-sets',
    'golden',
    'golden-set',
    'golden-sets',
    'source-bank',
    'source-banks',
    'source-allocation',
    'source-allocations',
    'sessions',
    'real-sessions',
    'captures',
    'traces',
    # Embedded environments and generated model state.
    'sandbox',
    'quarantine',
    'repo',
    'repos',
    'home',
    'workspace',
    'workspaces',
    'sample-workspace',
    'sample-workspaces',
    'model',
    'models',
    'checkpoint',
    'checkpoints',
})

_EVALUATION_PROTECTED_PREFIXES: tuple[str, ...] = (
    'private-',
    'sensitive-',
    'secret-',
    'raw-',
)


def _evaluation_path_parts(
    rel_path: str,
    *,
    root_is_evaluation: bool = False,
) -> tuple[str, ...] | None:
    """Return normalized parts at and below an evaluation-root segment."""

    parts = tuple(part.casefold() for part in PurePosixPath(rel_path).parts)
    if root_is_evaluation:
        return ('eval', *parts)
    for index, part in enumerate(parts):
        if part in EVALUATION_ROOT_NAMES:
            return parts[index:]
    return None


def _evaluation_directory_prune_reason(
    rel_path: str,
    *,
    root_is_evaluation: bool = False,
) -> str | None:
    """Explain a protected evaluation subtree, or allow traversal."""

    evaluation_parts = _evaluation_path_parts(
        rel_path,
        root_is_evaluation=root_is_evaluation,
    )
    if evaluation_parts is None:
        return None
    for part in evaluation_parts[1:]:
        normalized = part.replace('_', '-').lstrip('.-')
        if (
            normalized in _EVALUATION_PROTECTED_DIRS
            or normalized.startswith(_EVALUATION_PROTECTED_PREFIXES)
        ):
            return f"protected evaluation subtree {part!r}"
    return None


ExcludeReason = str


@dataclass(frozen=True)
class Candidate:
    """One convention-supported file considered for admission."""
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
    # Traversal counters are diagnostic receipt data, not candidate-set
    # identity. A new non-candidate file may change these counters without
    # changing any bytes admission evaluated.
    directories_seen: int = field(default=0, compare=False)
    files_seen: int = field(default=0, compare=False)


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
            str(item['key']): usable_path(Path(str(item['original_path'])))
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
        root = resolved_logical_path(repo_root)
        absolute = resolved_logical_path(source_path)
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
            self._original_paths[normalized] = usable_path(
                resolved_logical_path(original_path)
            )

    def _capture_source(self, repo_root: Path, source_path: Path) -> str:
        """Add one declared source that the convention walker did not copy."""
        absolute = usable_path(resolved_logical_path(source_path))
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
        root = resolved_logical_path(repo_root)
        return tuple(
            self._original_paths.get(rel_path, usable_path(root / rel_path))
            for rel_path in self._source_plan[source_name]
        )

    def source_mapping(self, repo_root: Path) -> dict[Path, Path]:
        """Map original absolute paths to their immutable snapshot copies."""
        if self._closed:
            return {}
        root = resolved_logical_path(repo_root)
        return {
            self._original_paths.get(
                rel_path,
                usable_path(resolved_logical_path(root / rel_path)),
            ): snapshot_path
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
                'original_path': str(logical_path(
                    self._original_paths.get(key, key)
                )),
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
        root = resolved_logical_path(repo_root)
        candidate = Path(source_path)
        absolute = (
            usable_path(resolved_logical_path(candidate))
            if candidate.is_absolute()
            else usable_path(resolved_logical_path(root / candidate))
        )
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
    root = resolved_logical_path(repo_root)
    fingerprints: list[CandidateFingerprint] = []
    try:
        for candidate in candidates:
            fingerprints.append(CandidateFingerprint(
                rel_path=str(candidate.rel_path).replace('\\', '/'),
                sha256=_sha256_file(candidate.path),
            ))
        ignore_path = usable_path(root / '.daecoreignore')
        if ignore_path.exists():
            if not ignore_path.is_file():
                raise IsADirectoryError(
                    ".daecoreignore is not a regular file"
                )
            ignore_sha256 = _sha256_file(ignore_path)
        else:
            ignore_sha256 = None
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
    candidates, _excluded, traversal = discover_candidates_with_report(repo_root)
    inventory = fingerprint_discovery_candidates(repo_root, candidates)
    return replace(
        inventory,
        complete=inventory.complete and traversal.complete,
        error=inventory.error or traversal.error,
        directories_seen=traversal.directories_seen,
        files_seen=traversal.files_seen,
    )


def discover_candidates(
    repo_root: Path,
    *,
    extra_skip_dirs: Iterable[str] = (),
) -> tuple[list[Candidate], list[ExcludedPath]]:
    """Walk `repo_root` and return (candidates, excluded).

    `extra_skip_dirs` extends the default skip-dir set; useful for
    repo-local conventions (e.g. a `_archive/` folder).
    """
    candidates, excluded, _report = discover_candidates_with_report(
        repo_root,
        extra_skip_dirs=extra_skip_dirs,
    )
    return candidates, excluded


def consider_discovery_file(
    repo_root: Path,
    path: Path,
    *,
    extra_skip_dirs: Iterable[str] = (),
) -> tuple[Candidate | None, ExcludedPath | None]:
    """Apply the walker's path policy to one live filesystem event.

    This is the incremental counterpart to the full discovery walk. It does no
    directory enumeration, but applies the same containment, skip-directory,
    protected-evaluation, suffix, size, and empty-file rules.
    """

    root = resolved_logical_path(repo_root)
    candidate_path = Path(path)
    try:
        rel_path = logical_relative_path(candidate_path, root)
    except (OSError, ValueError):
        return None, ExcludedPath(
            rel_path=str(candidate_path).replace("\\", "/"),
            reason="resolves outside repo_root (symlink/junction)",
        )
    parts = PurePosixPath(rel_path).parts
    normalized_skips = {
        os.path.normcase(name)
        for name in DEFAULT_SKIP_DIRS | frozenset(extra_skip_dirs)
    }
    for part in parts[:-1]:
        if os.path.normcase(part) in normalized_skips:
            return None, ExcludedPath(
                rel_path=rel_path,
                reason=f"matched skip-dir {part!r}",
            )
    root_is_evaluation = root.name.casefold() in EVALUATION_ROOT_NAMES
    evaluation_reason = _evaluation_directory_prune_reason(
        PurePosixPath(*parts[:-1]).as_posix(),
        root_is_evaluation=root_is_evaluation,
    )
    if evaluation_reason is not None:
        return None, ExcludedPath(rel_path=rel_path, reason=evaluation_reason)
    evaluation_parts = _evaluation_path_parts(
        rel_path,
        root_is_evaluation=root_is_evaluation,
    )
    eligible_suffixes = (
        EVALUATION_REPORT_SUFFIXES
        if evaluation_parts is not None
        else INDEXABLE_SUFFIXES
    )
    suffix = candidate_path.suffix.lower()
    if suffix not in eligible_suffixes:
        scope = "evaluation report" if evaluation_parts is not None else "discovery"
        return None, ExcludedPath(
            rel_path=rel_path,
            reason=f"unsupported {scope} suffix {suffix or '<none>'!r}",
        )
    excluded: list[ExcludedPath] = []
    candidate = _consider_file(candidate_path, root, excluded)
    return candidate, excluded[0] if excluded else None


def discover_candidates_with_report(
    repo_root: Path,
    *,
    extra_skip_dirs: Iterable[str] = (),
    limits: TraversalLimits | None = None,
) -> tuple[list[Candidate], list[ExcludedPath], TraversalReport]:
    """Discover candidates and retain the traversal completeness receipt."""

    repo_root = resolved_logical_path(repo_root)
    root_is_evaluation = repo_root.name.casefold() in EVALUATION_ROOT_NAMES
    traversal = walk_files(
        repo_root,
        recursive=True,
        skip_dirs=DEFAULT_SKIP_DIRS | frozenset(extra_skip_dirs),
        containment_root=repo_root,
        limits=limits,
        directory_prune_reason=lambda rel_path: _evaluation_directory_prune_reason(
            rel_path,
            root_is_evaluation=root_is_evaluation,
        ),
    )
    candidates: list[Candidate] = []
    excluded = [
        ExcludedPath(rel_path=issue.rel_path, reason=issue.reason)
        for issue in traversal.report.issues
    ]
    for item in traversal.files:
        suffix = item.path.suffix.lower()
        evaluation_parts = _evaluation_path_parts(
            item.rel_path,
            root_is_evaluation=root_is_evaluation,
        )
        eligible_suffixes = (
            EVALUATION_REPORT_SUFFIXES
            if evaluation_parts is not None
            else INDEXABLE_SUFFIXES
        )
        if suffix not in eligible_suffixes:
            continue
        candidate = _consider_file(
            item.path,
            repo_root,
            excluded,
        )
        if candidate is not None:
            candidates.append(candidate)

    # Sort by rel_path so output is deterministic across OSes.
    candidates.sort(key=lambda c: c.rel_path)
    excluded.sort(key=lambda e: (e.rel_path, e.reason))
    return candidates, excluded, traversal.report


def _consider_file(
    path: Path,
    repo_root: Path,
    excluded: list[ExcludedPath],
) -> Candidate | None:
    """Decide whether one convention-supported file becomes a candidate."""
    try:
        resolved_rel_path = logical_relative_path(path, repo_root)
    except (OSError, ValueError):
        # File resolved outside repo_root (junction/symlink). Drop it
        # rather than index a path that resolves outside repo_root.
        excluded.append(ExcludedPath(
            rel_path=str(path).replace('\\', '/'),
            reason='resolves outside repo_root (symlink/junction)',
        ))
        return None

    try:
        size = path.stat().st_size
    except OSError as e:
        excluded.append(ExcludedPath(
            rel_path=resolved_rel_path,
            reason=f'stat failed: {type(e).__name__}',
        ))
        return None

    # Drop oversize CHANGELOGs. The agent rarely needs to recall release
    # notes, and embedding 100 KB+ of "bumped X to Y" lines wastes both
    # build time and retrieval relevance.
    if path.name.upper() == 'CHANGELOG.MD' and size > LARGE_CHANGELOG_BYTES:
        excluded.append(ExcludedPath(
            rel_path=resolved_rel_path,
            reason=f'CHANGELOG.md too large ({size:,} bytes; cap {LARGE_CHANGELOG_BYTES:,})',
        ))
        return None

    # Empty files contribute nothing to retrieval. Quietly drop.
    if size == 0:
        excluded.append(ExcludedPath(
            rel_path=resolved_rel_path,
            reason='empty file',
        ))
        return None

    return Candidate(
        path=usable_path(path),
        rel_path=resolved_rel_path,
        size_bytes=size,
    )
