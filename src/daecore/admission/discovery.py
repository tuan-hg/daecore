"""Admission's convention-based corpus discovery.

The walker identifies supported files while the admission cascade decides
whether their content is useful knowledge.  Traversal is bounded and reports
whether enumeration completed; an incomplete walk may be inspected, but it is
never authoritative for index publication.
"""
from __future__ import annotations

import hashlib
import os
import weakref
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath

from daecore import exception_text
from daecore.config import packaged_default_ignore_patterns
from daecore.document_formats import (
    CONVENTION_DOCUMENT_SUFFIXES,
    EVALUATION_REPORT_SUFFIXES,
)
from daecore.file_hash import sha256_file
from daecore.file_read import FileChangedError, lexical_path
from daecore.filesystem_walk import (
    INTRINSIC_SKIP_DIRS,
    TraversalLimits,
    TraversalReport,
    logical_path,
    logical_relative_path,
    resolved_logical_path,
    usable_path,
    walk_files,
)
from daecore.input_budget import CaptureBudget, DocumentLimitExceeded, OverLimitInput
from daecore.source_capture import capture_source

# Intrinsic safety boundaries (`filesystem_walk.INTRINSIC_SKIP_DIRS`, imported
# above): never walked, never configurable, and a `!` negation in ignore
# policy cannot re-allow them. VCS metadata plus Daecore's own mutable
# workspace state, shared with the declared-source lane. Everything that is
# merely NOISE (dependencies, build output, caches, test scaffolding) lives
# in editable ignore policy instead — see DEFAULT_NOISE_IGNORE_PATTERNS.

# Configurable noise defaults have one authoring surface: the packaged
# authority template. Direct walker callers use that exact parsed pattern set;
# there is no shadow Python list for upgrades to drift against.
DEFAULT_NOISE_IGNORE_PATTERNS: tuple[str, ...] = (
    packaged_default_ignore_patterns()
)


def _fallback_ignore_rules() -> list[tuple[bool, str]]:
    """Composed rules when no resolved policy was passed in.

    Workspace resolution passes the composed authority policy explicitly;
    a direct caller (an intake probe, a test) gets the packaged noise
    defaults. Repository-local ignore files are inert — the configuration
    authority is the only policy source.
    """
    from daecore.ignore_policy import compile_pattern_layers

    return compile_pattern_layers(DEFAULT_NOISE_IGNORE_PATTERNS)

# CHANGELOG files larger than this are treated as rotation artifacts —
# their size hurts retrieval (tons of low-signal "bumped X to Y" lines)
# and they're rarely the docs an agent recalls. An operator can declare one
# explicitly in the workspace's authority stanza.
LARGE_CHANGELOG_BYTES: int = 100_000

# Base extensions the walker considers indexable. The universal `auto` parser
# detects each convention-safe file's shape (markdown variants or plain text)
# at index time. JSONL, NDJSON, CSV, and ordinary JSON remain available to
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
    extraction_failure: str | None = None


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

    Snapshot files are stored in a leased work group and named by a
    hash of their repository-relative path.  Keeping the bytes off-heap avoids
    making peak Python memory proportional to the admitted corpus while still
    letting every later source consumer observe the exact stream admission
    hashed.  The owning build closes the store after source-derived facet
    planning. The shared collector retries removal after an interrupted build.
    """

    def __init__(self) -> None:
        from daecore.document_extraction.session import ExtractionSession
        from daecore.paths import home
        from daecore.work import WorkArea

        context = WorkArea(home()).allocate('discovery', reason='discovery input copies are no longer in use')
        work = context.__enter__()
        try:
            work.payload.mkdir(mode=0o700)
            self._root = work.payload
            self.capture_budget = CaptureBudget(self._root)
            self.extraction_session = ExtractionSession(
                budget=self.capture_budget, on_close=lambda: context.__exit__(None, None, None))
        except BaseException:
            context.__exit__(None, None, None)
            raise
        # The decoder owns the raw lease too: cleanup must not remove a file
        # that a child still holds after a failed stop.
        self._cleanup = weakref.finalize(self, self.extraction_session.close)
        self._paths: dict[str, Path] = {}
        self._hashes: dict[str, str] = {}
        self._over_limit: dict[str, str] = {}
        self._original_paths: dict[str, Path] = {}
        self._source_plan: dict[str, tuple[str, ...]] | None = None
        self._source_inventory: tuple[CandidateFingerprint, ...] = ()
        self._closed = False

    @classmethod
    def from_export(cls, root: Path, manifest: dict) -> DiscoveryContentSnapshotStore:
        """Rehydrate one trusted install-plan export without recopying live files."""
        store = cls.__new__(cls)
        store._cleanup = None  # The frozen install plan owns these copies.
        store._root = Path(root)
        store.capture_budget = CaptureBudget(store._root)
        from daecore.document_extraction.session import ExtractionSession

        store.extraction_session = ExtractionSession(budget=store.capture_budget)
        store._paths = {
            str(item['key']): store._root / str(item['snapshot'])
            for item in manifest['files'] if item['snapshot'] is not None
        }
        store._hashes = {
            str(item['key']): str(item['sha256'])
            for item in manifest['files']
        }
        store._over_limit = {
            str(item['key']): str(item['over_limit'])
            for item in manifest['files'] if item['snapshot'] is None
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
            CandidateFingerprint(rel_path=key, sha256=store._hashes[key])
            for key in sorted({key for keys in store._source_plan.values() for key in keys})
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
        """Return a stable name within the approved root, without resolving it again."""
        root = lexical_path(repo_root)
        absolute = lexical_path(source_path)
        try:
            return absolute.relative_to(root).as_posix()
        except ValueError:
            raise OSError('source is outside its authorized root') from None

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
            self._original_paths[normalized] = lexical_path(original_path)

    def _capture_source(self, repo_root: Path, source_path: Path) -> str | None:
        """Add one declared source that the convention walker did not copy.

        A file saved while it is read gets one more read. One still changing,
        or removed, stays out of this plan; the next sync indexes it.
        """
        absolute = lexical_path(source_path)
        rel_path = self.source_key(repo_root, absolute)
        self._original_paths[rel_path] = absolute
        if rel_path in self._hashes:
            return rel_path
        destination = self.destination_for(rel_path)

        def copy():
            try:
                with destination.open('xb') as target:
                    return capture_source(absolute, root=repo_root, budget=self.capture_budget,
                                          destination=target), None
            except DocumentLimitExceeded as exc:
                destination.unlink(missing_ok=True)
                # Planned by its size and never copied; parsing reports it unsupported.
                return capture_source(absolute, root=repo_root, budget=self.capture_budget), exc.reason
            except BaseException:
                destination.unlink(missing_ok=True)
                raise

        try:
            try:
                capture, over_limit = copy()
            except FileChangedError:
                capture, over_limit = copy()
        except (FileChangedError, FileNotFoundError):
            return None
        if over_limit is not None:
            self._hashes[rel_path] = capture.sha256
            self._over_limit[rel_path] = over_limit
            return rel_path
        self.register(rel_path, destination, capture.sha256)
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
        try:
            for source_name, paths in paths_by_source.items():
                rel_paths = tuple(
                    rel_path for rel_path in (self._capture_source(repo_root, path) for path in paths)
                    if rel_path is not None
                )
                plan[source_name] = rel_paths
                all_paths.update(rel_paths)
        except BaseException:
            self.close()
            raise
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
        root = lexical_path(repo_root)
        return tuple(
            self._original_paths.get(rel_path, usable_path(root / rel_path))
            for rel_path in self._source_plan[source_name]
        )

    def source_mapping(self, repo_root: Path) -> dict[Path, Path | OverLimitInput]:
        """Map original absolute paths to their immutable snapshot copies.

        A member over its input limit maps to that limit instead of a copy.
        """
        if self._closed:
            return {}
        root = lexical_path(repo_root)
        frozen = {**self._paths, **{key: OverLimitInput(reason) for key, reason in self._over_limit.items()}}
        return {
            self._original_paths.get(
                rel_path,
                lexical_path(root / rel_path),
            ): snapshot_path
            for rel_path, snapshot_path in frozen.items()
        }

    def export_to(self, destination: Path) -> dict:
        """Copy this frozen plan into a process-independent private directory."""
        from daecore._atomic_file import atomic_copy_file

        if self._closed or self._source_plan is None:
            raise RuntimeError('discovery source plan is unavailable for export')
        destination = Path(destination)
        destination.mkdir(parents=True, exist_ok=False)
        files = []
        for index, key in enumerate(sorted(self._hashes)):
            # A member over its input limit was planned without a copy.
            source = self._paths.get(key)
            name = f'{index:06d}.snapshot' if source is not None else None
            if source is not None and not atomic_copy_file(source, destination / name):
                raise OSError(f'could not export approved source snapshot {source}')
            files.append({
                'key': key,
                'snapshot': name,
                'over_limit': self._over_limit.get(key),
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
            if sha256_file(path) != self._hashes[key]:
                raise OSError(f'approved source snapshot changed: {path}')

    def snapshot_for(self, repo_root: Path, source_path: str | Path) -> Path | None:
        """Return the frozen copy for a source path, when the walker saw it."""
        if self._closed:
            return None
        root = lexical_path(repo_root)
        candidate = Path(source_path)
        absolute = (
            lexical_path(candidate)
            if candidate.is_absolute()
            else lexical_path(root / candidate)
        )
        rel_path = self.source_key(root, absolute)
        return self._paths.get(rel_path)

    def close(self) -> None:
        """Delete every candidate copy. Safe to call more than once."""
        if self._closed:
            return
        self.extraction_session.close()
        self._closed = True
        self._paths.clear()
        self._hashes.clear()
        self._over_limit.clear()
        self._original_paths.clear()
        if self._cleanup is not None:
            self._cleanup()


def fingerprint_discovery_candidates(
    repo_root: Path,
    candidates: Iterable[Candidate],
    *,
    policy_hash: str | None = None,
) -> DiscoveryInventory:
    """Fingerprint the exact candidate list supplied by one walker pass.

    Admission and publication use this snapshot as a unit. ``policy_hash``
    is the canonical corpus-policy identity that selected the walk's ignore
    rules (the ``ignore_sha256`` column of the inventory); the repository
    holds no policy files of its own. An unreadable candidate makes the
    snapshot incomplete rather than silently omitting an input.
    """
    budget = CaptureBudget()
    fingerprints: list[CandidateFingerprint] = []
    try:
        for candidate in candidates:
            fingerprints.append(CandidateFingerprint(
                rel_path=str(candidate.rel_path).replace('\\', '/'),
                sha256=capture_source(candidate.path, root=repo_root, budget=budget).sha256,
            ))
    except OSError as exc:
        return DiscoveryInventory(
            candidates=tuple(fingerprints),
            ignore_sha256=None,
            complete=False,
            error=exception_text.type_name(exc),
        )
    return DiscoveryInventory(
        candidates=tuple(sorted(fingerprints, key=lambda item: item.rel_path)),
        ignore_sha256=policy_hash,
    )


def capture_discovery_inventory(
    repo_root: Path,
    *,
    ignore_rules: Iterable[tuple[bool, str]] | None = None,
    policy_hash: str | None = None,
) -> DiscoveryInventory:
    """Run a fresh walker pass and fingerprint every resulting candidate.

    ``ignore_rules``/``policy_hash`` must be the same composed policy the
    original admission pass ran under, so a revalidation walk reproduces
    the frozen snapshot byte-for-byte.
    """
    candidates, _excluded, traversal = discover_candidates_with_report(
        repo_root, ignore_rules=ignore_rules,
    )
    inventory = fingerprint_discovery_candidates(
        repo_root, candidates, policy_hash=policy_hash,
    )
    return replace(
        inventory,
        complete=inventory.complete and traversal.complete,
        error=inventory.error or traversal.error,
        directories_seen=traversal.directories_seen,
        files_seen=traversal.files_seen,
    )


def consider_discovery_file(
    repo_root: Path,
    path: Path,
    *,
    extra_skip_dirs: Iterable[str] = (),
    ignore_rules: Iterable[tuple[bool, str]] | None = None,
) -> tuple[Candidate | None, ExcludedPath | None]:
    """Apply the walker's path policy to one live filesystem event.

    This is the incremental counterpart to the full discovery walk. It does no
    directory enumeration, but applies the same containment, intrinsic
    skip-directory, ignore-policy pruning, protected-evaluation, suffix,
    size, and empty-file rules.
    """

    from daecore.ignore_policy import (
        dir_is_pruned,
        negation_descend_prefixes,
    )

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
        for name in INTRINSIC_SKIP_DIRS | frozenset(extra_skip_dirs)
    }
    for part in parts[:-1]:
        if os.path.normcase(part) in normalized_skips:
            return None, ExcludedPath(
                rel_path=rel_path,
                reason=f"matched skip-dir {part!r}",
            )
    rules = (
        list(ignore_rules)
        if ignore_rules is not None
        else _fallback_ignore_rules()
    )
    neg_prefixes = negation_descend_prefixes(rules)
    for depth in range(1, len(parts)):
        ancestor = '/'.join(parts[:depth])
        if dir_is_pruned(ancestor, rules, neg_prefixes):
            return None, ExcludedPath(
                rel_path=rel_path,
                reason=f"ignore policy excludes directory {ancestor!r}",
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
    suffix = PurePosixPath(rel_path).suffix.lower()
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
    ignore_rules: Iterable[tuple[bool, str]] | None = None,
) -> tuple[list[Candidate], list[ExcludedPath], TraversalReport]:
    """Discover candidates and retain the traversal completeness receipt.

    ``ignore_rules`` is the composed, compiled ignore policy (installation
    layer plus workspace layer). Directory pruning is negation-aware: an
    ignored directory still descends when a later ``!`` rule could re-allow
    content beneath it. Intrinsic boundaries prune regardless of policy.
    """

    from daecore.ignore_policy import (
        dir_is_pruned,
        negation_descend_prefixes,
    )

    repo_root = resolved_logical_path(repo_root)
    extra_skip_dirs = tuple(extra_skip_dirs)
    root_is_evaluation = repo_root.name.casefold() in EVALUATION_ROOT_NAMES
    rules = (
        list(ignore_rules)
        if ignore_rules is not None
        else _fallback_ignore_rules()
    )
    neg_prefixes = negation_descend_prefixes(rules)

    def _prune_reason(rel_path: str) -> str | None:
        reason = _evaluation_directory_prune_reason(
            rel_path, root_is_evaluation=root_is_evaluation,
        )
        if reason is not None:
            return reason
        if dir_is_pruned(rel_path, rules, neg_prefixes):
            return 'ignore policy excludes this directory'
        return None

    traversal = walk_files(
        repo_root,
        recursive=True,
        skip_dirs=INTRINSIC_SKIP_DIRS | frozenset(extra_skip_dirs),
        containment_root=repo_root,
        limits=limits,
        directory_prune_reason=_prune_reason,
    )
    candidates: list[Candidate] = []
    excluded = [
        ExcludedPath(rel_path=issue.rel_path, reason=issue.reason)
        for issue in traversal.report.issues
    ]
    for item in traversal.files:
        if item.path.suffix.lower() not in INDEXABLE_SUFFIXES | EVALUATION_REPORT_SUFFIXES:
            continue
        candidate, exclusion = consider_discovery_file(
            repo_root, item.path, extra_skip_dirs=extra_skip_dirs, ignore_rules=rules,
        )
        if candidate is not None:
            candidates.append(candidate)
        elif exclusion is not None and not exclusion.reason.startswith('unsupported '):
            excluded.append(exclusion)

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
            reason=f'stat failed: {exception_text.error_kind(e)}',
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
