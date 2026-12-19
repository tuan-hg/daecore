"""Every file one lane takes, listed alone.

No product code calls these: a build takes both lanes from one survey. Tests and an evaluation script check each
lane's rules through them.
"""
from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace
from pathlib import Path

from daecore.eligibility.boundaries import contained_in, enters_intrinsic
from daecore.eligibility.declared import DeclaredWalk
from daecore.eligibility.discovery import (
    DiscoveredFile,
    ExcludedPath,
    consider_file,
    discovery_rules,
    outside_file,
    policy_exclusion,
)
from daecore.eligibility.file_evidence import ListedFile
from daecore.filesystem_walk import (
    TraversalLimits,
    TraversalReport,
    TraversalResult,
    resolved_logical_path,
    usable_path,
    walk_shared,
)
from daecore.ignore_policy import WorkspaceIgnore


def walk_discovered(
    root: Path,
    *,
    ignore_rules: WorkspaceIgnore,
    limits: TraversalLimits | None = None,
) -> tuple[list[DiscoveredFile], list[ExcludedPath], TraversalReport]:
    """Walk the workspace once and apply the discovery rules to every file it finds.

    The walk never enters an ignored folder: as in git, nothing beneath it can
    be brought back. Intrinsic folders are pruned regardless of the rules. The
    report says whether enumeration completed; an incomplete walk may be
    inspected, but it is never authoritative for index publication.
    """
    root = resolved_logical_path(root)
    rules = discovery_rules(ignore_rules, limits)
    traversal = walk_shared(root, (rules,), containment_root=root)[0].result()
    return _discovered(root, traversal, ignore_rules)


def _discovered(root: Path, traversal: TraversalResult, ignore_rules: WorkspaceIgnore
                ) -> tuple[list[DiscoveredFile], list[ExcludedPath], TraversalReport]:
    """Apply the discovery rules to each file a discovery walk held."""
    files: list[DiscoveredFile] = []
    excluded = [
        ExcludedPath(rel_path=issue.rel_path, reason=issue.reason)
        for issue in traversal.report.issues
    ]
    targets = set()
    for item in traversal.files:
        # Collapse aliases by their current resolved path, including ignored and outside files in the
        # traversal receipt. Keep the first spelling the walk reached, as for other traversal callers.
        seen = ListedFile.observe(item.path, root)
        if seen.target in targets:
            continue
        targets.add(seen.target)
        decision = _discovery_decision(item.path, seen, ignore_rules)
        if isinstance(decision, DiscoveredFile):
            files.append(decision)
        elif not decision.reason.startswith('unsupported '):
            excluded.append(decision)
    # Sorted by relative path so output is deterministic across systems.
    files.sort(key=lambda item: item.rel_path)
    excluded.sort(key=lambda item: (item.rel_path, item.reason))
    return files, excluded, replace(traversal.report, files_returned=len(targets))


def _discovery_decision(path: Path, seen: ListedFile, ignore_rules: WorkspaceIgnore) -> DiscoveredFile | ExcludedPath:
    """Decide from the current target of this spelling, under the pass's resolved root."""
    if seen.key is None:
        return outside_file(path)
    return policy_exclusion(seen.key, ignore_rules) or consider_file(path, seen.key, seen.info)


def visit_source_files(source_path: str, files: Sequence[str], repo_root: Path,
                       visitor: Callable[[Path], None]) -> None:
    """Visit a declaration's members under the declared lane's membership rules.

    Every visited path is checked for containment and intrinsic exclusions.
    A failed visit or traversal raises; earlier visits do not prove complete
    coverage. The visitor receives each member as the walk reached it;
    `expand_paths` resolves and deduplicates them for the document parser.

    `path` names one file or one folder relative to `repo_root`. A file is the
    source's only member and lists no `files`. A folder must list them, and
    they read as a .gitignore placed in that folder would, under the
    workspace's case rule: the last matching line decides, a `!` line drops a
    path again, and a matched folder takes everything inside it. The walk
    enters only the folders a line can reach. A path that names nothing
    visits nothing.
    """
    walk = DeclaredWalk(source_path, files, repo_root, visitor)
    walk.finish(walk_shared(repo_root, (walk.rules,), containment_root=repo_root)[0] if walk.rules else None)


def expand_paths(source_path: str, files: Sequence[str], repo_root: Path) -> list[Path]:
    """Return sorted, resolved, unique members of a declared source."""
    visited: list[Path] = []
    visit_source_files(source_path, files, repo_root, visited.append)
    return [contained for contained, _ in _members(visited, resolved_logical_path(repo_root), resolved_logical_path)]


def _members(visited: Iterable[Path], root: Path, resolve: Callable[[Path], Path]) -> list[tuple[Path, Path]]:
    """The paths a declaration visited as its members, each file once in a stable order: its resolved path, and the
    path the walk first reached it by."""
    chosen: dict[str, tuple[Path, Path]] = {}
    for target, path in _member_paths(visited, root, resolve):
        chosen.setdefault(os.path.normcase(str(target)), (target, path))
    return [chosen[identity] for identity in sorted(chosen)]


def _member_paths(visited: Iterable[Path], root: Path, resolve: Callable[[Path], Path]):
    """All safe spellings visited by this declaration, including two links to the same member."""
    for path in visited:
        target = contained_in(path, resolve(path), root)
        if not enters_intrinsic(target.relative_to(root).parts[:-1]):
            yield usable_path(target), path


__all__ = [
    'expand_paths',
    'visit_source_files',
    'walk_discovered',
]
