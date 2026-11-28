"""Which files a workspace's two lanes take, and why every other file is left out.

A declaration selects files by its own lines and keeps them through the ignore rules. Discovery takes a file
whose suffix is a discovery suffix when no ignore rule excludes it or a folder above it, and the file is not
empty.
The first declaration, in stanza order, that selects a file owns it. Both lanes stay inside the workspace and
outside the intrinsic folders, and decide from names and file metadata without opening a document. This module
holds those rules for the discovery walk, one path, and the expansion of one declaration.
"""
from __future__ import annotations

import os
import stat
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path, PurePosixPath
from typing import Literal, Protocol

from daecore import exception_text, file_probe
from daecore.document_formats import CONVENTION_DOCUMENT_SUFFIXES
from daecore.file_read import lexical_path
from daecore.filesystem_walk import (
    INTRINSIC_SKIP_DIRS,
    TraversalIncompleteError,
    TraversalLimits,
    TraversalReport,
    TraversalResult,
    WalkOutcome,
    WalkRules,
    logical_path,
    logical_relative_path,
    physical_path,
    resolved_logical_path,
    usable_path,
    walk_shared,
)
from daecore.ignore_policy import IgnoreRules, PatternList, WorkspaceIgnore, workspace_ignore_case

# Intrinsic folder names as this platform compares them: on a system that
# ignores case, `.Daecore` is Daecore's own folder.
_INTRINSIC_KEYS = frozenset(os.path.normcase(name) for name in INTRINSIC_SKIP_DIRS)


def _enters_intrinsic(parts: Iterable[str]) -> bool:
    return any(os.path.normcase(part) in _INTRINSIC_KEYS for part in parts)


@dataclass(frozen=True)
class ExcludedPath:
    """A path the rules considered and left out. Surfaces in the report."""
    rel_path: str              # POSIX
    reason: str                # human-readable, e.g. 'matched skip-dir node_modules'
    # False when the path could not be resolved or its details read: it was left out without being examined.
    examined: bool = True
    by_ignore_rule: bool = field(default=False, compare=False)


@dataclass(frozen=True)
class DiscoveredFile:
    """A discovered file the rules take, with the metadata they decided it from."""
    path: Path                 # absolute, usable for I/O
    rel_path: str              # POSIX, workspace-root-relative
    size_bytes: int
    info: os.stat_result | None = field(default=None, compare=False, repr=False)


def discovery_suffix(rel_path: str) -> str:
    """The lowercased last suffix of a path's final name, read as `PurePath.suffix` reads it.

    The walk calls this for every file it visits, so it avoids building a path
    object; the walk and the single-file check share it so they always agree.
    """
    name = rel_path.rpartition('/')[2].lstrip('.')
    index = name.rfind('.')
    return name[index:].lower() if index != -1 else ''


def consider_discovered(
    root: Path,
    path: Path,
    *,
    ignore_rules: WorkspaceIgnore,
    extra_skip_dirs: Iterable[str] = (),
) -> DiscoveredFile | ExcludedPath:
    """Apply the discovery rules to one path without listing a folder or reading the file.

    Containment, intrinsic folders, an ignored folder above the path, suffix,
    an ignore line naming the file itself, then emptiness, in that order. The ignore files that decide the path are read on the way, so the
    walk's record lists them.
    """
    root = resolved_logical_path(root)
    path = Path(path)
    rel_path = _discovery_key(path, root)
    if isinstance(rel_path, ExcludedPath):
        return rel_path
    refusal = _policy_exclusion(rel_path, ignore_rules, extra_skip_dirs)
    if refusal is not None:
        return refusal
    # The one-path route rechecks containment after reading the ignore inputs.
    rel_path = _discovery_key(path, root)
    if isinstance(rel_path, ExcludedPath):
        return rel_path
    return _consider_file(path, rel_path, _file_stat(path))


def _discovery_key(path: Path, root: Path) -> str | ExcludedPath:
    try:
        return logical_relative_path(path, root)
    except OSError as exc:
        return ExcludedPath(path.as_posix(), f'could not be resolved: {exception_text.error_kind(exc)}', examined=False)
    except ValueError:
        return _outside_file(path)


def _outside_file(path: Path) -> ExcludedPath:
    return ExcludedPath(path.as_posix(), 'resolves outside repo_root (symlink/junction)')


def _file_stat(path: Path, *, follow_symlinks: bool = True) -> os.stat_result | OSError:
    try:
        return usable_path(path).stat(follow_symlinks=follow_symlinks)
    except OSError as exc:
        return exc


@dataclass(frozen=True)
class _SurveyFile:
    """The current target and metadata of a spelling the walk listed. No document is opened."""

    target: Path
    info: os.stat_result | OSError

    @classmethod
    def observe(cls, path: Path, root: Path) -> _SurveyFile:
        # Resolve *after* examining the listed entry. A directory replaced by an outgoing link
        # between enumeration and stat cannot lend the new file an old, contained key.
        info = _file_stat(path, follow_symlinks=False)
        target = resolved_logical_path(path)
        if not isinstance(info, OSError) and target != logical_path(path) and target.is_relative_to(root):
            # A link entry's size/identity, or the stamp of its previous target, cannot describe this file.
            info = _file_stat(target, follow_symlinks=False)
        return cls(target, info)


def _discovery_decision(root: Path, path: Path, seen: _SurveyFile, ignore_rules: WorkspaceIgnore,
                        extra_skip_dirs: Iterable[str]) -> DiscoveredFile | ExcludedPath:
    """Decide from the current target of this spelling, under the pass's resolved root."""
    try:
        rel_path = seen.target.relative_to(root).as_posix()
    except ValueError:
        return _outside_file(path)
    return _policy_exclusion(rel_path, ignore_rules, extra_skip_dirs) or _consider_file(path, rel_path, seen.info)


def _policy_exclusion(rel_path: str, ignore_rules: WorkspaceIgnore,
                      extra_skip_dirs: Iterable[str]) -> ExcludedPath | None:
    parts = PurePosixPath(rel_path).parts
    normalized_skips = {
        os.path.normcase(name)
        for name in INTRINSIC_SKIP_DIRS | frozenset(extra_skip_dirs)
    }
    for part in parts[:-1]:
        if os.path.normcase(part) in normalized_skips:
            return ExcludedPath(rel_path=rel_path, reason=f'matched skip-dir {part!r}')
    excluded_folder = ignore_rules.excluded_ancestor(rel_path)
    if excluded_folder is not None:
        return ExcludedPath(
            rel_path=rel_path,
            reason=f'ignore policy excludes directory {excluded_folder!r}',
            by_ignore_rule=True,
        )
    ignore_rules.read_rules_for(rel_path)
    suffix = discovery_suffix(rel_path)
    if suffix not in CONVENTION_DOCUMENT_SUFFIXES:
        return ExcludedPath(
            rel_path=rel_path,
            reason=f'unsupported discovery suffix {suffix or "<none>"!r}',
        )
    if ignore_rules.excludes(rel_path, is_dir=False):
        return ExcludedPath(rel_path=rel_path, reason='ignore policy excludes this file', by_ignore_rule=True)
    return None


def file_exclusion(info: os.stat_result) -> str | None:
    """A metadata refusal shared by both lanes, including a file's turn after it was selected."""
    if not stat.S_ISREG(info.st_mode):
        return 'not a regular file'
    return 'empty file' if info.st_size == 0 else None


def _consider_file(path: Path, resolved_rel_path: str, info: os.stat_result | OSError) -> DiscoveredFile | ExcludedPath:
    """Apply the metadata verdict after the path's containment and ignore decisions."""
    if isinstance(info, OSError):
        return ExcludedPath(rel_path=resolved_rel_path, reason=f'stat failed: {exception_text.error_kind(info)}',
                            examined=False)
    if reason := file_exclusion(info):
        return ExcludedPath(rel_path=resolved_rel_path, reason=reason)
    return DiscoveredFile(path=usable_path(path), rel_path=resolved_rel_path, size_bytes=info.st_size, info=info)


def walk_discovered(
    root: Path,
    *,
    ignore_rules: WorkspaceIgnore,
    extra_skip_dirs: Iterable[str] = (),
    limits: TraversalLimits | None = None,
) -> tuple[list[DiscoveredFile], list[ExcludedPath], TraversalReport]:
    """Walk the workspace once and apply the discovery rules to every file it finds.

    The walk never enters an ignored folder: as in git, nothing beneath it can
    be brought back. Intrinsic folders are pruned regardless of the rules. The
    report says whether enumeration completed; an incomplete walk may be
    inspected, but it is never authoritative for index publication.
    """
    root = resolved_logical_path(root)
    extra_skip_dirs = tuple(extra_skip_dirs)
    rules = _discovery_rules(ignore_rules, extra_skip_dirs, limits)
    traversal = walk_shared(root, (rules,), containment_root=root)[0].result()
    return _discovered(root, traversal, ignore_rules, extra_skip_dirs)


def _discovery_rules(ignore_rules: WorkspaceIgnore, extra_skip_dirs: tuple[str, ...],
                     limits: TraversalLimits | None) -> WalkRules:
    """The discovery walk: it never enters an ignored or intrinsic folder, and holds only document files."""

    def _prune_reason(rel_path: str) -> str | None:
        if ignore_rules.excludes(rel_path, is_dir=True):
            return 'ignore policy excludes this directory'
        return None

    return WalkRules(
        recursive=True,
        skip_dirs=INTRINSIC_SKIP_DIRS | frozenset(extra_skip_dirs),
        limits=limits,
        directory_prune_reason=_prune_reason,
        # Only documents can be taken, so the walk holds no other file.
        keep_file=lambda rel_path: discovery_suffix(rel_path) in CONVENTION_DOCUMENT_SUFFIXES,
        defer_file_identity=True,
    )


def _discovered(root: Path, traversal: TraversalResult, ignore_rules: WorkspaceIgnore,
                extra_skip_dirs: tuple[str, ...], *, declared_files: dict[str, _SurveyFile] | None = None,
                preserve_spellings: bool = False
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
        seen = declared_files.get(str(logical_path(item.path))) if declared_files else None
        if seen is None:
            seen = _SurveyFile.observe(item.path, root)
        if seen.target in targets and not preserve_spellings:
            continue
        targets.add(seen.target)
        decision = _discovery_decision(root, item.path, seen, ignore_rules, extra_skip_dirs)
        if isinstance(decision, DiscoveredFile):
            files.append(decision)
        elif not decision.reason.startswith('unsupported '):
            excluded.append(decision)
    # Sorted by relative path so output is deterministic across systems.
    files.sort(key=lambda item: item.rel_path)
    excluded.sort(key=lambda item: (item.rel_path, item.reason))
    return files, excluded, replace(traversal.report, files_returned=len(targets))


def discovery_check(root: Path, ignore_patterns: Sequence[str] = ()) -> Callable[[Path], bool]:
    """A test of whether the discovery rules take a path now, decided from its name and metadata.

    The workspace's ignore files are read once, however many paths the test is asked about.
    """
    rules = WorkspaceIgnore(root, tuple(ignore_patterns))
    return lambda path: isinstance(consider_discovered(root, path, ignore_rules=rules), DiscoveredFile)


def _ensure_within_repo(p: Path, repo_root: Path) -> Path:
    """Reject source paths that resolve outside `repo_root`.

    Without this fence, a configuration with `path = "~/.ssh"` or
    `path = "/etc"` would be expanded as-is, indexed, and exposed via
    the fixed MCP recall tools. Workspace containment is an intrinsic
    safety boundary: declared sources never bypass it, and no override
    exists.
    """
    return usable_path(_contained(p, resolved_logical_path(p), resolved_logical_path(repo_root)))


def _contained(p: Path, resolved: Path, rr: Path) -> Path:
    try:
        resolved.relative_to(rr)
    except ValueError:
        raise ValueError(
            f"source path {p!s} resolves to {resolved!s} which is outside "
            f"repo_root {rr!s}. Daecore sources must live inside the "
            f"workspace root; containment is not configurable."
        ) from None
    return resolved


def _reject_intrinsic_source_anchor(relative: Path) -> None:
    """A source may not point INTO an intrinsic tree (`.git`, `.daecore`, …).

    VCS metadata and Daecore's own mutable state are structural boundaries
    every intake lane shares; a declared source naming one is an operator
    error, not a preference.
    """
    intrinsic = {part for part in relative.parts if os.path.normcase(part) in _INTRINSIC_KEYS}
    if intrinsic:
        raise ValueError(
            f"source path {relative.as_posix()!r} enters {sorted(intrinsic)!r}: VCS metadata "
            "and Daecore-internal state are never indexable"
        )


class DeclaredWalk:
    """One declaration's members in two parts, so the walk of its folder can join a walk shared with others.

    Making it checks the declaration's path as `visit_source_files` describes; a check that fails is kept as
    ``failure`` and raised by ``finish``. ``kind`` says what the path names: ``file``, ``folder``, ``missing`` when
    its own entry is not there, or ``unlistable`` when the entry is there but leads to neither a file nor a
    folder, like a link to a folder that is gone. ``rules`` is the walk of a folder, starting at it, and None
    otherwise. ``take`` receives each member as the walk reaches it, once it passes the containment and intrinsic
    checks; without one, ``members`` holds them in that order, so a caller can take them after the walk.
    ``finish`` takes the walk's outcome, takes the file a path names, and raises what kept the walk from
    completing.
    """

    def __init__(self, source_path: str, files: Sequence[str], repo_root: Path,
                 take: Callable[[Path], None] | None = None, *, cancelled: Callable[[], bool] | None = None,
                 preserve_aliases: bool = False, defer_members: bool = False):
        self.repo_root, self.cancelled = repo_root, cancelled
        self.defer_members = defer_members
        self.members: list[Path] = []
        self.take = take if take is not None else self.members.append
        self.anchor: Path | None = None
        self.rules: WalkRules | None = None
        self.kind: str | None = None
        self.failure: OSError | ValueError | None = None
        try:
            self._check(source_path, files, preserve_aliases)
        except (OSError, ValueError) as exc:
            self.failure = exc

    def _check(self, source_path: str, files: Sequence[str], preserve_aliases: bool) -> None:
        repo_root = self.repo_root
        declared = Path(source_path).expanduser()
        if not declared.is_absolute():
            declared = Path(repo_root) / declared
        if self.defer_members and not files and file_probe.path_is_file(os.fspath(physical_path(declared))):
            # No listing is needed. Check the file as a declared anchor at the same observation
            # that gives its membership, including any change to the link since this stat.
            self.anchor, self.kind = declared, 'file'
            return
        # Enforce repo-root containment BEFORE any filesystem walk so a
        # malicious `path = "/etc"` can't even get a directory listing.
        root = repo_root if self.defer_members else resolved_logical_path(repo_root)
        contained_anchor = _contained(declared, resolved_logical_path(declared), root)
        relative = contained_anchor.relative_to(root)
        _reject_intrinsic_source_anchor(relative)
        self.anchor = declared if preserve_aliases or self.defer_members else usable_path(contained_anchor)
        if file_probe.path_is_file(os.fspath(physical_path(self.anchor))):
            if files:
                raise ValueError(
                    f"source path {source_path!r} is a file; `files` selects "
                    "inside a folder only"
                )
            self.kind = 'file'
        elif file_probe.path_is_dir(os.fspath(physical_path(self.anchor))):
            if not files:
                raise ValueError(
                    f"source path {source_path!r} is a folder; list the files it "
                    "takes with `files`"
                )
            self.kind = 'folder'
            # Each caller names the folder as it reaches it: name observation keeps the declared spelling.
            start = (lexical_path(declared).relative_to(lexical_path(repo_root)).as_posix() if preserve_aliases
                     else relative.as_posix())
            self.rules = self._folder_rules('' if start == '.' else start, files, preserve_aliases)
        elif file_probe.path_exists(os.fspath(physical_path(declared)), follow_symlinks=False):
            self.kind = 'unlistable'
        else:
            self.kind = 'missing'

    def _folder_rules(self, start: str, files: Sequence[str], preserve_aliases: bool) -> WalkRules:
        lines = PatternList(
            '\n'.join(files), ignore_case=workspace_ignore_case(self.repo_root),
        )
        # A path the lines match, alone or through a folder above it, is
        # taken: exactly the paths git would ignore.
        taken = IgnoreRules((lines,))

        def keep_file(relative: str) -> bool:
            if taken.is_ignored(relative):
                self._take(self.anchor / relative)
            return False

        return WalkRules(
            recursive=True,
            start=start,
            skip_dirs=INTRINSIC_SKIP_DIRS,
            should_descend=lambda folder: (
                taken.is_ignored(folder, is_dir=True)
                or lines.may_match_inside(folder)
            ),
            keep_file=keep_file,
            cancelled=self.cancelled,
            preserve_aliases=preserve_aliases,
        )

    def _take(self, path: Path) -> None:
        if self.cancelled is not None and self.cancelled():
            raise InterruptedError('declared source visit cancelled')
        if self.defer_members:
            # The survey checks containment and intrinsic folders after enumeration, before taking any member.
            self.members.append(path)
            return
        contained = _ensure_within_repo(path, self.repo_root)
        rel_parts = PurePosixPath(logical_relative_path(contained, self.repo_root)).parts
        if not _enters_intrinsic(rel_parts[:-1]):
            self.take(path)

    def finish(self, outcome: WalkOutcome | None, *, allow_partial: bool = False) -> TraversalReport | None:
        """Finish the declaration. A survey can keep its members when only individual children were unreadable.

        ``outcome`` is the walk of the folder's, None when the path names no folder.
        """
        if self.failure is not None:
            raise self.failure
        if self.kind == 'file':
            self._take(self.anchor)
        if self.rules is None:
            return
        result = outcome.result()
        # A cancelled walk is reported as cancelled, whatever else it met before it stopped.
        if result.report.error == 'TraversalCancelled':
            raise TraversalIncompleteError(result.report)
        outside = next((issue for issue in result.report.issues
                        if issue.reason.startswith('resolves outside traversal boundary')), None)
        if outside is not None:
            raise ValueError(f'source path resolves outside repo_root: {outside.rel_path}')
        if not result.report.complete:
            if allow_partial:
                missing = [issue for issue in result.report.issues if issue.affects_completeness]
                if missing and all(issue.kind == 'hole' or (issue.rel_path != '.' and issue.kind in {'unlisted', 'unexamined'})
                                   for issue in missing):
                    return result.report
            raise TraversalIncompleteError(result.report)
        return None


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


def selected_by(source_path: str, files: Sequence[str], repo_root: Path, spelling: str, path: Path) -> bool:
    """Whether a declaration still selects ``path`` by ``spelling``, the path below its folder that its walk
    reached the file by: decided from that one path, without listing a folder.

    The spelling must still lead to the file, inside the workspace and outside the intrinsic folders, and the
    declaration's lines must still take it, or the declaration must name the file itself. False says only that
    this spelling no longer selects the file: a walk may still find it by another.
    """
    declared = Path(source_path).expanduser()
    if not declared.is_absolute():
        declared = Path(repo_root) / declared
    try:
        contained = _ensure_within_repo(declared / spelling if spelling else declared, repo_root)
        if _member_identity(contained) != _member_identity(_ensure_within_repo(path, repo_root)):
            return False
        rel_parts = PurePosixPath(logical_relative_path(contained, repo_root)).parts
    except (OSError, ValueError):
        return False
    if _enters_intrinsic(rel_parts[:-1]):
        return False
    if not files:
        return spelling == ''
    lines = PatternList('\n'.join(files), ignore_case=workspace_ignore_case(repo_root))
    return IgnoreRules((lines,)).is_ignored(spelling)


def within_declaration(source_path: str, repo_root: Path, path: Path) -> bool:
    """Whether ``path`` is a declaration's file or lies inside its folder: the only paths it can select.

    Decided from names alone, so a caller can let a path of any suffix through
    to the declaration's own lines without walking its folder.
    """
    anchor = Path(source_path).expanduser()
    if not anchor.is_absolute():
        anchor = Path(repo_root) / anchor
    try:
        anchor_key = os.path.normcase(str(resolved_logical_path(anchor)))
        path_key = os.path.normcase(str(resolved_logical_path(path)))
    except (OSError, ValueError):
        return False
    return path_key == anchor_key or path_key.startswith(anchor_key.rstrip(os.sep) + os.sep)


@dataclass(frozen=True)
class PathVerdict:
    """Which lane takes one path, or why neither does."""
    rel_path: str
    lane: str | None = None            # 'declared' or 'discovered'
    owner: str | None = None           # the first declaration that selects it
    also: tuple[str, ...] = ()         # later declarations that also select it
    reason: str | None = None          # why no lane takes it
    ignore_rule: dict | None = None
    ignored: bool = False                 # eligibility conclusively excludes this file


class PreviousMembership(Protocol):
    """The two facts a survey can use from an earlier index, independent of its storage layout."""

    def selected_path(self, key: str) -> str | None: ...

    def selected_by(self, key: str, name: str) -> bool: ...


def decide_path(
    root: Path,
    path: Path,
    *,
    declarations: Sequence,
    discovers: bool,
    ignore_rules: WorkspaceIgnore | None,
    previous: PreviousMembership | None = None,
) -> PathVerdict:
    """Answer for one path what the walk and a declaration's expansion would.

    ``declarations`` are the stanza's sources in order, each with ``name``,
    ``path`` and ``files``. Each is expanded as a build expands it, so a link
    selects the file it leads to; the first whose members include the path
    owns it, through the ignore rules. Otherwise discovery decides, when it is
    on. Nothing is read but names and metadata. An invalid declaration raises.
    An unreadable entry or folder leaves the affected paths undecided.
    """
    root = resolved_logical_path(root)
    path = Path(path)
    try:
        rel_path = logical_relative_path(path, root)
    except (OSError, ValueError):
        return PathVerdict(str(path).replace('\\', '/'), reason='resolves outside repo_root (symlink/junction)')
    survey = survey_workspace(root, declarations=declarations, discovers=False, ignore_rules=None, strict=True)
    discovery = None
    if discovers and ignore_rules is not None:
        discovery = consider_discovered(root, path, ignore_rules=ignore_rules)
        if isinstance(discovery, DiscoveredFile) and discovery.rel_path == rel_path:
            survey.observations.setdefault(rel_path, []).append(_discovery_observation(discovery, root))
    choice = survey.ownership(rel_path, previous)
    if choice.file:
        return PathVerdict(rel_path, choice.file.lane, choice.file.source_name, survey.selectors.get(rel_path, ())[1:])
    if reason := choice.undecided or choice.excluded:
        return PathVerdict(rel_path, reason=reason)
    try:
        info = file_probe.path_stat(os.fspath(physical_path(path)))
    except OSError as exc:
        return PathVerdict(rel_path, reason=f'stat failed: {exception_text.error_kind(exc)}')
    if info is None or not stat.S_ISREG(info.st_mode):
        return PathVerdict(rel_path, reason='no such file')
    if isinstance(discovery, ExcludedPath):
        rule = ignore_rules.exclusion_rule(discovery.rel_path) if discovery.by_ignore_rule else None
        return PathVerdict(rel_path, reason=discovery.reason, ignore_rule=rule, ignored=discovery.examined)
    if discovery is not None:
        return PathVerdict(rel_path, reason='not in the workspace listing')
    return PathVerdict(rel_path, reason='no declared source selects it and discovery is off', ignored=True)


def _member_identity(contained: Path) -> str:
    """One member of a declaration however it is spelled: its resolved path under the platform's case rule."""
    return os.path.normcase(str(resolved_logical_path(contained)))


def _covering[T](key: str, scopes: dict[str, T]) -> T | None:
    """Evidence at this path or an ancestor, including an entry whose kind could not be examined."""
    if scopes:
        path = PurePosixPath(key)
        for ancestor in (path, *path.parents):
            if (value := scopes.get(ancestor.as_posix())) is not None:
                return value
    return None


def below_failed_listing(key: str, folders: Collection[str], selected_path: str | None) -> bool:
    """Whether the resolved key or the path a declaration used is behind a failed listing."""
    if not folders:
        return False
    paths = [PurePosixPath(key)]
    if selected_path is not None:
        paths.append(PurePosixPath(selected_path))
    return any(parent.as_posix() in folders for path in paths for parent in (path, *path.parents))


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
        target = _contained(path, resolve(path), root)
        if not _enters_intrinsic(target.relative_to(root).parts[:-1]):
            yield usable_path(target), path


@dataclass(frozen=True)
class Observed:
    """One eligible file as its metadata shows it, read without opening the file."""
    lane: str                  # 'declared' or 'discovered'
    source_name: str | None    # the declaration that observed it
    size: int
    mtime_ns: int
    identity: str | None
    locality: str              # 'local', or 'nonlocal' when a cloud provider keeps the content elsewhere
    # Path from the declaration's anchor, or from the workspace for a discovered alias.
    # An empty spelling names a declared file directly. None means discovery used the ledger key.
    spelling: str | None = None

    def workspace_path(self, key: str, anchors) -> str:
        if self.source_name is None:
            return self.spelling or key
        return (Path(anchors[self.source_name][0]) / self.spelling).as_posix()


@dataclass(frozen=True)
class UnresolvedClaim:
    """Where one declaration lost evidence, including the destination if this spelling could be resolved."""
    kind: Literal['entry', 'subtree', 'declaration']
    path: str
    target: str | None
    reason: str


@dataclass(frozen=True)
class Ownership:
    """The observation authorized to supply this file, or the evidence that keeps it out or undecided."""
    file: Observed | None = None
    undecided: str | None = None
    excluded: str | None = None


@dataclass(frozen=True)
class Survey:
    """One look at a workspace: its eligible files by the path the index keys them by, and what it could not see.

    Each positive observation keeps its spelling and selection evidence. Another walk may have failed to list
    an ancestor; membership decides what the combined evidence establishes for the file's row.
    """
    observations: dict[str, list[Observed]]
    unexamined: dict[str, str]     # names whose details could not be read, with the reason
    unlisted: dict[str, str]       # reportable listing problems, including a hole in an otherwise listed folder
    pruned: tuple[str, ...]        # folders the rules left out
    complete: bool
    error: str | None = None
    # How many files each declaration's own lines select, whether or not an earlier declaration owns them.
    declared_matches: dict[str, int] = field(default_factory=dict)
    unlisted_declarations: frozenset[str] = frozenset()
    # Each ignore file the rules read: its path, whether it lies in a working tree, and its digest.
    ignore_files: tuple[tuple[str, bool, str | None], ...] = ()
    # The declarations in stanza order, the order in which they take files.
    declarations: tuple[str, ...] = ()
    # The declarations observed to select each key, in stanza order. An earlier claim can still be unresolved.
    selectors: dict[str, tuple[str, ...]] = field(default_factory=dict)
    # Original declaration path and the kind seen at that path, independent of who won a selected file.
    anchors: dict[str, tuple[str, str]] = field(default_factory=dict)
    unresolved_claims: dict[str, list[UnresolvedClaim]] = field(default_factory=dict)
    inaccessible: dict[str, str] = field(default_factory=dict)  # subtrees whose directory listing actually failed

    @cached_property
    def _claim_scopes(self) -> dict[str, dict[str, str]]:
        """Index the facts once so a file can check its ancestors without visiting every failed entry."""
        scopes = {}
        for name, claims in self.unresolved_claims.items():
            paths = scopes[name] = {}
            for claim in claims:
                paths[claim.path] = claim.reason
                if claim.target is not None:
                    paths[claim.target] = claim.reason
        return scopes

    def ownership(self, key: str, previous: PreviousMembership | None = None) -> Ownership:
        """Choose the first selecting declaration, then discovery. An earlier unresolved claim holds this path."""
        facts = self.observations.get(key, ())
        selectors = self.selectors.get(key, ())
        owner = selectors[0] if selectors else None
        seen = next((fact for fact in facts if fact.source_name == owner), None)
        previous_path = previous.selected_path(key) if previous and not self.complete else None
        if self.inaccessible:
            path = seen.workspace_path(key, self.anchors) if seen else self.anchors[owner][0] if owner is not None else None
            if (below_failed_listing(key, self.inaccessible, path)
                    or (seen is None and previous_path and _covering(previous_path, self.inaccessible))):
                return Ownership(undecided='a folder above it could not be listed')
        paths = [key]
        if self.unresolved_claims:
            # A later observer can establish where a link leads even if the earlier one could not resolve it.
            paths.extend(fact.workspace_path(key, self.anchors) for fact in facts)
        if previous_path is not None:
            paths.append(previous_path)
        for name in self.declarations if self.unresolved_claims else ():
            if name == owner and seen is not None:
                break
            scopes = self._claim_scopes.get(name, {})
            if scopes:
                for path in paths:
                    if reason := _covering(path, scopes):
                        return Ownership(undecided=reason)
                if previous_path is None and previous and previous.selected_by(key, name):
                    return Ownership(undecided=f'the earlier declaration {name!r} could not be checked')
            if name == owner:
                break
        if seen is not None:
            if seen.size == 0:
                return Ownership(excluded='empty file')
            # A discovered row has no selecting declaration or selection spelling.
            return Ownership(file=replace(seen, spelling=None) if owner is None and seen.spelling else seen)
        for path in paths:
            if reason := _covering(path, self.unexamined):
                return Ownership(undecided=reason)
        return Ownership(excluded='not a regular file' if selectors else None)

    @cached_property
    def files(self) -> dict[str, Observed]:
        """Files with an established owner. Undecided positives remain in observations."""
        return {key: seen for key in self.observations if (seen := self.ownership(key).file) is not None}

    @cached_property
    def empty_declared(self) -> frozenset[str]:
        return frozenset(key for key in self.selectors if self.ownership(key).excluded == 'empty file')

    def restricted_to(self, roster: Collection[str]) -> Survey:
        """Keep evidence of uncertainty while limiting positive selections to an approved roster."""
        return replace(self, observations={key: facts for key, facts in self.observations.items() if key in roster},
                       selectors={key: names for key, names in self.selectors.items() if key in roster})

    def anchor_evidence(self, previous: dict) -> dict:
        """Keep the last known kind for the same declaration path while it cannot be observed."""
        if '.' in self.inaccessible:
            return previous
        evidence = {}
        for name, (path, kind) in self.anchors.items():
            earlier = previous.get(name)
            evidence[name] = earlier if kind not in ('file', 'folder') and earlier and earlier[0] == path else (path, kind)
        return evidence

    def missing_file_anchor(self, name: str, previous: dict) -> bool:
        """A listed parent proved its entry absent and an earlier look established it was a file."""
        current = self.anchors.get(name)
        return bool(current and current[1] == 'missing' and tuple(previous.get(name, ())) == (current[0], 'file'))

class SurveyWalk:
    """One survey in two parts, so other observers can share its walk.

    Making it checks the root and each declaration's path; ``rules`` are the walks the survey needs, discovery's
    and one for each declared folder, and ``finish`` takes their outcomes, in the same order, and returns the
    ``Survey``. ``survey_workspace`` runs one alone.
    """

    def __init__(self, root: Path, *, declarations: Sequence = (), discovers: bool,
                 ignore_rules: WorkspaceIgnore | None, limits: TraversalLimits | None = None):
        self.root = resolved_logical_path(root)
        self.root_spelling = root
        self.ignore_rules = ignore_rules
        self.observations: dict[str, list[Observed]] = {}
        self.unexamined: dict[str, str] = {}
        self.unlisted: dict[str, str] = {}
        self.inaccessible: dict[str, str] = {}
        self.errors: list[str] = []
        self.matches: dict[str, int] = {}
        self.selectors: dict[str, list[str]] = {}
        self.unlisted_declarations: set[str] = set()
        self.claims: dict[str, list[UnresolvedClaim]] = {}
        self.unfinished: dict[str, str] = {}
        self.rules: list[WalkRules] = []
        # Each declaration with its walk, and where the walk of its folder is in ``rules``.
        self.declared: list[tuple[object, DeclaredWalk, int | None]] = []
        self.discovers = discovers and ignore_rules is not None
        try:
            if not file_probe.path_is_dir(os.fspath(physical_path(self.root))):
                self.unlisted['.'] = 'the workspace root is missing'
        except OSError as exc:
            self.unlisted['.'] = f'unreadable: {exception_text.error_kind(exc)}'
        self.root_unavailable = bool(self.unlisted)
        if self.root_unavailable:
            return
        if self.discovers:
            self.rules.append(_discovery_rules(ignore_rules, (), limits))
        missing: dict[Path, dict[str, list[DeclaredWalk]]] = {}
        for declaration in declarations:
            walk = DeclaredWalk(declaration.path, declaration.files, self.root, defer_members=True)
            self.declared.append((declaration, walk, len(self.rules) if walk.rules is not None else None))
            if walk.rules is not None:
                self.rules.append(walk.rules)
            elif walk.kind == 'missing':
                # A failed stat alone cannot authorize a loss. Request just the names in the nearest existing
                # parent, sharing its listing with other declarations and discovery. Until it succeeds, hold.
                walk.kind = 'unlistable'
                child = walk.anchor
                try:
                    while child != self.root and file_probe.path_stat(child.parent) is None:
                        child = child.parent
                    if child != self.root:
                        missing.setdefault(child.parent, {}).setdefault(os.path.normcase(child.name), []).append(walk)
                except OSError:
                    pass  # The declaration remains unlistable.
        for parent, requested in missing.items():
            def listed(names, requested=requested):
                absent = set(requested)
                absent.difference_update(os.path.normcase(name) for name in names)
                for name in absent:
                    for walk in requested[name]:
                        walk.kind = 'missing'

            start = logical_relative_path(parent, self.root)
            self.rules.append(WalkRules(start='' if start == '.' else start, recursive=False, listed_names=listed,
                                        limits=limits))

    def _take_declared(self, declaration, walk: DeclaredWalk, outcome: WalkOutcome | None,
                       observe: Callable[[Path], _SurveyFile], *, strict: bool) -> None:
        """Take the files one declaration selects, or record why it could not be listed."""
        failure, members = None, []
        try:
            partial = walk.finish(outcome, allow_partial=True)
            if walk.kind == 'file':
                target = _contained(walk.anchor, observe(walk.anchor).target, self.root)
                _reject_intrinsic_source_anchor(target.relative_to(self.root))
                members = [(usable_path(target), walk.anchor)]
            else:
                members = list(_member_paths(walk.members, self.root, lambda path: observe(path).target))
        except (OSError, ValueError) as exc:
            if strict and isinstance(exc, ValueError):
                raise
            failure = exc
        if isinstance(failure, TraversalIncompleteError):
            self._record_issues(failure.report, start=walk.rules.start, name=declaration.name)
            self.unlisted[declaration.path] = f'declaration {declaration.name!r} could not be listed'
        elif failure is not None:
            self.errors.append(exception_text.type_name(failure))
            self.unlisted[declaration.path] = f'declaration {declaration.name!r}: {exception_text.error_kind(failure)}'
        elif walk.kind == 'unlistable':
            # Its path is there but leads nowhere, as when a linked folder is unavailable: nothing it held is gone.
            self.errors.append('DeclarationUnlistable')
            self.unlisted[declaration.path] = f'declaration {declaration.name!r}: its path leads to no file or folder'
            self.inaccessible[declaration.path] = self.unlisted[declaration.path]
        else:
            if partial is not None:
                self._record_issues(partial, start=walk.rules.start, name=declaration.name)
                # A positive match is known. Zero matches in a partial walk cannot prove a declaration empty.
                self.unlisted_declarations.add(declaration.name)
            count = 0
            for member, reached in members:
                key = logical_path(member).relative_to(self.root).as_posix()
                selectors = self.selectors.setdefault(key, [])
                if not selectors or selectors[-1] != declaration.name:
                    selectors.append(declaration.name)
                    count += 1
                info = observe(reached).info
                if isinstance(info, OSError):
                    self.unexamined[key] = f'stat failed: {exception_text.error_kind(info)}'
                    self._unresolved(declaration.name, reached.relative_to(self.root).as_posix(), 'entry', self.unexamined[key])
                    continue
                if not stat.S_ISREG(info.st_mode):
                    continue
                spelling = reached.relative_to(walk.anchor).as_posix()
                self.observations.setdefault(key, []).append(
                    _observed('declared', declaration.name, info, '' if spelling == '.' else spelling))
            self.matches[declaration.name] = count
            return
        self.unlisted_declarations.add(declaration.name)
        if not isinstance(failure, ValueError):
            # A declaration rejected for its configuration or containment cannot select a member.
            self._unresolved(declaration.name, declaration.path, 'declaration', self.unlisted[declaration.path])

    def _unresolved(self, name: str, key: str, kind: Literal['entry', 'subtree', 'declaration'], reason: str) -> None:
        try:
            target = logical_relative_path(self.root / key, self.root)
        except (OSError, ValueError):
            target = None
        self.claims.setdefault(name, []).append(UnresolvedClaim(kind, key, target, reason))

    def _record_issues(self, report: TraversalReport, *, start: str | None = None, name: str | None = None) -> None:
        """Keep unreadable folders and entries under their workspace paths; walk reports are relative to start."""
        for issue in report.issues:
            if issue.kind in {'cancelled', 'limit'}:
                self.unfinished[start or '.'] = 'the walk stopped before it finished'
                continue
            if issue.kind not in {'unlisted', 'hole', 'unexamined'}:
                continue
            key = (PurePosixPath(start) / issue.rel_path).as_posix() if start else issue.rel_path
            if issue.kind == 'unexamined':
                self.unexamined.setdefault(key, issue.reason)
            else:
                self.unlisted[key] = issue.reason
                if issue.kind == 'hole':
                    # The skipped name cannot be an encodable ledger key. Its siblings were listed.
                    continue
                self.inaccessible[key] = issue.reason
            if name is not None:
                self._unresolved(name, key, 'entry' if issue.kind == 'unexamined' else 'subtree', issue.reason)
        if not report.complete:
            self.errors.append(report.error or 'TraversalIncomplete')

    def finish(self, outcomes: Sequence[WalkOutcome], *, strict: bool = False) -> Survey:
        """The survey, from the outcomes of the walks in ``rules``, in the same order."""
        if self.root_unavailable:
            # A root that is missing or cannot be examined proves nothing about the files it held.
            return Survey({}, {}, self.unlisted, (), False, 'WorkspaceRootUnavailable', inaccessible=self.unlisted)
        # Only share observations made after the walk, never a target remembered while listing. Keep
        # the original spelling case-sensitive: Windows can host case-sensitive directories.
        declared_files: dict[str, _SurveyFile] = {}

        def observe_declared(path: Path) -> _SurveyFile:
            spelling = str(logical_path(path))
            if spelling not in declared_files:
                declared_files[spelling] = _SurveyFile.observe(path, self.root)
            return declared_files[spelling]

        # Collect every lane's facts; a failed claim and another lane's observation can name the same file.
        for declaration, walk, index in self.declared:
            self._take_declared(declaration, walk, outcomes[index] if index is not None else None,
                                observe_declared, strict=strict)
        pruned: list[str] = []
        if self.discovers:
            found, excluded, report = _discovered(self.root, outcomes[0].result(), self.ignore_rules, (),
                                                 declared_files=declared_files, preserve_spellings=True)
            for item in found:
                self.observations.setdefault(item.rel_path, []).append(_discovery_observation(item, self.root))
            for item in excluded:
                if not item.examined:
                    self.unexamined.setdefault(item.rel_path, item.reason)
            self._record_issues(report)
            pruned.extend(issue.rel_path for issue in report.issues if issue.kind == 'pruned')
        # A stopped walk gives no negative evidence for the rest of its scope. Other walks can still see files there.
        self.unexamined.update(self.unfinished)
        # A name that could not be examined leaves the survey incomplete, even where the walk itself finished.
        try:
            moved_root = resolved_logical_path(self.root_spelling) != self.root
        except OSError:
            moved_root = True
        if moved_root:
            failure = {'.': 'the workspace root changed during the walk'}
            return Survey({}, {}, failure, (), False, 'WorkspaceRootUnavailable', inaccessible=failure)
        anchors = {d.name: (d.path, walk.kind or 'unlistable') for d, walk, _index in self.declared}
        return Survey(self.observations, self.unexamined, self.unlisted, tuple(sorted(pruned)),
                      not (self.errors or self.unexamined or self.unlisted), self.errors[0] if self.errors else None,
                      self.matches, frozenset(self.unlisted_declarations),
                      self.ignore_rules.ignore_files() if self.ignore_rules is not None else (),
                      tuple(declaration.name for declaration, _, _ in self.declared),
                      {key: tuple(names) for key, names in self.selectors.items()},
                      anchors, self.claims, self.inaccessible)


def _discovery_observation(item: DiscoveredFile, root: Path) -> Observed:
    try:
        spelling = logical_path(item.path).relative_to(root).as_posix()
    except ValueError:
        # A path query may spell a workspace file through an alias outside the root.
        spelling = item.rel_path
    return _observed('discovered', None, item.info, spelling if spelling != item.rel_path else None)


def _observed(lane: str, name: str | None, info: os.stat_result, spelling: str | None = None) -> Observed:
    from daecore.source_capture import content_locality, file_identity

    return Observed(lane, name, info.st_size, info.st_mtime_ns, file_identity(info), content_locality(info), spelling)


def survey_workspace(
    root: Path,
    *,
    declarations: Sequence = (),
    discovers: bool,
    ignore_rules: WorkspaceIgnore | None,
    limits: TraversalLimits | None = None,
    strict: bool = False,
) -> Survey:
    """List a workspace's eligible files with their metadata, as a build would take them, without reading one.

    ``declarations`` are the stanza's declared sources in order, each with ``name``, ``path`` and ``files``; the
    first that selects a nonempty file owns it, and discovery takes what none selects. With ``strict`` an invalid
    declaration or a containment failure raises its own error. Incomplete listings remain survey evidence.
    """
    survey = SurveyWalk(root, declarations=declarations, discovers=discovers, ignore_rules=ignore_rules,
                        limits=limits)
    outcomes = walk_shared(survey.root, survey.rules, containment_root=survey.root) if survey.rules else ()
    return survey.finish(outcomes, strict=strict)


__all__ = [
    'DeclaredWalk', 'DiscoveredFile', 'ExcludedPath', 'Observed', 'Ownership', 'PathVerdict', 'Survey', 'SurveyWalk',
    'UnresolvedClaim',
    'below_failed_listing', 'consider_discovered', 'decide_path', 'discovery_check', 'discovery_suffix', 'expand_paths',
    'file_exclusion', 'selected_by',
    'survey_workspace', 'visit_source_files', 'walk_discovered', 'within_declaration',
]
