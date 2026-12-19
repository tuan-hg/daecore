"""The files a declared source takes: those its own lines select, kept through the ignore rules.

A declaration names one file, or one folder with the lines that select files inside it.
"""
from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from pathlib import Path, PurePosixPath

from daecore import file_probe
from daecore.eligibility.boundaries import (
    contained_in,
    ensure_within_repo,
    enters_intrinsic,
    reject_intrinsic_anchor,
)
from daecore.file_read import lexical_path
from daecore.filesystem_walk import (
    INTRINSIC_SKIP_DIRS,
    TraversalIncompleteError,
    TraversalReport,
    WalkOutcome,
    WalkRules,
    logical_relative_path,
    physical_path,
    resolved_logical_path,
    usable_path,
)
from daecore.ignore_policy import IgnoreRules, PatternList, workspace_ignore_case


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
        self.capture = None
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
        contained_anchor = contained_in(declared, resolved_logical_path(declared), root)
        relative = contained_anchor.relative_to(root)
        reject_intrinsic_anchor(relative)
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
                if self.capture is None:
                    self._take(self.anchor / relative)
                else:
                    self.capture(relative)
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
        contained = ensure_within_repo(path, self.repo_root)
        rel_parts = PurePosixPath(logical_relative_path(contained, self.repo_root)).parts
        if not enters_intrinsic(rel_parts[:-1]):
            self.take(path)

    def finish(self, outcome: WalkOutcome | None, *, allow_partial: bool = False) -> TraversalReport | None:
        """Finish the declaration. A survey can keep its members when only individual children were unreadable.

        ``outcome`` is the walk of the folder's, None when the path names no folder.
        """
        if self.failure is not None:
            raise self.failure
        if self.kind == 'file':
            if self.capture is None:
                self._take(self.anchor)
            else:
                self.capture('')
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
        contained = ensure_within_repo(declared / spelling if spelling else declared, repo_root)
        if _member_identity(contained) != _member_identity(ensure_within_repo(path, repo_root)):
            return False
        rel_parts = PurePosixPath(logical_relative_path(contained, repo_root)).parts
    except (OSError, ValueError):
        return False
    if enters_intrinsic(rel_parts[:-1]):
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


def _member_identity(contained: Path) -> str:
    """One member of a declaration however it is spelled: its resolved path under the platform's case rule."""
    return os.path.normcase(str(resolved_logical_path(contained)))


__all__ = [
    'DeclaredWalk',
    'selected_by',
    'within_declaration',
]
