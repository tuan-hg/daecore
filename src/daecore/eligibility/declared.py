"""The files a declared source takes: those its own lines select, kept through the ignore rules.

A declaration names one file or one folder, relative to the workspace root. A file is the source's only member and
lists no ``files``. A folder must list them, and they read as a .gitignore placed in that folder would, under the
workspace's case rule: the last matching line decides, a `!` line drops a path again, and a matched folder takes
everything inside it. A path that names nothing selects nothing.
"""
from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Literal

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

AnchorKind = Literal['file', 'folder', 'missing', 'unlistable']


@dataclass(frozen=True)
class Anchor:
    """What a declaration's path names now: ``path``, which its files are read from, and ``key``, where it leads.

    It is ``missing`` when its own entry is not there, and ``unlistable`` when the entry is there but leads to
    neither a file nor a folder, like a link to a folder that is gone.
    """

    path: Path
    key: str
    kind: AnchorKind


def declared_path(source_path: str, repo_root: Path) -> Path:
    """The path a declaration names, as it spells it."""
    return Path(repo_root) / Path(source_path).expanduser()


def names_file(path: Path) -> bool:
    return file_probe.path_is_file(os.fspath(physical_path(path)))


def locate(source_path: str, files: Sequence[str], repo_root: Path, root: Path, *, spelled: bool) -> Anchor:
    """Check a declaration's path before anything is listed. ``root`` is ``repo_root`` resolved, and ``spelled``
    reads the files from the path as the declaration spells it instead of where it leads.

    Raises ``ValueError`` for a path that leaves the workspace or enters an intrinsic folder, and for ``files``
    that do not fit what the path names.
    """
    declared = declared_path(source_path, repo_root)
    # Enforce repo-root containment BEFORE any filesystem walk so a
    # malicious `path = "/etc"` can't even get a directory listing.
    contained = contained_in(declared, resolved_logical_path(declared), root)
    relative = contained.relative_to(root)
    reject_intrinsic_anchor(relative)
    path = declared if spelled else usable_path(contained)
    kind = _anchor_kind(path, declared)
    if kind == 'file' and files:
        raise ValueError(
            f"source path {source_path!r} is a file; `files` selects "
            "inside a folder only"
        )
    if kind == 'folder' and not files:
        raise ValueError(
            f"source path {source_path!r} is a folder; list the files it "
            "takes with `files`"
        )
    return Anchor(path, relative.as_posix(), kind)


def _anchor_kind(path: Path, declared: Path) -> AnchorKind:
    if names_file(path):
        return 'file'
    if file_probe.path_is_dir(os.fspath(physical_path(path))):
        return 'folder'
    entry = os.fspath(physical_path(declared))
    return 'unlistable' if file_probe.path_exists(entry, follow_symlinks=False) else 'missing'


def folder_rules(start: str, files: Sequence[str], repo_root: Path, reached: Callable[[str], None], *,
                 cancelled: Callable[[], bool] | None = None, preserve_aliases: bool = False) -> WalkRules:
    """The walk of a declared folder. It enters only the folders a line can reach, and ``reached`` receives each
    file the lines take by its path below the folder."""
    lines = PatternList(
        '\n'.join(files), ignore_case=workspace_ignore_case(repo_root),
    )
    # A path the lines match, alone or through a folder above it, is
    # taken: exactly the paths git would ignore.
    taken = IgnoreRules((lines,))

    def keep_file(relative: str) -> bool:
        if taken.is_ignored(relative):
            reached(relative)
        return False

    return WalkRules(
        recursive=True,
        start='' if start == '.' else start,
        skip_dirs=INTRINSIC_SKIP_DIRS,
        should_descend=lambda folder: (
            taken.is_ignored(folder, is_dir=True)
            or lines.may_match_inside(folder)
        ),
        keep_file=keep_file,
        cancelled=cancelled,
        preserve_aliases=preserve_aliases,
    )


def walk_report(outcome: WalkOutcome) -> TraversalReport:
    """What the walk of a declared folder reports, once it neither was cancelled nor left the workspace."""
    report = outcome.result().report
    # A cancelled walk is reported as cancelled, whatever else it met before it stopped.
    if report.error == 'TraversalCancelled':
        raise TraversalIncompleteError(report)
    outside = next((issue for issue in report.issues
                    if issue.reason.startswith('resolves outside traversal boundary')), None)
    if outside is not None:
        raise ValueError(f'source path resolves outside repo_root: {outside.rel_path}')
    return report


class DeclaredWalk:
    """One declaration's members in two parts, so the walk of its folder can join a walk shared with others.

    Making it checks the declaration's path; a check that fails is kept and raised by ``finish``. ``kind`` is what
    the path names, and ``rules`` is the walk of a folder, starting at it, and None otherwise. ``take`` receives
    each member as the walk reaches it, once it passes the containment and intrinsic checks; without one,
    ``members`` holds them in that order, so a caller can take them after the walk. ``preserve_aliases`` keeps the
    spelling the declaration and the folders below it give each member.
    """

    def __init__(self, source_path: str, files: Sequence[str], repo_root: Path,
                 take: Callable[[Path], None] | None = None, *, cancelled: Callable[[], bool] | None = None,
                 preserve_aliases: bool = False):
        self._repo_root, self._cancelled = repo_root, cancelled
        self.members: list[Path] = []
        self._take = take if take is not None else self.members.append
        self.kind: AnchorKind | None = None
        self.rules: WalkRules | None = None
        self._failure: OSError | ValueError | None = None
        try:
            anchor = locate(source_path, files, repo_root, resolved_logical_path(repo_root), spelled=preserve_aliases)
            self.kind, self._anchor = anchor.kind, anchor.path
            if anchor.kind == 'folder':
                start = (lexical_path(anchor.path).relative_to(lexical_path(repo_root)).as_posix()
                         if preserve_aliases else anchor.key)
                self.rules = folder_rules(start, files, repo_root, self._reach, cancelled=cancelled,
                                          preserve_aliases=preserve_aliases)
        except (OSError, ValueError) as exc:
            self._failure = exc

    def _reach(self, relative: str) -> None:
        if self._cancelled is not None and self._cancelled():
            raise InterruptedError('declared source visit cancelled')
        path = self._anchor / relative
        contained = ensure_within_repo(path, self._repo_root)
        rel_parts = PurePosixPath(logical_relative_path(contained, self._repo_root)).parts
        if not enters_intrinsic(rel_parts[:-1]):
            self._take(path)

    def finish(self, outcome: WalkOutcome | None) -> None:
        """Take the file the path names, or raise what kept the walk of its folder, ``outcome``, from completing."""
        if self._failure is not None:
            raise self._failure
        if self.kind == 'file':
            self._reach('')
        if self.rules is not None:
            report = walk_report(outcome)
            if not report.complete:
                raise TraversalIncompleteError(report)


def selected_by(source_path: str, files: Sequence[str], repo_root: Path, spelling: str, path: Path) -> bool:
    """Whether a declaration still selects ``path`` by ``spelling``, the path below its folder that its walk
    reached the file by: decided from that one path, without listing a folder.

    The spelling must still lead to the file, inside the workspace and outside the intrinsic folders, and the
    declaration's lines must still take it, or the declaration must name the file itself. False says only that
    this spelling no longer selects the file: a walk may still find it by another.
    """
    try:
        contained = ensure_within_repo(declared_path(source_path, repo_root) / spelling, repo_root)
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


def anchor_key(source_path: str, repo_root: Path) -> str:
    """Where a declaration's path leads, below the workspace. Raises ``ValueError`` when it leads outside."""
    return logical_relative_path(declared_path(source_path, repo_root), repo_root)


def own_spelling(anchor: str, key: str) -> str | None:
    """The path of the file at ``key`` below the declared folder ``anchor``, empty when they are one path, and None when
    it lies elsewhere. A walk may also reach the file through a link inside the folder, by another spelling.

    Raises ``ValueError`` when only letter case tells the two paths apart.
    """
    if anchor == '.':
        return key
    if not f'{key}/'.casefold().startswith(f'{anchor}/'.casefold()):
        return None
    if not f'{key}/'.startswith(f'{anchor}/'):
        raise ValueError(f'{key!r} and the declared path {anchor!r} differ only in letter case')
    return key[len(anchor) + 1:]


def within_declaration(source_path: str, repo_root: Path, path: Path) -> bool:
    """Whether ``path`` is a declaration's file or lies inside its folder: the only paths it can select.

    Decided from names alone, so a caller can let a path of any suffix through
    to the declaration's own lines without walking its folder.
    """
    try:
        anchor_key = _member_identity(declared_path(source_path, repo_root))
        path_key = _member_identity(path)
    except (OSError, ValueError):
        return False
    return path_key == anchor_key or path_key.startswith(anchor_key.rstrip(os.sep) + os.sep)


def _member_identity(contained: Path) -> str:
    """One member of a declaration however it is spelled: its resolved path under the platform's case rule."""
    return os.path.normcase(str(resolved_logical_path(contained)))


__all__ = [
    'Anchor',
    'AnchorKind',
    'DeclaredWalk',
    'anchor_key',
    'declared_path',
    'folder_rules',
    'locate',
    'names_file',
    'own_spelling',
    'selected_by',
    'walk_report',
    'within_declaration',
]
