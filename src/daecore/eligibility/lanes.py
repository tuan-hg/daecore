"""The two kinds of source in a survey: discovery, and one lane for each declaration.

Each lane brings the walk it needs and then judges the files that walk listed, while it is ``open``. Both answer
``examine`` with the fact the survey's store keeps, or ``None`` for a file they leave out, and ``fail`` when a listed
name could not be looked at.
"""
from __future__ import annotations

import os
from collections.abc import Callable, Iterable
from functools import partial
from pathlib import Path, PurePosixPath

from daecore import exception_text, file_probe
from daecore.eligibility.boundaries import contained_in, enters_intrinsic, reject_intrinsic_anchor
from daecore.eligibility.declared import (
    AnchorKind,
    declared_path,
    folder_rules,
    locate,
    names_file,
    walk_report,
)
from daecore.eligibility.discovery import discovery_rules, policy_exclusion
from daecore.eligibility.file_evidence import ListedFile, file_exclusion, file_stamp
from daecore.eligibility.gaps import SurveyGaps
from daecore.eligibility.survey_store import Fact, SurveyStore
from daecore.filesystem_walk import (
    TraversalIncompleteError,
    TraversalLimits,
    TraversalReport,
    WalkOutcome,
    WalkRules,
    logical_relative_path,
)
from daecore.ignore_policy import WorkspaceIgnore


class DiscoveryLane:
    """Discovery's part in a survey."""

    open = True

    def __init__(self, number: int, ignore_rules: WorkspaceIgnore, limits: TraversalLimits | None, *,
                 listed: Callable[[str], None], gaps: SurveyGaps):
        self.number, self._ignore_rules, self._gaps = number, ignore_rules, gaps
        # One folder's decision, kept while its files come in. Rules that decide for themselves are always asked.
        self._decides_by_folder = type(ignore_rules) is WorkspaceIgnore
        self._folder: str | None = None
        self._folder_excludes: Callable[[str], bool] | None = None
        self.rules = discovery_rules(ignore_rules, limits, listed)

    def examine(self, listed: ListedFile, spelling: str, place: int) -> Fact | None:
        key, info = listed.key, listed.info
        if key is None or self._left_out(listed, spelling):
            return None
        if isinstance(info, OSError):
            self._gaps.unexamined.setdefault(key, f'stat failed: {exception_text.error_kind(info)}')
            return None
        if file_exclusion(info) is not None:
            return None
        return key, self.number, place, spelling if spelling != key else None, *file_stamp(info)

    def _left_out(self, listed: ListedFile, spelling: str) -> bool:
        if listed.path is None and self._decides_by_folder and spelling == listed.key:
            # The discovery walk already admitted this exact folder and suffix.
            folder = spelling.rpartition('/')[0]
            if folder != self._folder:
                self._folder, self._folder_excludes = folder, self._ignore_rules.files_in(folder)
            return self._folder_excludes(spelling)
        return policy_exclusion(listed.key, self._ignore_rules) is not None

    def fail(self, failure: OSError | ValueError) -> None:
        raise failure


class DeclaredLane:
    """One declared source's part in a survey. Once it fails, every file it selected is rejected.

    ``kind`` is what its path names, or ``None`` when the path was refused. With ``strict`` a refused declaration
    raises its own error.
    """

    def __init__(self, number: int, declaration, root: Path, *, strict: bool,
                 listed_below: Callable[[Path, int], Callable[[str], None]], gaps: SurveyGaps):
        self.number, self.declaration, self._root, self._strict, self._gaps = number, declaration, root, strict, gaps
        self.open = False
        self.kind: AnchorKind | None = None
        self.rules: WalkRules | None = None
        self._missed: TraversalReport | None = None
        self._unreadable: list[tuple[str, str, str]] = []
        self._failure: OSError | ValueError | None = None
        try:
            self.path = declared_path(declaration.path, root)
            self._listed = listed_below(self.path, number)
            self._locate()
        except (OSError, ValueError) as exc:
            self._failure = exc

    def _locate(self) -> None:
        source, files = self.declaration.path, self.declaration.files
        if not files and names_file(self.path):
            # No listing is needed. Check the file as a declared anchor at the same observation
            # that gives its membership, including any change to the link since this stat.
            self.kind = 'file'
            return
        anchor = locate(source, files, self._root, self._root, spelled=True)
        self.kind = anchor.kind
        if anchor.kind == 'folder':
            self.rules = folder_rules(anchor.key, files, self._root, self._listed)

    def settle(self, outcome: WalkOutcome | None) -> None:
        """Open the lane if its path and ``outcome``, the walk of its folder, can be relied on."""
        if self._failure is None:
            try:
                self._finish_listing(outcome)
            except (OSError, ValueError) as exc:
                self._failure = exc
        if self._failure is not None:
            self.fail(self._failure)
        elif self.kind == 'unlistable':
            self._gaps.declaration_unlistable(self.declaration)
        else:
            self.open = True

    def _finish_listing(self, outcome: WalkOutcome | None) -> None:
        if self.kind == 'file':
            self._listed('')
        if self.rules is not None:
            report = walk_report(outcome)
            if not report.complete:
                self._missed = _only_children_missed(report)

    def fail(self, failure: OSError | ValueError) -> None:
        if self._strict and isinstance(failure, ValueError):
            raise failure
        self._gaps.declaration_failed(self.declaration, failure, start=self.rules.start if self.rules else None)
        self.open = False

    def examine(self, listed: ListedFile, spelling: str, place: int) -> Fact | None:
        try:
            if not self._may_take(listed):
                return None
        except ValueError as exc:
            self.fail(exc)
            return None
        if isinstance(listed.info, OSError):
            reached = listed.path.relative_to(self._root).as_posix()
            self._unreadable.append((listed.key, reached, exception_text.error_kind(listed.info)))
        return listed.key, self.number, place, spelling, *listed.stamp()

    def _may_take(self, listed: ListedFile) -> bool:
        if listed.key is None:
            contained_in(listed.path, listed.target, self._root)  # It leads outside, so this raises.
        if self.kind == 'file':
            reject_intrinsic_anchor(PurePosixPath(listed.key))
            return True
        return not enters_intrinsic(listed.key.split('/')[:-1])

    def settle_files(self, store: SurveyStore) -> None:
        """Reject what a failed lane selected, and report the files an open one could not read."""
        if not self.open:
            store.reject(self.number)
            return
        for key, reached, error in self._unreadable:
            self._gaps.entry_unreadable(self.declaration.name, key, reached, error)

    def report_missed(self) -> None:
        """Report the children its walk could not read, while it keeps the others."""
        if self.open and self._missed is not None:
            self._gaps.record_walk(self._missed, start=self.rules.start, name=self.declaration.name)
            self._gaps.unlisted_declarations.add(self.declaration.name)


def _only_children_missed(report: TraversalReport) -> TraversalReport:
    """An incomplete walk whose members still count, because only individual children were unreadable."""
    missing = [issue for issue in report.issues if issue.affects_completeness]
    if missing and all(_is_child(issue) for issue in missing):
        return report
    raise TraversalIncompleteError(report)


def _is_child(issue) -> bool:
    return issue.kind == 'hole' or (issue.rel_path != '.' and issue.kind in {'unlisted', 'unexamined'})


def absence_checks(lanes: Iterable[DeclaredLane], root: Path, limits: TraversalLimits | None) -> list[WalkRules]:
    """Ask the nearest folder that is there whether each missing declaration's name is really absent.

    A failed stat alone cannot authorize a loss. Each walk requests just the names in one folder, sharing its
    listing with the other lanes, and until it succeeds the declaration stays unlistable.
    """
    wanted: dict[Path, dict[str, list[DeclaredLane]]] = {}
    for lane in lanes:
        if lane.kind != 'missing':
            continue
        lane.kind = 'unlistable'
        entry = _nearest_unlisted(lane.path, root)
        if entry is not None:
            wanted.setdefault(entry.parent, {}).setdefault(os.path.normcase(entry.name), []).append(lane)
    return [_names_listing(parent, root, partial(_prove_missing, lanes_by_name), limits)
            for parent, lanes_by_name in wanted.items()]


def _nearest_unlisted(path: Path, root: Path) -> Path | None:
    """The highest part of ``path`` below ``root`` that is missing, or ``None`` when a folder cannot be examined."""
    try:
        while path != root and file_probe.path_stat(path.parent) is None:
            path = path.parent
    except OSError:
        return None
    return path if path != root else None


def _names_listing(folder: Path, root: Path, listed_names, limits: TraversalLimits | None) -> WalkRules:
    start = logical_relative_path(folder, root)
    return WalkRules(start='' if start == '.' else start, recursive=False, listed_names=listed_names, limits=limits)


def _prove_missing(lanes_by_name: dict[str, list[DeclaredLane]], names: Iterable[str]) -> None:
    absent = set(lanes_by_name)
    absent.difference_update(os.path.normcase(name) for name in names)
    for name in absent:
        for lane in lanes_by_name[name]:
            lane.kind = 'missing'


__all__ = [
    'DeclaredLane',
    'DiscoveryLane',
    'absence_checks',
]
