"""Survey a workspace with one walk for both lanes, which other observers can share."""
from __future__ import annotations

import os
import stat
from collections.abc import Callable, Sequence
from dataclasses import replace
from itertools import groupby
from operator import itemgetter
from pathlib import Path, PurePosixPath
from typing import Literal

from daecore import exception_text, file_probe
from daecore._walk_scratch import WINDOW
from daecore.eligibility.boundaries import contained_in, enters_intrinsic, reject_intrinsic_anchor
from daecore.eligibility.declared import DeclaredWalk
from daecore.eligibility.discovery import discovery_rules, policy_exclusion
from daecore.eligibility.file_evidence import ListedFile, file_exclusion
from daecore.eligibility.survey import Observed, Survey, UnresolvedClaim
from daecore.eligibility.survey_store import SurveyStore
from daecore.filesystem_walk import (
    TraversalIncompleteError,
    TraversalLimits,
    TraversalReport,
    WalkOutcome,
    WalkRules,
    logical_relative_path,
    physical_path,
    resolved_logical_path,
    walk_shared,
)
from daecore.ignore_policy import WorkspaceIgnore


class SurveyWalk:
    """One survey in two parts, so other observers can share its walk.

    Making it checks the root and each declaration's path; ``rules`` are the walks the survey needs, discovery's
    and one for each declared folder, and ``finish`` takes their outcomes, in the same order, and returns the
    ``Survey``. A caller that only needs the finished survey can omit the duplicate discovery listing
    from the walk outcome. ``survey_workspace`` runs one alone.
    """

    def __init__(self, root: Path, *, declarations: Sequence = (), discovers: bool,
                 ignore_rules: WorkspaceIgnore | None, limits: TraversalLimits | None = None,
                 retain_discovery_listing: bool = True, found: Callable[[str], None] | None = None):
        self.root = resolved_logical_path(root)
        self.found = found
        self.root_spelling = root
        self.ignore_rules = ignore_rules
        self.store = SurveyStore((d.name for d in declarations), Observed)
        self.unexamined: dict[str, str] = {}
        self.unlisted: dict[str, str] = {}
        self.inaccessible: dict[str, str] = {}
        self.errors: list[str] = []
        self.matches: dict[str, int] = {}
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
            discovery = discovery_rules(ignore_rules, (), limits)
            capture = self._capture(self.root, len(declarations))

            def listed(key):
                if discovery.keep_file(key):
                    capture(key)
                    return retain_discovery_listing
                return False

            self.rules.append(replace(discovery, keep_file=listed))
        missing: dict[Path, dict[str, list[DeclaredWalk]]] = {}
        for lane, declaration in enumerate(declarations):
            walk = DeclaredWalk(declaration.path, declaration.files, self.root, defer_members=True)
            if walk.anchor is not None:
                walk.capture = self._capture(walk.anchor, lane)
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

    def _capture(self, anchor, lane):
        base = anchor.as_posix()
        store = self.store
        found = self.found

        def add(relative):
            path = f'{base.rstrip("/")}/{relative}' if relative else base
            folder, _, name = path.rpartition('/')
            store.list(folder, name, lane, relative)
            if found is not None:
                found(path)

        return add

    def _declared_failure(self, declaration, walk, failure):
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

    def _examine(self, eligible, *, strict):
        """Examine each distinct spelling once after listing. A rejected declaration loses all its facts."""
        from daecore.source_capture import content_locality, file_identity

        discovery = len(self.declared)
        problems = {}
        batch = []
        for folder, entries in self.store.folders():
            parent = Path(folder + '/')
            try:
                prefix = parent.relative_to(self.root).as_posix()
            except ValueError:
                prefix = None
            ordinary = {}
            if os.name == 'nt' and self.store.large and prefix is not None:
                from daecore._windows_directory import ordinary_files
                ordinary = ordinary_files(str(physical_path(parent)), WINDOW)
            excludes_file = None
            for name, claims in groupby(entries, itemgetter(1)):
                if self.declared:
                    claims = [claim for claim in claims if claim[2] == discovery or claim[2] in eligible]
                    if not claims:
                        continue
                info = ordinary.get(name)
                seen = None
                if info is None:
                    path = parent / name
                    try:
                        seen = ListedFile.observe(path, self.root)
                    except (OSError, ValueError) as exc:
                        for _, _, lane, _, _ in claims:
                            if lane == discovery or (strict and isinstance(exc, ValueError)):
                                raise
                            if lane in eligible:
                                declaration, walk, _ = self.declared[lane]
                                self._declared_failure(declaration, walk, exc)
                                eligible.remove(lane)
                        continue
                    try:
                        key = seen.target.relative_to(self.root).as_posix()
                    except ValueError:
                        key = None
                    info = seen.info
                else:
                    key = name if prefix == '.' else f'{prefix}/{name}'
                for _, _, lane, spelling, seq in claims:
                    if lane == discovery:
                        if key is None:
                            continue
                        if seen is None and spelling == key and type(self.ignore_rules) is WorkspaceIgnore:
                            # The discovery walk already admitted this exact folder and suffix.
                            if excludes_file is None:
                                excludes_file = self.ignore_rules.files_in('' if prefix == '.' else prefix)
                            if excludes_file(key):
                                continue
                        elif policy_exclusion(key, self.ignore_rules, ()):
                            continue
                        if isinstance(info, OSError):
                            self.unexamined.setdefault(key, f'stat failed: {exception_text.error_kind(info)}')
                            continue
                        if file_exclusion(info):
                            continue
                        spelling = spelling if spelling != key else None
                    elif lane in eligible:
                        decl, walk, _ = self.declared[lane]
                        try:
                            if key is None:
                                contained_in(path, seen.target, self.root)
                            if walk.kind == 'file':
                                reject_intrinsic_anchor(PurePosixPath(key))
                            elif enters_intrinsic(PurePosixPath(key).parts[:-1]):
                                continue
                        except ValueError as exc:
                            if strict:
                                raise
                            self._declared_failure(decl, walk, exc)
                            eligible.remove(lane)
                            continue
                        if isinstance(info, OSError):
                            reached = path.relative_to(self.root).as_posix()
                            problems.setdefault(lane, []).append((key, reached, exception_text.error_kind(info)))
                    else:
                        continue
                    stamp = ((info.st_size, info.st_mtime_ns, file_identity(info), content_locality(info))
                             if not isinstance(info, OSError) and stat.S_ISREG(info.st_mode) else (None,) * 4)
                    batch.append((key, lane, seq, spelling, *stamp))
                    if len(batch) == WINDOW:
                        self.store.facts(batch)
                        batch.clear()
        self.store.facts(batch)
        for lane, (decl, _, _) in enumerate(self.declared):
            if lane not in eligible:
                self.store.reject(lane)
                continue
            for key, reached, error in problems.get(lane, ()):
                self.unexamined[key] = f'stat failed: {error}'
                self._unresolved(decl.name, reached, 'entry', self.unexamined[key])

    def finish(self, outcomes: Sequence[WalkOutcome], *, strict: bool = False) -> Survey:
        """The survey, from the outcomes of the walks in ``rules``, in the same order."""
        if self.root_unavailable:
            # A root that is missing or cannot be examined proves nothing about the files it held.
            self.store.cleanup()
            return Survey({}, {}, self.unlisted, (), False, 'WorkspaceRootUnavailable', inaccessible=self.unlisted)
        eligible = set()
        partial_reports = {}
        for lane, (declaration, walk, index) in enumerate(self.declared):
            try:
                partial = walk.finish(outcomes[index] if index is not None else None, allow_partial=True)
            except (ValueError, OSError) as exc:
                if strict and isinstance(exc, ValueError):
                    raise
                self._declared_failure(declaration, walk, exc)
                continue
            if walk.kind == 'unlistable':
                self._declared_failure(declaration, walk, None)
                continue
            if partial is not None:
                partial_reports[lane] = partial
            eligible.add(lane)
        self._examine(eligible, strict=strict)
        for lane, partial in partial_reports.items():
            if lane in eligible:
                declaration, walk, _ = self.declared[lane]
                self._record_issues(partial, start=walk.rules.start, name=declaration.name)
                self.unlisted_declarations.add(declaration.name)
        pruned = []
        if self.discovers:
            report = outcomes[0].result().report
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
            self.store.cleanup()
            return Survey({}, {}, failure, (), False, 'WorkspaceRootUnavailable', inaccessible=failure)
        anchors = {d.name: (d.path, walk.kind or 'unlistable') for d, walk, _index in self.declared}
        counts = self.store.counts()
        self.matches = {self.declared[i][0].name: counts.get(i, 0) for i in eligible}
        observations, selectors = self.store.views()
        return Survey(observations, self.unexamined, self.unlisted, tuple(sorted(pruned)),
                      not (self.errors or self.unexamined or self.unlisted), self.errors[0] if self.errors else None,
                      self.matches, frozenset(self.unlisted_declarations),
                      self.ignore_rules.ignore_files() if self.ignore_rules is not None else (),
                      tuple(declaration.name for declaration, _, _ in self.declared),
                      selectors,
                      anchors, self.claims, self.inaccessible, self.ignore_rules)


def survey_workspace(
    root: Path,
    *,
    declarations: Sequence = (),
    discovers: bool,
    ignore_rules: WorkspaceIgnore | None,
    limits: TraversalLimits | None = None,
    strict: bool = False,
    found: Callable[[str], None] | None = None,
) -> Survey:
    """List a workspace's eligible files with their metadata, as a build would take them, without reading one.

    ``declarations`` are the stanza's declared sources in order, each with ``name``, ``path`` and ``files``; the
    first that selects a nonempty file owns it, and discovery takes what none selects. With ``strict`` an invalid
    declaration or a containment failure raises its own error. Incomplete listings remain survey evidence.
    ``found`` receives each eligible file's path, in POSIX form, as the walk finds it.
    """
    survey = SurveyWalk(root, declarations=declarations, discovers=discovers, ignore_rules=ignore_rules,
                        limits=limits, retain_discovery_listing=False, found=found)
    outcomes = walk_shared(survey.root, survey.rules, containment_root=survey.root) if survey.rules else ()
    return survey.finish(outcomes, strict=strict)


__all__ = [
    'SurveyWalk',
    'survey_workspace',
]
