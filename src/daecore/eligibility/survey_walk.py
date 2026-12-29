"""Survey a workspace with one walk for both lanes, which other observers can share."""
from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from pathlib import Path

from daecore import exception_text, file_probe
from daecore.eligibility.examination import examine
from daecore.eligibility.gaps import SurveyGaps
from daecore.eligibility.lanes import DeclaredLane, DiscoveryLane, absence_checks
from daecore.eligibility.survey import Observed, Survey
from daecore.eligibility.survey_store import SurveyStore
from daecore.filesystem_walk import (
    TraversalLimits,
    WalkOutcome,
    WalkRules,
    physical_path,
    resolved_logical_path,
    walk_shared,
)
from daecore.ignore_policy import WorkspaceIgnore


class SurveyWalk:
    """One survey in two parts, so other observers can share its walk.

    Making it checks the root and each declaration's path; ``rules`` are the walks the survey needs, discovery's
    and one for each declared folder, and ``finish`` takes their outcomes, in the same order, and returns the
    ``Survey``. ``survey_workspace`` runs one alone, and describes the options.
    """

    def __init__(self, root: Path, *, declarations: Sequence = (), discovers: bool,
                 ignore_rules: WorkspaceIgnore | None, limits: TraversalLimits | None = None,
                 strict: bool = False, found: Callable[[str], None] | None = None):
        self.root = resolved_logical_path(root)
        self._root_spelling, self._ignore_rules, self._found = root, ignore_rules, found
        self._store = SurveyStore((d.name for d in declarations), Observed)
        self._gaps = SurveyGaps(self.root)
        self._declared: list[DeclaredLane] = []
        self._discovery: DiscoveryLane | None = None
        self.rules: list[WalkRules] = []
        self._root_problem = _root_problem(self.root)
        if self._root_problem is not None:
            return
        if discovers and ignore_rules is not None:
            number = len(declarations)
            self._discovery = DiscoveryLane(number, ignore_rules, limits, listed=self._listed_below(self.root, number),
                                            gaps=self._gaps)
            self.rules.append(self._discovery.rules)
        for number, declaration in enumerate(declarations):
            self._declared.append(DeclaredLane(number, declaration, self.root, strict=strict,
                                               listed_below=self._listed_below, gaps=self._gaps))
        self.rules += [lane.rules for lane in self._declared if lane.rules is not None]
        self.rules += absence_checks(self._declared, self.root, limits)

    def _listed_below(self, folder: Path, lane: int) -> Callable[[str], None]:
        """Receive each file a walk takes for ``lane``, by its path below ``folder``. An empty path is ``folder``'s own."""
        base, found = folder.as_posix(), self._found
        inside, keep = base.rstrip('/') + '/', self._store.list

        def add(relative: str) -> None:
            path = inside + relative if relative else base
            parent, _, name = path.rpartition('/')
            keep(parent, name, lane, relative)
            if found is not None:
                found(path)

        return add

    def finish(self, outcomes: Sequence[WalkOutcome]) -> Survey:
        """The survey, from the outcomes of the walks in ``rules``, in the same order."""
        if self._root_problem is not None:
            # A root that is missing or cannot be examined proves nothing about the files it held.
            return self._unavailable(self._root_problem)
        outcomes = iter(outcomes)
        discovered = next(outcomes) if self._discovery is not None else None
        for lane in self._declared:
            lane.settle(next(outcomes) if lane.rules is not None else None)
        discovery = () if self._discovery is None else (self._discovery,)
        examine(self._store, (*self._declared, *discovery), self.root)
        for lane in self._declared:
            lane.settle_files(self._store)
        for lane in self._declared:
            lane.report_missed()
        pruned = self._finish_discovery(discovered) if discovered is not None else ()
        self._gaps.hold_unfinished()
        if self._root_moved():
            return self._unavailable('the workspace root changed during the walk')
        return self._survey(pruned)

    def _finish_discovery(self, outcome: WalkOutcome) -> tuple[str, ...]:
        """Record what discovery's walk could not see, and return the folders the rules left out."""
        report = outcome.result().report
        self._gaps.record_walk(report)
        return tuple(sorted(issue.rel_path for issue in report.issues if issue.kind == 'pruned'))

    def _root_moved(self) -> bool:
        try:
            return resolved_logical_path(self._root_spelling) != self.root
        except OSError:
            return True

    def _unavailable(self, reason: str) -> Survey:
        self._store.cleanup()
        failure = {'.': reason}
        return Survey(observations={}, unexamined={}, unlisted=failure, pruned=(), complete=False,
                      error='WorkspaceRootUnavailable', inaccessible=failure)

    def _survey(self, pruned: tuple[str, ...]) -> Survey:
        gaps, counts = self._gaps, self._store.counts()
        observations, selectors = self._store.views()
        return Survey(
            observations=observations,
            unexamined=gaps.unexamined,
            unlisted=gaps.unlisted,
            pruned=pruned,
            # A name that could not be examined leaves the survey incomplete, even where the walk itself finished.
            complete=gaps.none,
            error=gaps.errors[0] if gaps.errors else None,
            declared_matches={lane.declaration.name: counts.get(lane.number, 0) for lane in self._declared if lane.open},
            unlisted_declarations=frozenset(gaps.unlisted_declarations),
            ignore_files=self._ignore_rules.ignore_files() if self._ignore_rules is not None else (),
            declarations=tuple(lane.declaration.name for lane in self._declared),
            selectors=selectors,
            anchors={lane.declaration.name: (lane.declaration.path, lane.kind or 'unlistable') for lane in self._declared},
            unresolved_claims=gaps.claims,
            inaccessible=gaps.inaccessible,
            unfinished=tuple(gaps.unfinished),
            holes=frozenset(gaps.holes),
            ignore_rules=self._ignore_rules,
        )


def _root_problem(root: Path) -> str | None:
    try:
        return None if file_probe.path_is_dir(os.fspath(physical_path(root))) else 'the workspace root is missing'
    except OSError as exc:
        return f'unreadable: {exception_text.error_kind(exc)}'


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
                        limits=limits, strict=strict, found=found)
    outcomes = walk_shared(survey.root, survey.rules, containment_root=survey.root) if survey.rules else ()
    return survey.finish(outcomes)


__all__ = [
    'SurveyWalk',
    'survey_workspace',
]
