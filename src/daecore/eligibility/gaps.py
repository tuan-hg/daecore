"""What a survey could not see, recorded as its walks end and its files are examined."""
from __future__ import annotations

from pathlib import Path, PurePosixPath
from typing import Literal

from daecore import exception_text
from daecore.eligibility.survey import UnresolvedClaim
from daecore.filesystem_walk import TraversalIncompleteError, TraversalReport, logical_relative_path


class SurveyGaps:
    """The holes in one survey, by workspace path with the reason, and the declarations they leave unsettled.

    ``unexamined`` names entries whose details could not be read. ``unlisted`` names every reportable listing
    problem, and ``inaccessible`` the folders among them whose listing failed. ``holes`` names the
    listed folders that hold a name that cannot be encoded, and ``unfinished`` each scope whose walk stopped early.
    ``errors`` keeps the order the problems were met in: the first one is the survey's.
    """

    def __init__(self, root: Path):
        self._root = root
        self.unexamined: dict[str, str] = {}
        self.unlisted: dict[str, str] = {}
        self.inaccessible: dict[str, str] = {}
        self.errors: list[str] = []
        self.claims: dict[str, list[UnresolvedClaim]] = {}
        self.unlisted_declarations: set[str] = set()
        self.unfinished: dict[str, str] = {}
        self.holes: set[str] = set()

    @property
    def none(self) -> bool:
        return not (self.errors or self.unexamined or self.unlisted)

    def declaration_failed(self, declaration, failure: OSError | ValueError, *, start: str | None) -> None:
        """Nothing a declaration selected can be relied on. ``start`` is where the walk of its folder started."""
        if isinstance(failure, TraversalIncompleteError):
            self.record_walk(failure.report, start=start, name=declaration.name)
            reason = f'declaration {declaration.name!r} could not be listed'
        else:
            self.errors.append(exception_text.type_name(failure))
            reason = f'declaration {declaration.name!r}: {exception_text.error_kind(failure)}'
        # A declaration rejected for its configuration or containment cannot select a member.
        self._declaration_unlisted(declaration, reason, may_select=not isinstance(failure, ValueError))

    def declaration_unlistable(self, declaration) -> None:
        """Its path is there but leads nowhere, as when a linked folder is unavailable: nothing it held is gone."""
        self.errors.append('DeclarationUnlistable')
        reason = f'declaration {declaration.name!r}: its path leads to no file or folder'
        self.inaccessible[declaration.path] = reason
        self._declaration_unlisted(declaration, reason, may_select=True)

    def _declaration_unlisted(self, declaration, reason: str, *, may_select: bool) -> None:
        self.unlisted[declaration.path] = reason
        self.unlisted_declarations.add(declaration.name)
        if may_select:
            self._claim(declaration.name, declaration.path, 'declaration', reason)

    def entry_unreadable(self, name: str, key: str, reached: str, error: str) -> None:
        """The declaration ``name`` selects ``key`` by the path ``reached``, but its details cannot be read."""
        self.unexamined[key] = f'stat failed: {error}'
        self._claim(name, reached, 'entry', self.unexamined[key])

    def record_walk(self, report: TraversalReport, *, start: str | None = None, name: str | None = None) -> None:
        """Keep unreadable folders and entries under their workspace paths; walk reports are relative to start."""
        for issue in report.issues:
            if issue.kind in {'cancelled', 'limit'}:
                self.unfinished[start or '.'] = 'the walk stopped before it finished'
            elif issue.kind in {'unlisted', 'hole', 'unexamined'}:
                key = (PurePosixPath(start) / issue.rel_path).as_posix() if start else issue.rel_path
                self._record_issue(issue, key, name)
        if not report.complete:
            self.errors.append(report.error or 'TraversalIncomplete')

    def _record_issue(self, issue, key: str, name: str | None) -> None:
        if issue.kind == 'unexamined':
            self.unexamined.setdefault(key, issue.reason)
        else:
            self.unlisted[key] = issue.reason
            if issue.kind == 'hole':
                # The skipped name cannot be an encodable ledger key. Its siblings were listed.
                self.holes.add(key)
                return
            self.inaccessible[key] = issue.reason
        if name is not None:
            self._claim(name, key, 'entry' if issue.kind == 'unexamined' else 'subtree', issue.reason)

    def hold_unfinished(self) -> None:
        """A stopped walk gives no negative evidence for the rest of its scope. Other walks can still see files there."""
        self.unexamined.update(self.unfinished)

    def _claim(self, name: str, key: str, kind: Literal['entry', 'subtree', 'declaration'], reason: str) -> None:
        try:
            target = logical_relative_path(self._root / key, self._root)
        except (OSError, ValueError):
            target = None
        self.claims.setdefault(name, []).append(UnresolvedClaim(kind, key, target, reason))


__all__ = ['SurveyGaps']
