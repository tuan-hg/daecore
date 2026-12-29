"""What each lane takes, asked of the survey that a build uses."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

from daecore.eligibility.path_verdict import decide_path
from daecore.eligibility.survey import Survey
from daecore.eligibility.survey_walk import survey_workspace
from daecore.ignore_policy import WorkspaceIgnore


def discovered(root: Path, patterns: Sequence[str] = (), **options) -> Survey:
    """The survey of a workspace that declares nothing."""
    return survey_workspace(root, discovers=True, ignore_rules=WorkspaceIgnore(root, tuple(patterns)), **options)


def why_not_discovered(root: Path, path: str, patterns: Sequence[str] = ()) -> str | None:
    return decide_path(root, root / path, declarations=(), discovers=True,
                       ignore_rules=WorkspaceIgnore(root, tuple(patterns))).reason


def declared(root: Path, path: str, *files: str) -> list[str]:
    """The files that one declaration selects. One that a build refuses raises."""
    source = SimpleNamespace(name='source', path=path, files=files)
    survey = survey_workspace(root, declarations=[source], discovers=False, ignore_rules=None, strict=True)
    assert survey.complete, survey.unlisted
    return sorted(survey.selectors)
