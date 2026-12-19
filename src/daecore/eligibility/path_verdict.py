"""Which lane takes one path, or why neither does, without reading the file."""
from __future__ import annotations

import os
import stat
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from daecore import exception_text, file_probe
from daecore.eligibility.discovery import DiscoveredFile, ExcludedPath, consider_discovered
from daecore.eligibility.file_evidence import file_stamp
from daecore.eligibility.survey import Observed, PreviousMembership
from daecore.eligibility.survey_walk import survey_workspace
from daecore.filesystem_walk import (
    logical_path,
    logical_relative_path,
    physical_path,
    resolved_logical_path,
)
from daecore.ignore_policy import WorkspaceIgnore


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
    discovery_rules = ignore_rules if discovers else None
    try:
        rel_path = logical_relative_path(path, root)
    except (OSError, ValueError):
        return PathVerdict(str(path).replace('\\', '/'), reason='resolves outside repo_root (symlink/junction)')
    survey = survey_workspace(root, declarations=declarations, discovers=False, ignore_rules=None, strict=True)
    facts, selectors = list(survey.observations.get(rel_path, ())), survey.selectors.get(rel_path, ())
    discovery = None
    if discovery_rules is not None:
        discovery = consider_discovered(root, path, ignore_rules=discovery_rules)
        if isinstance(discovery, DiscoveredFile) and discovery.rel_path == rel_path:
            facts.append(_discovery_observation(discovery, root))
    choice = survey.choose(rel_path, facts, selectors, previous)
    if choice.file:
        return PathVerdict(rel_path, choice.file.lane, choice.file.source_name, selectors[1:])
    if reason := choice.undecided or choice.excluded:
        return PathVerdict(rel_path, reason=reason)
    return _not_a_file(path, rel_path, discovery_rules) or _left_out(rel_path, discovery, discovery_rules)


def _not_a_file(path: Path, rel_path: str, ignore_rules: WorkspaceIgnore | None) -> PathVerdict | None:
    """The verdict for a path that names a folder, nothing, or something that cannot be looked at."""
    try:
        info = file_probe.path_stat(os.fspath(physical_path(path)))
    except OSError as exc:
        return PathVerdict(rel_path, reason=f'stat failed: {exception_text.error_kind(exc)}')
    if info is not None and stat.S_ISDIR(info.st_mode):
        rule = ignore_rules.exclusion_rule(rel_path, is_dir=True) if ignore_rules is not None else None
        if rule:
            return PathVerdict(rel_path, reason='ignore policy excludes this directory', ignore_rule=rule, ignored=True)
        return PathVerdict(rel_path, reason='this path is a folder')
    if info is None or not stat.S_ISREG(info.st_mode):
        return PathVerdict(rel_path, reason='no such file')
    return None


def _left_out(rel_path: str, discovery: DiscoveredFile | ExcludedPath | None,
              ignore_rules: WorkspaceIgnore | None) -> PathVerdict:
    """Why discovery does not take a file that no declaration selects."""
    if discovery is None:
        return PathVerdict(rel_path, reason='no declared source selects it and discovery is off', ignored=True)
    if isinstance(discovery, DiscoveredFile):
        return PathVerdict(rel_path, reason='not in the workspace listing')
    rule = ignore_rules.exclusion_rule(discovery.rel_path) if discovery.by_ignore_rule else None
    return PathVerdict(rel_path, reason=discovery.reason, ignore_rule=rule, ignored=discovery.examined)


def _discovery_observation(item: DiscoveredFile, root: Path) -> Observed:
    try:
        spelling = logical_path(item.path).relative_to(root).as_posix()
    except ValueError:
        # A path query may spell a workspace file through an alias outside the root.
        spelling = item.rel_path
    return Observed('discovered', None, *file_stamp(item.info), spelling if spelling != item.rel_path else None)


__all__ = [
    'PathVerdict',
    'decide_path',
]
