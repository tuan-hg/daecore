"""Which lane takes one path, or why neither does, without reading the file."""
from __future__ import annotations

import os
import stat
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from daecore import exception_text, file_probe
from daecore.eligibility.discovery import DiscoveredFile, ExcludedPath, consider_discovered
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
    try:
        rel_path = logical_relative_path(path, root)
    except (OSError, ValueError):
        return PathVerdict(str(path).replace('\\', '/'), reason='resolves outside repo_root (symlink/junction)')
    survey = survey_workspace(root, declarations=declarations, discovers=False, ignore_rules=None, strict=True)
    facts = list(survey.observations.get(rel_path, ()))
    discovery = None
    if discovers and ignore_rules is not None:
        discovery = consider_discovered(root, path, ignore_rules=ignore_rules)
        if isinstance(discovery, DiscoveredFile) and discovery.rel_path == rel_path:
            facts.append(_discovery_observation(discovery, root))
    choice = survey.choose(rel_path, facts, survey.selectors.get(rel_path, ()), previous)
    if choice.file:
        return PathVerdict(rel_path, choice.file.lane, choice.file.source_name, survey.selectors.get(rel_path, ())[1:])
    if reason := choice.undecided or choice.excluded:
        return PathVerdict(rel_path, reason=reason)
    try:
        info = file_probe.path_stat(os.fspath(physical_path(path)))
    except OSError as exc:
        return PathVerdict(rel_path, reason=f'stat failed: {exception_text.error_kind(exc)}')
    if info is not None and stat.S_ISDIR(info.st_mode):
        if discovers and ignore_rules is not None:
            rule = ignore_rules.exclusion_rule(rel_path, is_dir=True)
            if rule:
                return PathVerdict(rel_path, reason='ignore policy excludes this directory', ignore_rule=rule, ignored=True)
        return PathVerdict(rel_path, reason='this path is a folder')
    if info is None or not stat.S_ISREG(info.st_mode):
        return PathVerdict(rel_path, reason='no such file')
    if isinstance(discovery, ExcludedPath):
        rule = ignore_rules.exclusion_rule(discovery.rel_path) if discovery.by_ignore_rule else None
        return PathVerdict(rel_path, reason=discovery.reason, ignore_rule=rule, ignored=discovery.examined)
    if discovery is not None:
        return PathVerdict(rel_path, reason='not in the workspace listing')
    return PathVerdict(rel_path, reason='no declared source selects it and discovery is off', ignored=True)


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


__all__ = [
    'PathVerdict',
    'decide_path',
]
