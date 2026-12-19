"""The files discovery takes: documents by their suffix, which no ignore rule excludes and which are not empty.

Discovery stays inside the workspace and outside the intrinsic folders, and decides from names and file metadata
without opening a document. The same rules serve a walk and one path.
"""
from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from daecore import exception_text
from daecore.document_formats import CONVENTION_DOCUMENT_SUFFIXES
from daecore.eligibility.boundaries import intrinsic_folder
from daecore.eligibility.file_evidence import file_exclusion, file_stat
from daecore.filesystem_walk import (
    INTRINSIC_SKIP_DIRS,
    TraversalLimits,
    WalkRules,
    logical_relative_path,
    resolved_logical_path,
    usable_path,
)
from daecore.ignore_policy import WorkspaceIgnore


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


def consider_discovered(root: Path, path: Path, *, ignore_rules: WorkspaceIgnore) -> DiscoveredFile | ExcludedPath:
    """Apply the discovery rules to one path without listing a folder or reading the file.

    Containment, intrinsic folders, an ignored folder above the path, suffix,
    an ignore line naming the file itself, then emptiness, in that order. The
    ignore files that decide the path are read on the way, so the walk's
    record lists them.
    """
    root = resolved_logical_path(root)
    path = Path(path)
    rel_path = _discovery_key(path, root)
    if isinstance(rel_path, ExcludedPath):
        return rel_path
    refusal = policy_exclusion(rel_path, ignore_rules)
    if refusal is not None:
        return refusal
    # The one-path route rechecks containment after reading the ignore inputs.
    rel_path = _discovery_key(path, root)
    if isinstance(rel_path, ExcludedPath):
        return rel_path
    return consider_file(path, rel_path, file_stat(path))


def _discovery_key(path: Path, root: Path) -> str | ExcludedPath:
    try:
        return logical_relative_path(path, root)
    except OSError as exc:
        return ExcludedPath(path.as_posix(), f'could not be resolved: {exception_text.error_kind(exc)}', examined=False)
    except ValueError:
        return outside_file(path)


def outside_file(path: Path) -> ExcludedPath:
    return ExcludedPath(path.as_posix(), 'resolves outside repo_root (symlink/junction)')


def policy_exclusion(rel_path: str, ignore_rules: WorkspaceIgnore) -> ExcludedPath | None:
    """Why a path's names alone keep it out: an intrinsic or ignored folder above it, its suffix or an ignore line."""
    intrinsic = intrinsic_folder(PurePosixPath(rel_path).parts[:-1])
    if intrinsic is not None:
        return ExcludedPath(rel_path=rel_path, reason=f'matched skip-dir {intrinsic!r}')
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


def consider_file(path: Path, resolved_rel_path: str, info: os.stat_result | OSError) -> DiscoveredFile | ExcludedPath:
    """Apply the metadata verdict after the path's containment and ignore decisions."""
    if isinstance(info, OSError):
        return ExcludedPath(rel_path=resolved_rel_path, reason=f'stat failed: {exception_text.error_kind(info)}',
                            examined=False)
    if reason := file_exclusion(info):
        return ExcludedPath(rel_path=resolved_rel_path, reason=reason)
    return DiscoveredFile(path=usable_path(path), rel_path=resolved_rel_path, size_bytes=info.st_size, info=info)


def discovery_rules(ignore_rules: WorkspaceIgnore, limits: TraversalLimits | None,
                    listed: Callable[[str], None] | None = None) -> WalkRules:
    """The discovery walk: it never enters an ignored or intrinsic folder, and lists only document files.

    ``listed`` receives each of them as the walk reaches it. Without one, the walk's outcome holds them.
    """

    def _prune_reason(rel_path: str) -> str | None:
        if ignore_rules.excludes(rel_path, is_dir=True):
            return 'ignore policy excludes this directory'
        return None

    def keep_file(rel_path: str) -> bool:
        # Only documents can be taken, so the walk holds no other file.
        if discovery_suffix(rel_path) not in CONVENTION_DOCUMENT_SUFFIXES:
            return False
        if listed is not None:
            listed(rel_path)
        return listed is None

    return WalkRules(
        recursive=True,
        skip_dirs=INTRINSIC_SKIP_DIRS,
        limits=limits,
        directory_prune_reason=_prune_reason,
        keep_file=keep_file,
        defer_file_identity=True,
    )


__all__ = [
    'DiscoveredFile',
    'ExcludedPath',
    'consider_discovered',
    'consider_file',
    'discovery_rules',
    'discovery_suffix',
    'outside_file',
    'policy_exclusion',
]
