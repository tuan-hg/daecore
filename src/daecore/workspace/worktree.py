"""Establish a Git worktree's relationship to one registered main checkout.

Ignore rules and intake can describe a checkout from a one-way pointer. A
request selecting a project needs the other end too. Never run Git or follow
an arbitrary gitdir from the caller to find out who owns it.
"""
from __future__ import annotations

import os
import stat
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

from daecore.file_read import read_bounded_regular


def _pointer(path: Path, *, prefix: str = '') -> Path:
    line = read_bounded_regular(path, max_bytes=4096).decode('utf-8').removesuffix('\n').removesuffix('\r')
    if not line.startswith(prefix) or any(c in line for c in '\r\n\0'):
        raise ValueError('invalid Git pointer')
    target = Path(line[len(prefix):])
    if not target.parts or (target.anchor and not target.is_absolute()):
        raise ValueError('empty or drive-relative Git pointer')
    if os.name == 'nt' and (target.drive.startswith('\\\\') or any(
            ':' in part for part in target.parts[1:])):
        raise ValueError('nonlocal Git pointer')
    # Git writes relative links with leading .. components. Never collapse
    # a directory/.. pair, which could step through a link to a different tree.
    if any(part == '..' and previous != '..' for previous, part in pairwise(target.parts)):
        raise ValueError('indirect Git pointer')
    return Path(os.path.normpath(path.parent / target))


def _plain(path: Path, kind) -> bool:
    info = path.lstat()
    return kind(info.st_mode) and not getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT


@dataclass(frozen=True)
class LinkedWorktree:
    marker: Path
    admin: Path

    def registered_checkout(self, registry):
        """Only probe the exact, serving registration named by the Git layout."""
        common = self.admin.parent.parent
        matches = [entry for entry in registry.workspaces if Path(entry.root_path) / '.git' == common]
        if len(matches) != 1 or matches[0].disabled or matches[0].availability != 'available':
            return None
        entry = matches[0]
        try:
            if not _plain(common.parent, stat.S_ISDIR) or not entry.root_identity_matches():
                return None
            if not all(_plain(folder, stat.S_ISDIR) for folder in (common, self.admin.parent, self.admin)):
                return None
            if (_plain(common / 'HEAD', stat.S_ISREG) and _plain(self.admin / 'HEAD', stat.S_ISREG)
                    and _pointer(self.admin / 'commondir') == common
                    and _pointer(self.admin / 'gitdir') == self.marker):
                return entry
        except (OSError, ValueError):
            return None
        return None


def linked_worktree(directory: Path, *, boundary: Path | None) -> LinkedWorktree | None:
    """Stop at a registered root or the nearest Git boundary, including broken ones."""
    try:
        depth = len(boundary.parts) if boundary else 0
        if len(directory.parts) <= depth or (os.name == 'nt' and directory.drive.startswith('\\\\')):
            return None
        if not _plain(directory, stat.S_ISDIR):
            return None
        folder = directory
        while len(folder.parts) > depth:
            marker = folder / '.git'
            try:
                if not _plain(marker, stat.S_ISREG):
                    return None
            except FileNotFoundError:
                if folder == folder.parent:
                    return None
                folder = folder.parent
                continue
            admin = _pointer(marker, prefix='gitdir: ')
            if admin.parent == admin.parent.parent / 'worktrees':
                return LinkedWorktree(marker, admin)
            return None
    except (OSError, ValueError):
        return None
    return None
