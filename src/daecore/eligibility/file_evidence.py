"""What a file's metadata shows now, read without opening the file."""
from __future__ import annotations

import os
import stat
from dataclasses import dataclass
from pathlib import Path

from daecore.filesystem_walk import logical_path, resolved_logical_path, usable_path


def file_stat(path: Path, *, follow_symlinks: bool = True) -> os.stat_result | OSError:
    try:
        return usable_path(path).stat(follow_symlinks=follow_symlinks)
    except OSError as exc:
        return exc


@dataclass(frozen=True)
class ListedFile:
    """The current target and metadata of a spelling the walk listed. No document is opened."""

    target: Path
    info: os.stat_result | OSError

    @classmethod
    def observe(cls, path: Path, root: Path) -> ListedFile:
        # Resolve *after* examining the listed entry. A directory replaced by an outgoing link
        # between enumeration and stat cannot lend the new file an old, contained key.
        info = file_stat(path, follow_symlinks=False)
        target = resolved_logical_path(path)
        if not isinstance(info, OSError) and target != logical_path(path) and target.is_relative_to(root):
            # A link entry's size/identity, or the stamp of its previous target, cannot describe this file.
            info = file_stat(target, follow_symlinks=False)
        return cls(target, info)


def file_exclusion(info: os.stat_result) -> str | None:
    """A metadata refusal shared by both lanes, including a file's turn after it was selected."""
    if not stat.S_ISREG(info.st_mode):
        return 'not a regular file'
    return 'empty file' if info.st_size == 0 else None


__all__ = [
    'ListedFile',
    'file_exclusion',
    'file_stat',
]
