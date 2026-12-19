"""What a file's metadata shows now, read without opening the file."""
from __future__ import annotations

import os
import stat
from pathlib import Path

from daecore.filesystem_walk import logical_path, resolved_logical_path, usable_path
from daecore.source_capture import content_locality, file_identity


def file_stat(path: Path, *, follow_symlinks: bool = True) -> os.stat_result | OSError:
    try:
        return usable_path(path).stat(follow_symlinks=follow_symlinks)
    except OSError as exc:
        return exc


def file_exclusion(info: os.stat_result) -> str | None:
    """A metadata refusal shared by both lanes, including a file's turn after it was selected."""
    if not stat.S_ISREG(info.st_mode):
        return 'not a regular file'
    return 'empty file' if info.st_size == 0 else None


class ListedFile:
    """A spelling a walk listed: the file it leads to now, and that file's metadata.

    ``key`` is the file's path below the workspace root, or ``None`` when it leads outside. ``path`` and ``target``
    are ``None`` for an ordinary file that its folder's listing already described: it is where it was listed.
    """

    __slots__ = ('info', 'key', 'path', 'target')

    def __init__(self, key: str | None, info: os.stat_result | OSError, path: Path | None = None,
                 target: Path | None = None):
        self.key, self.info, self.path, self.target = key, info, path, target

    @classmethod
    def observe(cls, path: Path, root: Path) -> ListedFile:
        # Resolve *after* examining the listed entry. A directory replaced by an outgoing link
        # between enumeration and stat cannot lend the new file an old, contained key.
        info = file_stat(path, follow_symlinks=False)
        target = resolved_logical_path(path)
        if not target.is_relative_to(root):
            return cls(None, info, path, target)
        if not isinstance(info, OSError) and target != logical_path(path):
            # A link entry's size/identity, or the stamp of its previous target, cannot describe this file.
            info = file_stat(target, follow_symlinks=False)
        return cls(target.relative_to(root).as_posix(), info, path, target)

    def stamp(self) -> tuple:
        """Its size, modification time, identity and locality, or four blanks for what is not a readable file."""
        info = self.info
        if isinstance(info, OSError) or not stat.S_ISREG(info.st_mode):
            return (None,) * 4
        return file_stamp(info)


def file_stamp(info: os.stat_result) -> tuple[int, int, str | None, str]:
    """What tells one version of a file from another, and whether its content is stored on this machine."""
    return info.st_size, info.st_mtime_ns, file_identity(info), content_locality(info)


__all__ = [
    'ListedFile',
    'file_exclusion',
    'file_stamp',
    'file_stat',
]
