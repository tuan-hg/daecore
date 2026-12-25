"""Prove that a name still leads to the same real file or folder, never to a link."""
from __future__ import annotations

import os
import stat
from pathlib import Path

from .results import WorkError


def linked(info: os.stat_result) -> bool:
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, 'st_file_attributes', 0) & 0x400)


def directory_identity(path: Path) -> tuple[int, int]:
    info = path.lstat()
    if linked(info) or not stat.S_ISDIR(info.st_mode):
        raise WorkError(f'work directory was replaced or linked: {path}')
    return info.st_dev, info.st_ino


def regular_file(path: Path, what: str) -> os.stat_result:
    """``path`` as a real file. It may have a second name: a publication that stopped can leave one."""
    info = path.lstat()
    if linked(info) or not stat.S_ISREG(info.st_mode):
        raise WorkError(f'{what} was replaced or linked')
    return info


def single_file(path: Path, what: str, *, max_bytes: int | None = None) -> os.stat_result:
    """``path`` as a real file with one name and, with ``max_bytes``, of a size its writer can have produced."""
    info = regular_file(path, what)
    if info.st_nlink != 1:
        raise WorkError(f'{what} was replaced or linked')
    if max_bytes is not None and info.st_size > max_bytes:
        raise WorkError(f'{what} was replaced or is oversized')
    return info


def file_identity(path: Path, what: str) -> tuple[int, int]:
    info = single_file(path, what)
    return info.st_dev, info.st_ino
