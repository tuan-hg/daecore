"""Describe and digest a directory tree exactly, without following links.

Rollback snapshots and relocation bind their copies to these entries. A digest
is a durable journal value, so its recipe never changes: relative path, entry
kind, empty directories, symlink targets, file size and file content.
"""

from __future__ import annotations

import hashlib
import os
import stat
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from daecore import file_probe
from daecore.file_hash import sha256_file
from daecore.tree_copy import copy_private_tree

#: ``st_file_attributes`` bit of a Windows reparse point, such as a directory junction.
_REPARSE_POINT = 0x400


@dataclass(frozen=True)
class TreeSnapshotEntry:
    relative_path: str
    kind: str
    size: int | None = None
    content_sha256: str | None = None
    symlink_target: str | None = None


@dataclass(frozen=True)
class CopiedTree:
    """A tree copy's two roots and the physical files observed in each once it was made."""

    source: Path
    destination: Path
    source_stamps: MappingProxyType
    destination_stamps: MappingProxyType

    def copied_identity(self, relative_path: str, expected: tuple[int, ...] | None = None) -> tuple[int, int, int, int]:
        before = self.source_stamps.get(relative_path)
        after = self.destination_stamps.get(relative_path)
        if before is None or after is None or (expected is not None and before != expected):
            raise RuntimeError(f'copied ownership does not match the verified source: {relative_path}')
        for root, observed in ((self.source, before), (self.destination, after)):
            info = (root / relative_path).lstat()
            current = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
            if current != observed or not stat.S_ISREG(info.st_mode):
                raise RuntimeError(f'copied file changed after verification: {relative_path}')
        return after


def _is_physical_directory(root: Path) -> bool:
    return not (file_probe.path_is_symlink(root) or file_probe.path_is_junction(root)) and file_probe.path_is_dir(root)


def _copy_stamps(root: Path, excluded: frozenset[str]) -> dict[str, tuple[int, int, int, int]]:
    if not _is_physical_directory(root):
        raise RuntimeError('copied tree root is not a physical directory')
    result = {}

    def walk(directory: Path) -> None:
        with os.scandir(directory) as children:
            for child in children:
                path = Path(child.path)
                relative = path.relative_to(root).as_posix()
                if relative in excluded:
                    continue
                info = path.lstat()
                if stat.S_ISDIR(info.st_mode):
                    if getattr(info, 'st_file_attributes', 0) & _REPARSE_POINT:
                        raise RuntimeError(f'copied tree contains a directory junction: {relative}')
                    walk(path)
                elif stat.S_ISREG(info.st_mode) or stat.S_ISLNK(info.st_mode):
                    result[relative] = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
                else:
                    raise RuntimeError(f'copied tree contains an unsupported path: {relative}')

    walk(root)
    return result


def copy_tree_recorded(source: Path, destination: Path, *, excluded: frozenset[str] = frozenset(),
                       copied_bytes: Callable[[int, int], None] | None = None,
                       preserve_mtime: Callable[[str], bool] | None = None,
                       ) -> tuple[CopiedTree, tuple[TreeSnapshotEntry, ...]]:
    """Copy a tree into an existing private root in one pass, and describe what was copied.

    Each file is hashed as it is read, so the source is read once and never again. The entries
    come back in snapshot order. They say what was read, not what reached the disk: the caller
    proves the destination by reading it back once and comparing (:func:`tree_snapshot_entries`).
    ``copied_bytes`` is told, after each file or link, the bytes copied so far and the total.
    """
    source, destination = Path(source), Path(destination)
    before = _copy_stamps(source, excluded)
    total, done = sum(stamp[2] for stamp in before.values()), 0
    recorded: list[TreeSnapshotEntry] = []

    def record(*fields) -> None:
        nonlocal done
        entry = TreeSnapshotEntry(*fields)
        recorded.append(entry)
        if copied_bytes is not None and entry.relative_path in before:
            done += before[entry.relative_path][2]
            copied_bytes(done, total)

    copy_private_tree(source, destination, excluded=excluded, record=record, preserve_mtime=preserve_mtime)
    if before != _copy_stamps(source, excluded):
        raise RuntimeError('the copy source changed while it was copied')
    copied = CopiedTree(source, destination, MappingProxyType(before),
                        MappingProxyType(_copy_stamps(destination, excluded)))
    return copied, tuple(sorted(recorded, key=lambda entry: tuple(entry.relative_path.split('/'))))


def _checked_exclusions(values, *, label: str, error: type[Exception]) -> set[str]:
    excluded: set[str] = set()
    for value in values:
        normalized = Path(value).as_posix()
        if (
            not normalized
            or normalized.startswith("/")
            or normalized in {".", ".."}
            or any(part in {"", ".", ".."} for part in normalized.split("/"))
        ):
            raise error(f"{label} exclusion is invalid")
        excluded.add(normalized)
    return excluded


def _describe_entry(child: os.DirEntry, relative: str, *, label: str, error: type[Exception]) -> TreeSnapshotEntry:
    """Describe one directory entry; the walk decides whether to enter it."""
    path = Path(child.path)
    try:
        is_link = child.is_symlink()
        is_directory = child.is_dir(follow_symlinks=False)
        is_file = child.is_file(follow_symlinks=False)
    except OSError as exc:
        raise error(f"{label} contains an unreadable path") from exc
    if is_link:
        try:
            return TreeSnapshotEntry(relative, "symlink", symlink_target=os.readlink(path))
        except OSError as exc:
            raise error(f"{label} contains an unreadable symlink") from exc
    if is_directory:
        if getattr(child.stat(follow_symlinks=False), 'st_file_attributes', 0) & _REPARSE_POINT:
            raise error(f'{label} contains a directory junction: {relative}')
        return TreeSnapshotEntry(relative, "directory")
    if not is_file:
        raise error(f"{label} contains an unsupported path")
    try:
        size = child.stat(follow_symlinks=False).st_size
        return TreeSnapshotEntry(relative, "file", size=size, content_sha256=sha256_file(path))
    except OSError as exc:
        raise error(f"{label} contains an unreadable file") from exc


def tree_snapshot_entries(
    snapshot_root: Path,
    *,
    label: str,
    error: type[Exception] = RuntimeError,
    excluded_relative_paths: set[str] | frozenset[str] = frozenset(),
    allow_empty: bool = False,
) -> tuple[TreeSnapshotEntry, ...]:
    """Describe a complete tree without following symlinks."""
    root = Path(snapshot_root)
    if not _is_physical_directory(root):
        raise error(f"{label} root is not a real directory")
    excluded = _checked_exclusions(excluded_relative_paths, label=label, error=error)
    entries: list[TreeSnapshotEntry] = []

    def walk(directory: Path, relative_parent: Path) -> None:
        try:
            children = sorted(os.scandir(directory), key=lambda item: item.name)
        except OSError as exc:
            raise error(f"{label} could not be read: {exc}") from exc
        for child in children:
            relative_path = relative_parent / child.name
            relative = relative_path.as_posix()
            if relative in excluded:
                continue
            entry = _describe_entry(child, relative, label=label, error=error)
            entries.append(entry)
            if entry.kind == "directory":
                walk(Path(child.path), relative_path)

    walk(root, Path())
    if not entries and not allow_empty:
        raise error(f"{label} is empty")
    return tuple(entries)


def _digest_entry(digest, entry: TreeSnapshotEntry, *, label: str, error: type[Exception]) -> None:
    relative = entry.relative_path.encode("utf-8")
    digest.update(len(relative).to_bytes(8, "big"))
    digest.update(relative)
    if entry.kind == "symlink":
        target = os.fsencode(entry.symlink_target or "")
        digest.update(b"L")
        digest.update(len(target).to_bytes(8, "big"))
        digest.update(target)
    elif entry.kind == "directory":
        digest.update(b"D")
    elif entry.kind != "file":
        raise error(f"{label} contains an unsupported path")
    elif entry.size is None or entry.content_sha256 is None:
        raise error(f"{label} contains an invalid file record")
    else:
        digest.update(b"F")
        digest.update(entry.size.to_bytes(8, "big"))
        digest.update(bytes.fromhex(entry.content_sha256))


def tree_snapshot_sha256(
    snapshot_root: Path,
    *,
    label: str,
    error: type[Exception] = RuntimeError,
    excluded_relative_paths: set[str] | frozenset[str] = frozenset(),
    allow_empty: bool = False,
) -> str:
    """Digest a complete directory tree without following symlinks.

    Relative path, entry kind, empty directories, symlink targets, file size,
    and file content are bound. Timestamps and other host-specific metadata are
    deliberately excluded. Exclusions are exact POSIX-style relative paths;
    excluding a directory excludes its complete subtree.
    """
    return tree_entries_sha256(tree_snapshot_entries(
        snapshot_root,
        label=label,
        error=error,
        excluded_relative_paths=excluded_relative_paths,
        allow_empty=allow_empty,
    ), label=label, error=error)


def tree_entries_sha256(
    entries,
    *,
    label: str,
    error: type[Exception] = RuntimeError,
    excluded_relative_paths: set[str] | frozenset[str] = frozenset(),
) -> str:
    """Digest entries in snapshot order exactly as :func:`tree_snapshot_sha256` digests their tree.

    Entries already in hand, from a recorded copy or one read of a tree, need no second read.
    An excluded path leaves out its whole subtree, as it does when a tree is walked.
    """
    excluded = _checked_exclusions(excluded_relative_paths, label=label, error=error)
    digest = hashlib.sha256()
    for entry in entries:
        parts = entry.relative_path.split('/')
        if any('/'.join(parts[:depth]) in excluded for depth in range(1, len(parts) + 1)):
            continue
        _digest_entry(digest, entry, label=label, error=error)
    return digest.hexdigest()


__all__ = [
    "CopiedTree",
    "TreeSnapshotEntry",
    "copy_tree_recorded",
    "tree_entries_sha256",
    "tree_snapshot_entries",
    "tree_snapshot_sha256",
]
