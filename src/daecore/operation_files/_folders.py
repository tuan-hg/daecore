"""The real folder behind a work area, and the locks that let one process at a time change what is in it.

Lock order: the allocation lock guards groups, the publication lock guards staged files. A holder of the allocation
lock may take the publication lock, never the other way round.
"""
from __future__ import annotations

import contextlib
import os
import re
import time
from collections.abc import Iterator
from pathlib import Path
from typing import IO

from daecore import file_probe
from daecore._exclusive_lock import LockHeldError, acquire_lease
from daecore.lock_wait import entered_when_free, when_free
from daecore.private_files import control_directory, restrict_owned_directory

from ._identity import directory_identity, single_file
from ._layout import (
    ALLOCATION_LOCK,
    CURSOR,
    LEASE_LOCK,
    OWNER,
    PUBLICATION_LOCK,
    REGISTRY,
    WORK_FOLDER,
    external_folder_name,
    external_lock_name,
    interrupted_write,
)
from ._records import read_cursor
from ._registry import MAX_EXTERNAL_FOLDERS, read_registry, require_owner, write_registry
from ._removal import remove_directory, unlink
from .results import WorkError

LONGEST_WAIT_S = 10.0
_LISTING_S = 2.0
_UNREGISTERED = object()


class WorkFolder:
    """The folder ``work`` of a home."""

    # The record whose interrupted write can leave a temporary here.
    bookkeeping = REGISTRY

    def __init__(self, home: Path, path: Path | None = None) -> None:
        self.home = home
        self.path = home / WORK_FOLDER if path is None else path
        self._identity: tuple[int, int] | None = None

    def check(self) -> None:
        """Refuse a folder that others can change, or that is not the one this object saw first."""
        with control_directory(self.path, private=True):
            identity = directory_identity(self.path)
        if self._identity not in {None, identity}:
            raise WorkError('work root identity changed')
        self._identity = identity

    def create(self) -> None:
        # The parent is held while its child is made. Within it, neither this folder nor any group may be a link.
        with control_directory(self.path.parent, create=True):
            self.path.mkdir(mode=0o700, exist_ok=True)
            restrict_owned_directory(self.path)
            self.check()

    def allocating(self, *, deadline: float | None = None, create: bool = False):
        """Keep every other process from allocating, opening or removing a group here."""
        return self._guard(ALLOCATION_LOCK, deadline=deadline, create=create)

    def publishing(self, *, deadline: float | None = None, create: bool = False):
        """Keep every other process from staging, publishing or collecting a file here."""
        return self._guard(PUBLICATION_LOCK, deadline=deadline, create=create)

    @contextlib.contextmanager
    def _guard(self, name: str, *, deadline: float | None, create: bool) -> Iterator[None]:
        if create:
            self.create()
        else:
            self.check()
        with entered_when_free(lambda: self.lock(name), seconds=_seconds_until(deadline)):
            yield

    @contextlib.contextmanager
    def lock(self, name: str, *, shared: bool = False) -> Iterator[IO]:
        """Hold a lock file of this folder, or fail at once when another process does."""
        path = self.path / name
        with contextlib.suppress(FileNotFoundError):
            single_file(path, 'work lock')
        with acquire_lease(path, exclusive=not shared) as handle:
            # The lease holds the physical parent chain, so these checks bind the opened file to this private folder.
            self.check()
            if path.parent != self.path:
                with control_directory(path.parent, private=True):
                    pass
            yield handle

    def lease(self, group: str, *, exclusive: bool = True):
        """The lifetime lease of a group. Every caller holds the allocation lock and proves that the group exists
        BEFORE it opens this file, so an old reader can neither recreate a removed group nor wait on its old lock."""
        directory_identity(self.path / group)
        return self.lock(f'{group}/{LEASE_LOCK}', shared=not exclusive)

    def names(self, *patterns: re.Pattern, deadline: float | None = None) -> Iterator[str]:
        """Every name here that fits one of ``patterns``; TimeoutError when listing them takes too long."""
        end = time.monotonic() + _LISTING_S if deadline is None else deadline
        with os.scandir(self.path) as children:
            for child in children:
                if time.monotonic() >= end:
                    raise TimeoutError('work inventory exceeded its time budget; cleanup remains pending')
                if any(pattern.fullmatch(child.name) for pattern in patterns):
                    yield child.name

    def retire(self, *, deadline: float) -> None:
        """Give up an empty folder. A home keeps its own."""


class ExternalFolder(WorkFolder):
    """A registered work folder outside the home: on another volume, or beside an export.

    One lock of its own covers groups and staged files. The home is locked only for each step in its registry, so slow
    foreign storage never holds up work in the home.
    """

    bookkeeping = OWNER

    def __init__(self, home: Path, path: Path, *, identity: tuple[int, int] | None = None) -> None:
        super().__init__(home, path)
        self._identity = identity
        self._home_folder = WorkFolder(home)

    @contextlib.contextmanager
    def _guard(self, _name: str, *, deadline: float | None, create: bool) -> Iterator[None]:
        with self.held(deadline=deadline, create=create):
            if create:
                self._register(deadline)
            self.check()
            yield

    @contextlib.contextmanager
    def held(self, *, deadline: float | None = None, create: bool = False) -> Iterator[None]:
        """Hold this folder's lock without touching the folder.

        The lock is an ordinary staged file of the home: it is taken and removed under the home's publication lock, and
        the collector finds the one that a dead process leaves.
        """
        if create:
            if self.path.name != external_folder_name(self.home):
                raise WorkError('external work requires the publication directory boundary')
            self._home_folder.create()
        name = external_lock_name(self.path)
        with contextlib.ExitStack() as lease:
            identity = self._take(name, lease, time.monotonic() + _seconds_until(deadline), create=create)
            try:
                yield
            finally:
                # The collector removes the file when this cannot.
                with contextlib.suppress(OSError, WorkError, LockHeldError):
                    with self._home_folder.publishing(deadline=time.monotonic()):
                        current = (self._home_folder.path / name).lstat()
                        lease.close()
                        if (current.st_dev, current.st_ino) == identity:
                            (self._home_folder.path / name).unlink()

    def _take(self, name: str, lease: contextlib.ExitStack, end: float, *, create: bool) -> tuple[int, int]:
        def take():
            with self._home_folder.publishing(deadline=end):
                info = os.fstat(lease.enter_context(self._home_folder.lock(name)).fileno())
                if create:
                    self._reserve()
                return info.st_dev, info.st_ino

        return when_free(take, seconds=end - time.monotonic())

    def _reserve(self) -> None:
        folders = read_registry(self._home_folder.path, self.home)
        if str(self.path) in folders:
            return
        if len(folders) >= MAX_EXTERNAL_FOLDERS:
            raise WorkError('too many unfinished publication directories')
        write_registry(self._home_folder.path, self.home, {**folders, str(self.path): None})

    def registered(self, *, deadline: float | None = None):
        """This folder's entry in the registry: its identity, None before it exists, or no entry at all."""
        with self._home_folder.publishing(deadline=deadline):
            return read_registry(self._home_folder.path, self.home).get(str(self.path), _UNREGISTERED)

    def _record(self, expected, identity, *, deadline: float | None) -> None:
        """Change this folder's entry, which must still be ``expected``."""
        with self._home_folder.publishing(deadline=deadline):
            folders = read_registry(self._home_folder.path, self.home)
            if folders.pop(str(self.path), _UNREGISTERED) != expected:
                raise WorkError('publication registration changed')
            if identity is not _UNREGISTERED:
                folders[str(self.path)] = identity
            write_registry(self._home_folder.path, self.home, folders)

    def _register(self, deadline: float | None) -> None:
        """Bind the folder to its entry and to its own record of its owner, and create it when it is gone."""
        expected = self.registered(deadline=deadline)
        if expected is _UNREGISTERED:
            raise WorkError('publication registration disappeared while the root was leased')
        if not file_probe.path_exists(self.path, follow_symlinks=False):
            # Removal can have stopped before its entry was cleared. Record the absence BEFORE the folder is recreated.
            if expected is not None:
                self._record(expected, None, deadline=deadline)
                expected = None
            self._identity = None
        self.create()
        identity = list(directory_identity(self.path))
        if expected is None:
            # Work comes after the owner's record, so a folder with only an interrupted write of it is as good as empty.
            if any(not interrupted_write(child.name, OWNER) for child in self.path.iterdir()):
                # A lost entry is restored only from the owner's record, never from a generated folder name.
                require_owner(self.path, self.home)
        elif expected != identity:
            raise WorkError('registered publication directory was replaced')
        require_owner(self.path, self.home, create=True)
        if expected != identity:
            self._record(expected, identity, deadline=deadline)

    def retire(self, *, deadline: float) -> None:
        """Remove the folder once nothing but its own records is left. The caller holds its lock."""
        with os.scandir(self.path) as children:
            if any(child.name not in {CURSOR, OWNER} for child in children):
                return
        expected = self.registered(deadline=deadline)
        if expected != list(directory_identity(self.path)):
            raise WorkError('publication directory changed before retirement')
        read_cursor(self.path)  # Refuses one that was replaced or linked.
        with contextlib.suppress(FileNotFoundError):
            unlink(self.path / CURSOR, deadline=deadline)
        if file_probe.path_exists(self.path / OWNER):
            require_owner(self.path, self.home)
            unlink(self.path / OWNER, deadline=deadline)
        remove_directory(self.path, self.path.lstat(), deadline=deadline)
        # A crash before this write leaves an entry without a folder, which the next pass clears.
        self._identity = None
        self._record(expected, _UNREGISTERED, deadline=deadline)

    def settle(self, registered, *, deadline: float | None = None) -> bool:
        """Finish a registration or a removal that stopped halfway. True when nothing of the folder is left.

        The caller holds this folder's lock and read ``registered``, its entry, under it.
        """
        exists = file_probe.path_exists(self.path)
        if exists and registered is None:
            directory_identity(self.path)
            if next(self.path.iterdir(), None) is not None:
                self._register(deadline)
            else:
                self.path.rmdir()  # Nothing in it proves its owner, so only an empty folder goes.
                exists = False
        if exists:
            return False
        self._record(registered, _UNREGISTERED, deadline=deadline)
        return True


def _seconds_until(deadline: float | None) -> float:
    if deadline is None:
        return LONGEST_WAIT_S
    return min(LONGEST_WAIT_S, max(0.0, deadline - time.monotonic()))
