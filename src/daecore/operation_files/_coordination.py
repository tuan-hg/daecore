"""Physical work roots and the locks that serialize their publication and retirement."""
from __future__ import annotations

import contextlib
import hashlib
import os
import stat
import time
from collections.abc import Iterator
from pathlib import Path

from daecore import file_probe
from daecore._exclusive_lock import (
    LockHeldError,
    acquire_lease,
)
from daecore.private_files import control_directory, restrict_owned_directory

from ._files import (
    _directory_identity,
    _linked,
    _rmdir,
)
from ._records import (
    _ATOMIC,
    _GROUP,
    _MAX_PUBLICATION_ROOTS,
    _PUBLICATION_OWNER,
    publication_name,
    read_publications,
    require_publication_owner,
    write_publications,
)
from ._types import WorkError


class _WorkRoot:
    def __init__(self, home: Path, *, root: Path | None = None):
        self.home = Path(home).resolve()
        self.root = self.home / "work" if root is None else Path(root).absolute()
        self._root_identity: tuple[int, int] | None = None


    def _check_root(self) -> None:
        with control_directory(self.root, private=True):
            identity = _directory_identity(self.root)
        if self._root_identity is not None and identity != self._root_identity:
            raise WorkError("work root identity changed")
        self._root_identity = identity


    def _ensure_root(self) -> None:
        # Resolve the caller's physical boundary once, before creating children.
        # Within it, neither the work root nor any group may be a link/junction.
        with control_directory(self.root.parent, create=True):
            self.root.mkdir(mode=0o700, exist_ok=True)
            restrict_owned_directory(self.root)
            self._check_root()


    def _register_publication(self, coordinator: _WorkRoot, *, deadline: float | None = None) -> None:
        """Bind the root under its own lease, with only local registry writes."""
        if self.root.name != publication_name(self.home):
            raise WorkError('external work requires the publication directory boundary')
        name = str(self.root)
        with coordinator._guard(deadline=deadline, publication=True):
            roots = read_publications(coordinator.root, coordinator.home)
            if name not in roots:
                raise WorkError('publication registration disappeared while the root was leased')
            expected = roots[name]
        if not file_probe.path_exists(self.root, follow_symlinks=False):
            # Retirement may have removed the directory before its registry
            # update reached disk. Record that absence BEFORE recreating it.
            if expected is not None:
                with coordinator._guard(deadline=deadline, publication=True):
                    roots = read_publications(coordinator.root, coordinator.home)
                    if roots.get(name) != expected:
                        raise WorkError('publication registration changed')
                    roots[name] = None
                    write_publications(coordinator.root, coordinator.home, roots)
                expected = None
            self._root_identity = None
        self._ensure_root()
        identity = list(_directory_identity(self.root))
        if expected is None:
            if next(self.root.iterdir(), None) is not None:
                # A lost registry may be restored only from the independent
                # ownership record, never from a generated directory name.
                require_publication_owner(self.root, self.home)
        elif expected != identity:
            raise WorkError('registered publication directory was replaced')
        self._check_root()
        require_publication_owner(self.root, self.home, create=True)
        if expected != identity:
            with coordinator._guard(deadline=deadline, publication=True):
                roots = read_publications(coordinator.root, coordinator.home)
                if name not in roots or roots[name] != expected:
                    raise WorkError('publication registration changed')
                roots[name] = identity
                write_publications(coordinator.root, coordinator.home, roots)


    def _retire_publication_root(self, *, deadline: float | None = None) -> None:
        """Retire an empty external directory while its own lease is held."""
        if self.root == self.home / 'work':
            return
        with os.scandir(self.root) as children:
            for child in children:
                if child.name not in {'.cursor', _PUBLICATION_OWNER}:
                    return
        coordinator = _WorkRoot(self.home)
        with coordinator._guard(deadline=deadline, publication=True):
            expected = read_publications(coordinator.root, coordinator.home).get(str(self.root))
        if expected != list(_directory_identity(self.root)):
            raise WorkError('publication directory changed before retirement')
        self._cursor()  # Validate the optional fairness record before unlinking.
        (self.root / '.cursor').unlink(missing_ok=True)
        if file_probe.path_exists(self.root / _PUBLICATION_OWNER):
            require_publication_owner(self.root, self.home)
            (self.root / _PUBLICATION_OWNER).unlink()
        _rmdir(self.root, self.root.lstat())
        # A crash before this write leaves a missing directory for the next
        # pass. Only the root-specific lease spans the foreign filesystem I/O.
        self._root_identity = None
        with coordinator._guard(deadline=deadline, publication=True):
            roots = read_publications(coordinator.root, coordinator.home)
            if roots.get(str(self.root)) != expected:
                raise WorkError('publication directory changed during retirement')
            roots.pop(str(self.root))
            write_publications(coordinator.root, coordinator.home, roots)


    @contextlib.contextmanager
    def _external_guard(self, *, deadline: float | None = None, create: bool = False):
        """Serialize one foreign root without lending it a home-wide lock.

        This is an ordinary leased work file: acquisition and final unlink
        share home publication coordination, and process death leaves it for
        the existing single-file collector. No operation slot is allocated.
        """
        coordinator = _WorkRoot(self.home)
        if create:
            if self.root.name != publication_name(self.home):
                raise WorkError('external work requires the publication directory boundary')
            coordinator._ensure_root()
        identity = hashlib.sha256(os.path.normcase(str(self.root)).encode('utf-8')).hexdigest()[:32]
        path = coordinator.root / f'publication-lock-{identity}.tmp'
        end = min(time.monotonic() + 10.0, deadline) if deadline is not None else time.monotonic() + 10.0
        delay = 0.01
        with contextlib.ExitStack() as dependencies:
            while True:
                try:
                    with coordinator._guard(deadline=end, publication=True):
                        handle = dependencies.enter_context(coordinator._lock(path.name))
                        info = os.fstat(handle.fileno())
                        if create:
                            roots = read_publications(coordinator.root, coordinator.home)
                            if str(self.root) not in roots:
                                if len(roots) >= _MAX_PUBLICATION_ROOTS:
                                    raise WorkError('too many unfinished publication directories')
                                roots[str(self.root)] = None
                                write_publications(coordinator.root, coordinator.home, roots)
                    break
                except LockHeldError:
                    remaining = end - time.monotonic()
                    if remaining <= 0:
                        raise
                    time.sleep(min(delay, remaining))
                    delay = min(delay * 2, 0.1)
            try:
                yield
            finally:
                try:
                    with coordinator._guard(deadline=time.monotonic(), publication=True):
                        current = path.lstat()
                        dependencies.close()
                        if (current.st_dev, current.st_ino) == (info.st_dev, info.st_ino):
                            path.unlink()
                except (OSError, WorkError, LockHeldError):
                    pass  # The single-file collector retries abandoned control files.


    @contextlib.contextmanager
    def _guard(self, *, deadline: float | None = None, create: bool = False,
               publication: bool = False) -> Iterator[None]:
        if self.root != self.home / 'work':
            with self._external_guard(deadline=deadline, create=create):
                if create:
                    self._register_publication(_WorkRoot(self.home), deadline=deadline)
                self._check_root()
                yield
            return
        self._check_root()
        end = time.monotonic() + 10.0
        if deadline is not None:
            end = min(end, deadline)
        delay = 0.01
        while True:
            try:
                lease = self._lock('.publication.lock' if publication else '.allocation.lock')
                lease.__enter__()
                break
            except LockHeldError:
                remaining = end - time.monotonic()
                if remaining <= 0:
                    raise
                time.sleep(min(delay, remaining))
                delay = min(delay * 2, 0.1)
        try:
            self._check_root()
            yield
        finally:
            lease.__exit__(None, None, None)


    @contextlib.contextmanager
    def _publication_guard(self, *, deadline: float | None = None, create: bool = False):
        # Lock order is operation allocation -> publication. Atomic writes only
        # take publication, never the operation lock or its inventory/deletion.
        if self.root != self.home / 'work':
            with self._guard(deadline=deadline, create=create):
                yield
            return
        coordinator = self
        if create:
            coordinator._ensure_root()
        with coordinator._guard(deadline=deadline, publication=True):
            self._check_root()
            yield


    def _lease(self, name: str, *, exclusive: bool = True):
        # Every caller holds the allocation guard and proves the group exists
        # BEFORE opening this file. In particular an old reader cannot recreate
        # a retired group or wait on a removed lock's old inode.
        _directory_identity(self.root / name)
        return self._lock(f"{name}/.lease.lock", shared=not exclusive)


    @contextlib.contextmanager
    def _lock(self, name: str, *, shared: bool = False):
        path = self.root / name
        try:
            info = path.lstat()
        except FileNotFoundError:
            pass
        else:
            if _linked(info) or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise WorkError("work lock was replaced or linked")
        with acquire_lease(path, exclusive=not shared) as handle:
            # The lease retains the physical parent chain while these checks
            # bind the opened group to this area's private root.
            self._check_root()
            if path.parent != self.root:
                with control_directory(path.parent, private=True):
                    pass
            yield handle


    def _cursor(self, value: str | None = None) -> str:
        """A bounded fairness hint; loss or partial writing cannot release work."""
        path = self.root / ".cursor"
        try:
            info = path.lstat()
        except FileNotFoundError:
            if value is None:
                return ""
        else:
            if (
                _linked(info)
                or not stat.S_ISREG(info.st_mode)
                or info.st_nlink != 1
                or info.st_size > 128
            ):
                raise WorkError("collection cursor was replaced or linked")
        if value is None:
            try:
                name = path.read_text(encoding="ascii").strip()
            except (OSError, UnicodeError):
                return ""
            return name if _GROUP.fullmatch(name) or _ATOMIC.fullmatch(name) else ""
        path.write_text(value, encoding="ascii")
        return value
