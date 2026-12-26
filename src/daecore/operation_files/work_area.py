"""Lease temporary folders to operations, and keep each one for as long as something depends on it."""
from __future__ import annotations

import contextlib
import time
import uuid
from collections.abc import Callable, Iterator
from itertools import islice
from pathlib import Path

from daecore import file_probe
from daecore._exclusive_lock import LockHeldError, exclusive_lock_held
from daecore.lock_wait import when_free

from ._folders import LONGEST_WAIT_S, ExternalFolder, WorkFolder
from ._identity import directory_identity
from ._layout import GROUP, LEASE_LOCK, OWNER_LOCK, PAYLOAD, external_folder_name
from ._records import new_record, read_record, write_record
from ._registry import read_registry
from ._removal import Budget, outcome_of
from .results import Retention, WorkError, WorkResult
from .work_group import WorkGroup, clear_leftover, collect_group, retire

MAX_GROUPS = 4096
# Every kind of work this release creates. Work of any other kind was left by a
# one-time tool or another release, so nothing here will resume or release it.
# tests/architecture/test_work_kinds.py keeps this list equal to what the source creates.
WORK_KINDS = frozenset({
    'checkpoint', 'checkpoint-prune', 'checkpoint-read', 'checkpoint-source', 'checkpoint-verify',
    'decoder-tree', 'export', 'encrypted-snapshot', 'index-rollback',
    'import', 'install-refresh', 'maintenance-release', 'package-files', 'parser-input', 'profile-packages', 'relocation',
    'relocation-metadata', 'relocation-prune', 'restore-rollback', 'restore-stage', 'runtime-pointer',
    'runtime-prune', 'runtime-update-rollback', 'transfer-candidate',
    'transfer-rollback', 'update-preimage',
    'update-result',
})


class WorkArea:
    """The temporary files of one home, in its own work folder or in one registered folder outside it."""

    def __init__(self, home: Path) -> None:
        self.folder = WorkFolder(Path(home).resolve())

    @classmethod
    def outside(cls, home: Path, path: Path, *, identity: tuple[int, int] | None = None) -> WorkArea:
        """The area in one folder outside the home, which must still have ``identity`` when its registry gave one."""
        area = cls(home)
        area.folder = ExternalFolder(area.home, path, identity=identity)
        return area

    @property
    def home(self) -> Path:
        return self.folder.home

    @property
    def root(self) -> Path:
        return self.folder.path

    @classmethod
    def for_publication(cls, home: Path, destination: Path, *, in_destination: bool = False) -> WorkArea:
        """The area on the volume of ``destination``, so that a finished file can be renamed into place.

        ``in_destination`` stages in the destination's own folder even on the home's volume, as exports do.
        """
        home = Path(home).absolute()
        destination = Path(destination).parent.resolve() / Path(destination).name
        # An absent home can be normal for an empty explicit checkpoint. Its
        # nearest existing parent still identifies the target volume.
        ancestor = home
        while not file_probe.path_exists(ancestor):
            if ancestor.parent == ancestor:
                raise WorkError(f'home volume is unavailable: {home.anchor}')
            ancestor = ancestor.parent
        home = home.resolve()
        if not in_destination and ancestor.stat().st_dev == destination.parent.stat().st_dev:
            return cls(home)
        return cls.outside(home, destination.parent / external_folder_name(home))

    def external_areas(self) -> tuple[WorkArea, ...]:
        """The areas in registered folders outside the home."""
        inside = WorkFolder(self.home)
        try:
            inside.check()
        except FileNotFoundError:
            return ()
        return tuple(
            self.outside(self.home, Path(name), identity=tuple(identity))
            for name, identity in read_registry(inside.path, self.home).items() if identity is not None
        )

    @contextlib.contextmanager
    def allocate(
        self, kind: str, *, reason: str, state: Retention = 'ready', reference: str | None = None,
        work_id: str | None = None, cleanup_on_exit: bool = True, exclusive: bool = False,
        timeout: float = LONGEST_WAIT_S,
    ) -> Iterator[WorkGroup]:
        """Lease a new group. What it holds goes at the end unless its state says otherwise.

        ``cleanup_on_exit=False`` leaves that removal to :meth:`collect_released`, so that a caller can acknowledge
        its work first. ``work_id`` names a group that a later process must find again.
        """
        path = self.root / f'{kind}-{uuid.uuid4().hex if work_id is None else work_id.replace("-", "")}'
        record = new_record(path, self.home, state=state, reason=reason, reference=reference)
        with contextlib.ExitStack() as leases:
            with self.folder.allocating(create=True, deadline=_in(timeout)):
                if sum(1 for _name in islice(self.folder.names(GROUP), MAX_GROUPS)) >= MAX_GROUPS:
                    raise WorkError('work area is full; retained work needs its owner')
                group = self._create(path, record, leases, exclusive=exclusive)
            try:
                yield group
            finally:
                if cleanup_on_exit:
                    self._finish(group, leases)
                else:
                    group.close()

    def _create(self, path: Path, record: dict, leases: contextlib.ExitStack, *, exclusive: bool) -> WorkGroup:
        """Make a group's folder, locks and record in the place of one that nothing needs. A failure leaves no folder."""
        with contextlib.suppress(LockHeldError):  # A group in use stays, and refuses the new folder.
            clear_leftover(self, path)
        path.mkdir(mode=0o700)
        try:
            leases.enter_context(self.folder.lock(f'{path.name}/{OWNER_LOCK}'))
            leases.enter_context(self.folder.lease(path.name, exclusive=exclusive))
            write_record(path, record)
        except BaseException:
            leases.close()
            with contextlib.suppress(OSError, WorkError, LockHeldError):
                clear_leftover(self, path)
                self.folder.retire(deadline=Budget.for_group().deadline)
            raise
        return WorkGroup(self, path, record)

    def holds(self, path: Path) -> bool:
        """Whether something still needs this group. :meth:`allocate` takes the place of any other."""
        try:
            return self.retention(path) != 'ready'
        except FileNotFoundError:
            return False

    @contextlib.contextmanager
    def open(self, path: Path, *, timeout: float = LONGEST_WAIT_S) -> Iterator[WorkGroup]:
        """Join an existing group's lifetime before opening any payload file, once its present owner is done."""
        path, deadline = self._group_path(path), _in(timeout)
        with contextlib.ExitStack() as leases:
            # Every try lets the allocation lock go again, because the present owner needs it to finish.
            group = when_free(lambda: self._join(path, leases, deadline), seconds=timeout)
            try:
                yield group
            finally:
                self._finish(group, leases)

    def _join(self, path: Path, leases: contextlib.ExitStack, deadline: float) -> WorkGroup:
        with self.folder.allocating(deadline=deadline), contextlib.ExitStack() as joined:
            directory_identity(path)
            joined.enter_context(self.folder.lock(f'{path.name}/{OWNER_LOCK}'))
            joined.enter_context(self.folder.lease(path.name, exclusive=False))
            record = read_record(path, self.home)
            if record['state'] == 'ready':
                raise WorkError('released work cannot acquire a new dependency')
            group = WorkGroup(self, path, record)
            leases.enter_context(joined.pop_all())
            return group

    def _finish(self, group: WorkGroup, leases: contextlib.ExitStack) -> None:
        """End a lease and remove the group if its record releases it and nobody else reads it."""
        budget = Budget.for_group()
        try:
            with self.folder.allocating(deadline=budget.deadline):
                # No new opener crosses the allocation lock while the owner
                # closes its shared lifetime lease and requests exclusive removal.
                leases.close()
                with self.folder.lease(group.path.name):
                    drained = group.drain(budget)
                group.cleanup = retire(self, group.path, group.identity, drained, deadline=budget.deadline)
        except LockHeldError:
            group.cleanup = WorkResult(group.path, 'deferred', 'a reader still depends on this work')
        except (OSError, WorkError) as exc:
            group.cleanup = WorkResult(group.path, 'failed', str(exc))
        finally:
            group.close()

    @contextlib.contextmanager
    def read_payload(self, path: Path, *, witness: bool = False, reference: str | None = None) -> Iterator[Path]:
        """Read a payload while nobody can remove it.

        A custody ``witness`` may inspect released bytes and must never collect them.
        """
        path = self._group_path(path)

        def admit(record: dict) -> None:
            if reference is not None and record['reference'] != reference:
                raise WorkError('the retained work belongs to another operation')
            if not witness and record['state'] == 'ready' and not exclusive_lock_held(path / OWNER_LOCK):
                raise WorkError('released work cannot acquire a new reader')

        with self._reading(path, admit, deadline=_in(LONGEST_WAIT_S), collects=not witness):
            yield path / PAYLOAD

    @contextlib.contextmanager
    def pin(self, kind: str, work_id: str, *, reason: str, exclusive: bool = False) -> Iterator[None]:
        """Protect an artifact outside this area while it is used. An exclusive pin excludes every other one."""
        path = self.root / f'{kind}-{work_id}'
        deadline = _in(LONGEST_WAIT_S)

        def admit(record: dict) -> None:
            if record['state'] != 'ready' or file_probe.path_exists(path / PAYLOAD):
                raise WorkError('external reader bookkeeping has an unexpected dependency')

        def joined(pinned: contextlib.ExitStack) -> bool:
            """Join the pin or create it; False when another process created it first."""
            try:
                pinned.enter_context(self._reading(path, admit, deadline=deadline, exclusive=exclusive))
            except FileNotFoundError:
                try:
                    pinned.enter_context(self.allocate(kind, work_id=work_id, reason=reason, exclusive=exclusive,
                                                       timeout=deadline - time.monotonic()))
                except FileExistsError:
                    return False
            return True

        with contextlib.ExitStack() as pinned:
            # The final reader can remove the old pin while this caller is joining.
            # Retry that turnover without treating a missing pin as missing data.
            if not any(joined(pinned) for _attempt in range(3)):
                raise LockHeldError('external readers are changing; retry the operation')
            yield

    @contextlib.contextmanager
    def _reading(self, path: Path, admit: Callable[[dict], None], *, deadline: float, exclusive: bool = False,
                 collects: bool = True) -> Iterator[None]:
        """Hold a group as a reader that ``admit`` accepts. The last one out finishes what its writer had to leave."""
        with contextlib.ExitStack() as after, contextlib.ExitStack() as lease:
            with self.folder.allocating(deadline=deadline):
                lease.enter_context(self.folder.lease(path.name, exclusive=exclusive))
                admit(read_record(path, self.home))
            if collects:
                after.callback(self._finish_release, path)
            yield

    def _finish_release(self, path: Path) -> None:
        # Scheduled cleanup owns every retry and its diagnostics. It rechecks for other readers before removal.
        with contextlib.suppress(OSError, WorkError, LockHeldError):
            if self.retention(path) == 'ready' and not exclusive_lock_held(path / LEASE_LOCK):
                collect_group(self, path, Budget.for_group())

    def _group_path(self, path: Path) -> Path:
        path = Path(path).absolute()
        if path.parent != self.root or not GROUP.fullmatch(path.name):
            raise WorkError('work group is outside this area')
        return path

    def retention(self, path: Path) -> Retention:
        """Read the lifetime hint; domain journals still decide disposability."""
        path = self._group_path(path)
        self.folder.check()
        return read_record(path, self.home)['state']

    def retained_references(self, kind: str, *, deadline: float) -> set[str]:
        """Every reference that retained work of this kind holds. An incomplete list is refused."""
        if kind not in WORK_KINDS:
            raise WorkError('unknown work kind')
        try:
            self.folder.check()
        except FileNotFoundError:
            return set()
        references = set()
        try:
            for name in self.folder.names(GROUP, deadline=deadline):
                record = self._record_if_present(self.root / name) if GROUP.fullmatch(name)[1] == kind else None
                if record is not None and record['state'] != 'ready':
                    references.add(record['reference'])
        except TimeoutError as exc:
            raise WorkError('the retained work inventory could not finish in time') from exc
        return references - {None}

    def _record_if_present(self, path: Path) -> dict | None:
        try:
            return read_record(path, self.home)
        except FileNotFoundError:
            if file_probe.path_exists(path / PAYLOAD):
                raise WorkError('a work group has no retention record') from None
            return None  # Removed meanwhile, or never finished.

    def collect_released(self, path: Path, *, seconds: float = 2.0, reference: str | None = None) -> WorkResult:
        """Remove one group if it is released, and if it has the owner's original ``reference`` when one is given."""
        try:
            path = self._group_path(path)
        except WorkError as exc:
            return WorkResult(Path(path).absolute(), 'changed', str(exc))
        return outcome_of(path, lambda: collect_group(self, path, Budget.for_group(seconds), reference=reference))


def _in(seconds: float) -> float:
    return time.monotonic() + max(0.0, seconds)


__all__ = ['WORK_KINDS', 'WorkArea']
