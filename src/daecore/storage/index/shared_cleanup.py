"""Clean-up of shared retrieval payloads: which roots are still needed, and a bounded pass over the rest."""
from __future__ import annotations

import re
import time
from collections.abc import Iterator
from contextlib import ExitStack, closing
from dataclasses import dataclass, field
from pathlib import Path

from daecore import file_probe
from daecore._exclusive_lock import LockHeldError, acquire_lease
from daecore.storage import database
from daecore.storage.index import pointer
from daecore.storage.index.errors import SchemaMismatchError
from daecore.storage.index.shared_collection import (
    RETIRED_BATCH_ROWS,
    CollectionDeferred,
    collect,
    collection_candidates,
    retire_orphan_witness,
)
from daecore.storage.index.shared_layout import BATCH_ROWS
from daecore.storage.index.shared_objects import SharedObjects
from daecore.storage.index.shared_ownership import OwnershipFolder

_ROOT_WINDOW = 8
# A save or an edit that waits for the writer slot gets it between two turns: the slot then stays free for longer
# than SQLite's longest retry step (100 ms).
_TURN_SECONDS = 0.25
_WRITERS_TURN_SECONDS = 0.15
_CATALOG_TABLES = ('roots', 'objects', 'root_files')


def _collection_deferred(exc: BaseException) -> bool:
    return (isinstance(exc, (TimeoutError, LockHeldError, CollectionDeferred))
            or database.is_database_interruption(exc))


def _tables(conn) -> set[str]:
    return {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def _holds_rows(conn, names) -> bool:
    return any(conn.execute(f'SELECT 1 FROM {name} LIMIT 1').fetchone() for name in names)


def remove_empty_catalog(path: Path, key: bytes, *, deadline: float | None = None,
                         expected_identity: str | None = None) -> bool:
    """Remove an empty catalog only after every open handle has drained.

    The lifetime control survives until database deletion finishes, including
    after a process dies midway. New catalogs always use a fresh directory.
    """
    ownership = OwnershipFolder(path)
    ownership.require_safe_control()
    family = [Path(str(path) + suffix) for suffix in ('-wal', '-shm', '')]
    if not any(file_probe.path_exists(member) for member in (ownership.control, *family)):
        # Only an empty directory can survive the final unlink/rmdir boundary.
        # rmdir is atomic and refuses anything another writer has placed here.
        ownership.path.rmdir()
        return True
    try:
        with acquire_lease(ownership.control, exclusive=True, create=False) as held:
            if not ownership.proves(held):
                raise SchemaMismatchError('Shared retrieval catalog ownership differs from its location.')
            if file_probe.path_exists(path) and not _is_empty(path, key, deadline, expected_identity):
                return False
            # A root witness is evidence of interrupted ownership work. Its
            # regular reconciliation must finish before the container goes.
            if any(entry.name != 'catalog.lock' for entry in ownership.path.iterdir()):
                return False
            for member in family:
                member.unlink(missing_ok=True)
        ownership.control.unlink()
        ownership.path.rmdir()
        return True
    except LockHeldError:
        return False


def _is_empty(path: Path, key: bytes, deadline: float | None, expected_identity: str | None) -> bool:
    """Whether the catalog protects nothing, refusing one that is not the expected catalog."""
    with closing(database.open_encrypted_db(path, key, mode='recovery-ro', deadline=deadline)) as conn:
        tables = _tables(conn)
        if not tables:
            return True
        if not tables.issuperset(_CATALOG_TABLES):
            raise SchemaMismatchError('Unrecognized shared catalog cannot be collected.')
        if expected_identity is not None:
            found = conn.execute('SELECT identity FROM catalog_identity WHERE id=1').fetchone()
            if found is None or found[0] != expected_identity:
                raise SchemaMismatchError('The reserved shared catalog changed identity.')
        return not _holds_rows(conn, _CATALOG_TABLES)


@dataclass(frozen=True)
class RootCollection:
    retired: int
    references_removed: int
    references_checked: int
    roots_removed: int = 0
    failures: tuple[tuple[Path, str], ...] = ()
    deferred: tuple[tuple[Path, str], ...] = ()

    @property
    def progressed(self) -> bool:
        return bool(self.retired or self.references_checked or self.references_removed or self.roots_removed)


@dataclass
class _Tally:
    """What a pass has done so far. ``at`` names the file that a failure would concern."""

    at: Path
    retired: int = 0
    removed: int = 0
    checked: int = 0
    roots_removed: int = 0
    failures: list[tuple[Path, str]] = field(default_factory=list)
    deferred: list[tuple[Path, str]] = field(default_factory=list)

    def record_failure(self, exc: Exception, path: Path | None = None) -> None:
        kind = self.deferred if _collection_deferred(exc) else self.failures
        kind.append((path or self.at, str(exc)))

    def result(self) -> RootCollection:
        return RootCollection(self.retired, self.removed, self.checked, self.roots_removed,
                              tuple(self.failures), tuple(self.deferred))


class _Sweep:
    """Release one small batch of a retained root, while readers and writers are excluded.

    Settle the descriptor WAL before clearing catalog work: a power loss must
    not undo metadata after reclamation. Catalog changes precede withdrawal
    acknowledgements, making every interruption safe to retry.
    """

    def __init__(self, root, descriptors: list[Path], key: bytes, deadline: float | None, tally: _Tally):
        self._root, self._descriptors, self._key = root, descriptors, key
        self._deadline, self._tally = deadline, tally
        self._withdrawn: list[tuple[Path, object, list[str]]] = []

    def run(self) -> None:
        self._tally.at = self._descriptors[0]
        try:
            with ExitStack() as lifetime:
                after = self._root.collection_after()
                for path in self._descriptors:
                    self._tally.at = path
                    conn = self._open_settled(lifetime, path)
                    self._withdrawn.append((path, conn, self._withdrawals(conn, after)))
                self._settle_batch(after)
        except Exception as exc:  # noqa: BLE001 - report the whole opened-resource lifetime with its known progress
            self._tally.record_failure(exc)

    def _open(self, lifetime: ExitStack, path: Path, mode: str):
        conn = database.open_encrypted_db(path, self._key, mode=mode, durability='full', deadline=self._deadline)
        lifetime.callback(self._close, path, conn)
        return conn

    def _close(self, path: Path, conn) -> None:
        try:
            conn.close()
        except Exception as exc:  # noqa: BLE001 - teardown failures join the outcome without replacing committed facts
            self._tally.record_failure(exc, path)

    def _open_settled(self, lifetime: ExitStack, path: Path):
        from daecore.sqlite_space import settle_wal

        # A read-only handle outlives the writer, preventing an implicit
        # unbudgeted checkpoint when the maintenance connection closes.
        self._open(lifetime, path, 'recovery-ro')
        conn = self._open(lifetime, path, 'active')
        conn.execute('PRAGMA busy_timeout=0')
        if reason := settle_wal(conn, int(conn.execute('PRAGMA page_size').fetchone()[0]), deadline=self._deadline):
            raise LockHeldError(f'shared payload cleanup waits for a settled metadata snapshot: {reason}')
        conn.execute('BEGIN')
        binding = conn.execute('SELECT root FROM shared_payloads WHERE id=1').fetchone()
        if binding is None or binding[0] != self._root.identity:
            raise SchemaMismatchError('Generation payload ownership changed during cleanup.')
        return conn

    @staticmethod
    def _withdrawals(conn, after: bytes) -> list[str]:
        rows: list[str] = []
        for relation in ('>', '<='):
            rows.extend(row[0] for row in conn.execute(
                f'SELECT reference FROM payload_withdrawals WHERE reference{relation}? ORDER BY reference LIMIT ?',
                (after.hex(), BATCH_ROWS - len(rows)),
            ))
        return rows

    def _settle_batch(self, after: bytes) -> None:
        """Withdrawals take priority, but a wholly deferred page cannot
        permanently hide the independent pending-reference queue."""
        withdrawn = {bytes.fromhex(value) for _, _, values in self._withdrawn for value in values}
        deferred = None
        for withdrawals in (True, False):
            keys = (sorted(withdrawn, key=lambda key: (key <= after, key))[:BATCH_ROWS] if withdrawals
                    else self._root.pending())
            if not keys:
                continue
            try:
                self._settle(keys, withdrawals)
            except CollectionDeferred as exc:
                deferred = exc
                continue
            return
        if deferred is not None:
            raise deferred

    def _settle(self, keys: list[bytes], withdrawals: bool) -> None:
        from daecore.storage.index.payloads import unreferenced_payloads

        unused = set(keys)
        for _, conn, _ in self._withdrawn:
            unused.intersection_update(unreferenced_payloads(conn, keys))
        removed, settled = self._root.settle(keys, retained=set(keys) - unused, withdrawals=withdrawals)
        self._tally.removed += removed
        self._tally.checked += len(settled)  # Catalog progress is committed, whatever teardown does next.
        acknowledged = {key.hex() for key in settled}
        for path, conn, values in self._withdrawn:
            self._tally.at = path
            conn.executemany('DELETE FROM payload_withdrawals WHERE reference=?',
                             ((value,) for value in values if value in acknowledged))
            conn.commit()


def sweep_retained_root(root, descriptors: list[Path], key: bytes, *, deadline: float | None = None) -> RootCollection:
    """Release one small batch of a root that registered files still use."""
    if not descriptors:
        raise ValueError('retained-root settlement requires a registered descriptor')
    tally = _Tally(descriptors[0])
    _Sweep(root, descriptors, key, deadline, tally).run()
    return tally.result()


def _unpublished(base: Path, descriptor: Path) -> bool:
    """Whether ``descriptor`` is an index numbered above the served one, which belongs to its builder.

    The builder closes a finished index before it verifies and publishes it. A
    cleanup that opens it in between leaves write-log data there, and the
    publication then refuses the index.
    """
    number = descriptor.name.removeprefix(base.name + '.gen-')
    if not number.isdigit() or not file_probe.path_exists(descriptor):
        return False
    try:
        served = pointer.read_pointer(base)
    except pointer.GenerationActivationError:
        return True  # Nothing is served: a recovery build may own any of them.
    return int(number) > (0 if served is None else served.generation)


def _frozen_root(catalog: SharedObjects, protected_files) -> bool:
    """Frozen descriptors hold their entire root; never open/checkpoint them.

    The diagnostic owner has an exact pending-source lookup, independent of
    inventory paging. An unpublished index waits for its builder. Other
    registered snapshots outside the mutable numeric namespace remain
    immutable until their file owner removes them.
    """
    match = re.fullmatch(r'(.+)\.objects-[0-9a-f]{32}\.enc', catalog.path.name)
    base = catalog.path.with_name(match[1]) if match else None
    return any(_frozen_descriptor(base, descriptor) for _locator, descriptor in protected_files)


def _frozen_descriptor(base: Path | None, descriptor: Path) -> bool:
    from daecore.storage.index.diagnostics import source_blocker

    if base is not None and _is_generation(base, descriptor):
        return bool(source_blocker(base, descriptor)) or _unpublished(base, descriptor)
    return any(file_probe.path_exists(Path(str(descriptor) + suffix), follow_symlinks=False)
               for suffix in ('', '-wal', '-shm'))


def _is_generation(base: Path, descriptor: Path) -> bool:
    return (descriptor.parent == base.parent
            and re.fullmatch(re.escape(base.name) + r'(?:\.gen-\d+)?', descriptor.name) is not None)


def collect_roots(catalog: SharedObjects, key: bytes, *, limit: int = _ROOT_WINDOW,
                  deadline: float | None = None) -> RootCollection:
    """Inspect and reclaim one fair page of all root lifecycle states.

    All metadata copies register a root before publication. An exclusive
    root lease proves there is no writer preparing its binding or reader
    still using it. Unreadable descriptors retain their protection and
    report the failure; they are never inferred to be empty.
    """
    tally = _Tally(catalog.path)
    for identity in collection_candidates(catalog, limit=limit):
        if deadline is not None and time.monotonic() >= deadline:
            break
        tally.at = catalog.root_path(identity)
        try:
            _collect_root(catalog, key, identity, deadline, tally)
        except Exception as exc:  # noqa: BLE001 - one root failure must retain its committed facts and not hide other roots
            tally.record_failure(exc)
    return tally.result()


def _collect_root(catalog: SharedObjects, key: bytes, identity: str, deadline: float | None, tally: _Tally) -> None:
    retired = catalog.root_retired(identity)
    if retired is None:
        if not retire_orphan_witness(catalog, identity):
            return
        tally.retired += 1
        retired = True
    # A just-retired root can drain after its root lease closes. The
    # same explicit identity keeps retirement and selection separate.
    if retired or _sweep_live_root(catalog, key, identity, deadline, tally):
        step = collect(catalog, identity)
        if step is not None:
            tally.removed += step.references_removed
            tally.roots_removed += int(step.root_removed)
            if step.error is not None:
                raise step.error


def _sweep_live_root(catalog: SharedObjects, key: bytes, identity: str, deadline: float | None, tally: _Tally) -> bool:
    """Release what a root's files no longer use. Returns whether it has no file left and was retired."""
    with catalog.root(identity, exclusive=True) as root:
        protected = root.protected_files()
        if _frozen_root(catalog, protected):
            return False
        descriptors = []
        for locator, descriptor in protected:
            tally.at = descriptor
            if _still_bound(catalog, key, identity, descriptor, deadline):
                descriptors.append(descriptor)
            else:
                root.release_file(locator)
        # An unpublished root has no descriptor. The exclusive lease
        # also proves that its creator is no longer preparing one.
        if not root.protected_files():
            root.retire()
            tally.retired += 1
            return True
        _Sweep(root, descriptors, key, deadline, tally).run()
        return False


def _still_bound(catalog: SharedObjects, key: bytes, identity: str, descriptor: Path, deadline: float | None) -> bool:
    """Whether the file exists and still names this root, refusing one that cannot be trusted either way."""
    try:
        descriptor.lstat()
    except FileNotFoundError:
        return False
    if file_probe.path_is_symlink(descriptor):
        raise SchemaMismatchError('Shared retrieval descriptor is a symbolic link.')
    with closing(database.open_encrypted_db(descriptor, key, mode='recovery-ro', deadline=deadline)) as conn:
        tables = _tables(conn)
        binding = None
        if 'shared_payloads' in tables:
            binding = conn.execute('SELECT catalog_identity,root FROM shared_payloads WHERE id=1').fetchone()
        if binding is None:
            if _holds_rows(conn, tables.intersection(('chunks', 'search_atoms', 'vec_chunks', 'lexical_pages'))):
                raise SchemaMismatchError('A populated generation lost its shared binding; its payloads remain protected.')
            return False
        if tuple(binding) == (catalog.identity, identity):
            return True
        from daecore.storage.index.payloads import IndexPayloads

        # A damaged binding is not proof that a
        # different, valid owner replaced this root.
        with IndexPayloads(conn, descriptor, key, readonly=True, deadline=deadline):
            return False


def rotation_start(count: int) -> int:
    """The catalog a pass starts with; it advances every five minutes."""
    return int(time.time() // 300) % count


def collect_shared_storage(base: Path, *, seconds: float = 2.0) -> Iterator:
    """Use the existing maintenance scheduler; never create another worker.

    A pass empties retired roots until its time is used. Interrupted deletion
    resumes from the catalog's retained state.
    Report observed file-family reduction separately from deleted payload
    lengths. Physical allocation is measured by resource observations.
    """
    from daecore.operation_files.results import WorkResult
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect

    require_operation_authority(Authority.INDEX_GENERATION, Effect.DESTROY)
    deadline = time.monotonic() + seconds
    catalogs = list(pointer.catalog_paths(base))
    # Every catalog gets an equal share of the remaining time, and the first
    # catalog rotates with each five-minute pass, so a slow catalog cannot
    # starve the catalogs after it.
    if catalogs:
        start = rotation_start(len(catalogs))
        catalogs = catalogs[start:] + catalogs[:start]
    for position, path in enumerate(catalogs):
        now = time.monotonic()
        if now >= deadline:
            yield WorkResult(path, 'deferred', 'shared retrieval cleanup will continue on the next maintenance pass')
            return
        yield from _CatalogPass(base, path, now + (deadline - now) / (len(catalogs) - position)).run()


class _CatalogPass:
    """One catalog's share of a maintenance pass, and its report."""

    def __init__(self, base: Path, path: Path, share: float):
        self._base, self._path, self._share = base, path, share
        self._family = database.database_family_paths(path)
        self._before = self._removed = 0
        self._failures: dict[Path, str] = {}
        self._deferrals: dict[Path, str] = {}

    def _bytes(self) -> int:
        from daecore.disk_capacity import logical_file_bytes

        return logical_file_bytes(self._family)

    def _released(self) -> int:
        return max(0, self._before - self._bytes())

    def run(self) -> Iterator:
        try:
            yield from self._clean()
        except Exception as exc:  # noqa: BLE001 - reported for bounded retry
            deferred = time.monotonic() >= self._share or _collection_deferred(exc)
            try:
                released = self._released()
            except OSError:
                released = 0
            yield self._result('deferred' if deferred else 'failed', f'shared retrieval cleanup: {exc}', released)

    def _result(self, status: str, reason: str, released: int):
        from daecore.operation_files.results import WorkResult

        return WorkResult(self._path, status, reason, bytes_removed=released, entries_removed=self._removed)

    def _clean(self) -> Iterator:
        from daecore.operation_files.results import WorkResult
        from daecore.storage.index.key import key_for_open

        self._before = self._bytes()
        key = key_for_open(logical_base=self._base, resolved_path=self._base, deadline=self._share)
        if remove_empty_catalog(self._path, key, deadline=self._share):
            yield self._result('removed', 'unused shared catalog removed', self._before)
            return
        reclamation = self._collect(key) if file_probe.path_exists(self._path) else None
        removed_catalog = remove_empty_catalog(self._path, key, deadline=self._share)
        released = self._released()
        for failed_path, detail in self._failures.items():
            yield WorkResult(failed_path, 'failed', f'shared retrieval cleanup retained damaged ownership: {detail}')
        for held_path, detail in self._deferrals.items():
            yield WorkResult(held_path, 'deferred', f'shared retrieval cleanup deferred: {detail}')
        yield self._result(*self._outcome(reclamation, removed_catalog, released), released)

    def _outcome(self, reclamation, removed_catalog: bool, released: int) -> tuple[str, str]:
        if removed_catalog:
            return 'changed', 'unused shared catalog removed'
        if reclamation is not None and reclamation.status in {'pending', 'deferred'}:
            return 'deferred', reclamation.reason
        reason = ('unused payload references removed; remaining ownership is checked on later passes' if self._removed
                  else 'shared retrieval payloads remain protected by retained generations and active readers')
        return 'changed' if self._removed or released else 'retained', reason

    def _collect(self, key: bytes):
        """Visit the roots for one batch, then empty retired roots in turns until the time is used.

        Each turn starts on a settled write log, so clean-up never leaves more than one turn of it unsettled. While
        others use the log, the pass waits instead of adding to it.
        """
        with (closing(database.open_encrypted_db(self._path, key, mode='recovery-ro', deadline=self._share)),
              SharedObjects(self._path, key, deadline=self._share) as catalog):
            space = catalog.reclaim_space(deadline=self._share)
            if space.status == 'deferred':
                return space
            self._visit_roots(catalog, key)
            while self._let_writers_in():
                latest = catalog.reclaim_space(deadline=self._share)
                if latest.status == 'deferred':
                    continue
                space = latest
                if not self._empty_retired_root(catalog):
                    break
            return space

    def _visit_roots(self, catalog: SharedObjects, key: bytes) -> None:
        """A root in use releases one batch a pass, because each batch keeps searches out for a moment."""
        for _ in range(_ROOT_WINDOW):
            if time.monotonic() >= self._share:
                return
            found = collect_roots(catalog, key, limit=1, deadline=self._share)
            self._failures.update(found.failures)
            self._deferrals.update(found.deferred)
            self._removed += found.references_removed
            if found.progressed:
                return

    def _let_writers_in(self) -> bool:
        """Leave the writer slot to others for a moment. Returns whether the pass has time left."""
        time.sleep(max(0.0, min(_WRITERS_TURN_SECONDS, self._share - time.monotonic())))
        return time.monotonic() < self._share

    def _empty_retired_root(self, catalog: SharedObjects) -> bool:
        """Release batches of one retired root for a turn. Returns whether it released any."""
        identity = catalog.next_retired_root()
        if identity is None:
            return False
        ends, released = min(self._share, time.monotonic() + _TURN_SECONDS), False
        try:
            while time.monotonic() < ends and (step := collect(catalog, identity, limit=RETIRED_BATCH_ROWS)) is not None:
                released = True
                self._removed += step.references_removed
                if step.error is not None:
                    raise step.error
        except Exception as exc:  # noqa: BLE001 - the pass reports it beside what it released, and a later one retries
            (self._deferrals if _collection_deferred(exc) else self._failures)[catalog.root_path(identity)] = str(exc)
            return False
        return released
