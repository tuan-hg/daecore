"""The catalog of encrypted, immutable payloads that index generations share.

The catalog commits payload bytes and their protective references together,
before a generation may publish a reference. A generation rollback therefore
leaves excess retained objects, never a published reference to a lost write.
Only root retirement under an exclusive lease makes data collectible.
Registered descriptor bindings and live readers determine retention, not age.
"""
from __future__ import annotations

import hashlib
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path

from daecore import file_probe
from daecore._atomic_file import publish_bytes
from daecore._exclusive_lock import LockHeldError, acquire_lease
from daecore.storage.database import open_encrypted_db
from daecore.storage.index.errors import SchemaMismatchError
from daecore.storage.index.shared_layout import (
    create_tables,
    has_tables,
    path_locator,
    read_identity,
    require_current_tables,
    root_id,
)
from daecore.storage.index.shared_ownership import OwnershipFolder
from daecore.storage.index.shared_root import Root


def _remove_unpublished(path: Path, failure: BaseException) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError as cleanup:
        failure.add_note(f'Unpublished root ownership cleanup also failed: {cleanup}')


class SharedObjects:
    """One caller-owned connection; leases protect roots across processes.

    Operations on this connection serialize, as do existing index writers.
    Separate callers use independent SQLCipher connections and WAL snapshots.
    There is no new decrypted payload cache or background worker here.
    """

    def __init__(self, path: Path, key: bytes, *, create: bool = False, readonly: bool = False,
                 deadline: float | None = None, new_identity: str | None = None):
        if create and readonly:
            raise ValueError('a read-only catalog cannot initialize shared storage')
        self.path = Path(path).resolve()
        self._lock = threading.RLock()
        self._closed = False
        self._leases = 0
        self._readonly = readonly
        self._deadline = deadline
        self._ownership = OwnershipFolder(self.path)
        self._root_directory = self._ownership.path
        self._lifetime = ExitStack()
        existed = self._prepare_location(create, new_identity)
        try:
            self._hold_ownership(existed)
            self._conn = self._open_connection(key, create)
            self.identity = self._admit(create, new_identity)
            self._ownership.require_safe_folder()
        except BaseException:
            self._lifetime.close()
            raise

    def _prepare_location(self, create: bool, new_identity: str | None) -> bool:
        """Claim the location of a new catalog. Returns whether the catalog already existed."""
        existed = file_probe.path_is_file(self.path)
        if new_identity is not None:
            root_id(new_identity)
            if existed or not create:
                raise FileExistsError('the reserved shared catalog location is already in use')
        if existed:
            return True
        if not create:
            raise SchemaMismatchError('Shared retrieval data is missing; rebuild the search index.')
        self._ownership.create()
        return False

    def _hold_ownership(self, existed: bool) -> None:
        self._ownership.require_safe_control()
        try:
            held = self._lifetime.enter_context(self._lease(self._ownership.control, wait=self._readonly))
        except FileNotFoundError as exc:
            raise SchemaMismatchError('Shared retrieval catalog layout or ownership is missing.') from exc
        if not self._ownership.proves(held) or (existed and not file_probe.path_is_file(self.path)):
            raise SchemaMismatchError('Shared retrieval catalog ownership changed; reopen the current generation.')

    def _open_connection(self, key: bytes, create: bool):
        from daecore.storage.database import PAYLOAD_PAGE_CACHE_KIB

        conn = open_encrypted_db(self.path, key, durability='full',
                                 mode='recovery-ro' if self._readonly else 'active', deadline=self._deadline)
        self._lifetime.callback(conn.close)
        conn.execute(f'PRAGMA cache_size=-{PAYLOAD_PAGE_CACHE_KIB}')
        conn.create_function('daecore_payload_hash', 1, lambda value: hashlib.sha256(value).digest(), deterministic=True)
        conn.execute(f'PRAGMA busy_timeout={0 if self._deadline is not None else 5000}')
        conn.execute('PRAGMA foreign_keys=ON')
        if create and not has_tables(conn):
            from daecore.sqlite_space import install_pointer_map

            install_pointer_map(conn)
        return conn

    def _admit(self, create: bool, new_identity: str | None) -> str:
        """Create the tables of a new catalog, refuse unknown ones, and return the catalog's identity."""
        self._conn.execute('BEGIN' if self._readonly else 'BEGIN IMMEDIATE')
        if create and not has_tables(self._conn):
            self._root_directory.mkdir(exist_ok=True)
            create_tables(self._conn, new_identity or uuid.uuid4().hex)
        require_current_tables(self._conn)
        identity = read_identity(self._conn)
        self._conn.commit()
        return identity

    @contextmanager
    def _transaction(self):
        with self._lock, self._write_transaction() as conn:
            yield conn

    @contextmanager
    def _write_transaction(self):
        """Bracket writes without blocking native workers between statements.

        Callers serialize every use of the connection with _lock. A document
        writer releases that lock between operations so keyword merge workers
        can read their pages while the writer waits for them.
        """
        with self._lock:
            if self._closed:
                raise RuntimeError('shared retrieval catalog is closed')
            if self._readonly:
                raise RuntimeError('shared retrieval catalog is read-only')
            self._conn.execute('BEGIN IMMEDIATE')
        try:
            yield self._conn
            with self._lock:
                self._conn.commit()
        except BaseException as exc:
            with self._lock:
                try:
                    self._conn.rollback()
                except Exception as cleanup:  # noqa: BLE001 - the original failure is raised with this one noted
                    exc.add_note(f'Shared catalog rollback also failed: {cleanup}')
            raise

    def settle_acquisitions(self, operation: str, root: str, *, undo: bool) -> None:
        """Release only this writer's insertions. Other roots retain shared bytes."""
        key = (root_id(operation), root_id(root))
        with self._transaction() as conn:
            if not conn.execute("SELECT 1 FROM sqlite_schema WHERE name='publication_acquisitions'").fetchone():
                return
            selected = 'SELECT digest FROM publication_acquisitions WHERE operation=? AND root=? AND kind=?'
            if undo:
                conn.execute(f'DELETE FROM root_objects WHERE root=? AND digest IN ({selected})',
                             (root, *key, 'membership'))
                # An atom allocated by this transaction was absent even if the bytes
                # were already protected as a non-text payload. The offline fence
                # excludes other descriptor writers until this operation is settled.
                conn.execute(f'DELETE FROM text_atoms WHERE digest IN ({selected})', (*key, 'atom'))
                conn.execute(f'DELETE FROM objects WHERE digest IN ({selected}) AND NOT EXISTS '
                             '(SELECT 1 FROM root_objects r WHERE r.digest=objects.digest)', (*key, 'object'))
            conn.execute('DELETE FROM publication_acquisitions WHERE operation=? AND root=?', key)
            if not conn.execute('SELECT 1 FROM publication_acquisitions LIMIT 1').fetchone():
                conn.execute('DROP TABLE publication_acquisitions')

    def root_path(self, root: str) -> Path:
        """The lease file that holds one root's lifetime."""
        return self._root_directory / (root_id(root) + '.lock')

    def _witness(self, root: str) -> bytes:
        return f'{self.identity}:{root}\n'.encode('ascii')

    @contextmanager
    def create_root(self, descriptor: Path | None = None, *, identity: str | None = None) -> Iterator[Root]:
        """Publish ownership with its lease already held, before any payload write.

        The lease closes the creation-versus-collection race. A descriptor is
        registered in the same commit, so interrupted creation is discoverable.
        """
        from daecore.testing.crashpoints import crashpoint

        root = root_id(identity) if identity is not None else uuid.uuid4().hex
        with ExitStack() as allocation:
            self._register_root(allocation, root, descriptor)
            crashpoint('search-root-registered')
            with self.root(root) as bound:
                yield bound

    def _register_root(self, allocation: ExitStack, root: str, descriptor: Path | None) -> None:
        """Commit a root together with its lease.

        The catalog write lock also fences orphan-witness cleanup. A crash can
        leave a witness without a committed row, but a collector cannot mistake
        an in-flight allocation for one.
        """
        path = self.root_path(root)
        created = False
        try:
            with self._transaction() as conn:
                created = publish_bytes(path, self._witness(root), overwrite=False, owner_home=self.path.parent)
                if not created:
                    raise FileExistsError('retrieval root ownership already exists')
                allocation.enter_context(acquire_lease(path, exclusive=False, create=False))
                conn.execute('INSERT INTO roots(id) VALUES(?)', (root,))
                if descriptor is not None:
                    conn.execute('INSERT INTO root_files VALUES(?,?)',
                                 (root, path_locator(descriptor, self.path.parent)))
        except BaseException as exc:
            allocation.close()  # Windows cannot remove a file that is still leased.
            if created:
                _remove_unpublished(path, exc)
            raise

    @contextmanager
    def _lease(self, path, *, exclusive=False, wait=True):
        """One wait policy for catalog and root cleanup exclusion."""
        from daecore.request_deadline import current_deadline

        request = current_deadline()
        deadline = self._deadline
        if deadline is None and not self._readonly:
            deadline = time.monotonic() + 5.0
        with ExitStack() as lease:
            while True:
                self._require_waiting_allowed(request, deadline)
                try:
                    witness = lease.enter_context(acquire_lease(path, exclusive=exclusive, create=False))
                    break
                except LockHeldError:
                    if exclusive or not wait:
                        raise
                    time.sleep(0.01 if request is None else request.wait_seconds(0.01))
            yield witness

    def _require_waiting_allowed(self, request, deadline: float | None) -> None:
        if request is not None:
            request.check()
        if self._closed:
            raise RuntimeError('shared retrieval catalog is closed')
        if deadline is not None and time.monotonic() >= deadline:
            raise LockHeldError('shared retrieval acquisition budget exhausted')

    @contextmanager
    def root(self, root: str, *, exclusive: bool = False) -> Iterator[Root]:
        """Bind an actual lifetime lease before reading or changing membership."""
        path = self.root_path(root)
        if file_probe.path_is_symlink(path):
            raise SchemaMismatchError('Shared retrieval root ownership is unsafe.')
        try:
            with ExitStack() as lease:
                witness = lease.enter_context(self._lease(path, exclusive=exclusive))
                if witness.read() != self._witness(root):
                    raise SchemaMismatchError('Shared retrieval root ownership differs from its catalog.')
                self._count_lease(root)
                bound = Root(self, root, exclusive)
                try:
                    yield bound
                finally:
                    bound.end()
                    with self._lock:
                        self._leases -= 1
        except FileNotFoundError as exc:
            raise SchemaMismatchError('Shared retrieval root ownership is missing.') from exc

    def _count_lease(self, root: str) -> None:
        with self._lock:
            if self._closed:
                raise RuntimeError('shared retrieval catalog is closed')
            if self.root_retired(root) is not False:
                raise SchemaMismatchError('Retrieval root is missing or retired; reopen the current generation.')
            self._leases += 1

    def root_retired(self, root: str) -> bool | None:
        """Current catalog state; None identifies an unpublished/removed root."""
        with self._lock:
            row = self._conn.execute('SELECT retired FROM roots WHERE id=?', (root_id(root),)).fetchone()
        return None if row is None else bool(row[0])

    def next_retired_root(self) -> str | None:
        with self._lock:
            row = self._conn.execute('SELECT id FROM roots WHERE retired=1 ORDER BY id LIMIT 1').fetchone()
        return None if row is None else row[0]

    def roots_protecting(self, path: Path) -> list[str]:
        """The roots that registered this descriptor path, whatever it now holds."""
        with self._lock:
            return [row[0] for row in self._conn.execute(
                'SELECT root FROM root_files WHERE path=?', (path_locator(Path(path), self.path.parent),),
            )]

    def reclaim_space(self, *, deadline: float | None = None):
        """Yield to active users; reclaim excess free pages in bounded SQL steps."""
        from daecore.sqlite_space import reclaim_for_owner

        if not self._lock.acquire(blocking=False):
            raise LockHeldError('shared retrieval connection is in use')
        try:
            if self._closed or self._readonly:
                raise RuntimeError('shared retrieval catalog is not writable')
            if self._leases:
                raise LockHeldError('shared retrieval connection has active root users')
            return reclaim_for_owner(self._conn, self.path.parent, deadline=deadline)
        finally:
            self._lock.release()

    def close(self) -> None:
        with self._lock:
            if self._leases:
                raise RuntimeError('cannot close shared retrieval data while a root is leased')
            if not self._closed:
                self._lifetime.close()
                self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
