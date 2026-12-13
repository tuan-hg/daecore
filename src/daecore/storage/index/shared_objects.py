"""Encrypted immutable payloads retained by leased retrieval roots.

The catalog commits payload bytes and their protective references together,
before a generation may publish a reference. A generation rollback therefore
leaves excess retained objects, never a published reference to a lost write.
Only root retirement under an exclusive lease makes data collectible.
Registered descriptor bindings and live readers determine retention, not age.
"""
from __future__ import annotations

import hashlib
import os
import threading
import time
import uuid
from collections.abc import Iterable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import cache
from heapq import nsmallest
from itertools import islice
from pathlib import Path

from daecore import file_probe
from daecore._atomic_file import publish_bytes
from daecore._exclusive_lock import LockHeldError, acquire_lease
from daecore.file_read import read_bounded_regular
from daecore.storage.database import open_encrypted_db
from daecore.storage.index.errors import SchemaMismatchError

BATCH_ROWS = 512
# Linking a large index's references takes minutes, while other catalog writers wait at most 5 s for the write lock.
# Windows therefore share one commit for at most the hold, then the lock stays free for longer than SQLite's
# longest busy-retry step (100 ms), so a waiting writer gets its turn.
_LINK_HOLD_SECONDS = 1.0
_LINK_YIELD_SECONDS = 0.15
_COLLECTION_BYTES = 8 << 20
_MAX_COLLECTION_OBJECT_BYTES = 32 << 20
_DDL = (
    'CREATE TABLE catalog_identity (id INTEGER PRIMARY KEY CHECK(id=1), '
    "identity TEXT NOT NULL, collection_cursor TEXT NOT NULL DEFAULT '')",
    # Payloads are often larger than an index B-tree's inline cell limit.
    # A rowid table avoids an overflow page per ordinary passage/vector;
    # the narrow unique digest index still owns content-addressed lookup.
    'CREATE TABLE objects (object_id INTEGER PRIMARY KEY, '
    'digest BLOB NOT NULL UNIQUE CHECK(length(digest)=32), '
    "data BLOB NOT NULL CHECK(typeof(data)='blob'))",
    'CREATE TABLE roots (id TEXT PRIMARY KEY, retired INTEGER NOT NULL DEFAULT 0 '
    "CHECK(retired IN (0,1)), CHECK(length(id)=32 AND id NOT GLOB '*[^0-9a-f]*')) WITHOUT ROWID",
    'CREATE INDEX retired_roots ON roots(retired,id)',
    'CREATE TABLE root_objects (root TEXT NOT NULL REFERENCES roots(id), '
    'digest BLOB NOT NULL REFERENCES objects(digest), pending INTEGER NOT NULL DEFAULT 1 CHECK(pending IN (0,1)), '
    'PRIMARY KEY(root,digest)) WITHOUT ROWID',
    'CREATE INDEX object_roots ON root_objects(digest,root)',
    'CREATE INDEX pending_root_objects ON root_objects(root,digest) WHERE pending=1',
    'CREATE TABLE root_files (root TEXT NOT NULL REFERENCES roots(id), '
    'path TEXT NOT NULL, PRIMARY KEY(root,path)) WITHOUT ROWID',
    'CREATE TABLE text_atoms (atom_id INTEGER PRIMARY KEY AUTOINCREMENT, '
    'digest BLOB NOT NULL UNIQUE REFERENCES objects(digest) ON DELETE CASCADE)',
    'CREATE TRIGGER immutable_objects BEFORE UPDATE ON objects '
    'WHEN NEW.digest<>OLD.digest OR daecore_payload_hash(NEW.data)<>OLD.digest '
    'OR daecore_payload_hash(OLD.data)=OLD.digest BEGIN '
    "SELECT RAISE(ABORT,'shared payloads are immutable'); END",
)


# Present only while an operation owns undo work. Each row records an insertion
# that actually happened on the importing writer's connection.
_ACQUISITIONS = ('CREATE TABLE publication_acquisitions (operation TEXT NOT NULL, root TEXT NOT NULL, '
                 'kind TEXT NOT NULL, digest BLOB NOT NULL, PRIMARY KEY(operation,root,kind,digest)) WITHOUT ROWID')


@cache
def _catalog_definitions(with_acquisitions: bool) -> dict[str, str]:
    from daecore.sqlite_identity import sql_contract_tokens

    statements = (*_DDL, _ACQUISITIONS) if with_acquisitions else _DDL
    return {sql_contract_tokens(statement)[2]: statement for statement in statements}


@dataclass(frozen=True)
class CollectionStep:
    references_removed: int
    payload_bytes_removed: int
    root_removed: bool
    error: Exception | None = None


class CollectionDeferred(RuntimeError):
    """A payload cannot be retired inside the automatic work budget."""


def _collection_batch(connection, root, keys, *, retained=()):
    """Budget bodies actually eligible for deletion; retained references are cheap."""
    selected = []
    size = 0
    oversized = False
    for key in keys:
        row = None if key in retained else connection.execute(
            'SELECT length(data) FROM objects WHERE digest=? AND NOT EXISTS '
            '(SELECT 1 FROM root_objects WHERE digest=objects.digest AND root<>?)', (key, root),
        ).fetchone()
        length = int(row[0]) if row is not None else 0
        if length > _MAX_COLLECTION_OBJECT_BYTES:
            oversized = True
            continue
        if selected and size + length > _COLLECTION_BYTES:
            break
        selected.append(key)
        size += length
    if not selected and oversized:
        raise CollectionDeferred('a shared payload exceeds the bounded automatic collection size')
    return selected


def catalog_witness(path: Path) -> bytes:
    return f'shared retrieval catalog:{path.name}\n'.encode()


def _root_id(value: str) -> str:
    if not isinstance(value, str) or len(value) != 32 or any(c not in '0123456789abcdef' for c in value):
        raise ValueError('invalid retrieval root identity')
    return value


def _window(values: Iterable) -> list:
    result = list(islice(values, BATCH_ROWS + 1))
    if len(result) > BATCH_ROWS:
        raise ValueError(f'shared payload operations accept at most {BATCH_ROWS} entries per batch')
    return result


def _reference_window(references: Iterable[bytes]) -> list[bytes]:
    keys = _window(references)
    if any(type(key) is not bytes or len(key) != 32 for key in keys):
        raise ValueError('invalid shared retrieval payload reference')
    return keys


def path_locator(path: Path, parent: Path) -> str:
    """Keep a movable directory relative; different volumes need an absolute path."""
    try:
        return os.path.relpath(path.resolve(), parent.resolve())
    except ValueError:
        return str(path.resolve())


class SharedObjects:
    """One caller-owned connection; leases protect roots across processes.

    Operations on this connection serialize, as do existing index writers.
    Separate callers use independent SQLCipher connections and WAL snapshots.
    There is no new decrypted payload cache or background worker here.
    """

    def __init__(self, path: Path, key: bytes, *, create: bool = False, readonly: bool = False,
                 deadline: float | None = None, new_identity: str | None = None):
        if new_identity is not None:
            _root_id(new_identity)
        if create and readonly:
            raise ValueError('a read-only catalog cannot initialize shared storage')
        self.path = Path(path).resolve()
        self._lock = threading.RLock()
        self._closed = False
        self._leases = 0
        self._readonly = readonly
        self._deadline = deadline
        self._root_directory = self.path.with_name(self.path.name + '.roots')
        self._lifetime = ExitStack()
        existed = file_probe.path_is_file(self.path)
        if new_identity is not None and (existed or not create):
            raise FileExistsError('the reserved shared catalog location is already in use')
        if not create and not existed:
            raise SchemaMismatchError('Shared retrieval data is missing; rebuild the search index.')
        if create and not existed:
            self._root_directory.mkdir()
            publish_bytes(self._root_directory / 'catalog.lock', catalog_witness(self.path),
                          overwrite=False, owner_home=self.path.parent)
        try:
            control = self._root_directory / 'catalog.lock'
            if file_probe.path_is_symlink(self._root_directory) or file_probe.path_is_symlink(control):
                raise SchemaMismatchError('Shared retrieval catalog ownership is unsafe.')
            try:
                held = self._lifetime.enter_context(self._lease(control, wait=self._readonly))
            except FileNotFoundError as exc:
                raise SchemaMismatchError('Shared retrieval catalog layout or ownership is missing.') from exc
            if held.read() != catalog_witness(self.path) or (existed and not file_probe.path_is_file(self.path)):
                raise SchemaMismatchError('Shared retrieval catalog ownership changed; reopen the current generation.')
            self._conn = open_encrypted_db(self.path, key, durability='full',
                                           mode='recovery-ro' if readonly else 'active', deadline=deadline)
            self._lifetime.callback(self._conn.close)
            from daecore.storage.database import PAYLOAD_PAGE_CACHE_KIB

            self._conn.execute(f'PRAGMA cache_size=-{PAYLOAD_PAGE_CACHE_KIB}')
            self._conn.create_function('daecore_payload_hash', 1, lambda value: hashlib.sha256(value).digest(), deterministic=True)
            self._conn.execute(f'PRAGMA busy_timeout={0 if deadline is not None else 5000}')
            self._conn.execute('PRAGMA foreign_keys=ON')
            if create and not self._conn.execute(
                "SELECT 1 FROM sqlite_master WHERE name NOT LIKE 'sqlite_%' LIMIT 1"
            ).fetchone():
                self._conn.execute('PRAGMA auto_vacuum=INCREMENTAL')
                # SQLCipher has already initialized its encrypted header. An
                # empty-database vacuum installs SQLite's pointer map before
                # any payload exists; later reclamation stays incremental.
                self._conn.execute('VACUUM')
            self._conn.execute('BEGIN' if readonly else 'BEGIN IMMEDIATE')
            layout = "SELECT name, sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'"
            rows = self._conn.execute(layout).fetchall()
            if not rows and create:
                self._root_directory.mkdir(exist_ok=True)
                for statement in _DDL:
                    self._conn.execute(statement)
                self._conn.execute('INSERT INTO catalog_identity(id,identity) VALUES(1,?)',
                                   (new_identity or uuid.uuid4().hex,))
                rows = self._conn.execute(layout).fetchall()
            elif not rows:
                raise SchemaMismatchError('Shared retrieval catalog is empty; rebuild the search index.')
            from daecore.sqlite_identity import sql_contract_tokens

            # Compare the live schema on every open. Its usual spelling is the one we created.
            observed = dict(rows)
            expected = _catalog_definitions('publication_acquisitions' in observed)
            if len(rows) != len(expected) or observed.keys() != expected.keys() or any(
                actual != expected[name] and sql_contract_tokens(actual) != sql_contract_tokens(expected[name])
                for name, actual in observed.items()
            ):
                raise SchemaMismatchError('Shared retrieval catalog layout is invalid; rebuild the search index.')
            if self._conn.execute('PRAGMA auto_vacuum').fetchone()[0] != 2:
                raise SchemaMismatchError('Shared retrieval catalog cannot reclaim freed pages; rebuild the search index.')
            row = self._conn.execute('SELECT identity FROM catalog_identity WHERE id=1').fetchone()
            if row is None:
                raise SchemaMismatchError('Shared retrieval catalog identity is missing; rebuild the search index.')
            try:
                self.identity = _root_id(row[0])
            except ValueError as exc:
                raise SchemaMismatchError('Shared retrieval catalog identity is invalid.') from exc
            self._conn.commit()
            if (file_probe.path_is_symlink(self._root_directory) or not file_probe.path_is_dir(self._root_directory)
                    or getattr(self._root_directory.lstat(), 'st_file_attributes', 0) & 0x400):
                raise SchemaMismatchError('Shared retrieval root ownership is missing or unsafe.')
        except BaseException:
            self._lifetime.close()
            raise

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
        key = (_root_id(operation), _root_id(root))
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
        return self._root_directory / (_root_id(root) + '.lock')

    def _witness(self, root: str) -> bytes:
        return f'{self.identity}:{root}\n'.encode('ascii')

    @contextmanager
    def create_root(self, descriptor: Path | None = None, *, identity: str | None = None) -> Iterator[Root]:
        """Publish ownership with its lease already held, before any payload write.

        The lease closes the creation-versus-collection race. A descriptor is
        registered in the same commit, so interrupted creation is discoverable.
        """
        root = _root_id(identity) if identity is not None else uuid.uuid4().hex
        path = self.root_path(root)
        created = False
        committed = False
        try:
            with ExitStack() as allocation:
                # The catalog write lock also fences orphan-witness cleanup.
                # A crash can leave a witness without a committed row, but a
                # collector cannot mistake an in-flight allocation for one.
                with self._transaction() as conn:
                    created = publish_bytes(path, self._witness(root), overwrite=False, owner_home=self.path.parent)
                    if not created:
                        raise FileExistsError('retrieval root ownership already exists')
                    allocation.enter_context(acquire_lease(path, exclusive=False, create=False))
                    conn.execute('INSERT INTO roots(id) VALUES(?)', (root,))
                    if descriptor is not None:
                        conn.execute('INSERT INTO root_files VALUES(?,?)',
                                     (root, path_locator(descriptor, self.path.parent)))
                committed = True
                from daecore.testing.crashpoints import crashpoint
                crashpoint('search-root-registered')
                with self.root(root) as bound:
                    yield bound
        except BaseException as exc:
            if created and not committed:
                try:
                    path.unlink(missing_ok=True)
                except OSError as cleanup:
                    exc.add_note(f'Unpublished root ownership cleanup also failed: {cleanup}')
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
                if request is not None:
                    request.check()
                if self._closed:
                    raise RuntimeError('shared retrieval catalog is closed')
                if deadline is not None and time.monotonic() >= deadline:
                    raise LockHeldError('shared retrieval acquisition budget exhausted')
                try:
                    witness = lease.enter_context(acquire_lease(path, exclusive=exclusive, create=False))
                    break
                except LockHeldError:
                    if exclusive or not wait:
                        raise
                    time.sleep(0.01 if request is None else request.wait_seconds(0.01))
            yield witness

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
                with self._lock:
                    if self._closed:
                        raise RuntimeError('shared retrieval catalog is closed')
                    row = self._conn.execute('SELECT retired FROM roots WHERE id=?', (root,)).fetchone()
                    if row is None or row[0]:
                        raise SchemaMismatchError('Retrieval root is missing or retired; reopen the current generation.')
                    self._leases += 1
                bound = Root(self, root, exclusive)
                try:
                    yield bound
                finally:
                    bound._active = False
                    with self._lock:
                        self._leases -= 1
        except FileNotFoundError as exc:
            raise SchemaMismatchError('Shared retrieval root ownership is missing.') from exc

    def collect(self, root: str, *, limit: int = BATCH_ROWS) -> CollectionStep | None:
        """Release one bounded batch belonging to an explicitly retired root.

        The lifecycle selector owns fairness; this method never selects a
        different root after a failure. Return None for a missing/live root.
        The inverse index checks
        remaining owners; no full-catalog mark scan runs per batch. A failed
        ownership-file deletion keeps the retired row as a retry anchor.
        """
        if type(limit) is not int or not 1 <= limit <= BATCH_ROWS:
            raise ValueError(f'collection limit must be between 1 and {BATCH_ROWS}')
        with self._transaction() as conn:
            row = conn.execute('SELECT id FROM roots WHERE id=? AND retired=1', (_root_id(root),)).fetchone()
        if row is None:
            return None
        root = row[0]
        path = self.root_path(root)
        if file_probe.path_is_symlink(path):
            raise SchemaMismatchError('Shared retrieval root ownership is unsafe.')
        if not file_probe.path_exists(path):
            # A previous collection may have removed the witness then died
            # before retiring its empty database row. Live references refuse it.
            with self._transaction() as conn:
                if conn.execute('SELECT 1 FROM root_objects WHERE root=? LIMIT 1', (root,)).fetchone():
                    raise SchemaMismatchError('Shared retrieval root ownership is missing.')
                self._remove_cursor(root)
                conn.execute('DELETE FROM roots WHERE id=? AND retired=1', (root,))
            return CollectionStep(0, 0, True)
        removed_bytes = 0
        committed = False
        try:
            with acquire_lease(path, exclusive=True, create=False) as witness:
                if witness.read() != self._witness(root):
                    raise SchemaMismatchError('Shared retrieval root ownership differs from its catalog.')
                with self._lock:
                    keys = self._reference_window(root, limit=limit)
                    if keys:
                        self._cursor(root, keys[-1])
                with self._transaction() as conn:
                    keys = _collection_batch(conn, root, keys)
                    conn.executemany('DELETE FROM root_objects WHERE root=? AND digest=?', ((root, key) for key in keys))
                    for key in keys:
                        if conn.execute('SELECT 1 FROM root_objects WHERE digest=? LIMIT 1', (key,)).fetchone() is None:
                            payload = conn.execute('SELECT length(data) FROM objects WHERE digest=?', (key,)).fetchone()
                            if payload is None:
                                raise SchemaMismatchError('Shared retrieval reference points to missing data.')
                            removed_bytes += payload[0]
                            conn.execute('DELETE FROM objects WHERE digest=?', (key,))
                    finished = conn.execute('SELECT 1 FROM root_objects WHERE root=? LIMIT 1', (root,)).fetchone() is None
                committed = True
            if finished:
                # The retired state rejects new users after the lease closes.
                # Keep the retry row until witness and cursor removal succeed.
                path.unlink(missing_ok=True)
                self._remove_cursor(root)
                with self._transaction() as conn:
                    conn.execute('DELETE FROM roots WHERE id=? AND retired=1', (root,))
        except Exception as exc:  # noqa: BLE001 - late resource failures must retain confirmed committed progress
            if not committed:
                raise
            return CollectionStep(len(keys), removed_bytes, False, exc)
        return CollectionStep(len(keys), removed_bytes, finished)

    def _cursor(self, root: str, value: bytes | None = None, *, withdrawals: bool = False) -> bytes:
        """Store two queue positions, never plaintext content fingerprints.

        Deleting/reusing that object can repeat or reorder inspection. The
        hint grants no deletion authority; each visit rechecks actual owners.
        """
        with self._lock:
            path = self.root_path(root).with_suffix('.cursor')
            try:
                stored = read_bounded_regular(path, max_bytes=16)
                positions = [int.from_bytes(stored[start:start + 8], 'big') for start in (0, 8)]
                if len(stored) != 16 or any(position > 2**63 - 1 for position in positions):
                    raise ValueError('invalid object position')
                row = self._conn.execute('SELECT digest FROM objects WHERE object_id=?', (positions[int(withdrawals)],)).fetchone()
                previous = row[0] if row is not None else b''
            except FileNotFoundError:
                positions = [0, 0]
                previous = b''
            except (OSError, ValueError) as exc:
                raise SchemaMismatchError('Shared retrieval collection cursor is unreadable or malformed.') from exc
            if value is not None:
                if not isinstance(value, bytes) or len(value) != 32:
                    raise ValueError('collection cursor must be a payload digest')
                row = self._conn.execute('SELECT object_id FROM objects WHERE digest=?', (value,)).fetchone()
                positions[int(withdrawals)] = row[0] if row is not None else 0
                if not any(positions):
                    path.unlink(missing_ok=True)
                else:
                    publish_bytes(path, b''.join(int(position).to_bytes(8, 'big') for position in positions),
                                  overwrite=True, owner_home=self.path.parent)
            return previous

    def _remove_cursor(self, root: str) -> None:
        self._cursor(root)  # Unknown or linked bookkeeping is retained for review.
        self.root_path(root).with_suffix('.cursor').unlink(missing_ok=True)

    def _reference_window(self, root: str, *, limit: int = BATCH_ROWS, pending: bool = False) -> list[bytes]:
        after = self._cursor(root)
        keys = []
        for relation in ('>', '<='):
            keys.extend(row[0] for row in self._conn.execute(
                f'SELECT digest FROM root_objects WHERE root=? AND digest{relation}? '
                + ('AND pending=1 ' if pending else '') + 'ORDER BY digest LIMIT ?',
                (root, after, limit - len(keys)),
            ))
        return keys

    def collection_candidates(self, *, limit: int = 8) -> list[str]:
        """The next bounded page of live, retired and unpublished root identities.

        The cursor commits before any root is inspected, so a busy or damaged
        root cannot starve later ones. Inspection belongs to the caller.
        """
        if type(limit) is not int or not 1 <= limit <= BATCH_ROWS:
            raise ValueError('invalid root inspection limit')
        with self._transaction() as conn:
            after = conn.execute('SELECT collection_cursor FROM catalog_identity WHERE id=1').fetchone()[0]
            roots = [r[0] for r in conn.execute(
                'SELECT id FROM roots WHERE id>? ORDER BY id LIMIT ?', (after, limit),
            )]
            # There is one witness per generation, never per payload. Bound
            # each pass and use the same cursor for abandoned allocations so
            # valid witnesses cannot permanently hide an orphan behind them.
            with os.scandir(self._root_directory) as entries:
                witnesses = nsmallest(limit, (
                    entry.name[:-5] for entry in entries
                    if len(entry.name) == 37 and entry.name.endswith('.lock')
                    and all(c in '0123456789abcdef' for c in entry.name[:-5])
                    and entry.name[:-5] > after
                ))
            candidates = sorted(set(roots) | set(witnesses))[:limit]
            # An empty page at the end is a cursor wrap, not proof that
            # cleanup has caught up. Revisit the first bounded window now.
            wrap = not candidates and bool(after)
            conn.execute('UPDATE catalog_identity SET collection_cursor=? WHERE id=1',
                         (candidates[-1] if candidates else '',))
        if wrap:
            return self.collection_candidates(limit=limit)
        return candidates

    def root_retired(self, root: str) -> bool | None:
        """Current catalog state; None identifies an unpublished/removed root."""
        with self._lock:
            row = self._conn.execute('SELECT retired FROM roots WHERE id=?', (_root_id(root),)).fetchone()
        return None if row is None else bool(row[0])

    def retire_orphan_witness(self, root: str) -> bool:
        """Give an idle unpublished witness the same durable retirement path."""
        path = self.root_path(root)
        if not file_probe.path_exists(path, follow_symlinks=False):
            return False
        if file_probe.path_is_symlink(path):
            raise SchemaMismatchError('Shared retrieval root ownership is unsafe.')
        with acquire_lease(path, exclusive=True, create=False) as witness:
            if witness.read() != self._witness(root):
                raise SchemaMismatchError('Abandoned retrieval ownership differs from its catalog.')
            with self._transaction() as conn:
                if conn.execute('SELECT 1 FROM roots WHERE id=?', (root,)).fetchone():
                    return False
                conn.execute('INSERT INTO roots(id,retired) VALUES(?,1)', (root,))
        return True

    def roots_protecting(self, path: Path) -> list[str]:
        """The roots that registered this descriptor path, whatever it now holds."""
        with self._lock:
            return [row[0] for row in self._conn.execute(
                'SELECT root FROM root_files WHERE path=?', (path_locator(Path(path), self.path.parent),),
            )]

    def reclaim_space(self, *, deadline: float | None = None):
        """Yield to active users; reclaim excess free pages in bounded SQL steps."""
        from daecore.disk_capacity import free_bytes
        from daecore.sqlite_space import reclaim_pages

        if not self._lock.acquire(blocking=False):
            raise LockHeldError('shared retrieval connection is in use')
        try:
            if self._closed or self._readonly:
                raise RuntimeError('shared retrieval catalog is not writable')
            if self._leases:
                raise LockHeldError('shared retrieval connection has active root users')
            try:
                available = free_bytes(self.path.parent)
            except OSError:
                available = None
            timeout = int(self._conn.execute('PRAGMA busy_timeout').fetchone()[0])
            checkpoint = int(self._conn.execute('PRAGMA wal_autocheckpoint').fetchone()[0])
            self._conn.execute('PRAGMA busy_timeout=0')
            self._conn.execute('PRAGMA wal_autocheckpoint=0')
            try:
                return reclaim_pages(self._conn, deadline=time.monotonic() + .1 if deadline is None else deadline,
                                     available_bytes=available)
            finally:
                self._conn.execute(f'PRAGMA busy_timeout={timeout}')
                self._conn.execute(f'PRAGMA wal_autocheckpoint={checkpoint}')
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


class Root:
    """Leased catalog membership; callers cannot use it after its context ends."""

    def __init__(self, catalog: SharedObjects, identity: str, exclusive: bool):
        self._catalog = catalog
        self.identity = identity
        self._exclusive = exclusive
        self._active = True
        self._document = None

    def _check(self) -> None:
        if not self._active:
            raise RuntimeError('retrieval root lease has ended')

    @contextmanager
    def track_acquisitions(self, operation: str) -> Iterator[None]:
        """Bind insertions by this connection to rollback, including triggers and reuse."""
        self._check()
        operation, root = _root_id(operation), _root_id(self.identity)
        entries = (('objects', 'object'), ('text_atoms', 'atom'), ('root_objects', 'membership'))
        with self._catalog._transaction() as conn:
            if not conn.execute("SELECT 1 FROM sqlite_schema WHERE name='publication_acquisitions'").fetchone():
                conn.execute(_ACQUISITIONS)
            for table, kind in entries:
                guard = f" WHEN NEW.root='{root}'" if table == 'root_objects' else ''
                conn.execute(f"CREATE TEMP TRIGGER track_{table} AFTER INSERT ON main.{table}{guard} BEGIN "
                             f"INSERT INTO publication_acquisitions VALUES('{operation}','{root}','{kind}',NEW.digest); END")

        try:
            yield
        finally:
            with self._catalog._transaction() as conn:
                for table, _ in entries:
                    conn.execute(f'DROP TRIGGER temp.track_{table}')

    @contextmanager
    def document_write(self):
        """Only the document's own text and payload batches can join this transaction."""
        self._check()
        with self._catalog._write_transaction():
            self._document = object()
            try:
                yield self._document
            finally:
                self._document = None

    @contextmanager
    def _payload_write(self, document):
        if document is None:
            with self._catalog._transaction() as conn:
                yield conn
        else:
            with self._catalog._lock:
                if document is not self._document:
                    raise RuntimeError('payload batch belongs to another or completed document')
                yield self._catalog._conn

    def put(self, payloads: Iterable[bytes], *, document=None) -> list[bytes]:
        """Save exact bytes and protect them together, in this batch or the enclosing document write."""
        self._check()
        rows = _window(payloads)
        if any(type(payload) is not bytes for payload in rows):
            raise TypeError('shared retrieval payloads must be bytes')
        with self._payload_write(document) as conn:
            return self._put(conn, rows)

    def _put(self, conn, rows: list[bytes], *, repaired: set[bytes] | None = None) -> list[bytes]:
        keys = [hashlib.sha256(payload).digest() for payload in rows]
        values = dict(zip(keys, rows, strict=True))
        if any(values[key] != value for key, value in zip(keys, rows, strict=True)):
            raise SchemaMismatchError('Shared retrieval payload content identities conflict.')
        if not keys:
            return keys
        placeholders = ','.join('?' for _ in values)
        found = dict(conn.execute(f'SELECT digest,data FROM objects WHERE digest IN ({placeholders})', list(values)))
        for key, prior in found.items():
            if prior == values[key]:
                continue
            if repaired is None:
                raise SchemaMismatchError('Shared retrieval payload differs from its content identity.')
            if hashlib.sha256(prior).digest() == key:
                raise SchemaMismatchError('Shared retrieval payload content identities conflict.')
            conn.execute('UPDATE objects SET data=? WHERE digest=?', (values[key], key))
            repaired.add(key)
        if repaired is not None:
            repaired.update(values.keys() - found.keys())
        conn.executemany('INSERT INTO objects(digest,data) VALUES(?,?)',
                         ((key, value) for key, value in values.items() if key not in found))
        conn.executemany('INSERT OR IGNORE INTO root_objects(root,digest) VALUES(?,?)',
                         ((self.identity, key) for key in values))
        return keys

    def repair(self, payload: bytes) -> tuple[bytes, bool]:
        """Restore damaged bytes to their existing content identity, never change it.

        This explicit repair is durable before the index transaction. Restoring
        bytes whose checksum failed benefits every retained generation; rolling
        back a metadata edit must not bring the corruption back.
        """
        return self.repair_many([payload])[payload]

    def repair_many(self, payloads: Iterable[bytes]) -> dict[bytes, tuple[bytes, bool]]:
        """Protect a writer's window in one commit, before it writes descriptor references."""
        self._check()
        rows = _window(payloads)
        if not rows:
            return {}
        if any(type(payload) is not bytes for payload in rows):
            raise TypeError('shared retrieval payloads must be bytes')
        repaired = set()
        with self._catalog._transaction() as conn:
            keys = self._put(conn, rows, repaired=repaired)
        return {payload: (key, key in repaired) for payload, key in zip(rows, keys, strict=True)}

    def texts(self, values: Iterable[str], *, document=None) -> list[tuple[int, str]]:
        """Allocate stable exact-text atoms shared by every generation."""
        self._check()
        rows = _window(values)
        if any(type(value) is not str for value in rows):
            raise TypeError('retrieval text must be a string')
        with self._payload_write(document) as conn:
            keys = self._put(conn, [value.encode('utf-8') for value in rows])
            if not keys:
                return []
            placeholders = ','.join('?' for _ in keys)
            query = f'SELECT digest,atom_id FROM text_atoms WHERE digest IN ({placeholders})'
            atoms = dict(conn.execute(query, keys))
            conn.executemany('INSERT INTO text_atoms(digest) VALUES(?)',
                             ((key,) for key in dict.fromkeys(keys) if key not in atoms))
            atoms.update(conn.execute(query, keys))
            return [(int(atoms[key]), key.hex()) for key in keys]

    def link(self, references: Iterable[bytes]) -> None:
        """Reuse existing bytes without reading or copying their payloads."""
        self.link_batches((references,))

    def link_batches(self, batches: Iterable[Iterable[bytes]]) -> None:
        """Protect a descriptor's references, reading one bounded window at a time.

        Windows share a transaction for up to ``_LINK_HOLD_SECONDS``. A missing reference rolls back its own
        transaction's links; links committed before it stay with the root until the root is collected, as with any
        interrupted root.
        """
        self._check()
        windows = (keys for keys in map(_reference_window, batches) if keys)
        keys = next(windows, None)
        while keys is not None:
            with self._catalog._transaction() as conn:
                release = time.monotonic() + _LINK_HOLD_SECONDS
                while keys is not None:
                    placeholders = ','.join('?' for _ in keys)
                    count = conn.execute(f'SELECT count(*) FROM objects WHERE digest IN ({placeholders})', keys).fetchone()[0]
                    if count != len(set(keys)):
                        raise SchemaMismatchError('Shared retrieval payload is missing; rebuild the search index.')
                    conn.execute('INSERT OR IGNORE INTO root_objects(root,digest) '
                                 f'SELECT ?,digest FROM objects WHERE digest IN ({placeholders})', (self.identity, *keys))
                    keys = next(windows, None)
                    if time.monotonic() >= release:
                        break
            if keys is not None:
                time.sleep(_LINK_YIELD_SECONDS)

    def read(self, references: Iterable[bytes]) -> list[bytes]:
        """Read a bounded batch in request order, refusing missing or corrupt bytes."""
        self._check()
        keys = _window(references)
        if not keys:
            return []
        if any(type(key) is not bytes or len(key) != 32 for key in keys):
            raise ValueError('invalid shared retrieval payload reference')
        placeholders = ','.join('?' for _ in keys)
        with self._catalog._lock:
            rows = self._catalog._conn.execute(
                'SELECT o.digest,o.data FROM objects o WHERE object_id IN ('
                'SELECT p.object_id FROM root_objects r JOIN objects p ON p.digest=r.digest '
                f'WHERE r.root=? AND r.digest IN ({placeholders})) ORDER BY object_id', (self.identity, *keys),
            ).fetchall()
        found = dict(rows)
        if set(found) != set(keys):
            raise SchemaMismatchError('Retrieval root references missing shared data; rebuild the search index.')
        if any(hashlib.sha256(payload).digest() != key for key, payload in found.items()):
            raise SchemaMismatchError('Shared retrieval payload failed its content identity check.')
        return [found[key] for key in keys]

    def pending(self) -> list[bytes]:
        """New protective references that may have outlived an interrupted write."""
        self._check()
        with self._catalog._lock:
            return self._catalog._reference_window(self.identity, pending=True)

    def collection_after(self) -> bytes:
        """Descriptor withdrawals share one circular order, separate from pending refs."""
        self._check()
        return self._catalog._cursor(self.identity, withdrawals=True)

    def settle(self, references: Iterable[bytes], *, retained: set[bytes],
               withdrawals: bool = False) -> tuple[int, list[bytes]]:
        """Budget, settle and return the exact keys safe to acknowledge.

        Selection shares the mutation transaction: another root cannot drop
        its reference between a cheap shared-body check and our deletion.
        """
        self._check()
        if not self._exclusive:
            raise RuntimeError('payload reclamation requires exclusive root ownership')
        keys = _window(references)
        if not retained.issubset(keys):
            raise ValueError('retained payloads must belong to the inspected batch')
        if keys:
            self._catalog._cursor(self.identity, keys[-1], withdrawals=withdrawals)
        removed = 0
        with self._catalog._transaction() as conn:
            keys = _collection_batch(conn, self.identity, keys, retained=retained)
            for key in keys:
                if key in retained:
                    if conn.execute('UPDATE root_objects SET pending=0 WHERE root=? AND digest=?', (self.identity, key)).rowcount != 1:
                        raise SchemaMismatchError('A retained generation is missing shared payload protection.')
                else:
                    removed += conn.execute('DELETE FROM root_objects WHERE root=? AND digest=?', (self.identity, key)).rowcount
                    if conn.execute('SELECT 1 FROM root_objects WHERE digest=? LIMIT 1', (key,)).fetchone() is None:
                        conn.execute('DELETE FROM objects WHERE digest=?', (key,))
        return removed, keys

    def protected_files(self) -> list[tuple[str, Path]]:
        """Each registered descriptor's stored locator and the path it names."""
        self._check()
        with self._catalog._lock:
            locators = [r[0] for r in self._catalog._conn.execute(
                'SELECT path FROM root_files WHERE root=?', (self.identity,),
            )]
        return [(locator, self._catalog.path.parent / locator) for locator in locators]

    def release_file(self, locator: str) -> None:
        """Withdraw one descriptor's protection under the exclusive lifetime lease."""
        self._check()
        if not self._exclusive:
            raise RuntimeError('descriptor release requires exclusive root ownership')
        with self._catalog._transaction() as conn:
            conn.execute('DELETE FROM root_files WHERE root=? AND path=?', (self.identity, locator))

    def protect_file(self, path: Path) -> None:
        """Register a generation or rollback descriptor before publishing it."""
        self._check()
        locator = path_locator(Path(path), self._catalog.path.parent)
        with self._catalog._transaction() as conn:
            conn.execute('INSERT OR IGNORE INTO root_files VALUES(?,?)', (self.identity, locator))

    def retire(self) -> None:
        """Only an exclusive lifetime lease may make this root collectible."""
        self._check()
        if not self._exclusive:
            raise RuntimeError('retrieval root retirement requires its exclusive lifetime lease')
        with self._catalog._transaction() as conn:
            if conn.execute('SELECT 1 FROM root_files WHERE root=? LIMIT 1', (self.identity,)).fetchone():
                raise RuntimeError('retrieval root still protects a generation or rollback file')
            conn.execute('UPDATE roots SET retired=1 WHERE id=?', (self.identity,))
        self._active = False
