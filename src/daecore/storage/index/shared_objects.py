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
from heapq import nsmallest
from itertools import islice
from pathlib import Path

from daecore._atomic_file import publish_bytes
from daecore._exclusive_lock import LockHeldError, acquire_lease
from daecore.storage.database.encrypted import DB_ERRORS, EncryptedDbUnavailable, open_encrypted_db
from daecore.storage.index.profiles import SchemaMismatchError

_BATCH_ROWS = 512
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


@dataclass(frozen=True)
class CollectionStep:
    references_removed: int
    payload_bytes_removed: int
    root_removed: bool


@dataclass(frozen=True)
class ReconciledRoots:
    retired: int
    references_removed: int
    references_checked: int
    failures: tuple[tuple[Path, str], ...] = ()


def catalog_witness(path: Path) -> bytes:
    return f'shared retrieval catalog:{path.name}\n'.encode()


def _root_id(value: str) -> str:
    if not isinstance(value, str) or len(value) != 32 or any(c not in '0123456789abcdef' for c in value):
        raise ValueError('invalid retrieval root identity')
    return value


def _window(values: Iterable) -> list:
    result = list(islice(values, _BATCH_ROWS + 1))
    if len(result) > _BATCH_ROWS:
        raise ValueError(f'shared payload operations accept at most {_BATCH_ROWS} entries per batch')
    return result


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

    def __init__(self, path: Path, key: bytes, *, create: bool = False, readonly: bool = False):
        if create and readonly:
            raise ValueError('a read-only catalog cannot initialize shared storage')
        self.path = Path(path).resolve()
        self._lock = threading.RLock()
        self._closed = False
        self._leases = 0
        self._readonly = readonly
        self._root_directory = self.path.with_name(self.path.name + '.roots')
        self._lifetime = ExitStack()
        existed = self.path.is_file()
        if not create and not existed:
            raise SchemaMismatchError('Shared retrieval data is missing; rebuild the search index.')
        if create and not existed:
            self._root_directory.mkdir()
            publish_bytes(self._root_directory / 'catalog.lock', catalog_witness(self.path),
                          overwrite=False, owner_home=self.path.parent)
        try:
            control = self._root_directory / 'catalog.lock'
            if self._root_directory.is_symlink() or control.is_symlink():
                raise SchemaMismatchError('Shared retrieval catalog ownership is unsafe.')
            try:
                held = self._lifetime.enter_context(acquire_lease(control, exclusive=False, create=False))
            except FileNotFoundError as exc:
                raise SchemaMismatchError('Shared retrieval catalog layout or ownership is missing.') from exc
            if held.read() != catalog_witness(self.path) or (existed and not self.path.is_file()):
                raise SchemaMismatchError('Shared retrieval catalog ownership changed; reopen the current generation.')
            self._conn = open_encrypted_db(self.path, key, durability='full',
                                           mode='recovery-ro' if readonly else 'active')
            self._lifetime.callback(self._conn.close)
            from daecore.storage.database.read_pool import PAYLOAD_PAGE_CACHE_KIB

            self._conn.execute(f'PRAGMA cache_size=-{PAYLOAD_PAGE_CACHE_KIB}')
            self._conn.create_function('daecore_payload_hash', 1, lambda value: hashlib.sha256(value).digest(), deterministic=True)
            self._conn.execute('PRAGMA busy_timeout=5000')
            self._conn.execute('PRAGMA foreign_keys=ON')
            empty = self._conn.execute("SELECT 1 FROM sqlite_master WHERE name NOT LIKE 'sqlite_%' LIMIT 1").fetchone() is None
            if empty and create:
                self._conn.execute('PRAGMA auto_vacuum=INCREMENTAL')
                # SQLCipher has already initialized its encrypted header. An
                # empty-database vacuum installs SQLite's pointer map before
                # any payload exists; later reclamation stays incremental.
                self._conn.execute('VACUUM')
            self._conn.execute('BEGIN' if readonly else 'BEGIN IMMEDIATE')
            names = {r[0] for r in self._conn.execute("SELECT name FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'")}
            if not names and create:
                self._root_directory.mkdir(exist_ok=True)
                for statement in _DDL:
                    self._conn.execute(statement)
                self._conn.execute('INSERT INTO catalog_identity(id,identity) VALUES(1,?)',
                                   (uuid.uuid4().hex,))
            elif not names:
                raise SchemaMismatchError('Shared retrieval catalog is empty; rebuild the search index.')
            from daecore.sqlite_identity import sql_contract_tokens

            expected_names = {sql_contract_tokens(statement)[2] for statement in _DDL}
            actual_names = {r[0] for r in self._conn.execute("SELECT name FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'")}
            if actual_names != expected_names:
                raise SchemaMismatchError('Shared retrieval catalog layout is invalid; rebuild the search index.')
            for statement in _DDL:
                expected = sql_contract_tokens(statement)
                row = self._conn.execute('SELECT sql FROM sqlite_master WHERE name=?', (expected[2],)).fetchone()
                if row is None or sql_contract_tokens(row[0]) != expected:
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
            if (self._root_directory.is_symlink() or not self._root_directory.is_dir()
                    or getattr(self._root_directory.lstat(), 'st_file_attributes', 0) & 0x400):
                raise SchemaMismatchError('Shared retrieval root ownership is missing or unsafe.')
        except BaseException:
            self._lifetime.close()
            raise

    @contextmanager
    def _transaction(self):
        with self._lock:
            if self._closed:
                raise RuntimeError('shared retrieval catalog is closed')
            if self._readonly:
                raise RuntimeError('shared retrieval catalog is read-only')
            self._conn.execute('BEGIN IMMEDIATE')
            try:
                yield self._conn
                self._conn.commit()
            except BaseException as exc:
                try:
                    self._conn.rollback()
                except Exception as cleanup:  # noqa: BLE001 untriaged
                    exc.add_note(f'Shared catalog rollback also failed: {cleanup}')
                raise

    def _root_path(self, root: str) -> Path:
        return self._root_directory / (_root_id(root) + '.lock')

    def _witness(self, root: str) -> bytes:
        return f'{self.identity}:{root}\n'.encode('ascii')

    @contextmanager
    def create_root(self, descriptor: Path | None = None) -> Iterator[Root]:
        """Publish ownership with its lease already held, before any payload write.

        The lease closes the creation-versus-collection race. A descriptor is
        registered in the same commit, so interrupted creation is discoverable.
        """
        root = uuid.uuid4().hex
        path = self._root_path(root)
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
    def root(self, root: str, *, exclusive: bool = False) -> Iterator[Root]:
        """Bind an actual lifetime lease before reading or changing membership."""
        path = self._root_path(root)
        if path.is_symlink():
            raise SchemaMismatchError('Shared retrieval root ownership is unsafe.')
        try:
            with ExitStack() as lease:
                deadline = time.monotonic() + 5.0
                while True:
                    try:
                        witness = lease.enter_context(acquire_lease(path, exclusive=exclusive, create=False))
                        break
                    except LockHeldError:
                        if exclusive or time.monotonic() >= deadline:
                            raise
                        time.sleep(0.01)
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

    def collect(self, *, limit: int = _BATCH_ROWS) -> CollectionStep | None:
        """Release one bounded batch belonging to an explicitly retired root.

        Return None when no retired root remains. The inverse index checks
        remaining owners; no full-catalog mark scan runs per batch. A failed
        ownership-file deletion keeps the retired row as a retry anchor.
        """
        if type(limit) is not int or not 1 <= limit <= _BATCH_ROWS:
            raise ValueError(f'collection limit must be between 1 and {_BATCH_ROWS}')
        with self._transaction() as conn:
            row = conn.execute('SELECT id FROM roots WHERE retired=1 ORDER BY id LIMIT 1').fetchone()
        if row is None:
            return None
        root = row[0]
        path = self._root_path(root)
        if path.is_symlink():
            raise SchemaMismatchError('Shared retrieval root ownership is unsafe.')
        if not path.exists():
            # A previous collection may have removed the witness then died
            # before retiring its empty database row. Live references refuse it.
            with self._transaction() as conn:
                if conn.execute('SELECT 1 FROM root_objects WHERE root=? LIMIT 1', (root,)).fetchone():
                    raise SchemaMismatchError('Shared retrieval root ownership is missing.')
                conn.execute('DELETE FROM roots WHERE id=? AND retired=1', (root,))
            return CollectionStep(0, 0, True)
        removed_bytes = 0
        with acquire_lease(path, exclusive=True, create=False) as witness:
            if witness.read() != self._witness(root):
                raise SchemaMismatchError('Shared retrieval root ownership differs from its catalog.')
            with self._transaction() as conn:
                keys = [r[0] for r in conn.execute(
                    'SELECT digest FROM root_objects WHERE root=? ORDER BY digest LIMIT ?', (root, limit),
                )]
                conn.executemany('DELETE FROM root_objects WHERE root=? AND digest=?', ((root, key) for key in keys))
                for key in keys:
                    if conn.execute('SELECT 1 FROM root_objects WHERE digest=? LIMIT 1', (key,)).fetchone() is None:
                        payload = conn.execute('SELECT length(data) FROM objects WHERE digest=?', (key,)).fetchone()
                        if payload is None:
                            raise SchemaMismatchError('Shared retrieval reference points to missing data.')
                        removed_bytes += payload[0]
                        conn.execute('DELETE FROM objects WHERE digest=?', (key,))
                finished = conn.execute('SELECT 1 FROM root_objects WHERE root=? LIMIT 1', (root,)).fetchone() is None
        if finished:
            # The retired state rejects new users even after the exclusive
            # handle closes. Keep the row until unlink really succeeds.
            path.unlink(missing_ok=True)
            with self._transaction() as conn:
                conn.execute('DELETE FROM roots WHERE id=? AND retired=1', (root,))
        return CollectionStep(len(keys), removed_bytes, finished)

    def reconcile_files(self, key: bytes, *, limit: int = 8) -> ReconciledRoots:
        """Retire removed/replaced descriptors, bounded and fair across busy roots.

        All metadata copies register a root before publication. An exclusive
        root lease proves there is no writer preparing its binding or reader
        still using it. Unreadable descriptors retain their protection and
        report the failure; they are never inferred to be empty.
        """
        if type(limit) is not int or not 1 <= limit <= _BATCH_ROWS:
            raise ValueError('invalid root inspection limit')
        with self._transaction() as conn:
            after = conn.execute('SELECT collection_cursor FROM catalog_identity WHERE id=1').fetchone()[0]
            roots = [r[0] for r in conn.execute(
                'SELECT id FROM roots WHERE retired=0 AND id>? ORDER BY id LIMIT ?', (after, limit),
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
            roots = []
            for identity in candidates:
                row = conn.execute('SELECT retired FROM roots WHERE id=?', (identity,)).fetchone()
                if row is not None:
                    if not row[0]:
                        roots.append(identity)
                    continue
                path = self._root_path(identity)
                if path.is_symlink():
                    raise SchemaMismatchError('Shared retrieval root ownership is unsafe.')
                with acquire_lease(path, exclusive=True, create=False) as witness:
                    if witness.read() != self._witness(identity):
                        raise SchemaMismatchError('Abandoned retrieval ownership differs from its catalog.')
                path.unlink()
            conn.execute('UPDATE catalog_identity SET collection_cursor=? WHERE id=1',
                         (candidates[-1] if candidates else '',))
        if wrap:
            return self.reconcile_files(key, limit=limit)
        retired = 0
        removed = checked = 0
        failures = []
        for identity in roots:
            failed_path = self._root_path(identity)
            try:
                with self.root(identity, exclusive=True) as root:
                    descriptors = []
                    with self._lock:
                        locators = [r[0] for r in self._conn.execute(
                            'SELECT path FROM root_files WHERE root=?', (identity,),
                        )]
                    for locator in locators:
                        descriptor = self.path.parent / locator
                        failed_path = descriptor
                        try:
                            descriptor.lstat()
                        except FileNotFoundError:
                            binding = None
                        else:
                            if descriptor.is_symlink():
                                raise SchemaMismatchError('Shared retrieval descriptor is a symbolic link.')
                            connection = open_encrypted_db(descriptor, key, mode='recovery-ro')
                            try:
                                table = connection.execute("SELECT 1 FROM sqlite_master WHERE name='shared_payloads'").fetchone()
                                binding = connection.execute('SELECT catalog_identity,root FROM shared_payloads WHERE id=1').fetchone() if table else None
                                if binding is None:
                                    tables = {r[0] for r in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                                    populated = any(
                                        name in tables and connection.execute(f'SELECT 1 FROM {name} LIMIT 1').fetchone()
                                        for name in ('chunks', 'chunk_parents', 'search_atoms', 'vec_chunks', 'lexical_pages')
                                    )
                                    if populated:
                                        raise SchemaMismatchError('A populated generation lost its shared binding; its payloads remain protected.')
                                elif tuple(binding) != (self.identity, identity):
                                    from daecore.storage.index.payloads import IndexPayloads

                                    # A damaged binding is not proof that a
                                    # different, valid owner replaced this root.
                                    with IndexPayloads(connection, descriptor, key, readonly=True):
                                        pass
                            finally:
                                connection.close()
                        if binding is None or tuple(binding) != (self.identity, identity):
                            with self._transaction() as conn:
                                conn.execute('DELETE FROM root_files WHERE root=? AND path=?', (identity, locator))
                        else:
                            descriptors.append(descriptor)
                    # An unpublished root has no descriptor. The exclusive lease
                    # also proves that its creator is no longer preparing one.
                    with self._lock:
                        retained = self._conn.execute('SELECT 1 FROM root_files WHERE root=? LIMIT 1', (identity,)).fetchone()
                    if retained is None:
                        root.retire()
                        retired += 1
                    else:
                        from daecore.storage.index.shared_generations import sweep_retained_root

                        released, inspected = sweep_retained_root(root, descriptors, key)
                        removed += released
                        checked += inspected
            except LockHeldError:
                continue
            except (OSError, SchemaMismatchError, EncryptedDbUnavailable, *DB_ERRORS) as exc:
                failures.append((failed_path, str(exc)))
        return ReconciledRoots(retired, removed, checked, tuple(failures))

    def reclaim_space(self, *, pages: int = 256) -> None:
        """Return freed pages to the filesystem without copying the catalog."""
        if type(pages) is not int or not 1 <= pages <= 4096:
            raise ValueError('invalid shared-storage vacuum budget')
        with self._lock:
            if self._closed or self._readonly:
                raise RuntimeError('shared retrieval catalog is not writable')
            self._conn.execute(f'PRAGMA incremental_vacuum({pages})').fetchall()
            self._conn.execute('PRAGMA wal_checkpoint(PASSIVE)').fetchone()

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

    def _check(self) -> None:
        if not self._active:
            raise RuntimeError('retrieval root lease has ended')

    def put(self, payloads: Iterable[bytes]) -> list[bytes]:
        """Save exact bytes and protect them in one power-loss-durable commit."""
        self._check()
        rows = _window(payloads)
        if any(type(payload) is not bytes for payload in rows):
            raise TypeError('shared retrieval payloads must be bytes')
        with self._catalog._transaction() as conn:
            return self._put(conn, rows)

    def _put(self, conn, rows: list[bytes]) -> list[bytes]:
        keys = [hashlib.sha256(payload).digest() for payload in rows]
        values = dict(zip(keys, rows, strict=True))
        if any(values[key] != value for key, value in zip(keys, rows, strict=True)):
            raise SchemaMismatchError('Shared retrieval payload content identities conflict.')
        if not keys:
            return keys
        placeholders = ','.join('?' for _ in values)
        found = dict(conn.execute(f'SELECT digest,data FROM objects WHERE digest IN ({placeholders})', list(values)))
        if any(found[key] != values[key] for key in found):
            raise SchemaMismatchError('Shared retrieval payload differs from its content identity.')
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
        self._check()
        if type(payload) is not bytes:
            raise TypeError('shared retrieval payloads must be bytes')
        key = hashlib.sha256(payload).digest()
        with self._catalog._transaction() as conn:
            row = conn.execute('SELECT data FROM objects WHERE digest=?', (key,)).fetchone()
            changed = row is None or row[0] != payload
            if row is None:
                conn.execute('INSERT INTO objects(digest,data) VALUES(?,?)', (key, payload))
            elif row[0] != payload:
                if hashlib.sha256(row[0]).digest() == key:
                    raise SchemaMismatchError('Shared retrieval payload content identities conflict.')
                conn.execute('UPDATE objects SET data=? WHERE digest=?', (payload, key))
            conn.execute('INSERT OR IGNORE INTO root_objects(root,digest) VALUES(?,?)', (self.identity, key))
        return key, changed

    def texts(self, values: Iterable[str]) -> list[tuple[int, str]]:
        """Allocate stable exact-text atoms shared by every generation."""
        self._check()
        rows = _window(values)
        if any(type(value) is not str for value in rows):
            raise TypeError('retrieval text must be a string')
        with self._catalog._transaction() as conn:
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
        self._check()
        keys = _window(references)
        if any(type(key) is not bytes or len(key) != 32 for key in keys):
            raise ValueError('invalid shared retrieval payload reference')
        if not keys:
            return
        with self._catalog._transaction() as conn:
            placeholders = ','.join('?' for _ in keys)
            count = conn.execute(f'SELECT count(*) FROM objects WHERE digest IN ({placeholders})', keys).fetchone()[0]
            if count != len(set(keys)):
                raise SchemaMismatchError('Shared retrieval payload is missing; rebuild the search index.')
            conn.execute('INSERT OR IGNORE INTO root_objects(root,digest) '
                         f'SELECT ?,digest FROM objects WHERE digest IN ({placeholders})', (self.identity, *keys))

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
            return [row[0] for row in self._catalog._conn.execute(
                'SELECT digest FROM root_objects WHERE root=? AND pending=1 ORDER BY digest LIMIT ?',
                (self.identity, _BATCH_ROWS),
            )]

    def settle(self, references: Iterable[bytes], *, retained: set[bytes]) -> int:
        """Resolve a batch proved against durable, exclusively leased metadata."""
        self._check()
        if not self._exclusive:
            raise RuntimeError('payload reclamation requires exclusive root ownership')
        keys = _window(references)
        if not retained.issubset(keys):
            raise ValueError('retained payloads must belong to the inspected batch')
        removed = 0
        with self._catalog._transaction() as conn:
            for key in keys:
                if key in retained:
                    if conn.execute('UPDATE root_objects SET pending=0 WHERE root=? AND digest=?', (self.identity, key)).rowcount != 1:
                        raise SchemaMismatchError('A retained generation is missing shared payload protection.')
                else:
                    removed += conn.execute('DELETE FROM root_objects WHERE root=? AND digest=?', (self.identity, key)).rowcount
                    if conn.execute('SELECT 1 FROM root_objects WHERE digest=? LIMIT 1', (key,)).fetchone() is None:
                        conn.execute('DELETE FROM objects WHERE digest=?', (key,))
        return removed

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
