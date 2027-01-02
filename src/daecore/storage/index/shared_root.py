"""One leased root of the shared payload catalog: what its generation reads, writes and protects."""
from __future__ import annotations

import hashlib
import time
from collections.abc import Collection, Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from daecore.storage.index import shared_collection
from daecore.storage.index.errors import SchemaMismatchError
from daecore.storage.index.shared_layout import (
    ACQUISITIONS,
    BATCH_ROWS,
    bounded_window,
    path_locator,
    reference_window,
    root_id,
)

if TYPE_CHECKING:
    from daecore.storage.index.shared_objects import SharedObjects

# Protecting a large index's payloads takes a minute or more, while other catalog writers wait at most 5 s for the write
# lock. Entries therefore share one commit for at most the hold, then the lock stays free for longer than SQLite's
# longest busy-retry step (100 ms), so a waiting writer gets its turn.
_SHARE_HOLD_SECONDS = 1.0
_SHARE_YIELD_SECONDS = 0.15
_SHARE_ROWS = 4096
_PAST_EVERY_REFERENCE = b'\xff' * 33
# Both read the index over payloads: a new entry changes its pages anyway, so no other page is read from the disk.
_SHARE_EDGE = ('SELECT digest FROM root_objects INDEXED BY object_roots WHERE digest>? AND root=? '
               'ORDER BY digest LIMIT 1 OFFSET ?')
_SHARE_ENTRIES = (
    'INSERT OR IGNORE INTO root_objects(root,digest,pending) SELECT ?,r.digest,EXISTS('
    'SELECT 1 FROM root_objects p INDEXED BY pending_root_objects WHERE p.root=? AND p.digest=r.digest AND p.pending=1) '
    'FROM root_objects r INDEXED BY object_roots WHERE r.digest>? AND r.digest<=? AND r.root=?'
)
MOST_PLACES = 2 * BATCH_ROWS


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

    def end(self) -> None:
        """Refuse every later use. The catalog ends a root together with its lease."""
        self._active = False

    def _require_exclusive(self, refusal: str) -> None:
        self._check()
        if not self._exclusive:
            raise RuntimeError(refusal)

    @contextmanager
    def track_acquisitions(self, operation: str) -> Iterator[None]:
        """Bind insertions by this connection to rollback, including triggers and reuse."""
        self._check()
        operation, root = root_id(operation), root_id(self.identity)
        entries = (('objects', 'object'), ('text_atoms', 'atom'), ('root_objects', 'membership'))
        with self._catalog._transaction() as conn:
            if not conn.execute("SELECT 1 FROM sqlite_schema WHERE name='publication_acquisitions'").fetchone():
                conn.execute(ACQUISITIONS)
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
        rows = _payload_window(payloads)
        with self._payload_write(document) as conn:
            return self._put(conn, rows)

    def _put(self, conn, rows: list[bytes], *, repaired: set[bytes] | None = None) -> list[bytes]:
        keys = [hashlib.sha256(payload).digest() for payload in rows]
        values = dict(zip(keys, rows, strict=True))
        if any(values[key] != value for key, value in zip(keys, rows, strict=True)):
            raise SchemaMismatchError('Shared retrieval payload content identities conflict.')
        if not keys:
            return keys
        found = dict(conn.execute(f'SELECT digest,data FROM objects WHERE digest IN ({_marks(values)})', list(values)))
        for key, prior in found.items():
            if prior != values[key]:
                _repair_damaged(conn, key, prior, values[key], repaired)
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
        rows = _payload_window(payloads)
        if not rows:
            return {}
        repaired = set()
        with self._catalog._transaction() as conn:
            keys = self._put(conn, rows, repaired=repaired)
        return {payload: (key, key in repaired) for payload, key in zip(rows, keys, strict=True)}

    def texts(self, values: Iterable[str], *, document=None) -> list[tuple[int, str]]:
        """Allocate stable exact-text atoms shared by every generation."""
        self._check()
        rows = bounded_window(values)
        if any(type(value) is not str for value in rows):
            raise TypeError('retrieval text must be a string')
        with self._payload_write(document) as conn:
            keys = self._put(conn, [value.encode('utf-8') for value in rows])
            if not keys:
                return []
            query = f'SELECT digest,atom_id FROM text_atoms WHERE digest IN ({_marks(keys)})'
            atoms = dict(conn.execute(query, keys))
            conn.executemany('INSERT INTO text_atoms(digest) VALUES(?)',
                             ((key,) for key in dict.fromkeys(keys) if key not in atoms))
            atoms.update(conn.execute(query, keys))
            return [(int(atoms[key]), key.hex()) for key in keys]

    def link(self, references: Iterable[bytes]) -> None:
        """Reuse existing bytes without reading or copying their payloads."""
        self._check()
        keys = reference_window(references)
        if not keys:
            return
        with self._catalog._transaction() as conn:
            count = conn.execute(f'SELECT count(*) FROM objects WHERE digest IN ({_marks(keys)})', keys).fetchone()[0]
            if count != len(set(keys)):
                raise SchemaMismatchError('Shared retrieval payload is missing; rebuild the search index.')
            conn.execute('INSERT OR IGNORE INTO root_objects(root,digest) '
                         f'SELECT ?,digest FROM objects WHERE digest IN ({_marks(keys)})', (self.identity, *keys))

    def share_protection(self, source: str) -> None:
        """Protect every payload that another leased root protects, in turns that let other writers in.

        An interrupted copy leaves its entries with this root until the root is collected.
        """
        self._check()
        # Each payload already passed this check for the other root, whose lease keeps the payload. Repeating it
        # would read one more page of the lookup table for most entries.
        self._check_references(False)
        try:
            after: bytes | None = b''
            while (after := self._share_turn(source, after)) is not None:
                time.sleep(_SHARE_YIELD_SECONDS)
        finally:
            self._check_references(True)

    def _check_references(self, wanted: bool) -> None:
        with self._catalog._lock:
            self._catalog._conn.execute(f'PRAGMA foreign_keys={"ON" if wanted else "OFF"}')

    def _share_turn(self, source: str, after: bytes) -> bytes | None:
        """Copy entries for one hold of the write lock. Returns the last payload copied, or None at the end."""
        with self._catalog._transaction() as conn:
            release = time.monotonic() + _SHARE_HOLD_SECONDS
            while True:
                edge = conn.execute(_SHARE_EDGE, (after, source, _SHARE_ROWS - 1)).fetchone()
                last = _PAST_EVERY_REFERENCE if edge is None else edge[0]
                conn.execute(_SHARE_ENTRIES, (self.identity, source, after, last, source))
                if edge is None:
                    return None
                after = last
                if time.monotonic() >= release:
                    return after

    def read(self, references: Iterable[bytes]) -> list[bytes]:
        """Read a bounded batch in request order, refusing missing or corrupt bytes."""
        self._check()
        keys = reference_window(references)
        if not keys:
            return []
        with self._catalog._lock:
            rows = self._catalog._conn.execute(
                'SELECT o.digest,o.data FROM objects o WHERE object_id IN ('
                'SELECT p.object_id FROM root_objects r JOIN objects p ON p.digest=r.digest '
                f'WHERE r.root=? AND r.digest IN ({_marks(keys)})) ORDER BY object_id', (self.identity, *keys),
            ).fetchall()
        found = _sound(rows)
        if set(found) != set(keys):
            raise SchemaMismatchError('Retrieval root references missing shared data; rebuild the search index.')
        return [found[key] for key in keys]

    def places(self, references: Iterable[bytes]) -> dict[bytes, int]:
        """Where the payloads lie in the file, for a caller that then reads many of them in that order.

        A missing payload is left out. A place holds only while this root is leased.
        """
        self._check()
        keys = reference_window(references)
        with self._catalog._lock:
            return dict(self._catalog._conn.execute(
                f'SELECT digest,object_id FROM objects WHERE digest IN ({_marks(keys)})', keys))

    def read_places(self, places: Iterable[int]) -> dict[bytes, bytes]:
        """The payloads at these places by their references, refusing corrupt bytes."""
        self._check()
        keys = bounded_window(places)
        with self._catalog._lock:
            rows = self._catalog._conn.execute(
                f'SELECT digest,data FROM objects WHERE object_id IN ({_marks(keys)}) ORDER BY object_id', keys).fetchall()
        return _sound(rows)

    def read_between(self, first: int, last: int, *, length: int, wanted: Collection[bytes]) -> dict[bytes, bytes]:
        """The wanted payloads from one place to another, all of one length, so the body of a longer one is never read."""
        self._check()
        if last - first > MOST_PLACES:
            raise ValueError(f'one read covers at most {MOST_PLACES} places')
        with self._catalog._lock:
            rows = self._catalog._conn.execute(
                'SELECT digest,data FROM objects WHERE object_id BETWEEN ? AND ? AND length(data)=?',
                (first, last, length)).fetchall()
        return _sound(row for row in rows if row[0] in wanted)

    def pending(self) -> list[bytes]:
        """New protective references that may have outlived an interrupted write."""
        self._check()
        return shared_collection.pending_references(self._catalog, self.identity)

    def collection_after(self) -> bytes:
        """Descriptor withdrawals share one circular order, separate from pending refs."""
        self._check()
        return shared_collection.cursor(self._catalog, self.identity, withdrawals=True)

    def settle(self, references: Iterable[bytes], *, retained: set[bytes],
               withdrawals: bool = False) -> tuple[int, list[bytes]]:
        """Release the references not retained, and return the exact keys safe to acknowledge."""
        self._require_exclusive('payload reclamation requires exclusive root ownership')
        return shared_collection.settle_references(self._catalog, self.identity, references,
                                                   retained=retained, withdrawals=withdrawals)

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
        self._require_exclusive('descriptor release requires exclusive root ownership')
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
        self._require_exclusive('retrieval root retirement requires its exclusive lifetime lease')
        with self._catalog._transaction() as conn:
            if conn.execute('SELECT 1 FROM root_files WHERE root=? LIMIT 1', (self.identity,)).fetchone():
                raise RuntimeError('retrieval root still protects a generation or rollback file')
            conn.execute('UPDATE roots SET retired=1 WHERE id=?', (self.identity,))
        self._active = False


def _payload_window(payloads: Iterable[bytes]) -> list[bytes]:
    rows = bounded_window(payloads)
    if any(type(payload) is not bytes for payload in rows):
        raise TypeError('shared retrieval payloads must be bytes')
    return rows


def _sound(rows: Iterable[tuple[bytes, bytes]]) -> dict[bytes, bytes]:
    found = dict(rows)
    if any(hashlib.sha256(payload).digest() != key for key, payload in found.items()):
        raise SchemaMismatchError('Shared retrieval payload failed its content identity check.')
    return found


def _marks(values) -> str:
    return ','.join('?' for _ in values)


def _repair_damaged(conn, key: bytes, prior: bytes, value: bytes, repaired: set[bytes] | None) -> None:
    if repaired is None:
        raise SchemaMismatchError('Shared retrieval payload differs from its content identity.')
    if hashlib.sha256(prior).digest() == key:
        raise SchemaMismatchError('Shared retrieval payload content identities conflict.')
    conn.execute('UPDATE objects SET data=? WHERE digest=?', (value, key))
    repaired.add(key)
