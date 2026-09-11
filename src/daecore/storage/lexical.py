"""Transactional lexical components stored as pages in the encrypted index.

Native indexing runs before the owning SQLite commit. Its files, live term
counts, and source changes commit or roll back together; no external directory
or second encryption protocol participates in publication.
"""
from __future__ import annotations

import json
from collections import Counter, OrderedDict
from contextlib import nullcontext
from functools import cache
from threading import RLock

from daecore.storage.profiles import SchemaMismatchError

PAGE_BYTES = 65536
BLOCK_ROWS = 65536
WRITER_BYTES = 32 << 20
BATCH_ROWS = 512
PAGE_CACHE_BYTES = 2 << 20

DDL = (
    'CREATE TABLE IF NOT EXISTS lexical_files (name TEXT PRIMARY KEY, length INTEGER NOT NULL CHECK(length>=0), '
    'complete INTEGER NOT NULL CHECK(complete IN (0,1))) WITHOUT ROWID',
    'CREATE TABLE IF NOT EXISTS lexical_pages (name TEXT NOT NULL, page INTEGER NOT NULL CHECK(page>=0), '
    'data BLOB NOT NULL CHECK(typeof(data)=\'blob\' AND length(data)<=65536), PRIMARY KEY(name,page)) WITHOUT ROWID',
    'CREATE TABLE IF NOT EXISTS lexical_documents (atom_id INTEGER PRIMARY KEY, tokens INTEGER NOT NULL CHECK(tokens>=0))',
    'CREATE TABLE IF NOT EXISTS lexical_terms (term TEXT PRIMARY KEY, documents INTEGER NOT NULL CHECK(documents>0)) WITHOUT ROWID',
    'CREATE TABLE IF NOT EXISTS lexical_pending (atom_id INTEGER PRIMARY KEY, content TEXT NOT NULL, '
    'deleted INTEGER NOT NULL CHECK(deleted IN (0,1)))',
    'CREATE TABLE IF NOT EXISTS lexical_state (id INTEGER PRIMARY KEY CHECK(id=1), revision INTEGER NOT NULL, '
    'documents INTEGER NOT NULL CHECK(documents>=0), tokens INTEGER NOT NULL CHECK(tokens>=0))',
    'CREATE TABLE IF NOT EXISTS lexical_blocks (block INTEGER PRIMARY KEY, documents INTEGER NOT NULL CHECK(documents>0))',
)

INSERT_BODY = ('INSERT INTO lexical_pending VALUES(NEW.atom_id,NEW.content,0) '
               'ON CONFLICT(atom_id) DO UPDATE SET content=excluded.content,deleted=0;')
DELETE_BODY = ('INSERT INTO lexical_pending VALUES(OLD.atom_id,OLD.content,1) '
               'ON CONFLICT(atom_id) DO UPDATE SET content=excluded.content,deleted=1;')


def initialize(conn) -> None:
    for statement in DDL:
        conn.execute(statement)
    conn.execute('INSERT INTO lexical_state SELECT 1,0,0,0 WHERE NOT EXISTS (SELECT 1 FROM lexical_state)')


def _native():
    from daecore_core import _native as module

    if module.BLOCK_ROWS != BLOCK_ROWS:
        raise RuntimeError('Native keyword block geometry differs from Daecore; reinstall the matching package.')
    return module


def tokenizer(conn):
    module = _native()
    return module.open_tokenizer(conn, module.__file__)


def read_state(conn) -> tuple[int, int, int]:
    """A published lexical snapshot has no unfinished source or file changes."""
    if conn.execute('SELECT 1 FROM lexical_pending LIMIT 1').fetchone() is not None:
        raise SchemaMismatchError('Index contains unpublished lexical changes; run `daecore refresh --all`.')
    if conn.execute('SELECT 1 FROM lexical_files WHERE complete=0 LIMIT 1').fetchone() is not None:
        raise SchemaMismatchError('Index contains unfinished lexical files; run `daecore refresh --all`.')
    row = conn.execute('SELECT revision,documents,tokens FROM lexical_state WHERE id=1').fetchone()
    if row is None:
        raise SchemaMismatchError('Index lexical state is missing; run `daecore refresh --all`.')
    blocks = conn.execute('SELECT coalesce(sum(documents),0) FROM lexical_blocks').fetchone()[0]
    if blocks != row[1]:
        raise SchemaMismatchError('Index keyword block counts are incomplete; run `daecore refresh --all`.')
    return tuple(map(int, row))


def _verify_blocks(conn) -> None:
    expected = list(conn.execute(
        'SELECT atom_id / ?, count(*) FROM lexical_documents GROUP BY atom_id / ? ORDER BY 1',
        (BLOCK_ROWS, BLOCK_ROWS),
    ))
    actual = list(conn.execute('SELECT block,documents FROM lexical_blocks ORDER BY block'))
    if [tuple(row) for row in actual] != [tuple(row) for row in expected]:
        raise SchemaMismatchError('Index keyword blocks differ from their documents; run `daecore refresh --all`.')


def require_coverage(conn) -> None:
    """Check full text membership when loading a generation, never per query."""
    _, count, _ = read_state(conn)
    if (conn.execute('SELECT count(*) FROM lexical_documents').fetchone()[0] != count
            or conn.execute('SELECT count(*) FROM search_atoms').fetchone()[0] != count
            or conn.execute('SELECT 1 FROM search_atoms a LEFT JOIN lexical_documents d '
                            'ON d.atom_id=a.atom_id WHERE d.atom_id IS NULL LIMIT 1').fetchone()
            or conn.execute("SELECT 1 FROM lexical_files WHERE name='meta.json' AND complete=1").fetchone() is None):
        raise SchemaMismatchError('Index keyword coverage is incomplete; run `daecore refresh --all`.')
    _verify_blocks(conn)


class Directory:
    """Bounded native file I/O through one caller-owned SQLite connection.

    A reader supplies its current snapshot getter; a writer supplies its
    transaction connection. Each operation is serialized while native indexing
    workers use that connection. Durability belongs to the outer commit.
    """

    def __init__(self, connection, *, writable=False):
        self.connection = connection
        self.writable = writable
        self.lock = RLock() if writable else nullcontext()
        self._page_lock = RLock()
        self._pages = OrderedDict()

    def _writer(self):
        conn = self.connection()
        if not self.writable or not conn.in_transaction:
            raise RuntimeError('lexical writes require the owning index transaction')
        return conn

    def size(self, name):
        with self.lock:
            row = self.connection().execute('SELECT length,complete FROM lexical_files WHERE name=?', (name,)).fetchone()
            if row is None:
                return None
            if not row[1]:
                raise SchemaMismatchError('Index contains an unfinished lexical component; run `daecore refresh --all`.')
            return int(row[0])

    def read(self, name, start, end):
        if start == end:
            return b''
        with self.lock:
            first, last = start // PAGE_BYTES, (end - 1) // PAGE_BYTES
            # Small dictionary probes repeatedly touch the same pages during
            # merges. Keep a bounded page cache instead of fetching 64 KiB
            # through Python for every four-byte request.
            if first == last:
                key = (name, first)
                with self._page_lock:
                    page = self._pages.get(key)
                    if page is not None:
                        self._pages.move_to_end(key)
                if page is None:
                    row = self.connection().execute(
                        'SELECT data FROM lexical_pages WHERE name=? AND page=?', key,
                    ).fetchone()
                    if row is None:
                        raise SchemaMismatchError('Index contains missing lexical pages; run `daecore refresh --all`.')
                    page = row[0]
                    with self._page_lock:
                        self._pages[key] = page
                        while len(self._pages) > PAGE_CACHE_BYTES // PAGE_BYTES:
                            self._pages.popitem(last=False)
                return page[start % PAGE_BYTES:start % PAGE_BYTES + end - start]
            # Large reads are already retained by Tantivy. Return just their
            # requested bytes, without duplicating them in this page cache.
            rows = self.connection().execute(
                'SELECT page,substr(data,max(0,?-page*?)+1,min(?,(page+1)*?)-max(?,page*?)) '
                'FROM lexical_pages WHERE name=? AND page>=? AND page<=? ORDER BY page',
                (start, PAGE_BYTES, end, PAGE_BYTES, start, PAGE_BYTES, name, first, last),
            ).fetchall()
            expected = range(first, last + 1)
            if [row[0] for row in rows] != list(expected):
                raise SchemaMismatchError('Index contains missing lexical pages; run `daecore refresh --all`.')
            return b''.join(row[1] for row in rows)

    def create(self, name):
        with self.lock:
            self._writer().execute('INSERT INTO lexical_files VALUES(?,0,0)', (name,))

    def write(self, name, offset, data):
        with self.lock:
            conn = self._writer()
            view = memoryview(data)
            while view:
                page, within = divmod(offset, PAGE_BYTES)
                with self._page_lock:
                    self._pages.pop((name, page), None)
                size = min(len(view), PAGE_BYTES - within)
                if within:
                    row = conn.execute('SELECT data FROM lexical_pages WHERE name=? AND page=?', (name, page)).fetchone()
                    if row is None or len(row[0]) != within:
                        raise RuntimeError('lexical writes must append to the component')
                    conn.execute('UPDATE lexical_pages SET data=? WHERE name=? AND page=?',
                                 (row[0] + bytes(view[:size]), name, page))
                else:
                    conn.execute('INSERT INTO lexical_pages VALUES(?,?,?)', (name, page, bytes(view[:size])))
                offset += size
                view = view[size:]

    def finish(self, name, length):
        with self.lock:
            conn = self._writer()
            size = conn.execute('SELECT coalesce(sum(length(data)),0) FROM lexical_pages WHERE name=?', (name,)).fetchone()[0]
            if size != length:
                raise RuntimeError('lexical component did not finish at its declared length')
            conn.execute('UPDATE lexical_files SET length=?,complete=1 WHERE name=?', (length, name))

    def delete(self, name):
        with self.lock:
            with self._page_lock:
                for key in tuple(self._pages):
                    if key[0] == name:
                        del self._pages[key]
            conn = self._writer()
            conn.execute('DELETE FROM lexical_pages WHERE name=?', (name,))
            conn.execute('DELETE FROM lexical_files WHERE name=?', (name,))

    def replace(self, name, data):
        with self.lock:
            self.delete(name)
            self.create(name)
            self.write(name, 0, data)
            self.finish(name, len(data))

    def hash(self, atom):
        with self.lock:
            row = self.connection().execute(
                'SELECT text_sha256 FROM search_atoms INDEXED BY search_atom_hash_lookup WHERE atom_id=?', (atom,),
            ).fetchone()
            if row is None:
                raise SchemaMismatchError('Index contains an orphan lexical identity; run `daecore refresh --all`.')
            return bytes.fromhex(row[0])

    def verify_documents(self, documents):
        """Check native identities and exact lengths in bounded batches."""
        expected = {int(atom): (int(length), int(prefix)) for atom, length, prefix in documents}
        rows = self.connection().execute(
            'SELECT a.atom_id,d.tokens,a.text_sha256 FROM search_atoms a '
            'JOIN lexical_documents d ON d.atom_id=a.atom_id '
            'WHERE a.atom_id IN (SELECT value FROM json_each(?))',
            (json.dumps(list(expected)),),
        ).fetchall()
        actual = {int(row[0]): (int(row[1]), int(row[2][:8], 16)) for row in rows}
        if len(expected) != len(documents) or actual != expected:
            raise SchemaMismatchError('Lexical document membership differs from its source; run `daecore refresh --all`.')


def verify_integrity(conn) -> None:
    """Deep publication check; never part of a normal query."""
    _, count, tokens = read_state(conn)
    expected = conn.execute('SELECT count(*),coalesce(sum(tokens),0) FROM lexical_documents').fetchone()
    if tuple(expected) != (count, tokens) or conn.execute(
        'SELECT count(*) FROM search_atoms'
    ).fetchone()[0] != count:
        raise SchemaMismatchError('Lexical counts differ from source membership; run `daecore refresh --all`.')
    _verify_blocks(conn)
    try:
        _native().Reader(Directory(lambda: conn), count).verify()
    except _native().LexicalIndexError as exc:
        raise SchemaMismatchError('Lexical components failed integrity checks; run `daecore refresh --all`.') from exc


def prepare_commit(conn) -> None:
    """Finish native files and live statistics before publishing source changes."""
    if conn.execute("SELECT 1 FROM sqlite_master WHERE name='lexical_state'").fetchone() is None:
        return
    if (conn.execute('SELECT 1 FROM lexical_pending LIMIT 1').fetchone() is None
            and conn.execute("SELECT 1 FROM lexical_files WHERE name='meta.json' AND complete=1").fetchone()):
        return
    state = conn.execute('SELECT documents FROM lexical_state WHERE id=1').fetchone()
    if state is None or (state[0] and conn.execute(
        "SELECT 1 FROM lexical_files WHERE name='meta.json' AND complete=1"
    ).fetchone() is None):
        raise SchemaMismatchError('Index keyword state is missing; run `daecore refresh --all`.')
    native = _native()
    words = tokenizer(conn)
    directory = Directory(lambda: conn, writable=True)
    changed = False
    while True:
        pending = conn.execute('SELECT atom_id,content,deleted FROM lexical_pending ORDER BY atom_id LIMIT ?',
                               (BATCH_ROWS,)).fetchall()
        if not pending:
            break
        added, removed = [], []
        frequencies = Counter()
        document_delta = token_delta = 0
        for atom, content, deleted in pending:
            previous = conn.execute('SELECT tokens FROM lexical_documents WHERE atom_id=?', (atom,)).fetchone()
            tokens = words.tokens(content)
            terms = {word for word, _, _ in tokens}
            if deleted:
                if previous is None:
                    continue  # A text inserted and removed in this transaction was never indexed.
                removed.append(atom)
                document_delta -= 1
                token_delta -= previous[0]
                frequencies.subtract(terms)
                conn.execute('DELETE FROM lexical_documents WHERE atom_id=?', (atom,))
                block = atom // BLOCK_ROWS
                conn.execute('DELETE FROM lexical_blocks WHERE block=? AND documents=1', (block,))
                conn.execute('UPDATE lexical_blocks SET documents=documents-1 WHERE block=?', (block,))
            else:
                if previous is not None:
                    raise RuntimeError('immutable lexical identity was indexed twice')
                row = conn.execute('SELECT text_sha256,content FROM search_atoms WHERE atom_id=?', (atom,)).fetchone()
                if row is None or row[1] != content:
                    raise RuntimeError('lexical publication differs from its canonical text')
                added.append({'atom': atom, 'hash': row[0], 'content': content, 'tokens': tokens})
                document_delta += 1
                token_delta += len(tokens)
                frequencies.update(terms)
                conn.execute('INSERT INTO lexical_documents VALUES(?,?)', (atom, len(tokens)))
                conn.execute('INSERT INTO lexical_blocks VALUES(?,1) ON CONFLICT(block) DO UPDATE SET documents=documents+1',
                             (atom // BLOCK_ROWS,))
        for term, delta in frequencies.items():
            if delta > 0:
                conn.execute('INSERT INTO lexical_terms VALUES(?,?) ON CONFLICT(term) DO UPDATE SET documents=documents+excluded.documents', (term, delta))
            elif delta < 0:
                previous = conn.execute('SELECT documents FROM lexical_terms WHERE term=?', (term,)).fetchone()
                if previous is None or previous[0] < -delta:
                    raise SchemaMismatchError('Lexical term counts do not match their texts; run `daecore refresh --all`.')
                if previous[0] == -delta:
                    conn.execute('DELETE FROM lexical_terms WHERE term=?', (term,))
                else:
                    conn.execute('UPDATE lexical_terms SET documents=documents+? WHERE term=?', (delta, term))
        native.apply(directory, json.dumps(added, ensure_ascii=False), removed, WRITER_BYTES)
        conn.execute('UPDATE lexical_state SET documents=documents+?,tokens=tokens+? WHERE id=1', (document_delta, token_delta))
        conn.executemany('DELETE FROM lexical_pending WHERE atom_id=?', ((row[0],) for row in pending))
        changed = True
    if directory.size('meta.json') is None:
        native.apply(directory, '[]', [], WRITER_BYTES)
        changed = True
    if changed:
        conn.execute('UPDATE lexical_state SET revision=revision+1 WHERE id=1')


@cache
def connection_factory(driver):
    """The index connection owns the sole pre-commit publication hook."""
    class IndexCursor(driver.Cursor):
        def executescript(self, script):
            self.connection.commit()
            return super().executescript(script)

    class IndexConnection(driver.Connection):
        def cursor(self, factory=IndexCursor):
            return super().cursor(factory)

        def executescript(self, script):
            return self.cursor().executescript(script)

        def commit(self):
            try:
                if self.in_transaction:
                    prepare_commit(self)
                super().commit()
            except BaseException:
                try:
                    super().rollback()
                except Exception:
                    pass  # Preserve the publication failure; this connection must be retired.
                raise

        def __exit__(self, kind, value, traceback):
            if kind is None:
                self.commit()
            else:
                self.rollback()
            return False

    return IndexConnection
