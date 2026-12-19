"""Transactional keyword metadata with immutable pages in shared encrypted storage.

Native indexing runs before the owning SQLite commit. Page references, live
term counts and source changes commit together, after payload durability.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from contextlib import contextmanager, nullcontext
from functools import cache
from threading import RLock

from daecore.documents.excerpts import UNSPACED
from daecore.storage import native
from daecore.storage.index import metadata
from daecore.storage.index.errors import SchemaMismatchError

# Matches core/src/directory.rs: both sides address the same persisted pages.
# This byte size is independent of the shared atom-bitmap row count.
PAGE_BYTES = 65536
WRITER_BYTES = 32 << 20
BATCH_ROWS = 512
# Decrypted pages a native directory keeps for one operation: indexing,
# verification, or a reader outside the search cache. Pooled readers derive a
# larger bound from the search envelope.
PAGE_CACHE_BYTES = 2 << 20

DDL = (
    'CREATE TABLE IF NOT EXISTS lexical_files (name TEXT PRIMARY KEY, length INTEGER NOT NULL CHECK(length>=0), '
    'complete INTEGER NOT NULL CHECK(complete IN (0,1))) WITHOUT ROWID',
    # Every commit asks whether any file is unfinished: a lookup, never a walk over every segment's files.
    'CREATE INDEX IF NOT EXISTS lexical_file_completion ON lexical_files(complete)',
    'CREATE TABLE IF NOT EXISTS lexical_pages (name TEXT NOT NULL, page INTEGER NOT NULL CHECK(page>=0), '
    "reference BLOB NOT NULL CHECK(typeof(reference)='blob' AND length(reference)=32), "
    'length INTEGER NOT NULL CHECK(length>0 AND length<=65536), PRIMARY KEY(name,page)) WITHOUT ROWID',
    'CREATE TABLE IF NOT EXISTS lexical_documents (atom_id INTEGER PRIMARY KEY, tokens INTEGER NOT NULL CHECK(tokens>=0))',
    'CREATE TABLE IF NOT EXISTS lexical_terms (term TEXT PRIMARY KEY, documents INTEGER NOT NULL CHECK(documents>0)) WITHOUT ROWID',
    'CREATE TABLE IF NOT EXISTS lexical_pending (atom_id INTEGER PRIMARY KEY, text_sha256 TEXT NOT NULL, '
    'deleted INTEGER NOT NULL CHECK(deleted IN (0,1)))',
    'CREATE TABLE IF NOT EXISTS lexical_state (id INTEGER PRIMARY KEY CHECK(id=1), revision INTEGER NOT NULL, '
    'documents INTEGER NOT NULL CHECK(documents>=0), tokens INTEGER NOT NULL CHECK(tokens>=0))',
    'CREATE TABLE IF NOT EXISTS lexical_blocks (block INTEGER PRIMARY KEY, documents INTEGER NOT NULL CHECK(documents>0))',
)

INSERT_BODY = ('INSERT INTO lexical_pending VALUES(NEW.atom_id,NEW.text_sha256,0) '
               'ON CONFLICT(atom_id) DO UPDATE SET text_sha256=excluded.text_sha256,deleted=0;')
DELETE_BODY = ('INSERT INTO lexical_pending VALUES(OLD.atom_id,OLD.text_sha256,1) '
               'ON CONFLICT(atom_id) DO UPDATE SET text_sha256=excluded.text_sha256,deleted=1;')


def initialize(conn) -> None:
    conn.initialize_payloads()
    for statement in DDL:
        conn.execute(statement)
    if conn.execute('SELECT 1 FROM lexical_state').fetchone() is None:
        conn.execute('INSERT INTO lexical_state VALUES(1,0,0,0)')
        metadata.set_meta(conn, WORD_RULE_META, WORD_RULE)


def tokenizer(conn):
    module = native.load()
    return module.open_tokenizer(conn, module.__file__)


# How ``split_word`` cuts the words the index holds. The ranking policy names it, because the relevance mappings are
# fitted to the texts those words find, and each index is stamped with the rule that cut it.
WORD_RULE = f'unicode61, runs of [{UNSPACED}] as pairs'
WORD_RULE_META = 'word_rule'
_UNSPACED = re.compile(f'[{UNSPACED}]')
_RUN = re.compile(f'[{UNSPACED}]+|[^{UNSPACED}]+')


def split_word(word: str) -> list[str]:
    """The words the index holds for one word of the tokenizer.

    The tokenizer reads a whole run of Chinese or Japanese text as one word, which only the same run could match. The
    index holds the run's overlapping pairs instead, and the Latin word or number beside it as a word of its own.
    """
    parts = []
    for run in _RUN.findall(word):
        if len(run) > 2 and _UNSPACED.match(run):
            parts += [run[at:at + 2] for at in range(len(run) - 1)]
        else:
            parts.append(run)
    return parts


def index_tokens(words, text: str) -> list[tuple[str, int, int]]:
    """The words the index holds for ``text``, each with the place of the tokenizer's word it came from."""
    tokens = words.tokens(text)
    if _UNSPACED.search(text) is None:
        return tokens
    return [(part, start, end) for word, start, end in tokens for part in split_word(word)]


def word_rule_fault(conn) -> str | None:
    """Why this version can neither search the index's words nor add to them, or None: another rule cut them."""
    if metadata.get_meta(conn, WORD_RULE_META) == WORD_RULE:
        return None
    return ("Index keywords were split by another Daecore version's rule. "
            'Run `daecore refresh --all` to split the stored text again.')


def recut(conn) -> None:
    """Empty the keyword index and queue every stored text, so the commit that ends this transaction cuts them all
    again by this version's rule. No file is read and no vector changes."""
    for table in ('lexical_files', 'lexical_pages', 'lexical_documents', 'lexical_terms', 'lexical_blocks',
                  'lexical_pending'):
        conn.execute(f'DELETE FROM {table}')
    conn.execute('UPDATE lexical_state SET documents=0,tokens=0')
    conn.execute('INSERT INTO lexical_pending SELECT atom_id,text_sha256,0 FROM search_atoms')
    metadata.set_meta(conn, WORD_RULE_META, WORD_RULE)


def native_bytes(conn) -> int:
    """Bytes of every published native component, the most a reader can cache."""
    return int(conn.execute('SELECT coalesce(sum(length),0) FROM lexical_files WHERE complete=1').fetchone()[0])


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
        (native.BLOCK_ROWS, native.BLOCK_ROWS),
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
        # Only the final, incomplete page of each open native file is mutable.
        # Full pages enter shared storage once, avoiding an object per append.
        self._tails = {}
        self._write_offsets = {}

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
            # Native callers keep decrypted pages themselves, so each read is
            # one run of whole pages or one atomic file.
            first, last = start // PAGE_BYTES, (end - 1) // PAGE_BYTES
            rows = self.connection().execute(
                'SELECT page,reference,length '
                'FROM lexical_pages WHERE name=? AND page>=? AND page<=? ORDER BY page',
                (name, first, last),
            ).fetchall()
            expected = range(first, last + 1)
            if [row[0] for row in rows] != list(expected):
                raise SchemaMismatchError('Index contains missing lexical pages; run `daecore refresh --all`.')
            from daecore.storage.index.payloads import payloads

            values = payloads(self.connection()).read(row[1] for row in rows)
            if any(len(value) != row[2] for value, row in zip(values, rows, strict=True)):
                raise SchemaMismatchError('Index keyword page length differs from its shared payload.')
            return b''.join(value[max(0, start - row[0] * PAGE_BYTES):min(len(value), end - row[0] * PAGE_BYTES)]
                            for row, value in zip(rows, values, strict=True))

    def create(self, name):
        with self.lock:
            self._writer().execute('INSERT INTO lexical_files VALUES(?,0,0)', (name,))
            self._write_offsets[name] = 0

    def write(self, name, offset, data):
        with self.lock:
            conn = self._writer()
            if self._write_offsets.get(name) != offset:
                raise RuntimeError('lexical writes must append to an open component')
            view = memoryview(data)
            while view:
                page, within = divmod(offset, PAGE_BYTES)
                size = min(len(view), PAGE_BYTES - within)
                tail_page, tail = self._tails.get(name, (page, bytearray()))
                if tail_page != page or len(tail) != within:
                    raise RuntimeError('lexical writes must append to the component')
                tail.extend(view[:size])
                if len(tail) == PAGE_BYTES:
                    self._store_page(conn, name, page, bytes(tail))
                    self._tails.pop(name, None)
                else:
                    self._tails[name] = (page, tail)
                offset += size
                self._write_offsets[name] = offset
                view = view[size:]

    def _store_page(self, conn, name, page, value):
        from daecore.storage.index.payloads import payloads

        reference = payloads(conn).stage(value)
        conn.execute('INSERT INTO lexical_pages VALUES(?,?,?,?)', (name, page, reference, len(value)))

    def finish(self, name, length):
        with self.lock:
            conn = self._writer()
            if self._write_offsets.get(name) != length:
                raise RuntimeError('lexical component did not finish at its declared length')
            tail = self._tails.pop(name, None)
            if tail is not None:
                self._store_page(conn, name, tail[0], bytes(tail[1]))
            size = conn.execute('SELECT coalesce(sum(length),0) FROM lexical_pages WHERE name=?', (name,)).fetchone()[0]
            if size != length:
                raise RuntimeError('lexical component did not finish at its declared length')
            conn.execute('UPDATE lexical_files SET length=?,complete=1 WHERE name=?', (length, name))
            del self._write_offsets[name]

    def delete(self, name):
        with self.lock:
            conn = self._writer()
            self._tails.pop(name, None)
            self._write_offsets.pop(name, None)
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
                'SELECT text_sha256_bytes FROM search_atoms INDEXED BY search_atom_hash_lookup WHERE atom_id=?', (atom,),
            ).fetchone()
            if row is None:
                raise SchemaMismatchError('Index contains an orphan lexical identity; run `daecore refresh --all`.')
            return bytes(row[0])

    def verify_documents(self, documents):
        """Check native identities and exact lengths in bounded batches."""
        expected = {int(atom): (int(length), int(prefix)) for atom, length, prefix in documents}
        rows = self.connection().execute(
            'SELECT a.atom_id,d.tokens,a.text_sha256_bytes FROM search_atoms a '
            'JOIN lexical_documents d ON d.atom_id=a.atom_id '
            'WHERE a.atom_id IN (SELECT value FROM json_each(?))',
            (json.dumps(list(expected)),),
        ).fetchall()
        actual = {int(row[0]): (int(row[1]), int.from_bytes(row[2][:4], 'big')) for row in rows}
        if len(expected) != len(documents) or actual != expected:
            raise SchemaMismatchError('Lexical document membership differs from its source; run `daecore refresh --all`.')


def verify_integrity(conn) -> None:
    """Full check at publication and in Doctor; never part of a normal query."""
    _, count, tokens = read_state(conn)
    expected = conn.execute('SELECT count(*),coalesce(sum(tokens),0) FROM lexical_documents').fetchone()
    if tuple(expected) != (count, tokens) or conn.execute(
        'SELECT count(*) FROM search_atoms'
    ).fetchone()[0] != count:
        raise SchemaMismatchError('Lexical counts differ from source membership; run `daecore refresh --all`.')
    _verify_blocks(conn)
    try:
        native.load().Reader(Directory(lambda: conn), count, PAGE_CACHE_BYTES).verify()
    except native.load().LexicalIndexError as exc:
        raise SchemaMismatchError('Lexical components failed integrity checks; run `daecore refresh --all`.') from exc


def prepare_commit(conn) -> None:
    """Finish native files and live statistics before publishing source changes."""
    if conn.execute("SELECT 1 FROM sqlite_master WHERE name='lexical_state'").fetchone() is None:
        return
    if conn.execute('SELECT 1 FROM lexical_files WHERE complete=0 LIMIT 1').fetchone():
        raise SchemaMismatchError('Unfinished keyword files cannot be published; retry the index transaction.')
    if (conn.execute('SELECT 1 FROM lexical_pending LIMIT 1').fetchone() is None
            and conn.execute("SELECT 1 FROM lexical_files WHERE name='meta.json' AND complete=1").fetchone()):
        return
    state = conn.execute('SELECT documents FROM lexical_state WHERE id=1').fetchone()
    if state is None or (state[0] and conn.execute(
        "SELECT 1 FROM lexical_files WHERE name='meta.json' AND complete=1"
    ).fetchone() is None):
        raise SchemaMismatchError('Index keyword state is missing; run `daecore refresh --all`.')
    if fault := word_rule_fault(conn):
        raise SchemaMismatchError(fault)
    module = native.load()
    words = tokenizer(conn)
    directory = Directory(lambda: conn, writable=True)
    writer = module.Writer(directory, WRITER_BYTES, PAGE_CACHE_BYTES)
    changed = False
    while True:
        pending = conn.execute(
            'SELECT p.atom_id,p.text_sha256,p.deleted,d.tokens,a.text_sha256 '
            'FROM lexical_pending p LEFT JOIN lexical_documents d ON d.atom_id=p.atom_id '
            'LEFT JOIN search_atoms a ON a.atom_id=p.atom_id ORDER BY p.atom_id LIMIT ?',
            (BATCH_ROWS,),
        ).fetchall()
        if not pending:
            break
        added, removed = [], []
        frequencies = Counter()
        document_delta = token_delta = 0
        from daecore.storage.index.payloads import read_texts

        changes = []
        for atom, digest, deleted, previous_tokens, current_digest in pending:
            if (deleted and current_digest is not None) or (not deleted and current_digest != digest):
                raise RuntimeError('lexical publication differs from its canonical text')
            # Stable catalog atom ids can disappear and return during a
            # scoped refresh. Their bytes are immutable, so a delete followed
            # by reinsert in one transaction leaves the native document intact.
            if deleted == (previous_tokens is not None):
                changes.append((atom, digest, deleted, previous_tokens))
        texts = read_texts(conn, (row[1] for row in changes))
        for (atom, digest, deleted, previous_tokens), content in zip(changes, texts, strict=True):
            tokens = index_tokens(words, content)
            terms = {word for word, _, _ in tokens}
            if deleted:
                removed.append(atom)
                document_delta -= 1
                token_delta -= previous_tokens
                frequencies.subtract(terms)
                conn.execute('DELETE FROM lexical_documents WHERE atom_id=?', (atom,))
                block = atom // native.BLOCK_ROWS
                conn.execute('DELETE FROM lexical_blocks WHERE block=? AND documents=1', (block,))
                conn.execute('UPDATE lexical_blocks SET documents=documents-1 WHERE block=?', (block,))
            else:
                added.append({'atom': atom, 'hash': digest, 'content': content, 'tokens': tokens})
                document_delta += 1
                token_delta += len(tokens)
                frequencies.update(terms)
                conn.execute('INSERT INTO lexical_documents VALUES(?,?)', (atom, len(tokens)))
                conn.execute('INSERT INTO lexical_blocks VALUES(?,1) ON CONFLICT(block) DO UPDATE SET documents=documents+1',
                             (atom // native.BLOCK_ROWS,))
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
        if added or removed:
            writer.apply(json.dumps(added, ensure_ascii=False), removed)
            conn.execute('UPDATE lexical_state SET documents=documents+?,tokens=tokens+? WHERE id=1', (document_delta, token_delta))
            changed = True
        conn.executemany('DELETE FROM lexical_pending WHERE atom_id=?', ((row[0],) for row in pending))
    if directory.size('meta.json') is None:
        writer.apply('[]', [])
        changed = True
    if changed:
        conn.execute('UPDATE lexical_state SET revision=revision+1 WHERE id=1')


@cache
def connection_factory(connection_class, cursor_class):
    """The index connection owns the sole pre-commit publication hook."""
    class IndexCursor(cursor_class):
        def executescript(self, script):
            self.connection.commit()
            return super().executescript(script)

    class IndexConnection(connection_class):
        payloads = None
        _publishing = False

        def bind_payloads(self, path, key, *, readonly=False):
            """Bind encryption and generation identity after the key is verified."""
            self._payload_readonly = readonly
            if self.execute("SELECT 1 FROM sqlite_master WHERE name='shared_payloads'").fetchone():
                from daecore.storage.index.payloads import IndexPayloads

                self.payloads = IndexPayloads(self, path, key, readonly=readonly)
                self._payload_binding = None
            else:
                # Only an uninitialized writer needs the key until schema
                # creation. Established readers retain no Python key copy.
                self._payload_binding = None if readonly else (path, key)

        def initialize_payloads(self, *, before_create=None):
            if self.payloads is None:
                from daecore.storage.index.payloads import IndexPayloads

                if self._payload_binding is None:
                    raise RuntimeError('index payload initialization requires a bound writer')
                path, key = self._payload_binding
                self.payloads = IndexPayloads(self, path, key, initialize=True, before_create=before_create)
                self._payload_binding = None
            return self.payloads

        def cursor(self, factory=IndexCursor):
            return super().cursor(factory)

        def executescript(self, script):
            return self.cursor().executescript(script)

        def commit(self, *, before_publish=None):
            with self.publication(before_publish=before_publish):
                pass

        @contextmanager
        def publication(self, *, before_publish=None, document=False):
            """Make payloads durable, then validate and publish the index transaction."""
            if self._publishing:
                raise RuntimeError('a nested commit cannot publish an unfinished index transaction')
            self._publishing = True
            try:
                with self.payloads.document_write() if document else nullcontext():
                    yield
                    if self.in_transaction:
                        prepare_commit(self)
                    if self.payloads is not None and not self._payload_readonly:
                        self.payloads.flush()
                if before_publish is not None:
                    before_publish()
                super().commit()
            except BaseException as publication_error:
                try:
                    self.rollback()
                except Exception as rollback_error:  # noqa: BLE001 - discard an uncertain transaction
                    try:
                        self.close()
                    except Exception as close_error:  # noqa: BLE001 - preserve the original publication failure
                        rollback_error.add_note(f'Closing the index connection also failed: {close_error}')
                    raise publication_error from rollback_error
                raise
            finally:
                self._publishing = False

        def rollback(self):
            try:
                super().rollback()
            finally:
                if self.payloads is not None:
                    self.payloads.rollback()

        def close(self):
            self._payload_binding = None
            try:
                super().close()
            finally:
                if self.payloads is not None:
                    self.payloads.close()
                    self.payloads = None

        def __exit__(self, kind, value, traceback):
            if kind is None:
                self.commit()
            else:
                self.rollback()
            return False

    return IndexConnection
