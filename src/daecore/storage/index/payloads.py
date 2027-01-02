"""Generation-bound staging and batch reads of shared immutable payloads.

The index connection flushes these bytes before its own commit. Staging is
bounded and may flush early; rolling back the generation leaves conservative
root protection until that generation is retired.
"""
from __future__ import annotations

import hashlib
import os
import uuid
from collections import OrderedDict
from collections.abc import Collection, Iterable
from contextlib import ExitStack, contextmanager
from itertools import islice
from pathlib import Path

from daecore.storage.index.errors import SchemaMismatchError
from daecore.storage.index.schema import drop_digest_storage
from daecore.storage.index.shared_layout import BATCH_ROWS, path_locator
from daecore.storage.index.shared_objects import SharedObjects

STAGING_BYTES = 32 << 20
# The most text one verification read holds at once, unless a single text is larger.
READ_BYTES = 8 << 20
# The most texts one ``prepare_texts`` transaction allocates. A writer keeps the identities of the last two such
# batches ready, so a caller that prepares at most this many texts before binding them never prepares one twice.
TEXT_BATCH = BATCH_ROWS
BINDING_DDL = (
    'CREATE TABLE shared_payloads (id INTEGER PRIMARY KEY CHECK(id=1), '
    'catalog TEXT NOT NULL, catalog_identity TEXT NOT NULL, root TEXT NOT NULL)'
)
# Every reference column holds the 32 payload bytes; the withdrawal table and
# the transient keyword queue keep hex. A trigger on the update of a stored
# column fires; one on the virtual hex column never would.
RETENTION_DDL = (
    'CREATE TABLE IF NOT EXISTS payload_withdrawals ('
    "reference TEXT PRIMARY KEY CHECK(length(reference)=64 AND reference NOT GLOB '*[^0-9a-f]*')) WITHOUT ROWID",
    'CREATE INDEX IF NOT EXISTS vector_payload_reference ON vec_chunks(embedding_ref)',
    'CREATE INDEX IF NOT EXISTS keyword_payload_reference ON lexical_pages(reference)',
    'CREATE INDEX IF NOT EXISTS pending_payload_reference ON lexical_pending(text_sha256)',
    *(
        f'CREATE TRIGGER IF NOT EXISTS {table}_payload_delete AFTER DELETE ON {table} BEGIN '
        f'INSERT OR IGNORE INTO payload_withdrawals VALUES(lower(hex(OLD.{column}))); END'
        for table, column in (
            ('search_atoms', 'text_sha256_bytes'),
            ('vec_chunks', 'embedding_ref'), ('lexical_pages', 'reference'),
        )
    ),
    *(
        f'CREATE TRIGGER IF NOT EXISTS {table}_payload_update AFTER UPDATE OF {column} ON {table} '
        f'WHEN OLD.{column}<>NEW.{column} BEGIN '
        f'INSERT OR IGNORE INTO payload_withdrawals VALUES(lower(hex(OLD.{column}))); END'
        for table, column in (
            ('vec_chunks', 'embedding_ref'),
            ('lexical_pages', 'reference'),
        )
    ),
    # Text documents and record-unit manifests are separate nullable payloads.
    *(
        statement
        for index, trigger, column in (
            ('document', 'documents', 'text_sha256_bytes'),
            ('record_document', 'record_documents', 'record_units_ref_bytes'),
        )
        for statement in (
            f'CREATE INDEX IF NOT EXISTS {index}_payload_reference ON documents({column})',
            f'CREATE TRIGGER IF NOT EXISTS {trigger}_payload_delete AFTER DELETE ON documents '
            f'WHEN OLD.{column} IS NOT NULL BEGIN '
            f'INSERT OR IGNORE INTO payload_withdrawals VALUES(lower(hex(OLD.{column}))); END',
            f'CREATE TRIGGER IF NOT EXISTS {trigger}_payload_update AFTER UPDATE OF {column} '
            f'ON documents WHEN OLD.{column} IS NOT NULL AND OLD.{column} IS NOT NEW.{column} BEGIN '
            f'INSERT OR IGNORE INTO payload_withdrawals VALUES(lower(hex(OLD.{column}))); END',
        )
    ),
)


def initialize_retention(conn) -> None:
    """Record replaced references in the same transaction that withdraws them."""
    for statement in RETENTION_DDL:
        conn.execute(statement)


def retention_schema_faults(conn) -> list[str]:
    from daecore.sqlite_identity import sql_contract_tokens

    present = dict(conn.execute('SELECT name,sql FROM sqlite_master'))
    faults = []
    for statement in (BINDING_DDL, *RETENTION_DDL):
        expected = sql_contract_tokens(statement.replace(' IF NOT EXISTS', ''))
        name = expected[2]
        if 'vec_chunks' not in present and name in {
            'vector_payload_reference', 'vec_chunks_payload_delete', 'vec_chunks_payload_update',
        }:
            continue
        if sql_contract_tokens(present.get(name) or '') != expected:
            faults.append(name)
    return faults


def require_current_references(conn) -> None:
    """Recovery and reclamation must not guess an unsupported reference layout."""
    for table, name in (('search_atoms', 'text_sha256'), ('documents', 'text_sha256'),
                        ('documents', 'record_units_ref')):
        columns = {row[1] for row in conn.execute(f'PRAGMA table_info({table})')}
        if name + '_bytes' not in columns or name in columns:
            raise SchemaMismatchError(f'Index has no unambiguous current {table}.{name} payload reference.')


def unreferenced_payloads(conn, keys: list[bytes]) -> set[bytes]:
    """Check a bounded cleanup batch through inverse indexes, never body scans."""
    if not keys:
        return set()
    if len(keys) > BATCH_ROWS:
        raise ValueError('payload inspection requires a bounded batch')
    require_current_references(conn)
    values = ','.join('(?)' for _ in keys)
    rows = conn.execute(
        f'WITH requested(reference) AS (VALUES {values}) SELECT reference FROM requested r '
        'WHERE NOT EXISTS (SELECT 1 FROM search_atoms WHERE text_sha256_bytes=r.reference) '
        'AND NOT EXISTS (SELECT 1 FROM vec_chunks WHERE embedding_ref=r.reference) '
        'AND NOT EXISTS (SELECT 1 FROM lexical_pages WHERE reference=r.reference) '
        'AND NOT EXISTS (SELECT 1 FROM documents WHERE text_sha256_bytes=r.reference) '
        'AND NOT EXISTS (SELECT 1 FROM documents WHERE record_units_ref_bytes=r.reference) '
        'AND NOT EXISTS (SELECT 1 FROM lexical_pending WHERE text_sha256=lower(hex(r.reference)))', keys,
    )
    return {row[0] for row in rows}


def shared_catalog_path(index: Path) -> Path:
    from daecore.storage.index.pointer import logical_index_base

    base = logical_index_base(index)
    return base.with_name(base.name + f'.objects-{uuid.uuid4().hex}.enc')


def _read_binding(conn, declared: str) -> tuple[str, str, str]:
    """The catalog's place, its identity and this index's root in it. ``declared`` is the table's own definition."""
    from daecore.sqlite_identity import sql_contract_tokens

    if sql_contract_tokens(declared) != sql_contract_tokens(BINDING_DDL):
        raise SchemaMismatchError('Index shared-payload binding is malformed; rebuild the search index.')
    row = conn.execute('SELECT catalog,catalog_identity,root FROM shared_payloads WHERE id=1').fetchone()
    if row is None:
        raise SchemaMismatchError('Index shared-payload binding is missing; rebuild the search index.')
    if not isinstance(row[0], str) or not row[0]:
        raise SchemaMismatchError('Index shared-payload location is invalid.')
    return tuple(row)


class IndexPayloads:
    """One generation connection's payload owner; no global data or cache."""

    def __init__(self, conn, path: Path, key: bytes, *, initialize: bool = False, readonly: bool = False,
                 deadline: float | None = None, before_create=None):
        self._lifetime = ExitStack()
        self._root_lifetime = ExitStack()
        self._root = None
        self._pending: dict[bytes, bytes] = {}
        self._pending_bytes = 0
        self._atoms: OrderedDict[str, int] = OrderedDict()
        self._durable: OrderedDict[bytes, None] = OrderedDict()
        self._vector_repairs: dict[bytes, tuple[bytes, bool]] = {}
        self._document = None
        self._closed = False
        self._readonly = readonly
        self.path = Path(path).resolve()
        try:
            present = conn.execute("SELECT sql FROM sqlite_master WHERE name='shared_payloads'").fetchone()
            if present is not None:
                self._open_bound(conn, present[0], key, deadline)
            elif initialize and not readonly:
                self._bind_new(conn, key, deadline, before_create)
            else:
                raise SchemaMismatchError('Index has no shared-payload binding; rebuild the search index.')
            self._root_identity = self.root.identity
        except BaseException:
            self._lifetime.close()
            raise

    def _bind_new(self, conn, key: bytes, deadline: float | None, before_create) -> None:
        """Create a catalog and bind this new index to it."""
        catalog_path = shared_catalog_path(self.path)
        identity, root_id = uuid.uuid4().hex, uuid.uuid4().hex
        if before_create is not None:
            before_create(catalog_path, identity, root_id)
        self.catalog = self._lifetime.enter_context(SharedObjects(
            catalog_path, key, create=True, deadline=deadline, new_identity=identity,
        ))
        self._lifetime.callback(self._root_lifetime.close)
        self._root = self._root_lifetime.enter_context(self.catalog.create_root(self.path, identity=root_id))
        conn.execute(BINDING_DDL)
        conn.execute('INSERT INTO shared_payloads VALUES(1,?,?,?)',
                     (path_locator(catalog_path, self.path.parent), self.catalog.identity, self.root.identity))

    def _open_bound(self, conn, declared: str, key: bytes, deadline: float | None) -> None:
        """Open the catalog that the index names, and take its root."""
        locator, identity, root = _read_binding(conn, declared)
        catalog_path = (self.path.parent / locator).resolve()
        self.catalog = self._lifetime.enter_context(
            SharedObjects(catalog_path, key, readonly=self._readonly, deadline=deadline))
        self._lifetime.callback(self._root_lifetime.close)
        if self.catalog.identity != identity:
            raise SchemaMismatchError('Index refers to a different shared retrieval catalog.')
        self._root = self._root_lifetime.enter_context(self.catalog.root(root))

    def _check(self, *, write: bool = False) -> None:
        if self._closed:
            raise RuntimeError('generation payload owner is closed')
        if write and self._readonly:
            raise RuntimeError('generation payload owner is read-only')

    @property
    def root(self):
        if self._root is None:
            raise RuntimeError('shared payload reads require an active snapshot lease')
        return self._root

    def pause(self) -> None:
        """Idle read handles retain their SQL cache without retaining old data."""
        self._check()
        if not self._readonly:
            raise RuntimeError('writer payload ownership cannot be suspended')
        self._root_lifetime.close()
        self._root = None

    @contextmanager
    def lease(self):
        """Protect the entire read snapshot, beginning before its first SQL read."""
        self._check()
        acquired = self._root is None
        if acquired:
            self._root = self._root_lifetime.enter_context(self.catalog.root(self._root_identity))
        try:
            yield
        finally:
            if acquired:
                self.pause()

    def stage(self, payload: bytes) -> bytes:
        """Return a content reference now; publish its bytes before index commit."""
        self._check(write=True)
        if type(payload) is not bytes:
            raise TypeError('retrieval payloads must be bytes')
        digest = hashlib.sha256(payload).digest()
        if digest in self._durable:
            self._durable.move_to_end(digest)
            return digest
        previous = self._pending.get(digest)
        if previous is not None:
            if previous != payload:
                raise SchemaMismatchError('Retrieval payload content identities conflict.')
            return digest
        if self._pending_bytes + len(payload) > STAGING_BYTES:
            self.flush()
        if len(payload) > STAGING_BYTES:
            # A caller already owns this unusually large value. Do not add a
            # second staging lifetime or change the accepted text size.
            self.root.put([payload], document=self._document)
            return digest
        self._pending[digest] = payload
        self._pending_bytes += len(payload)
        return digest

    def flush(self) -> None:
        self._check(write=True)
        while self._pending:
            keys = list(islice(self._pending, BATCH_ROWS))
            self.root.put([self._pending[key] for key in keys], document=self._document)
            for key in keys:
                self._pending_bytes -= len(self._pending.pop(key))
            self._remember_durable(keys)

    def _remember_durable(self, keys) -> None:
        for key in keys:
            self._durable[key] = None
            self._durable.move_to_end(key)
            while len(self._durable) > BATCH_ROWS * 4:
                self._durable.popitem(last=False)

    def reuse(self, source: IndexPayloads, references: Iterable[bytes]) -> list[bytes]:
        """Read verified source bytes once and reuse their existing storage."""
        self._check(write=True)
        keys = list(references)
        if len(keys) > BATCH_ROWS:
            raise ValueError('payload reuse requires a bounded batch')
        values = source.read(keys)
        if self.catalog.identity == source.catalog.identity and os.path.samefile(self.catalog.path, source.catalog.path):
            self.root.link(keys)
        else:
            self.root.put(values)
        self._remember_durable(keys)
        return values

    @contextmanager
    def document_write(self):
        """One bounded file's payloads must be durable before its index commit."""
        from daecore.testing.crashpoints import crashpoint

        self._check(write=True)
        try:
            with self.root.document_write() as document:
                self._document = document
                yield
        except BaseException:
            # Atom ids and staged references were provisional until the
            # catalog committed. A retry can use the same descriptor writer.
            self._atoms.clear()
            self._durable.clear()
            raise
        finally:
            self._document = None
        crashpoint('search-text-catalog-committed')

    def prepare_texts(self, texts: Iterable[str]) -> None:
        """Allocate a staging window's stable text identities with batch commits."""
        self._check(write=True)
        iterator = iter(texts)
        from daecore.testing.crashpoints import crashpoint

        while rows := list(islice(iterator, BATCH_ROWS)):
            atoms = self.root.texts(rows, document=self._document)
            if self._document is None:
                crashpoint('search-text-catalog-committed')
            for atom, digest in atoms:
                self._remember_atom(atom, digest)

    def _remember_atom(self, atom: int, digest: str) -> None:
        """Keep a saved text's identity ready. Its bytes need no staging any more."""
        key = bytes.fromhex(digest)
        self._remember_durable([key])
        self._atoms[digest] = atom
        self._atoms.move_to_end(digest)
        pending = self._pending.pop(key, None)
        if pending is not None:
            self._pending_bytes -= len(pending)
        while len(self._atoms) > BATCH_ROWS * 2:
            self._atoms.popitem(last=False)

    def text_atom(self, text: str) -> tuple[int, str]:
        self._check(write=True)
        digest = hashlib.sha256(text.encode('utf-8')).hexdigest()
        if digest not in self._atoms:
            self.prepare_texts([text])
        self._atoms.move_to_end(digest)
        return self._atoms[digest], digest

    @contextmanager
    def prepared_vectors(self, vectors: Iterable[bytes]):
        """Reuse only this descriptor writer's durable results for the current window."""
        self._check(write=True)
        previous = self._vector_repairs
        self._vector_repairs = self.root.repair_many(vectors)
        try:
            yield
        finally:
            self._vector_repairs = previous

    def repair_vector(self, payload: bytes) -> tuple[bytes, bool]:
        if payload not in self._vector_repairs:
            return self.root.repair(payload)
        key, changed = self._vector_repairs[payload]
        if changed:
            # Only the first occurrence observes a repair of these shared bytes.
            self._vector_repairs[payload] = key, False
        return key, changed

    def rollback(self) -> None:
        """Discard unflushed bytes; an earlier safe flush remains root-protected."""
        self._check()
        self._pending.clear()
        self._pending_bytes = 0

    def read(self, references: Iterable[bytes]) -> list[bytes]:
        """Hydrate in bounded batches, preserving the caller's order and repeats."""
        self._check()
        result = []
        iterator = iter(references)
        while keys := list(islice(iterator, BATCH_ROWS)):
            if any(type(key) is not bytes or len(key) != 32 for key in keys):
                raise ValueError('invalid retrieval payload reference')
            missing = list(dict.fromkeys(key for key in keys if key not in self._pending))
            found = dict(zip(missing, self.root.read(missing), strict=True))
            result.extend(self._pending[key] if key in self._pending else found[key] for key in keys)
        return result

    def places(self, references: Iterable[bytes]) -> dict[bytes, int]:
        """Where at most one batch of published payloads lies in the payload file."""
        self._check()
        return self.root.places(references)

    def read_places(self, places: Iterable[int]) -> dict[bytes, bytes]:
        self._check()
        return self.root.read_places(places)

    def read_between(self, first: int, last: int, *, length: int, wanted: Collection[bytes]) -> dict[bytes, bytes]:
        self._check()
        return self.root.read_between(first, last, length=length, wanted=wanted)

    def close(self) -> None:
        if not self._closed:
            self._pending.clear()
            self._atoms.clear()
            self._durable.clear()
            self._pending_bytes = 0
            self._closed = True
            self._lifetime.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def payloads(conn) -> IndexPayloads:
    """Require the actual bound index owner, never silently serve inline data."""
    owner = getattr(conn, 'payloads', None)
    if not isinstance(owner, IndexPayloads):
        raise SchemaMismatchError('Index shared-payload owner is unavailable; reopen the index.')
    return owner


def read_text_payloads(conn, keys: Iterable[bytes]) -> list[str]:
    """Shared texts by their stored digests; a malformed payload or reference is a schema fault."""
    try:
        return [value.decode('utf-8') for value in payloads(conn).read(keys)]
    except (UnicodeDecodeError, TypeError, ValueError) as exc:
        raise SchemaMismatchError('Shared retrieval text or its reference is invalid.') from exc


def read_texts(conn, references: Iterable[str]) -> list[str]:
    try:
        keys = [bytes.fromhex(value) for value in references]
    except (TypeError, ValueError) as exc:
        raise SchemaMismatchError('Shared retrieval text or its reference is invalid.') from exc
    return read_text_payloads(conn, keys)


def hydrate_text_rows(conn, rows) -> list[dict]:
    """Restore semantic chunk dictionaries at a bounded storage-read boundary.

    A whole stored row also carries the digest bytes behind its hex
    identities; the semantic dictionary keeps only the hex form.
    """
    result = [dict(row) for row in rows]
    texts = read_texts(conn, (row['content_ref'] for row in result))
    for row, text in zip(result, texts, strict=True):
        row.pop('content_ref')
        drop_digest_storage(row)
        row['content'] = text
    return result


def reference_batches(conn):
    """Walk the descriptor's actual references, including unpublished text deletes.

    The caller holds a metadata snapshot. Each column is read in the order of its own index, which is the order the
    catalog stores memberships in: linking a copy in any other order rewrites the same pages again and again.
    Repeated references are intentional, because removing them would take a corpus-sized Python set.
    """
    require_current_references(conn)
    tables = (
        ('search_atoms', 'text_sha256_bytes', False),
        ('lexical_pending', 'text_sha256', True),
        ('vec_chunks', 'embedding_ref', False),
        ('lexical_pages', 'reference', False),
        ('documents', 'text_sha256_bytes', False),
        ('documents', 'record_units_ref_bytes', False),
    )
    for table, column, hexadecimal in tables:
        # Only record documents have an optional text reference. A missing
        # reference elsewhere is damaged metadata, not an empty membership.
        optional = f' WHERE {column} IS NOT NULL' if table == 'documents' else ''
        cursor = conn.execute(f'SELECT {column} FROM {table}{optional} ORDER BY {column}')
        while rows := cursor.fetchmany(BATCH_ROWS):
            yield _reference_keys(rows, hexadecimal=hexadecimal)


def _reference_keys(rows, *, hexadecimal: bool) -> list[bytes]:
    try:
        return [bytes.fromhex(row[0]) if hexadecimal else bytes(row[0]) for row in rows]
    except (TypeError, ValueError) as exc:
        raise SchemaMismatchError('Index contains an invalid shared-payload reference.') from exc


def _within_budget(cursor):
    """Rows whose second column is a stored length, in batches of at most ``BATCH_ROWS`` rows and ``READ_BYTES`` of
    length, or of one row longer than that by itself, so a batch's size does not grow with the texts."""
    batch, size = [], 0
    for row in cursor:
        length = int(row[1] or 0)
        full = len(batch) == BATCH_ROWS or size + length > READ_BYTES
        if batch and full:
            yield batch
            batch, size = [], 0
        batch.append(row)
        size += length
    if batch:
        yield batch


def verify_payloads(conn) -> None:
    """Verify the generation's shared data at publication or in Doctor's inspection.

    Only the referenced population is read, in batches bounded by row count and by text length. This never
    runs on the recall path and never admits damaged data as a missing result.
    """
    owner = payloads(conn)
    own_snapshot = not conn.in_transaction
    if own_snapshot:
        conn.execute('BEGIN')
    try:
        _verify_passage_texts(conn)
        _verify_vectors(conn, owner)
        _verify_keyword_pages(conn, owner)
        _verify_documents(conn, owner)
    except (TypeError, ValueError) as exc:
        raise SchemaMismatchError('Index contains an invalid shared retrieval payload.') from exc
    finally:
        if own_snapshot:
            conn.rollback()


def _verify_passage_texts(conn) -> None:
    inconsistent = conn.execute(
        'SELECT 1 FROM chunks c LEFT JOIN chunk_search_atoms r ON r.chunk_id=c.id '
        'LEFT JOIN search_atoms a ON a.atom_id=r.atom_id '
        'WHERE a.atom_id IS NULL OR c.content_ref_bytes<>a.text_sha256_bytes '
        'OR c.content_length<>a.content_length LIMIT 1',
    ).fetchone()
    if inconsistent:
        raise SchemaMismatchError('Index passage text differs from its shared search identity.')
    for rows in _within_budget(conn.execute('SELECT text_sha256_bytes,content_length FROM search_atoms')):
        texts = read_text_payloads(conn, [row[0] for row in rows])
        if any(len(text) != row[1] for text, row in zip(texts, rows, strict=True)):
            raise SchemaMismatchError('Index text length differs from its shared payload.')


def _verify_vectors(conn, owner: IndexPayloads) -> None:
    import numpy as np

    from daecore.storage.index.vector_encoding import (
        _vector_dimension,
        pack_embedding,
        sign_codes,
        unpack_embeddings,
    )

    dimension = _vector_dimension(conn)
    cursor = conn.execute('SELECT v.embedding_ref,c.code FROM vec_chunks v LEFT JOIN vec_codes c ON c.rowid=v.rowid')
    while rows := cursor.fetchmany(BATCH_ROWS):
        values = owner.read(row[0] for row in rows)
        matrix = unpack_embeddings([pack_embedding(value) for value in values], dimension)
        if not np.isfinite(matrix).all():
            raise SchemaMismatchError('Index contains non-finite shared vectors.')
        _require_same_codes((row[1] for row in rows), sign_codes(matrix, dimension))


def _require_same_codes(stored, codes) -> None:
    """``search_integrity_faults`` reports a vector that has no code."""
    for value, code in zip(stored, codes, strict=True):
        if value is not None and bytes(value) != code.tobytes():
            raise SchemaMismatchError('Index discovery codes differ from their shared vectors.')


def _verify_keyword_pages(conn, owner: IndexPayloads) -> None:
    for rows in _within_budget(conn.execute('SELECT reference,length FROM lexical_pages')):
        values = owner.read(row[0] for row in rows)
        if any(len(value) != row[1] for value, row in zip(values, rows, strict=True)):
            raise SchemaMismatchError('Index keyword page length differs from its shared payload.')


def _verify_documents(conn, owner: IndexPayloads) -> None:
    from daecore.documents.record_units import decode_record_units

    for (reference,) in conn.execute('SELECT record_units_ref_bytes FROM documents WHERE format=\'records\''):
        decode_record_units(owner.read([bytes(reference)])[0])
    for rows in _within_budget(conn.execute(
            'SELECT text_sha256_bytes,text_length FROM documents WHERE text_sha256_bytes IS NOT NULL')):
        values = owner.read(bytes(row[0]) for row in rows)
        for value, row in zip(values, rows, strict=True):
            if len(value) != row[1]:
                raise SchemaMismatchError('Index document text length differs from its shared payload.')
            value.decode('utf-8')
