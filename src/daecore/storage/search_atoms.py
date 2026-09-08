"""Unique exact-text search entries and their canonical chunk references.

Canonical chunk identities stay unchanged. FTS and vectors belong to one
text entry; transactional triggers remove them only after its last reference.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from itertools import islice

from daecore.sqlite_identity import sql_contract_tokens

# Stable vector-block ownership for bounded reads and cache invalidation.
DENSE_BLOCK_ROWS = 2048

# The fields read by ChunkSelection. Keep the hot membership scan separate
# from the much wider provenance row, with one transactional projection.
_ELIGIBILITY_FIELDS = (
    'memory_id', 'invalid_at', 'served_to', 'corpus_state',
    'content_types', 'workspace_id', 'source',
)
_OCCURRENCE_FIELDS = (*_ELIGIBILITY_FIELDS, 'corpus_date', 'observed_at', 'source_uid', 'passage_ordinal')

_VECTOR_VIEW_DDL = """CREATE VIEW IF NOT EXISTS chunk_vectors AS
    SELECT chunks.rowid AS rowid, vec_chunks.embedding AS embedding
    FROM chunks JOIN chunk_search_atoms ON chunk_search_atoms.chunk_id=chunks.id
    JOIN vec_chunks ON vec_chunks.rowid=chunk_search_atoms.atom_id"""

_ADVANCE_SEARCH_REVISION = """INSERT INTO daecore_meta(key, value) VALUES ('search_revision', '1')
    ON CONFLICT(key) DO UPDATE SET value=CAST(daecore_meta.value AS INTEGER)+1;"""


def _scope_sql(alias: str) -> str:
    return (f"CASE WHEN {alias}.memory_id IS NOT NULL THEN 'memory' "
            f"ELSE 'corpus:' || COALESCE({alias}.workspace_id, '') END")


def _advance_scope_sql(alias: str) -> str:
    return (f'INSERT INTO search_scope_revisions(scope, revision) VALUES ({_scope_sql(alias)}, 1) '
            'ON CONFLICT(scope) DO UPDATE SET revision=revision+1;')

# Ranking and eligibility changes invalidate a query. Build progress, health,
# usage counters and other operational metadata do not change its snapshot.
_CHUNK_QUERY_FIELDS = (
    'content', *_ELIGIBILITY_FIELDS,
    'served_from', 'valid_at', 'correction_revision_identity',
    'corpus_date', 'observed_at',
)

_DDL = (
    """CREATE TABLE IF NOT EXISTS search_scope_revisions (
        scope TEXT PRIMARY KEY,
        revision INTEGER NOT NULL CHECK (typeof(revision)='integer' AND revision>=0)
    )""",
    """CREATE TABLE IF NOT EXISTS search_atoms (
        atom_id INTEGER PRIMARY KEY AUTOINCREMENT,
        text_sha256 TEXT NOT NULL UNIQUE CHECK (
            length(text_sha256)=64 AND text_sha256 NOT GLOB '*[^0-9a-f]*'
        ),
        content TEXT NOT NULL
    )""",
    # Ranking needs the stable text hash without reading the passage body.
    # The rowid table keeps that body on the same pages as its identity.
    """CREATE INDEX IF NOT EXISTS search_atom_hash_lookup
        ON search_atoms(atom_id, text_sha256)""",
    f"""CREATE TABLE IF NOT EXISTS chunk_search_atoms (
        chunk_id TEXT NOT NULL UNIQUE REFERENCES chunks(id),
        atom_id INTEGER NOT NULL REFERENCES search_atoms(atom_id),
        {', '.join(field + ' TEXT' for field in _OCCURRENCE_FIELDS if field != 'passage_ordinal')},
        passage_ordinal INTEGER,
        timeline_at TEXT GENERATED ALWAYS AS (
            CASE WHEN length(corpus_date)=10 AND date(corpus_date, '+0 days')=corpus_date
            THEN corpus_date || 'T00:00:00.000000Z' END
        ) STORED,
        PRIMARY KEY (atom_id, chunk_id)
    ) WITHOUT ROWID""",
    """CREATE INDEX IF NOT EXISTS search_occurrence_timeline
        ON chunk_search_atoms(workspace_id, timeline_at, chunk_id)""",
    """CREATE INDEX IF NOT EXISTS search_occurrence_activity
        ON chunk_search_atoms(workspace_id, observed_at DESC, chunk_id DESC)""",
    """CREATE INDEX IF NOT EXISTS search_occurrence_source
        ON chunk_search_atoms(source_uid, passage_ordinal, chunk_id)""",
    f"""CREATE VIEW IF NOT EXISTS search_occurrences AS
        SELECT r.atom_id, r.chunk_id AS id, {', '.join('r.' + field for field in _OCCURRENCE_FIELDS)},
            r.timeline_at,
            (SELECT content FROM search_atoms a WHERE a.atom_id=r.atom_id) AS content
        FROM chunk_search_atoms r""",
    """CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
        content, content='search_atoms', content_rowid='atom_id', tokenize='unicode61'
    )""",
    _VECTOR_VIEW_DDL,
    """CREATE TRIGGER IF NOT EXISTS search_atoms_insert AFTER INSERT ON search_atoms
        BEGIN
            INSERT INTO chunks_fts(rowid, content) VALUES(NEW.atom_id, NEW.content);
        END""",
    """CREATE TRIGGER IF NOT EXISTS search_atoms_immutable BEFORE UPDATE ON search_atoms
        BEGIN
            SELECT RAISE(ABORT, 'search text entries are immutable');
        END""",
    f"""CREATE TRIGGER IF NOT EXISTS search_atoms_delete AFTER DELETE ON search_atoms
        BEGIN
            INSERT INTO chunks_fts(chunks_fts, rowid, content)
                VALUES('delete', OLD.atom_id, OLD.content);
            DELETE FROM vec_chunks WHERE rowid=OLD.atom_id;
            INSERT INTO search_scope_revisions(scope, revision)
                VALUES ('dense-block:' || (OLD.atom_id / {DENSE_BLOCK_ROWS}), 1)
                ON CONFLICT(scope) DO UPDATE SET revision=revision+1;
        END""",
    """CREATE TRIGGER IF NOT EXISTS chunks_delete_search AFTER DELETE ON chunks
        BEGIN
            DELETE FROM chunk_search_atoms WHERE chunk_id=OLD.id;
        END""",
    f"""CREATE TRIGGER IF NOT EXISTS chunk_search_insert AFTER INSERT ON chunk_search_atoms
        BEGIN {_ADVANCE_SEARCH_REVISION} {_advance_scope_sql('NEW')} END""",
    f"""CREATE TRIGGER IF NOT EXISTS chunk_search_delete_orphan
        AFTER DELETE ON chunk_search_atoms
        BEGIN
            {_ADVANCE_SEARCH_REVISION} {_advance_scope_sql('OLD')}
            DELETE FROM search_atoms WHERE atom_id=OLD.atom_id AND NOT EXISTS (
                SELECT 1 FROM chunk_search_atoms WHERE atom_id=OLD.atom_id
            );
        END""",
    f"""CREATE TRIGGER IF NOT EXISTS chunk_search_update
        AFTER UPDATE ON chunk_search_atoms
        WHEN OLD.atom_id<>NEW.atom_id OR OLD.chunk_id<>NEW.chunk_id
            OR {' OR '.join(f'OLD.{field} IS NOT NEW.{field}' for field in _OCCURRENCE_FIELDS)}
        BEGIN
            {_ADVANCE_SEARCH_REVISION} {_advance_scope_sql('OLD')} {_advance_scope_sql('NEW')}
            DELETE FROM search_atoms WHERE atom_id=OLD.atom_id AND NOT EXISTS (
                SELECT 1 FROM chunk_search_atoms WHERE atom_id=OLD.atom_id
            );
        END""",
    f"""CREATE TRIGGER IF NOT EXISTS chunks_search_eligibility_update AFTER UPDATE ON chunks
        WHEN {' OR '.join(f'OLD.{field} IS NOT NEW.{field}' for field in _OCCURRENCE_FIELDS)}
        BEGIN
            UPDATE chunk_search_atoms SET
                {', '.join(f'{field}=NEW.{field}' for field in _OCCURRENCE_FIELDS)}
                WHERE chunk_id=NEW.id;
        END""",
    f"""CREATE TRIGGER IF NOT EXISTS chunks_search_revision_insert AFTER INSERT ON chunks
        BEGIN {_ADVANCE_SEARCH_REVISION} {_advance_scope_sql('NEW')} END""",
    f"""CREATE TRIGGER IF NOT EXISTS chunks_search_revision_delete AFTER DELETE ON chunks
        BEGIN {_ADVANCE_SEARCH_REVISION} {_advance_scope_sql('OLD')} END""",
    f"""CREATE TRIGGER IF NOT EXISTS chunks_search_revision_update AFTER UPDATE ON chunks
        WHEN {' OR '.join(f'OLD.{field} IS NOT NEW.{field}' for field in _CHUNK_QUERY_FIELDS)}
        BEGIN {_ADVANCE_SEARCH_REVISION} {_advance_scope_sql('OLD')} {_advance_scope_sql('NEW')} END""",
)

_SCHEMA_CONTRACTS = {}
for _statement in _DDL:
    _tokens = sql_contract_tokens(_statement.replace('IF NOT EXISTS ', '', 1))
    if _tokens[1] != 'virtual':
        _SCHEMA_CONTRACTS[_tokens[2]] = (_tokens[1], _tokens)


def search_schema_faults(conn) -> list[str]:
    """Read-only structural checks for the shared text/vector ownership."""
    present = {row[0]: (row[1], row[2]) for row in conn.execute('SELECT name, type, sql FROM sqlite_master')}
    faults = []
    for name, (kind, expected) in _SCHEMA_CONTRACTS.items():
        actual_kind, definition = present.get(name, (None, None))
        try:
            matches = actual_kind == kind and sql_contract_tokens(definition or '') == expected
        except ValueError:
            matches = False
        if not matches:
            faults.append(name)
    # A missing lexical/vector lane has its own degraded-service policy. When
    # present, it must use the shared-text layout rather than the old chunks FTS.
    if present.get('chunks_fts', (None,))[0] == 'table':
        columns = {str(row[1]) for row in conn.execute('PRAGMA table_info(chunks_fts)')}
        if columns != {'content'}:
            faults.append('chunks_fts columns')
    return sorted(faults)


def search_integrity_faults(conn) -> list[str]:
    """Check reference and payload ownership at build publication or deep inspection.

    These scans stay in SQLite with indexed joins. Normal query admission uses
    the structural check, so full-index verification does not enter recall latency.
    """
    checks = {
        'missing or mismatched text reference': (
            'SELECT 1 FROM chunks c LEFT JOIN chunk_search_atoms r ON r.chunk_id=c.id '
            'LEFT JOIN search_atoms a ON a.atom_id=r.atom_id '
            'WHERE a.atom_id IS NULL OR c.content<>a.content LIMIT 1'
        ),
        'orphan text reference': (
            'SELECT 1 FROM chunk_search_atoms r LEFT JOIN chunks c ON c.id=r.chunk_id '
            'WHERE c.id IS NULL LIMIT 1'
        ),
        'mismatched occurrence eligibility': (
            'SELECT 1 FROM chunk_search_atoms r JOIN chunks c ON c.id=r.chunk_id WHERE '
            + ' OR '.join(f'r.{field} IS NOT c.{field}' for field in _OCCURRENCE_FIELDS) + ' LIMIT 1'
        ),
        'unreferenced search text': (
            'SELECT 1 FROM search_atoms a WHERE NOT EXISTS '
            '(SELECT 1 FROM chunk_search_atoms r WHERE r.atom_id=a.atom_id) LIMIT 1'
        ),
        'orphan vector': (
            'SELECT 1 FROM vec_chunks v LEFT JOIN search_atoms a ON a.atom_id=v.rowid '
            'WHERE a.atom_id IS NULL LIMIT 1'
        ),
    }
    return [name for name, query in checks.items() if conn.execute(query).fetchone()]


def init_search_schema(conn) -> None:
    """Create search ownership after the canonical chunks and vector tables."""
    for statement in _DDL:
        conn.execute(statement)


def init_vector_view(conn) -> None:
    conn.execute(_VECTOR_VIEW_DDL)


def advance_search_revision(conn, *, atom_ids=None) -> None:
    """Mark a vector-lane mutation in its caller's transaction."""
    conn.execute(_ADVANCE_SEARCH_REVISION)
    if atom_ids is None:
        conn.execute("INSERT INTO search_scope_revisions VALUES('vectors', 1) "
                     'ON CONFLICT(scope) DO UPDATE SET revision=revision+1')
    elif atom_ids:
        placeholders = ','.join('?' for _ in atom_ids)
        conn.execute(
            f"INSERT INTO search_scope_revisions(scope, revision) SELECT DISTINCT 'vector:' || {_scope_sql('c')}, 1 "
            'FROM chunk_search_atoms r JOIN chunks c ON c.id=r.chunk_id '
            f'WHERE r.atom_id IN ({placeholders}) '
            'ON CONFLICT(scope) DO UPDATE SET revision=revision+1', tuple(atom_ids),
        )
        conn.executemany(
            'INSERT INTO search_scope_revisions(scope, revision) VALUES (?, 1) '
            'ON CONFLICT(scope) DO UPDATE SET revision=revision+1',
            [('dense-block:' + str(block_id),)
             for block_id in sorted({int(value) // DENSE_BLOCK_ROWS for value in atom_ids})],
        )


def search_revision(conn, *, workspace_ids=None, include_memory=True, include_vectors=True) -> int:
    """A monotone watermark for the populations this request can observe.

    Chronology excludes projected-memory and vector-only changes. Relevance
    includes global memory plus its selected corpus workspaces. Unscoped
    library consumers use the complete generation watermark.
    """
    if workspace_ids is not None:
        scopes = ['corpus:' + workspace for workspace in sorted(set(workspace_ids))]
        if include_memory:
            scopes.append('memory')
        if include_vectors:
            scopes.extend('vector:' + scope for scope in tuple(scopes))
            scopes.append('vectors')
        return sum(row[0] for row in conn.execute(
            'SELECT revision FROM search_scope_revisions '
            'WHERE scope IN (SELECT value FROM json_each(?))', (json.dumps(scopes),),
        ))
    row = conn.execute("SELECT value FROM daecore_meta WHERE key='search_revision'").fetchone()
    value = row[0] if row is not None else '0'
    if not str(value).isdecimal():
        raise ValueError('the search revision is invalid')
    return int(value)


def chunk_vector_relation(conn) -> str:
    """Read vectors when importing or comparing a supported predecessor index.

    Schema 20 is the C1 upgrade/rollback input. Its occurrence-owned vectors
    remain readable until that predecessor is retired; no new index writes it.
    """
    from daecore.schema_versions import INDEX_SCHEMA_VERSION
    from daecore.storage.profiles import SchemaMismatchError

    row = conn.execute(
        "SELECT value FROM daecore_meta WHERE key='schema_version'",
    ).fetchone()
    version = str(row[0]) if row is not None else None
    if version == str(INDEX_SCHEMA_VERSION):
        return 'chunk_vectors'
    if version == '20':
        return 'vec_chunks'
    raise SchemaMismatchError(f'unsupported vector projection schema: {version}')


def exact_text_sha256(content: str) -> str:
    """Hash the actual UTF-8 passage bytes, with no normalization."""
    return hashlib.sha256(content.encode('utf-8')).hexdigest()


def bind_chunk_text(conn, *, chunk_id: str, content: str) -> int:
    """Bind a persisted chunk to its immutable text within the caller's transaction."""
    chunk = conn.execute(
        'SELECT content, ' + ', '.join(_OCCURRENCE_FIELDS) + ' FROM chunks WHERE id=?', (chunk_id,),
    ).fetchone()
    if chunk is None or chunk[0] != content:
        raise ValueError('search text must match a persisted chunk')
    digest = exact_text_sha256(content)
    row = conn.execute(
        'SELECT atom_id, content FROM search_atoms WHERE text_sha256=?', (digest,),
    ).fetchone()
    if row is None:
        inserted = conn.execute(
            'INSERT INTO search_atoms(text_sha256, content) VALUES (?, ?)',
            (digest, content),
        )
        atom_id = int(inserted.lastrowid)
    else:
        if str(row[1]) != content:
            raise ValueError('search text digest matches different passage bytes')
        atom_id = int(row[0])
    copied = ('atom_id', *_OCCURRENCE_FIELDS)
    conn.execute(
        f"INSERT INTO chunk_search_atoms(chunk_id, {', '.join(copied)}) "
        f"VALUES ({', '.join('?' for _ in range(len(copied) + 1))}) "
        'ON CONFLICT(chunk_id) DO UPDATE SET '
        + ', '.join(f'{field}=excluded.{field}' for field in copied)
        + ' WHERE ' + ' OR '.join(f'{field} IS NOT excluded.{field}' for field in copied),
        (chunk_id, atom_id, *tuple(chunk)[1:]),
    )
    return atom_id


def insert_chunk_vectors(conn, rows) -> int:
    """Store one vector per text, accepting bounded windows of chunk rowids.

    A new occurrence reuses an existing vector. Repair is a single-text
    operation (replace_chunk_vector); a batch cannot supply conflicting
    replacements for different occurrences of that text. The caller owns
    the transaction and supplies vectors from the index's embedder.
    """
    pending = iter(rows)
    written = 0
    while window := list(islice(pending, 512)):
        by_chunk = {}
        for rowid, payload in window:
            by_chunk.setdefault(int(rowid), payload)
        placeholders = ','.join('?' for _ in by_chunk)
        found = conn.execute(
            'SELECT chunks.rowid, chunk_search_atoms.atom_id, vec_chunks.embedding '
            'FROM chunks JOIN chunk_search_atoms ON chunk_search_atoms.chunk_id=chunks.id '
            'LEFT JOIN vec_chunks ON vec_chunks.rowid=chunk_search_atoms.atom_id '
            f'WHERE chunks.rowid IN ({placeholders})', tuple(by_chunk),
        ).fetchall()
        if len(found) != len(by_chunk):
            raise KeyError('vector insertion requires an indexed chunk text reference')
        vectors = {}
        for chunk_rowid, atom_id, existing in found:
            payload = by_chunk[int(chunk_rowid)]
            if existing is None:
                vectors.setdefault(int(atom_id), payload)
        conn.executemany(
            'INSERT INTO vec_chunks(rowid, embedding) VALUES (?, ?)',
            ((atom_id, sqlite3.Binary(payload)) for atom_id, payload in vectors.items()),
        )
        if vectors:
            advance_search_revision(conn, atom_ids=tuple(vectors))
            written += len(vectors)
    return written


def replace_chunk_vector(conn, chunk_rowid: int, payload: bytes) -> bool:
    """Repair one shared text in the caller's transaction, including rollback.

    Memory projection repairs one record at a time. A bulk replacement API
    would have to reconcile repeated text across arbitrary input windows;
    no production caller needs that operation.
    """
    row = conn.execute(
        'SELECT r.atom_id, v.embedding FROM chunks c '
        'JOIN chunk_search_atoms r ON r.chunk_id=c.id '
        'LEFT JOIN vec_chunks v ON v.rowid=r.atom_id WHERE c.rowid=?',
        (int(chunk_rowid),),
    ).fetchone()
    if row is None:
        raise KeyError('vector repair requires an indexed chunk text reference')
    atom_id, existing = row
    if existing is not None and bytes(existing) == payload:
        return False
    # vec0 has no ON CONFLICT upsert. Both writes belong to this transaction.
    conn.execute('DELETE FROM vec_chunks WHERE rowid=?', (atom_id,))
    conn.execute('INSERT INTO vec_chunks(rowid, embedding) VALUES (?, ?)',
                 (atom_id, sqlite3.Binary(payload)))
    advance_search_revision(conn, atom_ids=(atom_id,))
    return True
