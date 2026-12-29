"""Unique exact-text search entries and their canonical chunk references.

Canonical chunk identities stay unchanged. Keyword data, the compact vector and its
sign code belong to one text entry; transactional triggers remove them only
after its last reference. Sign codes are partitioned per search scope so a
scoped query scans only the codes it may return.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import contextmanager
from itertools import islice

from daecore.sqlite_identity import schema_contract_faults, sql_contract_tokens
from daecore.storage import native
from daecore.storage.index.lexical import DDL as LEXICAL_DDL
from daecore.storage.index.lexical import DELETE_BODY, INSERT_BODY
from daecore.storage.index.lexical import initialize as initialize_lexical
from daecore.storage.index.vector_encoding import _vector_dimension, code_bytes, sign_codes
from daecore.time_utils import DateSelection

# Float32 rows are invalidated per block so a write retires a bounded set of
# cached accurate rows, never the whole generation.
DENSE_BLOCK_ROWS = 2048

# The fields read by ChunkSelection. Keep the hot membership scan separate
# from the much wider provenance row, with one transactional projection.
_ELIGIBILITY_FIELDS = (
    'memory_id', 'invalid_at', 'corpus_state',
    'workspace_id', 'source',
)
_OCCURRENCE_FIELDS = (
    *_ELIGIBILITY_FIELDS, 'corpus_date', 'updated_at', 'source_uid_bytes', 'position',
)
_OCCURRENCE_TYPES = {'source_uid_bytes': 'BLOB', 'position': 'INTEGER'}


def _is_day_sql(column: str) -> str:
    return (f"(length({column}) = 10 AND substr({column}, 1, 4) >= '0001' "
            f"AND date({column}, '+0 days') = {column})")


def _is_instant_sql(column: str) -> str:
    # Validate whole seconds separately: SQLite rounds fractions to milliseconds,
    # which can move .999999 into the next second. Our canonical parser emits
    # either whole seconds or six fractional digits, and ordering retains them.
    seconds = f"substr({column}, 1, 19) || 'Z'"
    return (
        f"(substr({column}, 1, 4) >= '0001' AND substr({column}, -1) = 'Z' "
        f"AND (length({column}) = 20 OR "
        f"(length({column}) = 27 AND substr({column}, 20, 1) = '.' "
        f"AND substr({column}, 21, 6) NOT GLOB '*[^0-9]*')) "
        f"AND strftime('%Y-%m-%dT%H:%M:%SZ', {seconds}, '+0 days') = ({seconds}))"
    )


def _timeline_choice_sql(day: str, instant: str, otherwise: str) -> str:
    """One CASE over the timeline's sources: the document's date, then when
    the current revision was first seen."""
    column = 'corpus_date'
    return (f'CASE WHEN {_is_day_sql(column)} THEN {day.format(column=column)} '
            f'WHEN {_is_instant_sql(column)} THEN {instant.format(column=column)} ELSE {otherwise} END')


# Every occurrence has a timeline position. A day sorts at its UTC midnight; a
# written text that is neither a day nor a UTC instant is not a date at all.
_DAY_START = 'T00:00:00.000000Z'
_DAY_POSITION = f"{{column}} || '{_DAY_START}'"
_INSTANT_POSITION = "CASE WHEN length({column}) = 20 THEN substr({column}, 1, 19) || '.000000Z' ELSE {column} END"
_TIMELINE_AT_SQL = _timeline_choice_sql(_DAY_POSITION, _INSTANT_POSITION, 'updated_at')
_TIMELINE_BASIS_SQL = _timeline_choice_sql("'{column}'", "'{column}'", "'updated_at'")
_TIMELINE_PRECISION_SQL = _timeline_choice_sql("'day'", "'instant'", "'instant'")


def day_position(day: str) -> str:
    """The stored timeline position of a date known only to ``day``."""
    return day + _DAY_START


def document_timeline_sql(alias: str) -> str:
    """The timeline columns of a ``documents`` row under ``alias``, as its passages carry them.

    A document holds one date and the basis that names where it came from.
    It is dated when that date is a day or a UTC instant, by the rule that
    validates a passage's, and its basis is anything but first indexing; a
    date whose provenance is unknown is still a date. Otherwise the document
    is undated, as a passage is, and stands at when it was first indexed.
    ``time_basis`` is the basis a reader is shown: an undated document says
    first indexed whatever was stored.
    """
    recorded, first_seen = f'{alias}.recorded_at', f'{alias}.first_indexed_at'
    stated = f"{alias}.time_basis <> 'first_indexed'"
    day, instant = f'({stated} AND {_is_day_sql(recorded)})', f'({stated} AND {_is_instant_sql(recorded)})'
    return (
        f"CASE WHEN {day} THEN {_DAY_POSITION.format(column=recorded)} "
        f"WHEN {instant} THEN {_INSTANT_POSITION.format(column=recorded)} "
        f"ELSE {_INSTANT_POSITION.format(column=first_seen)} END AS timeline_at, "
        f"CASE WHEN {day} OR {instant} THEN 'corpus_date' ELSE 'updated_at' END AS timeline_basis, "
        f"CASE WHEN {day} THEN 'day' ELSE 'instant' END AS timeline_precision, "
        f"CASE WHEN {day} OR {instant} THEN {alias}.time_basis ELSE 'first_indexed' END AS time_basis"
    )


def placed_dates_sql(relation: str) -> str:
    """The WITH terms that give ``relation``'s rows, as ``held``, the timeline columns their ``corpus_date`` decides.

    An undated row has no position here. A date is checked once for its position, which then decides the rest.
    """
    return (f"placed AS MATERIALIZED (SELECT *, {_timeline_choice_sql(_DAY_POSITION, _INSTANT_POSITION, 'NULL')} AS timeline_at "
            f'FROM ({relation})), '
            "held AS (SELECT *, CASE WHEN timeline_at IS NULL THEN 'updated_at' ELSE 'corpus_date' END AS timeline_basis, "
            "CASE WHEN timeline_at IS NOT NULL AND length(corpus_date) = 10 THEN 'day' ELSE 'instant' END "
            'AS timeline_precision FROM placed)')


def dated_within_sql(alias: str, dates: DateSelection) -> tuple[str, tuple[str, ...]]:
    """Whether a row under ``alias`` is dated within ``dates``, with its parameters.

    A date known only to the day matches by the civil days it falls between; a
    written instant, or a memory's recorded/source-written time, by the
    selection's spans. A passage known only by when it was indexed is undated
    and never matches. It reads only columns that ``chunks`` and
    ``search_occurrences`` share, so one predicate holds on either.
    """
    parameters: list[str] = []
    days = tuple(None if day is None else day.isoformat() for day in dates.days)

    def within(expression: str, low: str | None, high: str | None) -> str:
        clauses = [f'{expression} {operator} ?' for operator, bound in (('>=', low), ('<=', high)) if bound is not None]
        parameters.extend(bound for bound in (low, high) if bound is not None)
        return f"({' AND '.join(clauses)})" if clauses else '1'

    def instants(expression: str) -> str:
        sql, values = dates.sql(expression)
        parameters.extend(values)
        return sql

    column = f'{alias}.corpus_date'
    arms = (f'WHEN {_is_day_sql(column)} THEN {within(column, *days)}',
            f'WHEN {_is_instant_sql(column)} THEN {instants(_INSTANT_POSITION.format(column=column))}',
            f'WHEN {alias}.memory_id IS NOT NULL THEN {instants(f"{alias}.updated_at")}')
    return f"(CASE {' '.join(arms)} ELSE 0 END)", tuple(parameters)


_VECTOR_VIEW_DDL ="""CREATE VIEW IF NOT EXISTS chunk_vectors AS
    SELECT chunks.rowid AS rowid, vec_chunks.embedding_ref AS embedding_ref
    FROM chunks JOIN chunk_search_atoms ON chunk_search_atoms.chunk_id=chunks.id
    JOIN vec_chunks ON vec_chunks.rowid=chunk_search_atoms.atom_id"""

_ADVANCE_SEARCH_REVISION = """INSERT INTO daecore_meta(key, value) VALUES ('search_revision', '1')
    ON CONFLICT(key) DO UPDATE SET value=CAST(daecore_meta.value AS INTEGER)+1;"""


def _scope_sql(alias: str) -> str:
    return (f"CASE WHEN {alias}.memory_id IS NOT NULL THEN 'memory' "
            f"ELSE 'corpus:' || COALESCE({alias}.workspace_id, '') END")


def _searchable_sql(alias: str) -> str:
    """An occurrence that dense discovery may return: current memory or live corpus."""
    return (f'{alias}.invalid_at IS NULL AND '
            f"({alias}.memory_id IS NOT NULL OR {alias}.corpus_state='live')")


def _advance_scope_sql(alias: str) -> str:
    return (f'INSERT INTO search_scope_revisions(scope, revision) VALUES ({_scope_sql(alias)}, 1) '
            'ON CONFLICT(scope) DO UPDATE SET revision=revision+1;')


def _withdraw_scope_sql(alias: str, condition: str = '1') -> str:
    """Invalidate in-flight reads only when an occurrence may have been withdrawn."""
    return (
        'INSERT INTO search_scope_revisions(scope, revision) '
        f"SELECT 'withdraw:' || {_scope_sql(alias)}, 1 WHERE {_searchable_sql(alias)} AND ({condition}) "
        'ON CONFLICT(scope) DO UPDATE SET revision=revision+1;'
    )


def _code_block_sql(scope_sql: str, atom_sql: str) -> str:
    return f"'codes:' || ({scope_sql}) || ':' || ({atom_sql} / {native.BLOCK_ROWS})"


def _vector_revision_sql(alias: str) -> str:
    return (
        f"INSERT INTO search_scope_revisions(scope, revision) VALUES ('dense-block:' || ({alias}.rowid / {DENSE_BLOCK_ROWS}), 1) "
        'ON CONFLICT(scope) DO UPDATE SET revision=revision+1; '
        f"INSERT INTO search_scope_revisions(scope, revision) SELECT DISTINCT 'vector:' || {_scope_sql('r')}, 1 "
        f'FROM chunk_search_atoms r WHERE r.atom_id={alias}.rowid '
        'ON CONFLICT(scope) DO UPDATE SET revision=revision+1;'
    )


def _partition_insert_sql(alias: str) -> str:
    """Admit one occurrence's scope row when it is searchable and coded."""
    scope = _scope_sql(alias)
    return (
        'INSERT INTO search_scope_codes(scope, atom_id, code) '
        f'SELECT {scope}, {alias}.atom_id, v.code FROM vec_codes v '
        f'WHERE v.rowid={alias}.atom_id AND {_searchable_sql(alias)} '
        f'AND NOT EXISTS (SELECT 1 FROM search_scope_codes s WHERE s.scope={scope} AND s.atom_id={alias}.atom_id); '
    )


def _partition_delete_sql(alias: str) -> str:
    """Retire one occurrence's scope row when no searchable occurrence remains there."""
    scope = _scope_sql(alias)
    remaining = (
        'EXISTS (SELECT 1 FROM chunk_search_atoms r WHERE r.atom_id={atom} '
        f'AND {_scope_sql("r")}={scope} AND {_searchable_sql("r")})'
    ).format(atom=f'{alias}.atom_id')
    return (
        f'DELETE FROM search_scope_codes WHERE scope={scope} AND atom_id={alias}.atom_id AND NOT {remaining}; '
    )


def _partition_revision_sql(alias: str) -> str:
    # The global counter never resets inside a generation. Recreating an
    # emptied block therefore cannot reuse an old cache key, even though its
    # dead directory entry is removed immediately.
    key = _code_block_sql(f'{alias}.scope', f'{alias}.atom_id')
    return (
        _ADVANCE_SEARCH_REVISION
        + 'INSERT INTO search_scope_revisions(scope,revision) '
        f"SELECT {key}, CAST(value AS INTEGER) FROM daecore_meta WHERE key='search_revision' "
        'ON CONFLICT(scope) DO UPDATE SET revision=excluded.revision; '
        f'DELETE FROM search_scope_revisions WHERE scope={key} AND NOT EXISTS ('
        'SELECT 1 FROM search_scope_codes s '
        f'WHERE s.scope={alias}.scope AND s.atom_id>=({alias}.atom_id/{native.BLOCK_ROWS})*{native.BLOCK_ROWS} '
        f'AND s.atom_id<({alias}.atom_id/{native.BLOCK_ROWS}+1)*{native.BLOCK_ROWS}); '
    )


_VECTOR_TRIGGERS = (
    'CREATE TRIGGER IF NOT EXISTS scope_code_insert AFTER INSERT ON search_scope_codes '
    f'BEGIN {_partition_revision_sql("NEW")} END',
    'CREATE TRIGGER IF NOT EXISTS scope_code_delete AFTER DELETE ON search_scope_codes '
    f'BEGIN {_partition_revision_sql("OLD")} END',
    'CREATE TRIGGER IF NOT EXISTS scope_code_update AFTER UPDATE ON search_scope_codes '
    'WHEN OLD.scope<>NEW.scope OR OLD.atom_id<>NEW.atom_id OR OLD.code IS NOT NEW.code '
    f'BEGIN {_partition_revision_sql("OLD")} {_partition_revision_sql("NEW")} END',

    f'CREATE TRIGGER IF NOT EXISTS vector_revision_insert AFTER INSERT ON vec_chunks '
    f'BEGIN {_ADVANCE_SEARCH_REVISION} {_vector_revision_sql("NEW")} END',
    # A vector without a matching code is invisible to dense discovery until
    # the writer re-codes it; a stale code can never outlive its vector.
    f'CREATE TRIGGER IF NOT EXISTS vector_revision_delete AFTER DELETE ON vec_chunks '
    f'BEGIN {_ADVANCE_SEARCH_REVISION} {_vector_revision_sql("OLD")} '
    'DELETE FROM vec_codes WHERE rowid=OLD.rowid; END',
    'CREATE TRIGGER IF NOT EXISTS vector_revision_update AFTER UPDATE ON vec_chunks '
    'WHEN OLD.rowid<>NEW.rowid OR OLD.embedding_ref IS NOT NEW.embedding_ref '
    f'BEGIN {_ADVANCE_SEARCH_REVISION} {_vector_revision_sql("OLD")} {_vector_revision_sql("NEW")} '
    'DELETE FROM vec_codes WHERE rowid IN (OLD.rowid, NEW.rowid); END',
    # Sign codes fan out into every searchable scope of their text. Trigger
    # bodies inherit the firing statement's conflict policy, so partition
    # rows are guarded with NOT EXISTS rather than OR IGNORE.
    'CREATE TRIGGER IF NOT EXISTS code_partition_insert AFTER INSERT ON vec_codes BEGIN '
    'INSERT INTO search_scope_codes(scope, atom_id, code) '
    f'SELECT DISTINCT {_scope_sql("r")}, NEW.rowid, NEW.code FROM chunk_search_atoms r '
    f'WHERE r.atom_id=NEW.rowid AND {_searchable_sql("r")} AND NOT EXISTS '
    f'(SELECT 1 FROM search_scope_codes s WHERE s.scope={_scope_sql("r")} AND s.atom_id=NEW.rowid); END',
    'CREATE TRIGGER IF NOT EXISTS code_partition_delete BEFORE DELETE ON vec_codes BEGIN '
    'DELETE FROM search_scope_codes WHERE atom_id=OLD.rowid; END',
    'CREATE TRIGGER IF NOT EXISTS code_partition_update AFTER UPDATE ON vec_codes '
    'WHEN OLD.rowid<>NEW.rowid OR OLD.code IS NOT NEW.code BEGIN '
    'DELETE FROM search_scope_codes WHERE atom_id=OLD.rowid; '
    'INSERT INTO search_scope_codes(scope, atom_id, code) '
    f'SELECT DISTINCT {_scope_sql("r")}, NEW.rowid, NEW.code FROM chunk_search_atoms r '
    f'WHERE r.atom_id=NEW.rowid AND {_searchable_sql("r")} AND NOT EXISTS '
    f'(SELECT 1 FROM search_scope_codes s WHERE s.scope={_scope_sql("r")} AND s.atom_id=NEW.rowid); END',
)

# Ranking and eligibility changes invalidate a query. Build progress, health,
# usage counters and other operational metadata do not change its snapshot.
_CHUNK_QUERY_FIELDS = (
    'content_ref', *_ELIGIBILITY_FIELDS, 'correction_revision_identity',
    'corpus_date', 'updated_at',
)

_DDL = (
    """CREATE TABLE IF NOT EXISTS search_scope_revisions (
        scope TEXT PRIMARY KEY,
        revision INTEGER NOT NULL CHECK (typeof(revision)='integer' AND revision>=0)
    )""",
    # The text hash is stored as 32 bytes; the hex form readers expose is a
    # virtual column, so lookups and the covering index name the bytes.
    """CREATE TABLE IF NOT EXISTS search_atoms (
        atom_id INTEGER PRIMARY KEY,
        text_sha256_bytes BLOB NOT NULL UNIQUE CHECK (
            typeof(text_sha256_bytes)='blob' AND length(text_sha256_bytes)=32
        ),
        text_sha256 TEXT GENERATED ALWAYS AS (lower(hex(text_sha256_bytes))) VIRTUAL,
        content_length INTEGER NOT NULL CHECK(content_length>=0)
    )""",
    # Ranking needs the stable text hash without reading the passage body.
    # The rowid table keeps that body on the same pages as its identity.
    """CREATE INDEX IF NOT EXISTS search_atom_hash_lookup
        ON search_atoms(atom_id, text_sha256_bytes)""",
    f"""CREATE TABLE IF NOT EXISTS chunk_search_atoms (
        chunk_id TEXT NOT NULL UNIQUE REFERENCES chunks(id),
        atom_id INTEGER NOT NULL REFERENCES search_atoms(atom_id),
        {', '.join(f'{field} {_OCCURRENCE_TYPES.get(field, "TEXT")}' for field in _OCCURRENCE_FIELDS)},
        timeline_at TEXT GENERATED ALWAYS AS ({_TIMELINE_AT_SQL}) STORED,
        timeline_basis TEXT GENERATED ALWAYS AS ({_TIMELINE_BASIS_SQL}) STORED,
        timeline_precision TEXT GENERATED ALWAYS AS ({_TIMELINE_PRECISION_SQL}) STORED,
        PRIMARY KEY (atom_id, chunk_id)
    ) WITHOUT ROWID""",
    """CREATE INDEX IF NOT EXISTS search_occurrence_timeline
        ON chunk_search_atoms(workspace_id, timeline_at, chunk_id)""",
    """CREATE INDEX IF NOT EXISTS search_occurrence_activity
        ON chunk_search_atoms(workspace_id, updated_at DESC, chunk_id DESC)""",
    """CREATE INDEX IF NOT EXISTS search_occurrence_source
        ON chunk_search_atoms(source_uid_bytes, position, chunk_id)""",
    f"""CREATE VIEW IF NOT EXISTS search_occurrences AS
        SELECT r.atom_id, r.chunk_id AS id, {', '.join('r.' + field for field in _OCCURRENCE_FIELDS)},
            r.timeline_at, r.timeline_basis, r.timeline_precision
        FROM chunk_search_atoms r""",
    _VECTOR_VIEW_DDL,
    f"""CREATE TRIGGER IF NOT EXISTS search_atoms_insert AFTER INSERT ON search_atoms
        BEGIN {INSERT_BODY} END""",
    """CREATE TRIGGER IF NOT EXISTS search_atoms_immutable BEFORE UPDATE ON search_atoms
        BEGIN
            SELECT RAISE(ABORT, 'search text entries are immutable');
        END""",
    f"""CREATE TRIGGER IF NOT EXISTS search_atoms_delete AFTER DELETE ON search_atoms
        BEGIN
            {DELETE_BODY}
            DELETE FROM vec_chunks WHERE rowid=OLD.atom_id;
        END""",
    """CREATE TRIGGER IF NOT EXISTS chunks_delete_search AFTER DELETE ON chunks
        BEGIN
            DELETE FROM chunk_search_atoms WHERE chunk_id=OLD.id;
        END""",
    f"""CREATE TRIGGER IF NOT EXISTS chunk_search_insert AFTER INSERT ON chunk_search_atoms
        BEGIN {_ADVANCE_SEARCH_REVISION} {_advance_scope_sql('NEW')} {_partition_insert_sql('NEW')} END""",
    f"""CREATE TRIGGER IF NOT EXISTS chunk_search_delete_orphan
        AFTER DELETE ON chunk_search_atoms
        BEGIN
            {_ADVANCE_SEARCH_REVISION} {_advance_scope_sql('OLD')} {_partition_delete_sql('OLD')}
            {_withdraw_scope_sql('OLD')}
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
            {_withdraw_scope_sql('OLD', 'OLD.atom_id<>NEW.atom_id OR OLD.chunk_id<>NEW.chunk_id OR ' +
                                 ' OR '.join(f'OLD.{field} IS NOT NEW.{field}' for field in _ELIGIBILITY_FIELDS))}
            {_partition_delete_sql('OLD')} {_partition_insert_sql('NEW')}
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
    *_VECTOR_TRIGGERS,
)

_SCHEMA_CONTRACTS = {}
for _statement in (*_DDL, *LEXICAL_DDL):
    _tokens = sql_contract_tokens(_statement.replace('IF NOT EXISTS ', '', 1))
    if _tokens[1] != 'virtual':
        _SCHEMA_CONTRACTS[_tokens[2]] = (_tokens[1], _tokens)

_CODE_TRIGGER_PREFIXES = ('vector_revision_', 'code_partition_', 'scope_code_')

# Corpus lending looks up an atom by exact text. Memory lending joins a chunk to its vector through this view.
_LENDING_CONTRACTS = {name: _SCHEMA_CONTRACTS[name] for name in ('search_atoms', 'chunk_search_atoms', 'chunk_vectors')}


def code_table_ddl(embed_dim: int) -> tuple[str, ...]:
    """Sign codes per text and per searchable scope, with their width enforced.

    The atom index serves code retirement: a retired vector drops its rows
    from every scope, and without it each retirement scans the whole
    partition table (measured at 224 ms per deleted row on 316k rows).
    """
    width = code_bytes(embed_dim)
    check = f"CHECK(typeof(code)='blob' AND length(code)={width})"
    return (
        f'CREATE TABLE IF NOT EXISTS vec_codes (rowid INTEGER PRIMARY KEY, code BLOB NOT NULL {check})',
        'CREATE TABLE IF NOT EXISTS search_scope_codes ('
        f'scope TEXT NOT NULL, atom_id INTEGER NOT NULL, code BLOB NOT NULL {check}, '
        'PRIMARY KEY (scope, atom_id)) WITHOUT ROWID',
        'CREATE INDEX IF NOT EXISTS search_scope_code_atom ON search_scope_codes(atom_id)',
    )


def code_schema_matches(conn, embed_dim: int, *, for_reuse: bool = False) -> bool:
    """Check the per-text codes. Serving and copying also need the scope partitions and retirement index."""
    for statement in code_table_ddl(embed_dim):
        expected = sql_contract_tokens(statement.replace(' IF NOT EXISTS', ''))
        if for_reuse and expected[2] != 'vec_codes':
            continue
        row = conn.execute('SELECT sql FROM sqlite_master WHERE type=? AND name=?', expected[1:3]).fetchone()
        if not (row and row[0] and sql_contract_tokens(row[0]) == expected):
            return False
    return True


def search_schema_faults(conn) -> list[str]:
    """Read-only structural checks for the shared text/vector ownership."""
    def has_its_own_contract(name, present):
        # Missing dense storage has its own lane-degradation contract.
        return name.startswith(_CODE_TRIGGER_PREFIXES) and ('vec_chunks' not in present or 'vec_codes' not in present)

    return schema_contract_faults(conn, _SCHEMA_CONTRACTS, skip=has_its_own_contract)


def search_integrity_faults(conn) -> list[str]:
    """Check reference and payload ownership at build publication or in Doctor's inspection.

    These scans stay in SQLite with indexed joins. Normal query admission uses
    the structural check, so full-index verification does not enter recall latency.
    """
    checks = {
        'missing or mismatched text reference': (
            'SELECT 1 FROM chunks c LEFT JOIN chunk_search_atoms r ON r.chunk_id=c.id '
            'LEFT JOIN search_atoms a ON a.atom_id=r.atom_id '
            'WHERE a.atom_id IS NULL OR c.content_ref_bytes<>a.text_sha256_bytes '
            'OR c.content_length<>a.content_length LIMIT 1'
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
        'vector without sign code': (
            'SELECT 1 FROM vec_chunks v LEFT JOIN vec_codes c ON c.rowid=v.rowid '
            'WHERE c.rowid IS NULL LIMIT 1'
        ),
        'sign code without vector': (
            'SELECT 1 FROM vec_codes c LEFT JOIN vec_chunks v ON v.rowid=c.rowid '
            'WHERE v.rowid IS NULL LIMIT 1'
        ),
        'searchable occurrence without scope code': (
            'SELECT 1 FROM chunk_search_atoms r JOIN vec_codes v ON v.rowid=r.atom_id '
            f'WHERE {_searchable_sql("r")} AND NOT EXISTS (SELECT 1 FROM search_scope_codes s '
            f'WHERE s.scope={_scope_sql("r")} AND s.atom_id=r.atom_id AND s.code=v.code) LIMIT 1'
        ),
        'scope code without searchable occurrence': (
            'SELECT 1 FROM search_scope_codes s WHERE NOT EXISTS (SELECT 1 FROM chunk_search_atoms r '
            f'WHERE r.atom_id=s.atom_id AND {_scope_sql("r")}=s.scope AND {_searchable_sql("r")}) LIMIT 1'
        ),
    }
    return [name for name, query in checks.items() if conn.execute(query).fetchone()]


def scope_codes_missing(conn) -> bool:
    """Check every searchable vector's partition and its discovery directory.

    This runs at generation load, not per query. One healthy partition must
    not conceal a missing scope or block. Sealed-only vectors need no code.
    """
    return conn.execute(
        'SELECT 1 FROM chunk_search_atoms r JOIN vec_chunks v ON v.rowid=r.atom_id '
        f'WHERE {_searchable_sql("r")} AND NOT EXISTS ('
        'SELECT 1 FROM search_scope_codes s JOIN vec_codes c ON c.rowid=s.atom_id '
        f'JOIN search_scope_revisions d ON d.scope={_code_block_sql("s.scope", "s.atom_id")} '
        f'WHERE s.scope={_scope_sql("r")} AND s.atom_id=r.atom_id AND s.code=c.code) LIMIT 1',
    ).fetchone() is not None


def init_search_schema(conn) -> None:
    """Create search ownership after the canonical chunks and vector tables."""
    for statement in _DDL:
        conn.execute(statement)
    initialize_lexical(conn)


def init_vector_view(conn) -> None:
    conn.execute(_VECTOR_VIEW_DDL)
    for statement in _VECTOR_TRIGGERS:
        conn.execute(statement)


def advance_search_revision(conn) -> None:
    """Invalidate every vector block and code partition after full table replacement."""
    conn.execute(_ADVANCE_SEARCH_REVISION)
    conn.executemany("INSERT INTO search_scope_revisions VALUES(?, 1) "
                     'ON CONFLICT(scope) DO UPDATE SET revision=revision+1', [('vectors',), ('codes',)])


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


def withdrawal_revision(conn, *, workspace_ids=None, include_memory=True) -> int:
    """A scoped watermark for deletions or eligibility changes, excluding additions."""
    if workspace_ids is None:
        return int(conn.execute(
            "SELECT COALESCE(sum(revision), 0) FROM search_scope_revisions WHERE scope GLOB 'withdraw:*'",
        ).fetchone()[0])
    scopes = ['withdraw:corpus:' + workspace for workspace in sorted(set(workspace_ids))]
    if include_memory:
        scopes.append('withdraw:memory')
    return sum(row[0] for row in conn.execute(
        'SELECT revision FROM search_scope_revisions WHERE scope IN (SELECT value FROM json_each(?))',
        (json.dumps(scopes),),
    ))


def inference_reuse_compatible(conn) -> bool:
    """Admit earlier inference by its verified layout, without admitting it for serving.

    An older index can lend vectors when the passage layout and the relations
    used to find those vectors still match. Callers check the packed-vector
    layout, model contract and exact text. The predecessor stays read-only.
    """
    from daecore.schema_versions import INDEX_SCHEMA_VERSION
    from daecore.storage.database import DB_ERRORS
    from daecore.storage.index.schema import chunk_column_diff

    try:
        row = conn.execute("SELECT value FROM daecore_meta WHERE key='schema_version'").fetchone()
        if row is not None and str(row[0]) == str(INDEX_SCHEMA_VERSION):
            # The current number can still name a layout built while it was developed, with other passage columns.
            return not any(chunk_column_diff(conn))
        return not schema_contract_faults(conn, _LENDING_CONTRACTS) and not any(chunk_column_diff(conn))
    except DB_ERRORS:
        return False


def chunk_vector_relation(conn, *, for_reuse: bool = False) -> str:
    """Validate current vector ownership before any reuse or comparison."""
    from daecore.schema_versions import INDEX_SCHEMA_VERSION
    from daecore.storage.index.errors import SchemaMismatchError

    row = conn.execute(
        "SELECT value FROM daecore_meta WHERE key='schema_version'",
    ).fetchone()
    version = str(row[0]) if row is not None else None
    if version == str(INDEX_SCHEMA_VERSION) or (for_reuse and inference_reuse_compatible(conn)):
        return 'chunk_vectors'
    raise SchemaMismatchError(f'unsupported vector projection schema: {version}')


def exact_text_digest(content: str) -> bytes:
    """Hash the actual UTF-8 passage bytes, with no normalization."""
    return hashlib.sha256(content.encode('utf-8')).digest()


def exact_text_sha256(content: str) -> str:
    """The exact text digest as lowercase hex, the form readers expose."""
    return exact_text_digest(content).hex()


def _text_vectors(conn, digests: list[bytes], *, skip_incomplete: bool = False) -> list[tuple[bytes, bytes]]:
    """The vector reference of each text the index holds, looked up by exact text digest a bounded batch at a time;
    a held text whose vector is incomplete raises, or is left out with ``skip_incomplete``."""
    found = []
    for offset in range(0, len(digests), 512):
        batch = digests[offset:offset + 512]
        marks = ','.join('?' for _ in batch)
        for digest, vector, code in conn.execute(
                'SELECT a.text_sha256_bytes,v.embedding_ref,c.rowid FROM search_atoms a '
                'LEFT JOIN vec_chunks v ON v.rowid=a.atom_id LEFT JOIN vec_codes c ON c.rowid=a.atom_id '
                f'WHERE a.text_sha256_bytes IN ({marks})', tuple(batch)):
            if vector is None or code is None:
                if skip_incomplete:
                    continue
                raise ValueError('an existing search text has an incomplete vector')
            found.append((digest, vector))
    return found


def embedded_texts(conn, texts):
    """Select existing shared vectors by their exact input bytes, under the writer's generation lease."""
    by_digest = {exact_text_digest(text): text for text in texts}
    return {by_digest[digest] for digest, _vector in _text_vectors(conn, list(by_digest))}


def vectors_for_texts(conn, texts, *, lending: bool = False) -> dict[str, bytes]:
    """The packed vectors the index already holds for these exact texts; a text it does not hold is left out.

    Deleting a passage deletes its text's vector once nothing else uses that text, so a writer that deletes before
    it inserts reads here first the vectors it will reuse. ``lending`` reads a generation that lends its vectors to
    a build of the next one: a text it holds with an incomplete vector, as an older update could leave one, is left
    out, to be embedded, instead of raising.
    """
    from daecore.storage.index.payloads import payloads

    by_digest = {exact_text_digest(text): text for text in texts}
    found = _text_vectors(conn, list(by_digest), skip_incomplete=lending)
    vectors = payloads(conn).read(reference for _digest, reference in found)
    return {by_digest[digest]: vector for (digest, _reference), vector in zip(found, vectors, strict=True)}


def bind_chunk_text(conn, *, chunk_id: str, content: str) -> int:
    """Bind a persisted chunk to its immutable text within the caller's transaction."""
    chunk = conn.execute(
        'SELECT content_ref_bytes, ' + ', '.join(_OCCURRENCE_FIELDS) + ' FROM chunks WHERE id=?', (chunk_id,),
    ).fetchone()
    digest = exact_text_digest(content)
    if chunk is None or chunk[0] != digest:
        raise ValueError('search text must match a persisted chunk')
    row = conn.execute(
        'SELECT atom_id FROM search_atoms WHERE text_sha256_bytes=?', (digest,),
    ).fetchone()
    if row is None:
        from daecore.storage.index.payloads import payloads

        atom_id, _ = payloads(conn).text_atom(content)
        conn.execute(
            'INSERT INTO search_atoms(atom_id,text_sha256_bytes,content_length) VALUES (?, ?, ?)',
            (atom_id, digest, len(content)),
        )
    else:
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


def _checked_matrix(conn, packed):
    import numpy as np

    from daecore.storage.index.vector_encoding import unpack_embeddings

    matrix = unpack_embeddings(packed, _vector_dimension(conn))
    if not np.isfinite(matrix).all():
        raise ValueError('embedding contains non-finite values')
    return matrix


@contextmanager
def memory_payload_window(conn, texts, vectors):
    """Acquire text atoms and verified vector bytes before projecting their occurrences."""
    from daecore.storage.index.payloads import payloads

    owner = payloads(conn)
    owner.prepare_texts(texts)
    if vectors:
        _checked_matrix(conn, vectors.values())
    with owner.prepared_vectors(vectors.values()):
        yield


def _write_codes(conn, rows) -> None:
    """Store sign codes for freshly written vectors, in the same transaction."""
    if not rows:
        return
    from daecore.storage.index.vector_encoding import pack_embedding

    # Shared references carry no inline width; the generation's one geometry
    # authority must validate bytes before the first metadata write.
    atom_ids = [int(atom_id) for atom_id, _ in rows]
    matrix = _checked_matrix(conn, [pack_embedding(payload) for _, payload in rows])
    codes = sign_codes(matrix, matrix.shape[1])
    conn.executemany(
        'INSERT INTO vec_codes(rowid, code) VALUES (?, ?) ON CONFLICT(rowid) DO UPDATE SET code=excluded.code',
        ((atom_id, sqlite3.Binary(codes[index].tobytes())) for index, atom_id in enumerate(atom_ids)),
    )


def insert_chunk_vectors(conn, rows) -> int:
    """Store one vector and sign code per text, accepting bounded windows of chunk rowids.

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
            'SELECT chunks.rowid, chunk_search_atoms.atom_id, vec_chunks.embedding_ref '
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
        if vectors:
            from daecore.storage.index.payloads import payloads

            # Decode against the generation's declared width before staging
            # any metadata reference or its derived sign code.
            _write_codes(conn, list(vectors.items()))
            conn.executemany(
                'INSERT INTO vec_chunks(rowid, embedding_ref) VALUES (?, ?)',
                ((atom_id, payloads(conn).stage(bytes(value))) for atom_id, value in vectors.items()),
            )
            written += len(vectors)
    return written


def replace_chunk_vector(conn, chunk_rowid: int, payload: bytes) -> bool:
    """Repair one shared text in the caller's transaction, including rollback.

    Memory projection repairs one record at a time. A bulk replacement API
    would have to reconcile repeated text across arbitrary input windows;
    no production caller needs that operation.
    """
    row = conn.execute(
        'SELECT r.atom_id, v.embedding_ref FROM chunks c '
        'JOIN chunk_search_atoms r ON r.chunk_id=c.id '
        'LEFT JOIN vec_chunks v ON v.rowid=r.atom_id WHERE c.rowid=?',
        (int(chunk_rowid),),
    ).fetchone()
    if row is None:
        raise KeyError('vector repair requires an indexed chunk text reference')
    atom_id, existing = row
    from daecore.storage.index.payloads import payloads
    from daecore.storage.index.vector_encoding import pack_embedding

    payload = pack_embedding(payload)
    vector = _checked_matrix(conn, [payload])[0]
    reference, repaired = payloads(conn).repair_vector(payload)
    if existing is not None and bytes(existing) == reference:
        expected = sign_codes(vector, len(vector))[0].tobytes()
        code = conn.execute('SELECT code FROM vec_codes WHERE rowid=?', (atom_id,)).fetchone()
        expected_scopes = {row[0] for row in conn.execute(
            f'SELECT DISTINCT {_scope_sql("r")} FROM chunk_search_atoms r '
            f'WHERE r.atom_id=? AND {_searchable_sql("r")}', (atom_id,),
        )}
        actual_scopes = dict(conn.execute('SELECT scope, code FROM search_scope_codes WHERE atom_id=?', (atom_id,)))
        if (not repaired and code is not None and bytes(code[0]) == expected and set(actual_scopes) == expected_scopes
                and all(bytes(value) == expected for value in actual_scopes.values())):
            return False
        # Reinsert through the ordinary vector triggers: they retire stale
        # codes and invalidate both candidate and row caches transactionally.
        conn.execute('DELETE FROM vec_chunks WHERE rowid=?', (atom_id,))
    conn.execute('INSERT INTO vec_chunks(rowid, embedding_ref) VALUES (?, ?) '
                 'ON CONFLICT(rowid) DO UPDATE SET embedding_ref=excluded.embedding_ref',
                 (atom_id, reference))
    _write_codes(conn, [(int(atom_id), payload)])
    return True
