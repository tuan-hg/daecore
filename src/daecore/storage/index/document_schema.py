"""The tables behind indexed documents and written links, and the checks that they hold.

The status of every document citation a projected memory makes is cached beside
its links and judged again by each change to a document it can depend on, in the
same transaction (see ``storage.index.citation_reading``).
"""

from __future__ import annotations

from daecore.evidence_dates import TIME_BASES
from daecore.evidence_identity import EvidenceKind, sql_reference_check
from daecore.sqlite_identity import schema_contract_faults, sql_contract_tokens
from daecore.storage.index.document_visibility import DocumentVisibility

_DATE_BASES_SQL = ', '.join(f"'{basis}'" for basis in sorted(TIME_BASES))

_DOCUMENT_CHECK = sql_reference_check('id', EvidenceKind.DOCUMENT)
_MEMBER_CHECK = sql_reference_check('memory_id', EvidenceKind.IMPORTED)
# A note's link owner is its note id; the store validates its exact shape.
_NOTE_CHECK = "owner GLOB 'note_*'"
_LINK_SOURCE_CHECK = sql_reference_check('source_id', (EvidenceKind.DOCUMENT, EvidenceKind.MEMORY, EvidenceKind.IMPORTED))
_EDGE_CHECK = sql_reference_check('edge_id', EvidenceKind.EDGE)
_CITING_CHECK = sql_reference_check('memory_id', (EvidenceKind.MEMORY, EvidenceKind.IMPORTED))
_CITED_CHECK = sql_reference_check('cited_document_id', EvidenceKind.DOCUMENT)
_RESOLVED_CHECK = sql_reference_check('resolved_document_id', EvidenceKind.DOCUMENT)
_CITED_MEMORY_CHECK = sql_reference_check('cited_memory_id', EvidenceKind.IMPORTED)


def _digest_ddl(column: str, *, nullable: bool = False) -> str:
    shape = f"typeof({column}) = 'blob' AND length({column}) = 32"
    if nullable:
        return f'{column} BLOB CHECK ({column} IS NULL OR ({shape}))'
    return f'{column} BLOB NOT NULL CHECK ({shape})'


DOCUMENT_DDL = (
    f"""CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY CHECK ({_DOCUMENT_CHECK}),
    workspace_id TEXT NOT NULL CHECK (length(workspace_id) > 0),
    source_path TEXT NOT NULL CHECK (length(source_path) > 0),
    -- The identity the file's passages carry, by which a word found in them names the file.
    {_digest_ddl('source_uid_bytes')},
    source_path_key TEXT NOT NULL CHECK (length(source_path_key) > 0),
    folder_key TEXT NOT NULL,
    file_name_key TEXT NOT NULL CHECK (length(file_name_key) > 0),
    file_stem_key TEXT NOT NULL,
    declared_name_key TEXT,
    origin TEXT NOT NULL CHECK (origin IN ('corpus', 'imported')),
    format TEXT NOT NULL CHECK (format IN ('markdown', 'text', 'records')),
    corpus_state TEXT NOT NULL CHECK (corpus_state = 'live'),
    recorded_at TEXT NOT NULL CHECK (length(recorded_at) > 0),
    time_basis TEXT NOT NULL CHECK (time_basis IN ({_DATE_BASES_SQL})),
    first_indexed_at TEXT NOT NULL CHECK (length(first_indexed_at) > 0),
    {_digest_ddl('input_sha256_bytes')},
    {_digest_ddl('text_sha256_bytes', nullable=True)},
    {_digest_ddl('record_units_ref_bytes', nullable=True)},
    text_length INTEGER CHECK (text_length IS NULL OR text_length >= 0),
    -- Characters in everything the file says, records files included; text_length counts bytes.
    whole_length INTEGER NOT NULL CHECK (typeof(whole_length) = 'integer' AND whole_length >= 0),
    declared_name TEXT CHECK (declared_name IS NULL OR length(declared_name) > 0),
    extraction_json TEXT CHECK (extraction_json IS NULL OR (
        json_valid(extraction_json) AND json_type(extraction_json) = 'object'
        AND COALESCE(json_extract(extraction_json, '$.class') = 'native_text', 0)
        AND COALESCE(json_extract(extraction_json, '$.format') IN ('pdf', 'html', 'docx', 'pptx'), 0)
        AND COALESCE(json_type(extraction_json, '$.contract') = 'integer', 0)
        AND format = 'text' AND origin = 'corpus'
    )),
    CHECK ((format = 'records') = (text_sha256_bytes IS NULL)),
    CHECK ((format = 'records') = (record_units_ref_bytes IS NOT NULL)),
    CHECK ((text_sha256_bytes IS NULL) = (text_length IS NULL)),
    CHECK (format = 'markdown' OR declared_name IS NULL),
    CHECK ((declared_name IS NULL) = (declared_name_key IS NULL)),
    CHECK (origin = 'corpus' OR format <> 'records'),
    UNIQUE (workspace_id, source_path)
)""",
    """CREATE INDEX IF NOT EXISTS document_input_digest
    ON documents(workspace_id, input_sha256_bytes, source_path)""",
    """CREATE TABLE IF NOT EXISTS document_hygiene (
    file_id INTEGER PRIMARY KEY,
    document_id TEXT NOT NULL UNIQUE,
    features TEXT NOT NULL CHECK (json_type(features) = 'object'),
    units BLOB NOT NULL CHECK (typeof(units) = 'blob' AND length(units) % 32 = 0),
    spans BLOB NOT NULL CHECK (typeof(spans) = 'blob' AND (length(spans) = 0 OR length(spans)*4 = length(units)))
)""",
    f"""CREATE TABLE IF NOT EXISTS document_unit_postings (
    workspace_id TEXT NOT NULL,
    file_id INTEGER NOT NULL,
    {_digest_ddl('fingerprint')},
    occurrences INTEGER NOT NULL CHECK (occurrences > 0),
    PRIMARY KEY (file_id, fingerprint)
) WITHOUT ROWID""",
    """CREATE INDEX IF NOT EXISTS document_unit_files
    ON document_unit_postings(workspace_id, fingerprint, file_id, occurrences)""",
    """CREATE INDEX IF NOT EXISTS document_path_case
    ON documents(workspace_id, source_path_key)""",
    """CREATE INDEX IF NOT EXISTS document_file_name
    ON documents(workspace_id, folder_key, file_name_key, source_path)""",
    """CREATE INDEX IF NOT EXISTS document_file_stem
    ON documents(workspace_id, folder_key, file_stem_key, source_path)""",
    """CREATE INDEX IF NOT EXISTS document_declared_name
    ON documents(workspace_id, folder_key, declared_name_key, source_path)""",
    f"""CREATE TABLE IF NOT EXISTS document_outline (
    id TEXT PRIMARY KEY CHECK ({_DOCUMENT_CHECK}),
    document_id TEXT NOT NULL,
    ordinal INTEGER NOT NULL CHECK (ordinal >= 0),
    level INTEGER NOT NULL CHECK (level >= 0),
    parent_ordinal INTEGER CHECK (
        parent_ordinal IS NULL OR (parent_ordinal >= 0 AND parent_ordinal < ordinal)
    ),
    title TEXT,
    title_key TEXT,
    section_number TEXT,
    path TEXT NOT NULL,
    duplicate INTEGER NOT NULL CHECK (duplicate >= 0),
    slug TEXT,
    start_byte INTEGER NOT NULL CHECK (start_byte >= 0),
    heading_end_byte INTEGER NOT NULL,
    own_end_byte INTEGER NOT NULL,
    subtree_end_byte INTEGER NOT NULL,
    {_digest_ddl('own_fingerprint')},
    {_digest_ddl('body_fingerprint')},
    {_digest_ddl('body_text_fingerprint')},
    {_digest_ddl('subtree_fingerprint')},
    CHECK (start_byte <= heading_end_byte AND heading_end_byte <= own_end_byte
           AND own_end_byte <= subtree_end_byte),
    CHECK ((ordinal = 0) = (level = 0)),
    CHECK ((ordinal = 0) = (parent_ordinal IS NULL)),
    CHECK ((level = 0) = (title IS NULL)),
    CHECK ((title IS NULL) = (title_key IS NULL)),
    -- A heading an explicit outline supplies, as in RST, AsciiDoc or Org, has no slug.
    CHECK (level > 0 OR slug IS NULL),
    CHECK ((ordinal = 0) = (id = document_id)),
    UNIQUE (document_id, ordinal)
)""",
    """CREATE INDEX IF NOT EXISTS document_outline_slug
    ON document_outline(document_id, slug)""",
    """CREATE INDEX IF NOT EXISTS document_outline_title
    ON document_outline(document_id, title, ordinal)""",
    """CREATE INDEX IF NOT EXISTS document_outline_title_key
    ON document_outline(document_id, title_key, ordinal)""",
    """CREATE INDEX IF NOT EXISTS document_outline_number
    ON document_outline(document_id, section_number, ordinal)""",
    """CREATE INDEX IF NOT EXISTS document_outline_children
    ON document_outline(document_id, parent_ordinal, ordinal)""",
    # Exact normalized text identifies text-file moves. Origin filters
    # matching files before the two-candidate limit.
    """CREATE INDEX IF NOT EXISTS document_file_text
    ON documents(workspace_id, text_sha256_bytes, origin)""",
    """CREATE INDEX IF NOT EXISTS document_record_bytes
    ON documents(workspace_id, input_sha256_bytes, origin) WHERE format = 'records'""",
    """CREATE TABLE IF NOT EXISTS document_anchors (
    document_id TEXT NOT NULL,
    name TEXT NOT NULL CHECK (length(name) > 0),
    kind TEXT NOT NULL CHECK (kind IN ('heading', 'html', 'attribute')),
    ordinal INTEGER NOT NULL CHECK (ordinal >= 0),
    offset_byte INTEGER NOT NULL CHECK (offset_byte >= 0),
    PRIMARY KEY (document_id, offset_byte, kind, name)
) WITHOUT ROWID""",
    """CREATE INDEX IF NOT EXISTS document_anchor_name
    ON document_anchors(document_id, name)""",
    """CREATE TABLE IF NOT EXISTS document_links (
    document_id TEXT NOT NULL,
    ordinal INTEGER NOT NULL CHECK (ordinal >= 0),
    entry INTEGER NOT NULL CHECK (entry >= 0),
    start_byte INTEGER NOT NULL CHECK (start_byte >= 0),
    end_byte INTEGER NOT NULL,
    form TEXT NOT NULL CHECK (form IN ('explicit', 'mention')),
    kind TEXT NOT NULL CHECK (
        kind IN ('markdown', 'html', 'wiki', 'code', 'prose', 'section')
    ),
    written TEXT NOT NULL CHECK (length(written) > 0),
    target_kind TEXT NOT NULL CHECK (
        target_kind IN ('self', 'path', 'rooted', 'absolute', 'name', 'address')
    ),
    target TEXT NOT NULL,
    fragment TEXT,
    section TEXT,
    CHECK (start_byte < end_byte),
    CHECK ((kind = 'section') = (section IS NOT NULL)),
    PRIMARY KEY (document_id, ordinal)
) WITHOUT ROWID""",
    # Every memory ID a file's text or link targets spell, so an undo reads only the files that can name its memory.
    """CREATE TABLE IF NOT EXISTS document_memory_names (
    spelling TEXT NOT NULL CHECK (spelling GLOB 'mem_*'),
    document_id TEXT NOT NULL,
    PRIMARY KEY (spelling, document_id)
) WITHOUT ROWID""",
    """CREATE INDEX IF NOT EXISTS document_memory_name_document
    ON document_memory_names(document_id)""",
    # The keyword-index words of a file's text that none of its passages holds, usually none: a search for words
    # in whole files starts from the passages, and these name the files it would miss.
    """CREATE TABLE IF NOT EXISTS document_loose_words (
    word TEXT NOT NULL CHECK (length(word) > 0),
    document_id TEXT NOT NULL,
    PRIMARY KEY (word, document_id)
) WITHOUT ROWID""",
    """CREATE INDEX IF NOT EXISTS document_loose_word_document
    ON document_loose_words(document_id)""",
    """CREATE INDEX IF NOT EXISTS document_link_position
    ON document_links(document_id, start_byte, ordinal)""",
    # Each imported memory of a mirrored document, and where its own words lie
    # in that document's text, as UTF-8 byte offsets.
    f"""CREATE TABLE IF NOT EXISTS document_members (
    document_id TEXT NOT NULL,
    memory_id TEXT NOT NULL CHECK ({_MEMBER_CHECK}),
    words_start INTEGER NOT NULL CHECK (typeof(words_start) = 'integer' AND words_start >= 0),
    words_end INTEGER NOT NULL CHECK (typeof(words_end) = 'integer' AND words_end >= words_start),
    PRIMARY KEY (document_id, memory_id)
) WITHOUT ROWID""",
    """CREATE INDEX IF NOT EXISTS document_member_memory
    ON document_members(memory_id)""",
    # Owned bodies and local notes on either memory kind. Their source scope
    # governs revision visibility even when the last owner is removed.
    f"""CREATE TABLE IF NOT EXISTS memory_link_owners (
    memory_id TEXT NOT NULL CHECK ({_CITING_CHECK}),
    owner TEXT NOT NULL CHECK (owner = 'body' OR ({_NOTE_CHECK})),
    revision TEXT NOT NULL CHECK (length(revision) > 0),
    citing_scope TEXT,
    CHECK ((memory_id GLOB 'mem_*' AND citing_scope IS NULL)
        OR (memory_id GLOB 'imp_*' AND length(citing_scope) > 0 AND citing_scope IS NOT NULL AND owner <> 'body')),
    PRIMARY KEY (memory_id, owner)
) WITHOUT ROWID""",
    """CREATE TABLE IF NOT EXISTS memory_links (
    memory_id TEXT NOT NULL,
    owner TEXT NOT NULL,
    ordinal INTEGER NOT NULL CHECK (ordinal >= 0),
    start_byte INTEGER NOT NULL CHECK (start_byte >= 0),
    end_byte INTEGER NOT NULL,
    form TEXT NOT NULL CHECK (form IN ('explicit', 'mention')),
    kind TEXT NOT NULL CHECK (
        kind IN ('markdown', 'html', 'wiki', 'code', 'prose', 'section', 'id')
    ),
    written TEXT NOT NULL CHECK (length(written) > 0),
    target_kind TEXT NOT NULL CHECK (
        target_kind IN ('self', 'path', 'rooted', 'absolute', 'name', 'address', 'id')
    ),
    target TEXT NOT NULL,
    fragment TEXT,
    section TEXT,
    CHECK (start_byte < end_byte),
    CHECK ((kind = 'section') = (section IS NOT NULL)),
    PRIMARY KEY (memory_id, owner, ordinal)
) WITHOUT ROWID""",
    # Every place a stored link could land, so the links landing on a
    # document are found without reading every link: see resolution.link_keys.
    f"""CREATE TABLE IF NOT EXISTS link_keys (
    key TEXT NOT NULL CHECK (length(key) > 0),
    source_id TEXT NOT NULL CHECK ({_LINK_SOURCE_CHECK}),
    owner TEXT NOT NULL,
    ordinal INTEGER NOT NULL CHECK (ordinal >= 0),
    PRIMARY KEY (key, source_id, owner, ordinal)
) WITHOUT ROWID""",
    """CREATE INDEX IF NOT EXISTS link_key_source
    ON link_keys(source_id, owner)""",
    # Each document citation of a projected memory's body, as judged against
    # the documents indexed now: the locator it was judged from, the imported
    # memory whose own words it was judged in, the document it was judged in
    # and that document's revision, and when it was first seen stale.
    f"""CREATE TABLE IF NOT EXISTS citation_statuses (
    edge_id TEXT NOT NULL PRIMARY KEY CHECK ({_EDGE_CHECK}),
    cited_memory_id TEXT CHECK (cited_memory_id IS NULL OR ({_CITED_MEMORY_CHECK})),
    visibility TEXT NOT NULL CHECK (json_valid(visibility) AND json_type(visibility) = 'array'
                                   AND json_array_length(visibility) = 3),
    memory_id TEXT NOT NULL CHECK ({_CITING_CHECK}),
    citing_scope TEXT CHECK (citing_scope IS NULL OR length(citing_scope) > 0),
    owner TEXT NOT NULL CHECK (owner = 'body'),
    scope TEXT NOT NULL CHECK (length(scope) > 0),
    cited_document_id TEXT NOT NULL CHECK ({_CITED_CHECK}),
    {_digest_ddl('file_fingerprint')},
    locator TEXT NOT NULL CHECK (json_valid(locator)),
    quote TEXT CHECK (quote IS NULL OR length(quote) > 0),
    status TEXT CHECK (status IS NULL OR status IN ('current', 'modified', 'stale')),
    resolved_document_id TEXT CHECK (resolved_document_id IS NULL OR ({_RESOLVED_CHECK})),
    {_digest_ddl('target_revision', nullable=True)},
    heading TEXT CHECK (heading IS NULL OR json_valid(heading)),
    span_start INTEGER CHECK (span_start IS NULL OR span_start >= 0),
    span_end INTEGER,
    heading_entry INTEGER CHECK (heading_entry IS NULL OR heading_entry >= 0),
    CHECK ((memory_id GLOB 'imp_*') = (citing_scope IS NOT NULL)),
    CHECK (status IS NOT NULL OR (cited_memory_id IS NOT NULL AND resolved_document_id IS NULL)),
    CHECK ((resolved_document_id IS NULL) = (target_revision IS NULL)),
    CHECK (heading_entry IS NULL OR resolved_document_id IS NOT NULL),
    CHECK ((span_start IS NULL) = (span_end IS NULL)),
    CHECK (span_start IS NULL OR span_start < span_end)
)""",
    """CREATE INDEX IF NOT EXISTS citation_status_memory
    ON citation_statuses(memory_id)""",
    """CREATE INDEX IF NOT EXISTS citation_status_cited
    ON citation_statuses(cited_document_id)""",
    """CREATE INDEX IF NOT EXISTS citation_status_resolved
    ON citation_statuses(resolved_document_id, memory_id)""",
    """CREATE INDEX IF NOT EXISTS citation_status_words
    ON citation_statuses(scope, file_fingerprint)""",
    """CREATE INDEX IF NOT EXISTS citation_status_cited_memory
    ON citation_statuses(cited_memory_id) WHERE cited_memory_id IS NOT NULL""",
)

_CONTRACTS = {}
for _statement in DOCUMENT_DDL:
    _tokens = sql_contract_tokens(_statement.replace('IF NOT EXISTS ', '', 1))
    _CONTRACTS[_tokens[2]] = (_tokens[1], _tokens)


def init_document_schema(conn) -> None:
    """Create the document tables; the payload retention triggers follow them."""
    for statement in DOCUMENT_DDL:
        conn.execute(statement)


def document_schema_faults(conn) -> list[str]:
    """Names of document tables or indexes whose definition is not current."""
    return schema_contract_faults(conn, _CONTRACTS)


def document_integrity_faults(conn) -> list[str]:
    """Structural consistency of the document tables, checked at build publication."""
    checks = {
        'text document without its whole-file entry': (
            "SELECT 1 FROM documents d WHERE d.format <> 'records' AND NOT EXISTS ("
            'SELECT 1 FROM document_outline o WHERE o.document_id = d.id AND o.ordinal = 0) LIMIT 1'
        ),
        'record document with an outline': (
            "SELECT 1 FROM documents d WHERE d.format = 'records' AND EXISTS ("
            'SELECT 1 FROM document_outline o WHERE o.document_id = d.id) LIMIT 1'
        ),
        'outline entry without its document': (
            'SELECT 1 FROM document_outline o LEFT JOIN documents d ON d.id = o.document_id '
            'WHERE d.id IS NULL LIMIT 1'
        ),
        'anchor without its document': (
            'SELECT 1 FROM document_anchors a LEFT JOIN documents d ON d.id = a.document_id '
            'WHERE d.id IS NULL LIMIT 1'
        ),
        'link without its text document': (
            'SELECT 1 FROM document_links l LEFT JOIN documents d ON d.id = l.document_id '
            "WHERE d.id IS NULL OR d.format = 'records' LIMIT 1"
        ),
        'memory name without its document': (
            'SELECT 1 FROM document_memory_names n LEFT JOIN documents d ON d.id = n.document_id '
            'WHERE d.id IS NULL LIMIT 1'
        ),
        'loose word without its document': (
            'SELECT 1 FROM document_loose_words w LEFT JOIN documents d ON d.id = w.document_id '
            'WHERE d.id IS NULL LIMIT 1'
        ),
        'link beyond its text': (
            'SELECT 1 FROM document_links l JOIN documents d ON d.id = l.document_id '
            'WHERE l.end_byte > d.text_length LIMIT 1'
        ),
        'link outside its outline': (
            'SELECT 1 FROM document_links l WHERE NOT EXISTS (SELECT 1 FROM document_outline o '
            'WHERE o.document_id = l.document_id AND o.ordinal = l.entry) LIMIT 1'
        ),
        'link key without its link': (
            'SELECT 1 FROM link_keys k WHERE NOT EXISTS (SELECT 1 FROM document_links l '
            'WHERE l.document_id = k.source_id AND l.ordinal = k.ordinal) AND NOT EXISTS ('
            'SELECT 1 FROM memory_links m WHERE m.memory_id = k.source_id AND m.owner = k.owner '
            'AND m.ordinal = k.ordinal) LIMIT 1'
        ),
        'memory link without its owner': (
            'SELECT 1 FROM memory_links m WHERE NOT EXISTS (SELECT 1 FROM memory_link_owners o '
            'WHERE o.memory_id = m.memory_id AND o.owner = m.owner) LIMIT 1'
        ),
        'memory link owner without its memory': (
            'SELECT 1 FROM memory_link_owners o WHERE NOT EXISTS (SELECT 1 FROM chunks c '
            'WHERE c.memory_id = o.memory_id) LIMIT 1'
        ),
        'citation status without its memory': (
            'SELECT 1 FROM citation_statuses s WHERE NOT EXISTS (SELECT 1 FROM chunks c '
            'WHERE c.memory_id = s.memory_id) LIMIT 1'
        ),
        'citation status judged against another revision': (
            'SELECT 1 FROM citation_statuses s LEFT JOIN documents d ON d.id = s.resolved_document_id '
            'WHERE s.resolved_document_id IS NOT NULL AND (d.id IS NULL '
            'OR d.input_sha256_bytes <> s.target_revision) LIMIT 1'
        ),
        # A document citation is looked for elsewhere only while its own file is missing; an imported memory's is
        # never looked for elsewhere, and reads stale while the memory sits in another file.
        'present cited document judged elsewhere': (
            'SELECT 1 FROM citation_statuses s JOIN documents d ON d.id = s.cited_document_id '
            'WHERE (s.cited_memory_id IS NULL OR s.resolved_document_id IS NOT NULL) '
            'AND s.resolved_document_id IS NOT s.cited_document_id AND '
            + DocumentVisibility.row_sql('s.visibility', alias='d') + ' LIMIT 1'
        ),
        'outline beyond its text': (
            'SELECT 1 FROM document_outline o JOIN documents d ON d.id = o.document_id '
            'WHERE o.subtree_end_byte > d.text_length LIMIT 1'
        ),
        'document without projected passages': (
            "SELECT 1 FROM documents d WHERE d.origin = 'corpus' AND NOT EXISTS (SELECT 1 FROM chunks c "
            'WHERE c.memory_id IS NULL AND c.workspace_id = d.workspace_id '
            'AND c.source_path = d.source_path) LIMIT 1'
        ),
        'document named by another source identity': (
            "SELECT 1 FROM documents d WHERE d.origin = 'corpus' AND EXISTS (SELECT 1 FROM chunks c "
            'WHERE c.memory_id IS NULL AND c.workspace_id = d.workspace_id AND c.source_path = d.source_path '
            'AND c.source_uid_bytes <> d.source_uid_bytes) LIMIT 1'
        ),
        'projected passages without their document': (
            'SELECT 1 FROM chunks c WHERE c.memory_id IS NULL AND NOT EXISTS ('
            'SELECT 1 FROM documents d WHERE d.workspace_id = c.workspace_id '
            'AND d.source_path = c.source_path) LIMIT 1'
        ),
        'mirrored document without imported records': (
            "SELECT 1 FROM documents d WHERE d.origin = 'imported' AND NOT EXISTS ("
            'SELECT 1 FROM document_members m WHERE m.document_id = d.id) LIMIT 1'
        ),
        'member without its mirrored document': (
            'SELECT 1 FROM document_members m LEFT JOIN documents d ON d.id = m.document_id '
            "WHERE d.id IS NULL OR d.origin <> 'imported' LIMIT 1"
        ),
        'member words beyond their document': (
            'SELECT 1 FROM document_members m JOIN documents d ON d.id = m.document_id '
            'WHERE m.words_end > d.text_length LIMIT 1'
        ),
        'member without its projected record': (
            'SELECT 1 FROM document_members m WHERE NOT EXISTS (SELECT 1 FROM chunks c '
            'WHERE c.memory_id = m.memory_id) LIMIT 1'
        ),
    }
    return [name for name, query in checks.items() if conn.execute(query).fetchone()]


__all__ = [
    'DOCUMENT_DDL',
    'document_integrity_faults',
    'document_schema_faults',
    'init_document_schema',
]
