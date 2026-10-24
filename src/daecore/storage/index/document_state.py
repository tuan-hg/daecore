"""Indexed documents: one row per indexed file, its outline, anchors and written links.

Every file the index projects has a document row keyed by a ``doc_`` id derived
from its workspace and normalized path. A text document (Markdown or plain
text) also stores its normalized text as a shared catalog payload, the name its
front matter declares, its outline entries -- the file itself at ordinal 0, then
every heading -- its anchors, and its written links with their unresolved
targets. A record file (JSON, JSON Lines, CSV, logs) is a document with no
stored text: its records are its passages. Rows are derived and rebuildable;
``storage.index.document_writers`` writes them in the same transaction as the
file's passages.

The root outline entry shares the file's ``doc_`` id, so every walk handle a
document offers -- the file and each heading -- lives in the one outline table.
``IndexLinkView`` shows one reader the documents it may see, for resolving
links when they are read.

An owned memory's body and each of its notes have their written links too,
recorded with the revision they were found in, in the transaction that
projects the memory. The status of every document citation a projected memory
makes is cached beside them and judged again by each change to a document it
can depend on, in the same transaction (see ``storage.index.citation_reading``).
"""

from __future__ import annotations

import heapq
import json
import os
import posixpath
import sys
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from itertools import groupby, islice
from typing import Literal

from daecore.documents.identity import document_id
from daecore.documents.links import PROSE_PATHS_QUALIFIED, WrittenLink
from daecore.documents.outline import DocumentOutline, OutlineAnchor, OutlineEntry
from daecore.documents.resolution import (
    LinkSource,
    Resolution,
    VisibleDocument,
    fold_path,
    id_keys,
    incoming_keys,
    link_keys,
    resolve_link,
)
from daecore.evidence_identity import (
    MINIMUM_LOOKUP_LENGTH,
    AmbiguousEvidenceReference,
    EvidenceIdentityError,
    EvidenceKind,
    parse_lookup,
    resolve,
    sql_reference_check,
)
from daecore.sqlite_identity import sql_contract_tokens
from daecore.storage.index.document_visibility import DocumentVisibility

StoredFormat = Literal['markdown', 'text', 'records']
DocumentOrigin = Literal['corpus', 'imported']

_DOCUMENT_CHECK = sql_reference_check('id', EvidenceKind.DOCUMENT)
_MEMBER_CHECK = sql_reference_check('memory_id', EvidenceKind.IMPORTED)
_NOTE_CHECK = sql_reference_check('owner', EvidenceKind.EVENT)
_LINK_SOURCE_CHECK = sql_reference_check('source_id', (EvidenceKind.DOCUMENT, EvidenceKind.MEMORY, EvidenceKind.IMPORTED))
_EDGE_CHECK = sql_reference_check('edge_id', EvidenceKind.EDGE)
_CITING_CHECK = sql_reference_check('memory_id', (EvidenceKind.MEMORY, EvidenceKind.IMPORTED))
_CITED_CHECK = sql_reference_check('cited_document_id', EvidenceKind.DOCUMENT)
_RESOLVED_CHECK = sql_reference_check('resolved_document_id', EvidenceKind.DOCUMENT)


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
    source_path_key TEXT NOT NULL CHECK (length(source_path_key) > 0),
    folder_key TEXT NOT NULL,
    file_name_key TEXT NOT NULL CHECK (length(file_name_key) > 0),
    file_stem_key TEXT NOT NULL,
    declared_name_key TEXT,
    origin TEXT NOT NULL CHECK (origin IN ('corpus', 'imported')),
    format TEXT NOT NULL CHECK (format IN ('markdown', 'text', 'records')),
    corpus_state TEXT NOT NULL CHECK (corpus_state IN ('live', 'sealed')),
    {_digest_ddl('input_sha256_bytes')},
    {_digest_ddl('text_sha256_bytes', nullable=True)},
    text_length INTEGER CHECK (text_length IS NULL OR text_length >= 0),
    declared_name TEXT CHECK (declared_name IS NULL OR length(declared_name) > 0),
    extraction_json TEXT CHECK (extraction_json IS NULL OR (
        json_valid(extraction_json) AND json_type(extraction_json) = 'object'
        AND COALESCE(json_extract(extraction_json, '$.class') = 'native_text', 0)
        AND COALESCE(json_extract(extraction_json, '$.format') IN ('pdf', 'html', 'docx', 'pptx'), 0)
        AND COALESCE(json_extract(extraction_json, '$.contract') = 1, 0)
        AND format = 'markdown' AND origin = 'corpus'
    )),
    CHECK ((format = 'records') = (text_sha256_bytes IS NULL)),
    CHECK ((text_sha256_bytes IS NULL) = (text_length IS NULL)),
    CHECK (format = 'markdown' OR declared_name IS NULL),
    CHECK ((declared_name IS NULL) = (declared_name_key IS NULL)),
    CHECK (origin = 'corpus' OR format <> 'records'),
    UNIQUE (workspace_id, source_path)
)""",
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
    level INTEGER NOT NULL CHECK (level BETWEEN 0 AND 6),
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
    CHECK ((level = 0) = (slug IS NULL)),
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
    # Exact normalized text identifies text-file moves. Origin and archive
    # state filter matching files before the two-candidate limit.
    """CREATE INDEX IF NOT EXISTS document_file_text
    ON documents(workspace_id, text_sha256_bytes, origin, corpus_state)""",
    """CREATE INDEX IF NOT EXISTS document_record_bytes
    ON documents(workspace_id, input_sha256_bytes, origin, corpus_state) WHERE format = 'records'""",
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
    """CREATE INDEX IF NOT EXISTS document_link_position
    ON document_links(document_id, start_byte, ordinal)""",
    f"""CREATE TABLE IF NOT EXISTS document_members (
    document_id TEXT NOT NULL,
    memory_id TEXT NOT NULL CHECK ({_MEMBER_CHECK}),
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
    # Each document citation of a projected memory's body and active notes, as
    # judged against the documents indexed now: the locator it was judged from,
    # the document it was judged in and that document's revision, and when it
    # was first seen stale.
    f"""CREATE TABLE IF NOT EXISTS citation_statuses (
    edge_id TEXT NOT NULL CHECK ({_EDGE_CHECK}),
    history INTEGER NOT NULL CHECK (history IN (0, 1)),
    visibility TEXT NOT NULL CHECK (json_valid(visibility) AND json_type(visibility) = 'array'
                                   AND json_array_length(visibility) = 4),
    memory_id TEXT NOT NULL CHECK ({_CITING_CHECK}),
    citing_scope TEXT CHECK (citing_scope IS NULL OR length(citing_scope) > 0),
    owner TEXT NOT NULL CHECK (owner = 'body' OR ({_NOTE_CHECK})),
    scope TEXT NOT NULL CHECK (length(scope) > 0),
    cited_document_id TEXT NOT NULL CHECK ({_CITED_CHECK}),
    {_digest_ddl('file_fingerprint')},
    locator TEXT NOT NULL CHECK (json_valid(locator)),
    quote TEXT CHECK (quote IS NULL OR length(quote) > 0),
    status TEXT NOT NULL CHECK (status IN ('current', 'modified', 'stale')),
    resolved_document_id TEXT CHECK (resolved_document_id IS NULL OR ({_RESOLVED_CHECK})),
    {_digest_ddl('target_revision', nullable=True)},
    heading TEXT CHECK (heading IS NULL OR json_valid(heading)),
    span_start INTEGER CHECK (span_start IS NULL OR span_start >= 0),
    span_end INTEGER,
    heading_entry INTEGER CHECK (heading_entry IS NULL OR heading_entry >= 0),
    CHECK ((memory_id GLOB 'imp_*') = (citing_scope IS NOT NULL)),
    CHECK ((resolved_document_id IS NULL) = (target_revision IS NULL)),
    CHECK (heading_entry IS NULL OR resolved_document_id IS NOT NULL),
    CHECK ((span_start IS NULL) = (span_end IS NULL)),
    CHECK (span_start IS NULL OR span_start < span_end),
    CHECK (history IS json_extract(visibility, '$[1]')),
    PRIMARY KEY (edge_id, history)
)""",
    """CREATE INDEX IF NOT EXISTS citation_status_memory
    ON citation_statuses(memory_id)""",
    """CREATE INDEX IF NOT EXISTS citation_status_cited
    ON citation_statuses(cited_document_id)""",
    """CREATE INDEX IF NOT EXISTS citation_status_resolved
    ON citation_statuses(resolved_document_id, memory_id)""",
    """CREATE INDEX IF NOT EXISTS citation_status_words
    ON citation_statuses(scope, file_fingerprint)""",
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
    present = {
        row[0]: (row[1], row[2])
        for row in conn.execute('SELECT name, type, sql FROM sqlite_master')
    }
    faults = []
    for name, (kind, expected) in _CONTRACTS.items():
        actual_kind, definition = present.get(name, (None, None))
        try:
            matches = actual_kind == kind and sql_contract_tokens(definition or '') == expected
        except ValueError:
            matches = False
        if not matches:
            faults.append(name)
    return sorted(faults)


@dataclass(frozen=True, slots=True)
class StoredDocument:
    """A document row with its outline, anchors and written links, and its text
    when it was asked for."""

    id: str
    workspace_id: str
    source_path: str
    format: StoredFormat
    corpus_state: str
    input_sha256: str
    text_sha256: str | None
    text_length: int | None
    declared_name: str | None
    entries: tuple[OutlineEntry, ...]
    entry_ids: tuple[str, ...]
    anchors: tuple[OutlineAnchor, ...]
    links: tuple[WrittenLink, ...]
    text: str | None = None
    extraction: dict | None = None

    def outline(self) -> DocumentOutline | None:
        """The text document read with its text; None for a records file, which keeps none."""
        if self.text is None:
            if self.format != 'records':
                raise ValueError('a text document was read without its text')
            return None
        return DocumentOutline(self.format, self.text, self.entries, self.anchors, self.links, self.declared_name)


@contextmanager
def _one_snapshot(conn, *, protect_payloads: bool):
    """Every statement of one multi-part read sees the same committed state.

    A caller already inside a transaction owns the snapshot. Otherwise the read
    opens one and ends it, and shared payloads it hydrates stay protected for
    the whole read, beginning before its first statement.
    """
    from daecore.storage.index.payloads import payloads

    with ExitStack() as stack:
        if protect_payloads:
            stack.enter_context(payloads(conn).lease())
        own = not conn.in_transaction
        if own:
            conn.execute('BEGIN')
        try:
            yield
        finally:
            if own:
                conn.rollback()


LINKS_MEMORY = 'links:memory'
"""The links revision of owned memory, which every reader walks."""
_DOCUMENT_LINKS = 'links:document:'


def links_scope(scope: str) -> str:
    """The links revision of imported memory from one import source."""
    return 'links:scope:' + scope


def links_key(citing_scope: str | None) -> str:
    """The links revision a memory's own changes advance: owned memory's, or,
    for imported memory, its import source's, which only a reader whose
    consent admits that source walks."""
    return LINKS_MEMORY if citing_scope is None else links_scope(citing_scope)


def document_links_key(scope: str, origin: str, state: str, folder: str) -> str:
    """The links revision of one folder's documents of one scope, origin and
    archive state: the units a reader's visibility admits or leaves out."""
    return _DOCUMENT_LINKS + json.dumps(
        [scope, origin, state, folder], ensure_ascii=False, separators=(',', ':'),
    )


def links_changed(conn, key: str) -> None:
    """Advance one links revision, inside the transaction that changed its links."""
    conn.execute(
        'INSERT INTO search_scope_revisions(scope, revision) VALUES (?, 1) '
        'ON CONFLICT(scope) DO UPDATE SET revision = revision + 1',
        (key,),
    )


def links_revision(conn, scopes, visibility) -> int:
    """A watermark of what a reader of ``scopes`` can walk: it rises when a
    document that reader may see changes, when owned memory's links, citations
    or notes do, and when those of imported memory from one of those scopes do.

    ``visibility`` gives each scope's document eligibility. Archived documents
    count only for a reader of history, and folders a nested workspace owns
    never count for its enclosing scope, so a change the reader cannot see
    leaves the watermark as it was.
    """
    keys = [LINKS_MEMORY, *(links_scope(scope) for scope in sorted(set(scopes)))]
    row = conn.execute(
        'SELECT COALESCE(sum(revision), 0) FROM search_scope_revisions '
        'WHERE scope IN (SELECT value FROM json_each(?))',
        (json.dumps(keys),),
    ).fetchone()
    total = int(row[0])
    for scope in sorted(set(scopes)):
        admitted = visibility(scope)
        for state in ('live', 'sealed') if admitted.history else ('live',):
            # Every folder key of this scope, origin and state, and nothing else:
            # the folder is the one JSON string after this prefix.
            prefix = _DOCUMENT_LINKS + json.dumps(
                [scope, admitted.origin, state], ensure_ascii=False, separators=(',', ':'),
            )[:-1] + ',"'
            bounds = (prefix, prefix[:-1] + '#')
            if not admitted.excluded:
                total += int(conn.execute(
                    'SELECT COALESCE(sum(revision), 0) FROM search_scope_revisions WHERE scope >= ? AND scope < ?',
                    bounds,
                ).fetchone()[0])
                continue
            for key, revision in conn.execute(
                'SELECT scope, revision FROM search_scope_revisions WHERE scope >= ? AND scope < ?', bounds,
            ):
                folder = json.loads(key[len(_DOCUMENT_LINKS):])[3]
                if admitted.admits_folder(admitted.origin, state, folder):
                    total += int(revision)
    return total


def _entry_from_row(row) -> OutlineEntry:
    return OutlineEntry(
        ordinal=int(row['ordinal']),
        level=int(row['level']),
        title=row['title'],
        path=tuple(json.loads(row['path'])),
        duplicate=int(row['duplicate']),
        slug=row['slug'],
        parent=row['parent_ordinal'],
        start=int(row['start_byte']),
        heading_end=int(row['heading_end_byte']),
        own_end=int(row['own_end_byte']),
        subtree_end=int(row['subtree_end_byte']),
        own_fingerprint=bytes(row['own_fingerprint']),
        body_fingerprint=bytes(row['body_fingerprint']),
        body_text_fingerprint=bytes(row['body_text_fingerprint']),
        subtree_fingerprint=bytes(row['subtree_fingerprint']),
    )


_LINK_COLUMNS = (
    'ordinal, entry, start_byte, end_byte, form, kind, written, target_kind, target, '
    'fragment, section'
)


def link_from_row(row) -> WrittenLink:
    """Build a link from a positional row whose columns follow ``_LINK_COLUMNS``."""
    return WrittenLink(
        ordinal=int(row[0]),
        entry=int(row[1]),
        start=int(row[2]),
        end=int(row[3]),
        form=row[4],
        kind=row[5],
        written=str(row[6]),
        target_kind=row[7],
        target=str(row[8]),
        fragment=row[9],
        section=row[10],
    )


def read_document_links(
    conn, doc_id: str, *, first: int, last: int | None, after: tuple[int, int] | None, limit: int,
) -> tuple[WrittenLink, ...]:
    """A bounded page of links starting in a file or passage, in byte order."""
    if limit < 1:
        raise ValueError('a link page needs a positive limit')
    rows = conn.execute(
        f'SELECT {_LINK_COLUMNS} FROM document_links WHERE document_id = ? AND start_byte >= ? '
        + ('AND start_byte < ? ' if last is not None else '')
        + ('AND (start_byte, ordinal) > (?, ?) ' if after is not None else '')
        + 'ORDER BY start_byte, ordinal LIMIT ?',
        (doc_id, first, *((last,) if last is not None else ()), *(after or ()), limit),
    ).fetchall()
    return tuple(link_from_row(row) for row in rows)


def _anchors(conn, doc_id: str) -> tuple[OutlineAnchor, ...]:
    return tuple(
        OutlineAnchor(str(anchor[0]), anchor[1], int(anchor[2]), int(anchor[3]))
        for anchor in conn.execute(
            'SELECT name, kind, ordinal, offset_byte FROM document_anchors '
            'WHERE document_id = ? ORDER BY offset_byte, ordinal, kind, name',
            (doc_id,),
        ).fetchall()
    )


def read_document_by_id(
    conn, doc_id: str, *, include_text: bool = False, include_navigation: bool = True,
) -> StoredDocument | None:
    """One document with its outline, anchors and links, all from one committed state.

    ``include_text`` also hydrates a text document's normalized text inside
    that same read, so the text and the byte ranges always belong to one
    revision of the file. Citation-only reads omit navigation: anchors and
    written links cannot affect a locator's status.
    """
    with _one_snapshot(conn, protect_payloads=include_text):
        row = conn.execute(
            'SELECT id, workspace_id, source_path, format, corpus_state, input_sha256_bytes, '
            'text_sha256_bytes, text_length, declared_name, extraction_json FROM documents WHERE id = ?',
            (doc_id,),
        ).fetchone()
        if row is None:
            return None
        entry_rows = conn.execute(
            'SELECT * FROM document_outline WHERE document_id = ? ORDER BY ordinal',
            (doc_id,),
        ).fetchall()
        anchors = _anchors(conn, doc_id) if include_navigation else ()
        links = tuple(
            link_from_row(link)
            for link in conn.execute(
                f'SELECT {_LINK_COLUMNS} FROM document_links WHERE document_id = ? ORDER BY ordinal',
                (doc_id,),
            ).fetchall()
        ) if include_navigation else ()
        text = None
        if include_text and row[6] is not None:
            from daecore.storage.index.payloads import read_text_payloads

            text = read_text_payloads(conn, [bytes(row[6])])[0]
    return StoredDocument(
        id=str(row[0]),
        workspace_id=str(row[1]),
        source_path=str(row[2]),
        format=row[3],
        corpus_state=str(row[4]),
        input_sha256=bytes(row[5]).hex(),
        text_sha256=bytes(row[6]).hex() if row[6] is not None else None,
        text_length=int(row[7]) if row[7] is not None else None,
        declared_name=row[8],
        entries=tuple(_entry_from_row(entry) for entry in entry_rows),
        entry_ids=tuple(str(entry['id']) for entry in entry_rows),
        anchors=anchors,
        links=links,
        text=text,
        extraction=json.loads(row[9]) if row[9] is not None else None,
    )


def read_document_text(conn, doc_id: str) -> str | None:
    """Normalized text alone for an excerpt, without hydrating the outline."""
    from daecore.storage.index.payloads import read_text_payloads

    with _one_snapshot(conn, protect_payloads=True):
        row = conn.execute('SELECT text_sha256_bytes FROM documents WHERE id = ?', (doc_id,)).fetchone()
        return read_text_payloads(conn, [bytes(row[0])])[0] if row is not None and row[0] is not None else None


def _record_document_texts(conn, document: StoredDocument) -> Iterator[tuple[str, str, str]]:
    """Exact retained parser units for a record file, including overflow parents.

    Return identity, text digest and text. Child passages cannot prove that a
    written reference did not cross a split boundary. Missing parents or partial
    passage groups therefore refuse this complete read instead of skipping text.
    The caller may hold a larger snapshot; payload protection spans iteration.
    """
    from daecore.storage.index.payloads import read_text_payloads

    if document.format != 'records':
        raise ValueError('record text requires a records document')
    with _one_snapshot(conn, protect_payloads=True):
        rows = conn.execute(
            'SELECT parent_id, passage_count, passage_ordinal, parent_content_hash_bytes, '
            'passage_content_hash_bytes, content_ref_bytes FROM chunks '
            'WHERE memory_id IS NULL AND workspace_id = ? AND source_path = ? '
            'ORDER BY parent_id, passage_ordinal', (document.workspace_id, document.source_path),
        )
        found = False
        for identity, grouped in groupby(rows, key=lambda row: row[0]):
            found = True
            children = list(grouped)
            first, count = children[0], children[0][1]
            if (len(children) != count or [row[2] for row in children] != list(range(count))
                    or any(row[1] != count or row[3] != first[3] for row in children)):
                raise ValueError('a retained record has incomplete passage geometry')
            if count == 1:
                if first[3] != first[4]:
                    raise ValueError('a retained record does not contain its whole parser unit')
                reference = bytes(first[5])
            else:
                parent = conn.execute(
                    'SELECT content_ref_bytes, passage_content_hash_bytes FROM chunk_parents '
                    'WHERE id = ? AND workspace_id = ? AND source_path = ? AND memory_id IS NULL',
                    (identity, document.workspace_id, document.source_path),
                ).fetchone()
                if parent is None or parent[1] != first[3]:
                    raise ValueError('a split record has no matching retained parent')
                reference = bytes(parent[0])
            yield str(identity), reference.hex(), read_text_payloads(conn, [reference])[0]
        if not found:
            raise ValueError('a record document has no retained passages')


def retained_document_texts(conn) -> Iterator[tuple[str, str, StoredFormat, str, str]]:
    """Complete retained source units: unit ID, document ID, format, digest, text.

    A passage without its document cannot be silently excluded. One SQL
    snapshot and shared-payload lease cover the entire traversal, including
    text documents whose exact body is stored independently of their passages.
    """
    with _one_snapshot(conn, protect_payloads=True):
        if conn.execute(
            'SELECT 1 FROM chunks c WHERE c.memory_id IS NULL AND NOT EXISTS ('
            'SELECT 1 FROM documents d WHERE d.workspace_id=c.workspace_id '
            'AND d.source_path=c.source_path) LIMIT 1',
        ).fetchone():
            raise ValueError('a retained source passage has no document')
        if conn.execute(
            'SELECT 1 FROM chunk_parents p WHERE p.memory_id IS NULL AND ('
            'NOT EXISTS (SELECT 1 FROM documents d WHERE d.workspace_id=p.workspace_id '
            'AND d.source_path=p.source_path) OR NOT EXISTS ('
            'SELECT 1 FROM chunks c WHERE c.parent_id=p.id AND c.memory_id IS NULL '
            'AND c.workspace_id=p.workspace_id AND c.source_path=p.source_path)) LIMIT 1',
        ).fetchone():
            raise ValueError('a retained source parent has no document or child group')
        for (identity,) in conn.execute('SELECT id FROM documents ORDER BY id'):
            document = read_document_by_id(conn, identity, include_text=True, include_navigation=False)
            if document is None or document.format != 'records' and document.text is None:
                raise ValueError('a retained source could not be read completely')
            units = (_record_document_texts(conn, document) if document.format == 'records'
                     else [(document.id, document.text_sha256, document.text)])
            for unit, digest, text in units:
                yield unit, document.id, document.format, digest, text


def read_document(
    conn, workspace_id: str, source_path: str, *, include_text: bool = False,
) -> StoredDocument | None:
    """One file's document, or None when the index holds none."""
    return read_document_by_id(
        conn, document_id(workspace_id, source_path), include_text=include_text,
    )


def document_membership(conn):
    """Ordered ``document:<id>`` items, one per document row."""
    return (
        f'document:{row[0]}'
        for row in conn.execute("SELECT id FROM documents WHERE origin = 'corpus' ORDER BY id")
    )


def document_payload_membership(conn):
    """Ordered document items bound to every stored value of the row, outline,
    anchors and links."""
    for row in conn.execute(
        'SELECT id, workspace_id, source_path, format, corpus_state, input_sha256_bytes, '
        'text_sha256_bytes, text_length, declared_name, source_path_key, file_name_key, file_stem_key, declared_name_key, folder_key, extraction_json '
        "FROM documents WHERE origin = 'corpus' ORDER BY id"
    ):
        doc_id = str(row[0])
        entries = [
            [value.hex() if isinstance(value, bytes) else value for value in entry]
            for entry in conn.execute(
                'SELECT id, ordinal, level, parent_ordinal, title, title_key, section_number, path, duplicate, slug, '
                'start_byte, heading_end_byte, own_end_byte, subtree_end_byte, own_fingerprint, '
                'body_fingerprint, body_text_fingerprint, subtree_fingerprint FROM document_outline '
                'WHERE document_id = ? ORDER BY ordinal',
                (doc_id,),
            )
        ]
        anchors = [
            list(anchor)
            for anchor in conn.execute(
                'SELECT name, kind, ordinal, offset_byte FROM document_anchors '
                'WHERE document_id = ? ORDER BY offset_byte, kind, name',
                (doc_id,),
            )
        ]
        links = [
            list(link)
            for link in conn.execute(
                f'SELECT {_LINK_COLUMNS} FROM document_links WHERE document_id = ? ORDER BY ordinal',
                (doc_id,),
            )
        ]
        payload = json.dumps(
            [
                [value.hex() if isinstance(value, bytes) else value for value in row],
                entries,
                anchors,
                links,
            ],
            ensure_ascii=False,
            separators=(',', ':'),
        )
        yield f'document:{doc_id}\x00{payload}'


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
        # A citation is looked for elsewhere only while its own file is missing.
        'present cited document judged elsewhere': (
            'SELECT 1 FROM citation_statuses s JOIN documents d ON d.id = s.cited_document_id '
            'WHERE s.resolved_document_id IS NOT s.cited_document_id AND '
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
        'member without its projected record': (
            'SELECT 1 FROM document_members m WHERE NOT EXISTS (SELECT 1 FROM chunks c '
            'WHERE c.memory_id = m.memory_id) LIMIT 1'
        ),
    }
    return [name for name, query in checks.items() if conn.execute(query).fetchone()]


def document_input_digest(conn, doc_id: str) -> str | None:
    """The parser-input digest a stored document was built from, if it is stored."""
    row = conn.execute('SELECT input_sha256_bytes FROM documents WHERE id = ?', (doc_id,)).fetchone()
    return bytes(row[0]).hex() if row is not None else None


def write_memory_links(
    conn, memory_id: str, owners: Sequence[tuple[str, str, Sequence[WrittenLink]]],
    *, citing_scope: str | None = None, fresh: bool = False,
) -> None:
    """Make one memory's local link owners exactly ``owners``: each its owner
    (``body`` or a note's event id), the revision its links were found in, and
    those links. Links follow their revision, so owners already stored at the
    same revisions are left as they are. Inside the caller's transaction.
    ``fresh`` is for a full projection that already cleared the link tables
    and advanced their revisions in this transaction; insert without rereading
    those empty rows or advancing the revision for each record again."""
    stored = set() if fresh else {(owner, revision, scope) for owner, revision, scope in conn.execute(
        'SELECT owner, revision, citing_scope FROM memory_link_owners WHERE memory_id = ?', (memory_id,),
    )}
    if stored == {(owner, revision, citing_scope) for owner, revision, _links in owners}:
        return
    if not fresh:
        delete_memory_links(conn, memory_id)
        links_changed(conn, links_key(citing_scope))
    conn.executemany(
        'INSERT INTO memory_link_owners(memory_id, owner, revision, citing_scope) VALUES (?, ?, ?, ?)',
        [(memory_id, owner, revision, citing_scope) for owner, revision, _links in owners],
    )
    conn.executemany(
        'INSERT INTO memory_links(memory_id, owner, ordinal, start_byte, end_byte, form, kind, '
        'written, target_kind, target, fragment, section) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
        [
            (
                memory_id, owner, link.ordinal, link.start, link.end, link.form, link.kind,
                link.written, link.target_kind, link.target, link.fragment, link.section,
            )
            for owner, _revision, links in owners
            for link in links
        ],
    )
    conn.executemany(
        'INSERT INTO link_keys(key, source_id, owner, ordinal) VALUES (?, ?, ?, ?)',
        [
            (key, memory_id, owner, link.ordinal)
            for owner, _revision, links in owners
            for link in links
            for key in link_keys(link, LinkSource())
        ],
    )


def delete_memory_links(conn, memory_id: str) -> None:
    scopes = conn.execute(
        'SELECT DISTINCT citing_scope FROM memory_link_owners WHERE memory_id = ?', (memory_id,),
    ).fetchall()
    conn.execute('DELETE FROM link_keys WHERE source_id = ?', (memory_id,))
    conn.execute('DELETE FROM memory_links WHERE memory_id = ?', (memory_id,))
    conn.execute('DELETE FROM memory_link_owners WHERE memory_id = ?', (memory_id,))
    for (scope,) in scopes:
        links_changed(conn, links_key(scope))


def clear_memory_links(conn) -> None:
    """Remove every memory's links, as a whole memory projection does first."""
    scopes = conn.execute('SELECT DISTINCT citing_scope FROM memory_link_owners').fetchall()
    conn.execute("DELETE FROM link_keys WHERE source_id GLOB 'mem_*' OR source_id GLOB 'imp_*'")
    conn.execute('DELETE FROM memory_links')
    conn.execute('DELETE FROM memory_link_owners')
    for (scope,) in scopes:
        links_changed(conn, links_key(scope))


def matching_memory_link_owners(conn, memory_id: str, revisions: Mapping[str, str]) -> set[str]:
    """Which requested owners have been projected at their current revision."""
    if not revisions:
        return set()
    return {str(row[0]) for row in conn.execute(
        'SELECT o.owner FROM json_each(?) wanted JOIN memory_link_owners o '
        'ON o.memory_id = ? AND o.owner = wanted.key AND o.revision = wanted.value',
        (json.dumps(revisions), memory_id),
    )}


def read_memory_links(conn, memory_id: str, owner: str, *, after: int, limit: int) -> tuple[WrittenLink, ...]:
    """One indexed owner's link page, after its revision was checked."""
    if limit < 1:
        raise ValueError('a memory link page needs a positive limit')
    rows = conn.execute(
        'SELECT ordinal, 0, start_byte, end_byte, form, kind, written, target_kind, target, fragment, section '
        'FROM memory_links WHERE memory_id = ? AND owner = ? AND ordinal > ? ORDER BY ordinal LIMIT ?',
        (memory_id, owner, after, limit),
    ).fetchall()
    return tuple(link_from_row(row) for row in rows)


def memories_writing_links(conn, owners: Sequence[tuple[str, str, str]]) -> set[str]:
    """The memories among ``owners`` whose current owner revisions write a link
    to a path, heading or name, in one read. A web address is not a link a walk
    follows, and prose paths count only once they qualify."""
    if not owners:
        return set()
    prose = '' if PROSE_PATHS_QUALIFIED else " AND l.kind <> 'prose'"
    return {str(row[0]) for row in conn.execute(
        'SELECT DISTINCT o.memory_id FROM json_each(?) wanted JOIN memory_link_owners o '
        "ON o.memory_id = json_extract(wanted.value, '$[0]') AND o.owner = json_extract(wanted.value, '$[1]') "
        "AND o.revision = json_extract(wanted.value, '$[2]') "
        'WHERE EXISTS (SELECT 1 FROM memory_links l WHERE l.memory_id = o.memory_id AND l.owner = o.owner '
        f"AND l.target_kind <> 'address'{prose})",
        (json.dumps(owners),),
    )}


def document_links_of(conn, doc_ids: Sequence[str]) -> Iterator[tuple[str, WrittenLink]]:
    """The links written in each of ``doc_ids``, each with its document, in
    document and text order."""
    with closing(conn.execute(
        f'SELECT document_id, {_LINK_COLUMNS} FROM document_links '
        'WHERE document_id IN (SELECT value FROM json_each(?)) ORDER BY document_id, ordinal',
        (json.dumps(list(doc_ids)),),
    )) as rows:
        for row in rows:
            yield str(row[0]), link_from_row(tuple(row)[1:])


def read_memory_link_revisions(conn) -> dict[str, dict[str, str]]:
    """Every projected memory's link owners and their revisions."""
    revisions: dict[str, dict[str, str]] = {}
    for memory_id, owner, revision in conn.execute(
        'SELECT memory_id, owner, revision FROM memory_link_owners',
    ):
        revisions.setdefault(str(memory_id), {})[str(owner)] = str(revision)
    return revisions


# Roots compare the way the platform's default filesystem does: Windows and
# macOS fold case, other systems do not.
_FOLD_ROOT_CASE = os.name == 'nt' or sys.platform == 'darwin'
_VISIBLE_COLUMNS = 'id, workspace_id, source_path, format, corpus_state, declared_name'


def _absolute_form(path: str) -> str:
    return posixpath.normpath(path.replace('\\', '/'))


def current_link_owner_sql(record_alias: str = 'rec') -> str:
    """The projected owner ``o`` still describes this canonical record payload."""
    if not record_alias.isidentifier():
        raise ValueError('invalid record alias')
    payload = f'{record_alias}.payload'
    return (
        f"((o.owner = 'body' AND o.revision = json_extract({payload}, '$.correction_revision_identity')) OR "
        f"EXISTS (SELECT 1 FROM json_each({payload}, '$.metadata.annotations') n "
        "WHERE json_extract(n.value, '$.event_id') = o.owner "
        "AND json_extract(n.value, '$.revision') = o.revision))"
    )


def incoming_memory_mentions_sql(selection: tuple[str, tuple]) -> tuple[str, tuple]:
    """A visible, uniquely named memory ``rec.id`` with a current referring owner.

    The same predicate serves population filters and batched recall hints.
    Candidate buckets narrow the lookup; full spelling, ambiguity, canonical
    eligibility and owner revision are checked before it can match.
    """
    selected, parameters = selection
    query = (
        'EXISTS (SELECT 1 FROM link_keys k JOIN memory_links l '
        'ON l.memory_id=k.source_id AND l.owner=k.owner AND l.ordinal=k.ordinal '
        'JOIN memory_link_owners o ON o.memory_id=l.memory_id AND o.owner=l.owner '
        'JOIN canonical_memory.records written ON written.id=l.memory_id '
        f"WHERE k.key='id' || char(9) || substr(rec.id,1,instr(rec.id,'_')+{MINIMUM_LOOKUP_LENGTH}) "
        "AND l.target_kind='id' AND substr(rec.id,1,length(l.target))=l.target "
        f'AND {current_link_owner_sql("written")} '
        f'AND EXISTS (SELECT 1 FROM ({selected}) source WHERE source.id=l.memory_id) '
        f'AND EXISTS (SELECT 1 FROM ({selected}) target WHERE target.id=rec.id) '
        f'AND NOT EXISTS (SELECT 1 FROM ({selected}) candidate WHERE candidate.id<>rec.id '
        "AND candidate.id>=l.target AND candidate.id<l.target || 'g'))"
    )
    return query, parameters * 3


class IndexLinkView:
    """The documents one reader may see, for resolving written links.

    ``selected`` names the reader's workspaces and ``imports`` the import
    sources its consent admits, whose mirrored note files are documents too.
    ``roots`` holds every registered workspace's root. A path belongs to the
    deepest registered root that holds it, however the link spelled it, so a
    path into a registered workspace that is not selected is unavailable
    rather than found in an enclosing selected one. Archived documents are
    visible only with ``history``. Paths try exact spelling, then a unique
    case-insensitive fallback; roots compare as the platform's filesystem does. Use one view inside one read
    transaction: its lookups are cached for its lifetime.
    """

    def __init__(
        self,
        conn,
        selected: Sequence[str],
        *,
        history: bool = False,
        roots: Mapping[str, str] | None = None,
        imports: Sequence[str] = (),
        fold_case: bool = _FOLD_ROOT_CASE,
        memory_selection: tuple[str, tuple] | None = None,
        memory_targets: tuple[str, tuple] | None = None,
    ) -> None:
        self._conn = conn
        self._selected = tuple(dict.fromkeys(selected))
        self._imports = frozenset(imports)
        self._visible_workspaces = frozenset(self._selected) | self._imports
        self._history = history
        self._memory_selection = memory_selection
        self._memory_targets = memory_targets if memory_targets is not None else memory_selection
        self._fold_case = fold_case
        self._roots = {
            workspace_id: _absolute_form(root).rstrip('/')
            for workspace_id, root in (roots or {}).items()
        }
        self._compared_roots = {
            workspace_id: self._compared(root) for workspace_id, root in self._roots.items()
        }
        self._documents: dict[tuple[str, str], VisibleDocument | None] = {}
        self._case_documents: dict[tuple[str, str], tuple[VisibleDocument, ...]] = {}
        self._named_documents: dict[tuple[str, str, str, tuple[str, ...], bool], tuple[VisibleDocument, ...]] = {}
        self._admissions: dict[str, DocumentVisibility] = {}
        self._entries: dict[tuple[str, int], tuple[OutlineEntry, str] | None] = {}
        self._heading_matches: dict[tuple[str, str, str], tuple[tuple[OutlineEntry, str], ...]] = {}
        self._anchor_matches: dict[tuple[str, str], tuple[OutlineEntry, str] | None] = {}

    def _visible(self, row) -> VisibleDocument | None:
        archived = row[4] == 'sealed'
        if archived and not self._history:
            return None
        return VisibleDocument(
            id=str(row[0]),
            workspace_id=str(row[1]),
            path=str(row[2]),
            format=str(row[3]),
            archived=archived,
            declared_name=row[5],
        )

    def selected(self) -> Sequence[str]:
        return self._selected

    def _owner(self, workspace_id: str, path: str) -> tuple[str, str] | None:
        """The selected workspace owning a workspace-relative path, and the path
        within it; None when the owner is not selected."""
        if workspace_id not in self._roots:
            return (workspace_id, path) if workspace_id in self._visible_workspaces else None
        located = self.locate(workspace_id, path or '.')
        if located is None:
            return None
        owner, relative = located
        return owner, '' if relative == './' else relative

    def document(self, workspace_id: str, path: str) -> VisibleDocument | None:
        key = (workspace_id, path)
        if key not in self._documents:
            found = None
            owned = self._owner(workspace_id, path)
            if owned is not None and owned[1]:
                row = self._conn.execute(
                    f'SELECT {_VISIBLE_COLUMNS} FROM documents '
                    'WHERE workspace_id = ? AND source_path = ? AND origin = ?',
                    (*owned, self._origin(owned[0])),
                ).fetchone()
                found = self._visible(row) if row is not None else None
            self._documents[key] = found
        return self._documents[key]

    def case_matches(self, workspace_id: str, path: str) -> Sequence[VisibleDocument]:
        key = (workspace_id, path)
        if key not in self._case_documents:
            owned = self._owner(workspace_id, path)
            if owned is None:
                found = ()
            else:
                eligible, params = self._admission(owned[0])
                rows = self._conn.execute(
                    f'SELECT {_VISIBLE_COLUMNS} FROM documents '
                    f'WHERE workspace_id = ? AND source_path_key = ? AND {eligible} ORDER BY source_path LIMIT 2',
                    (owned[0], fold_path(owned[1]), *params),
                ).fetchall()
                found = tuple(self._visible(row) for row in rows)
            self._case_documents[key] = found
        return self._case_documents[key]

    def _admission(self, workspace_id: str) -> tuple[str, tuple[str, ...]]:
        """Archive and nested workspace ownership, before a candidate limit."""
        return self.visibility(workspace_id).sql()

    def visibility(self, workspace_id: str) -> DocumentVisibility:
        """The shared, serializable eligibility of documents in this scope."""
        if workspace_id not in self._admissions:
            root = self._compared_roots.get(workspace_id)
            nested = tuple(sorted({other[len(root) + 1:] for other in self._compared_roots.values()
                                   if root is not None and other.startswith(root + '/')}))
            self._admissions[workspace_id] = DocumentVisibility(
                self._origin(workspace_id), self._history, self._fold_case, nested,
            )
        return self._admissions[workspace_id]

    def find_documents(
        self, workspace_id: str, folder: str, kind: str, names: Sequence[str], *, case_insensitive: bool = False,
    ) -> Sequence[VisibleDocument]:
        key = workspace_id, folder, kind, tuple(names), case_insensitive
        if key not in self._named_documents:
            rows = []
            owned = self._owner(workspace_id, folder)
            if owned is not None:
                workspace_id, folder = owned
                name_column = {'file': 'file_name_key', 'stem': 'file_stem_key', 'declared': 'declared_name_key'}[kind]
                eligible, params = self._admission(workspace_id)
                lookup = (
                    f'SELECT {_VISIBLE_COLUMNS} FROM documents '
                    f'WHERE workspace_id = ? AND folder_key = ? AND {name_column} = ? AND {eligible} '
                )
                exact_folder, bounds = '', ()
                if folder and not case_insensitive:
                    # The folder key excludes descendants; these bounds retain
                    # exact folder spelling before considering a case fallback.
                    exact_folder = 'AND source_path > ? AND source_path < ? '
                    bounds = (f'{folder}/', f'{folder}0')
                # Names are in preference order. Stop at the first visible name:
                # only a second match of that name can make the target ambiguous.
                # Each query seeks one folder/name and hydrates at most two rows.
                for name in names:
                    rows = self._conn.execute(
                        lookup + exact_folder + 'ORDER BY source_path LIMIT 2',
                        (workspace_id, fold_path(folder), name, *params, *bounds),
                    ).fetchall()
                    if rows:
                        break
            self._named_documents[key] = tuple(self._visible(row) for row in rows)
        return self._named_documents[key]

    def _compared(self, path: str) -> str:
        """A path as roots compare it: folded where the filesystem folds case."""
        return fold_path(path) if self._fold_case else path

    def _origin(self, scope: str) -> str:
        """Where the documents of a visible scope come from: an admitted import
        source's are its mirrored note files, a workspace's are indexed."""
        return 'imported' if scope in self._imports else 'corpus'

    @property
    def roots(self) -> Mapping[str, str]:
        """Every registered workspace's root, normalized."""
        return self._roots

    def locate(self, workspace_id: str | None, path: str) -> tuple[str, str] | None:
        if workspace_id is None:
            written = _absolute_form(path)
        else:
            base = self._roots.get(workspace_id)
            if base is None:
                return None
            written = _absolute_form(f'{base}/{path}')
        compared = self._compared(written)
        holder: tuple[str, str] | None = None
        for candidate, root in self._roots.items():
            root_compared = self._compared_roots[candidate]
            if compared == root_compared:
                relative = './'
            elif compared.startswith(root_compared + '/'):
                relative = written[len(root) + 1:]
            else:
                continue
            if holder is None or len(root) > len(self._roots[holder[0]]):
                holder = (candidate, relative)
        if holder is None or holder[0] not in self._visible_workspaces:
            return None
        return holder

    def outline_entry(self, document: VisibleDocument, ordinal: int) -> tuple[OutlineEntry, str] | None:
        key = document.id, ordinal
        if key not in self._entries:
            row = self._conn.execute('SELECT * FROM document_outline WHERE document_id = ? AND ordinal = ?', key).fetchone()
            self._entries[key] = (_entry_from_row(row), str(row['id'])) if row is not None else None
        return self._entries[key]

    def find_headings(self, document: VisibleDocument, kind: str, value: str) -> tuple[tuple[OutlineEntry, str], ...]:
        column = {'slug': 'slug', 'title': 'title', 'key': 'title_key', 'number': 'section_number'}[kind]
        key = document.id, kind, value
        if key not in self._heading_matches:
            rows = self._conn.execute(
                f'SELECT * FROM document_outline WHERE document_id = ? AND {column} = ? '
                'AND ordinal > 0 ORDER BY ordinal LIMIT 2', (document.id, value),
            ).fetchall()
            self._heading_matches[key] = tuple((_entry_from_row(row), str(row['id'])) for row in rows)
        return self._heading_matches[key]

    def anchor(self, document: VisibleDocument, name: str) -> tuple[OutlineEntry, str] | None:
        key = document.id, name
        if key not in self._anchor_matches:
            row = self._conn.execute(
                'SELECT o.* FROM document_anchors a JOIN document_outline o '
                'ON o.document_id = a.document_id AND o.ordinal = a.ordinal '
                'WHERE a.document_id = ? AND a.name = ? ORDER BY a.offset_byte, a.ordinal, a.kind LIMIT 1', key,
            ).fetchone()
            self._anchor_matches[key] = (_entry_from_row(row), str(row['id'])) if row is not None else None
        return self._anchor_matches[key]

    def children(self, document: VisibleDocument, parent: int, *, after: int, limit: int) -> tuple[tuple[OutlineEntry, str], ...]:
        rows = self._conn.execute(
            'SELECT * FROM document_outline WHERE document_id = ? AND parent_ordinal = ? '
            'AND ordinal > ? ORDER BY ordinal LIMIT ?', (document.id, parent, after, limit),
        ).fetchall()
        return tuple((_entry_from_row(row), str(row['id'])) for row in rows)

    def child_count(self, document: VisibleDocument, parent: int) -> int:
        return int(self._conn.execute(
            'SELECT COUNT(*) FROM document_outline WHERE document_id = ? AND parent_ordinal = ?', (document.id, parent),
        ).fetchone()[0])

    def document_selection(self) -> tuple[str, tuple]:
        """Visible file ids, for bounded lookups that must filter before paging."""
        admitted, parameters = [], []
        for scope in sorted(self._visible_workspaces):
            eligible, params = self._admission(scope)
            admitted.append(f'(workspace_id = ? AND {eligible})')
            parameters.extend((scope, *params))
        return 'SELECT id FROM documents WHERE ' + (' OR '.join(admitted) or '0'), tuple(parameters)

    def reference(self, reference: str) -> str:
        """One exact visible id, with eligibility applied before a bounded lookup.

        Memory selection comes from the attached canonical snapshot, never the
        potentially stale chunk projection. No stored text or target is changed.
        """
        parsed = parse_lookup(reference)
        documents, params = self.document_selection()
        if parsed.kind in (EvidenceKind.MEMORY, EvidenceKind.IMPORTED):
            selected, parameters = self._memory_targets or ('SELECT NULL AS id WHERE 0', ())
        elif parsed.kind is EvidenceKind.DOCUMENT:
            selected = (f'SELECT id FROM documents WHERE id IN ({documents}) UNION '
                        f'SELECT id FROM document_outline WHERE document_id IN ({documents})')
            parameters = (*params, *params)
        elif parsed.kind is EvidenceKind.CORPUS:
            selected = (
                'SELECT c.id FROM chunks c JOIN documents d '
                'ON d.workspace_id=c.workspace_id AND d.source_path=c.source_path '
                "WHERE c.memory_id IS NULL AND c.invalid_at IS NULL AND (c.corpus_state='live' OR ?=1) "
                f'AND d.id IN ({documents})'
            )
            parameters = (int(self._history), *params)
        else:
            raise EvidenceIdentityError('this id kind is not a link target')
        upper = parsed.text[:-1] + chr(ord(parsed.text[-1]) + 1)
        matches = self._conn.execute(
            f'SELECT id FROM ({selected}) WHERE id >= ? AND id < ? ORDER BY id LIMIT 6',
            (*parameters, parsed.text, upper),
        ).fetchall()
        return resolve(parsed.text, (str(row[0]) for row in matches), operation='link resolution')

    def resolve_id(self, reference: str) -> Resolution:
        """A mention's exact target; unknown or hidden targets contribute nothing."""
        try:
            target = self.reference(reference)
        except AmbiguousEvidenceReference:
            return Resolution(counted=True, reason='ambiguous')
        except EvidenceIdentityError:
            return Resolution(counted=False)
        if target.startswith('corp_'):
            placed = self._conn.execute('SELECT workspace_id, source_path FROM chunks WHERE id=?', (target,)).fetchone()
            document = self.document(str(placed[0]), str(placed[1])) if placed is not None else None
            return Resolution(counted=True, target=target, document=document, match='exact')
        if not target.startswith('doc_'):
            return Resolution(counted=True, target=target, match='exact')
        row = self._conn.execute(
            'SELECT document_id, ordinal FROM document_outline WHERE id = ?', (target,),
        ).fetchone()
        file_id, ordinal = (str(row[0]), int(row[1])) if row is not None else (target, 0)
        placed = self._conn.execute(
            'SELECT workspace_id, source_path FROM documents WHERE id = ?', (file_id,),
        ).fetchone()
        document = self.document(str(placed[0]), str(placed[1])) if placed is not None else None
        if document is None:
            return Resolution(counted=False)
        heading = self.outline_entry(document, ordinal) if ordinal else None
        return Resolution(counted=True, target=target, document=document,
                          heading=heading[0] if heading else None, match='exact')

    def incoming(
        self,
        document: VisibleDocument | str,
        *,
        examine: int,
        after: LinkPosition | None = None,
        reference: str | None = None,
    ) -> tuple[tuple[IncomingLink, ...], LinkPosition | None, int]:
        """The written links that land on ``document`` for this reader, after
        ``after`` in source order, examining at most ``examine`` candidates;
        the position the next page resumes after (None when the candidates
        are exhausted); and how many candidates were examined.

        The keys stored beside each link find the candidates; each is then
        resolved forward exactly as its reader would, so incoming links always
        agree with outgoing ones. A link from a document the reader may not see
        is never returned. A memory's links are returned with the revision they
        were found in: whether that memory and revision are current is the
        caller's to judge against the store.
        """
        if examine < 1:
            raise ValueError('incoming examination allowance must be positive')
        keys = (id_keys(document) if isinstance(document, str) else
                incoming_keys(document, self._roots, fold_case=self._fold_case))
        if reference is not None:
            keys = tuple(dict.fromkeys((*keys, *id_keys(reference))))
        # A link from a document the reader may not see is left out before the
        # page is cut, so it costs the reader nothing; a memory's links are
        # every reader's, and whether the memory is current is the caller's.
        memory_sql, memory_params = self._memory_selection or ('', ())
        document_sql, admission_params = self.document_selection()
        admission = (
            f" AND (source_id NOT GLOB 'doc_*' OR EXISTS (SELECT 1 FROM ({document_sql}) visible_document "
            + 'WHERE visible_document.id = link_keys.source_id))'
            + (f" AND (source_id GLOB 'doc_*' OR EXISTS (SELECT 1 FROM ({memory_sql}) visible_memory "
               'WHERE visible_memory.id = link_keys.source_id))' if memory_sql else '')
            + (' AND (source_id, owner, ordinal) > (?, ?, ?)' if after is not None else '')
            + ' ORDER BY source_id, owner, ordinal LIMIT ?'
        )
        query = 'SELECT source_id, owner, ordinal FROM link_keys WHERE key = ?' + admission
        # Each key seeks an already ordered range. Bound every read before
        # merging duplicate candidates; never sort the file's entire fan-in.
        pages = [
            [tuple(row) for row in self._conn.execute(query, (
                key, *admission_params, *memory_params, *(after or ()), examine,
            ))]
            for key in keys
        ]
        if not isinstance(document, str):
            # A file/heading walk includes exact id mentions of its members.
            # Keep the candidate ranges in SQL and hydrate only this page.
            targets = (
                'SELECT id FROM document_outline WHERE document_id=? UNION SELECT ? AS id UNION '
                'SELECT id FROM chunks WHERE workspace_id=? AND source_path=? AND memory_id IS NULL '
                "AND invalid_at IS NULL AND (corpus_state='live' OR ?=1)"
            )
            bucket = f"'id' || char(9) || substr(id, 1, instr(id, '_') + {MINIMUM_LOOKUP_LENGTH})"
            pages.append([tuple(row) for row in self._conn.execute(
                'SELECT source_id, owner, ordinal FROM link_keys WHERE key IN ('
                f'SELECT {bucket} FROM ({targets}))' + admission,
                (document.id, document.id, document.workspace_id, document.path, int(self._history),
                 *admission_params, *memory_params, *(after or ()), examine),
            )])
        rows = list(islice((row for row, _ in groupby(heapq.merge(*pages))), examine))
        found: list[IncomingLink] = []
        examined: LinkPosition | None = None
        for source_id, owner, ordinal in rows:
            position = (str(source_id), str(owner), int(ordinal))
            confirmed = self._confirmed(document, *position)
            if confirmed is not None:
                found.append(confirmed)
            examined = position
        return tuple(found), examined if len(rows) == examine else None, len(rows)

    def _confirmed(
        self, document: VisibleDocument | str, source_id: str, owner: str, ordinal: int,
    ) -> IncomingLink | None:
        """One candidate link, when this reader resolves it to ``document``."""
        if source_id.startswith('doc_'):
            row = self._conn.execute(
                'SELECT workspace_id, source_path FROM documents WHERE id = ?', (source_id,),
            ).fetchone()
            visible = self.document(str(row[0]), str(row[1])) if row is not None else None
            if visible is None or visible.id != source_id:
                return None
            stored = self._conn.execute(
                f'SELECT {_LINK_COLUMNS} FROM document_links WHERE document_id = ? AND ordinal = ?',
                (source_id, ordinal),
            ).fetchone()
            source, revision = LinkSource(visible.workspace_id, visible.path), None
        else:
            stored = self._conn.execute(
                'SELECT l.ordinal, 0, l.start_byte, l.end_byte, l.form, l.kind, l.written, '
                'l.target_kind, l.target, l.fragment, l.section, o.revision FROM memory_links l '
                'JOIN memory_link_owners o ON o.memory_id = l.memory_id AND o.owner = l.owner '
                'WHERE l.memory_id = ? AND l.owner = ? AND l.ordinal = ?',
                (source_id, owner, ordinal),
            ).fetchone()
            source, revision = LinkSource(), (str(stored[11]) if stored is not None else None)
        if stored is None:
            return None
        link = link_from_row(stored)
        resolution = resolve_link(link, source, self)
        matches = (resolution.target == document if isinstance(document, str) else
                   resolution.document is not None and resolution.document.id == document.id)
        if not resolution.resolved or not matches:
            return None
        return IncomingLink(source_id, owner or None, revision, link, resolution)


LinkPosition = tuple[str, str, int]
"""Where an incoming link stands in source order: its source id, owner
(empty for a document) and ordinal."""


@dataclass(frozen=True, slots=True)
class IncomingLink:
    """One written link landing on a document: from a document (``owner`` None)
    or from an owned memory's body or note, with the revision it was found in."""

    source_id: str
    owner: str | None
    revision: str | None
    link: WrittenLink
    resolution: Resolution


__all__ = [
    'read_document_links',
    'read_document_text',
    'DOCUMENT_DDL',
    'DocumentOrigin',
    'IncomingLink',
    'IndexLinkView',
    'LINKS_MEMORY',
    'LinkPosition',
    'StoredDocument',
    'StoredFormat',
    'clear_memory_links',
    'delete_memory_links',
    'document_input_digest',
    'document_integrity_faults',
    'document_links_key',
    'document_links_of',
    'document_membership',
    'document_payload_membership',
    'document_schema_faults',
    'init_document_schema',
    'current_link_owner_sql',
    'incoming_memory_mentions_sql',
    'links_changed',
    'links_key',
    'links_revision',
    'links_scope',
    'read_document',
    'read_document_by_id',
    'read_memory_link_revisions',
    'read_memory_links',
    'matching_memory_link_owners',
    'memories_writing_links',
    'write_memory_links',
]
