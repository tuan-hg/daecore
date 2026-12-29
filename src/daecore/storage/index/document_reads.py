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
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from typing import Literal

from daecore.documents.identity import document_id
from daecore.documents.links import WrittenLink
from daecore.documents.outline import DocumentOutline, OutlineAnchor, OutlineEntry
from daecore.storage.index.errors import SchemaMismatchError

StoredFormat = Literal['markdown', 'text', 'records']
DocumentOrigin = Literal['corpus', 'imported']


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
    recorded_at: str
    time_basis: str
    first_indexed_at: str
    entries: tuple[OutlineEntry, ...]
    entry_ids: tuple[str, ...]
    anchors: tuple[OutlineAnchor, ...]
    links: tuple[WrittenLink, ...]
    text: str | None = None
    extraction: dict | None = None

    def outline(self) -> DocumentOutline | None:
        """The text document read with its text, and for a native document the lines its decoder wrote; None for a
        records file, which keeps none."""
        if self.text is None:
            if self.format != 'records':
                raise ValueError('a text document was read without its text')
            return None
        return DocumentOutline(self.format, self.text, self.entries, self.anchors, self.links, self.declared_name,
                               _decoder_lines(self.extraction, len(self.text)))


def _decoder_lines(extraction: dict | None, length: int) -> tuple[tuple[int, int], ...]:
    """The lines a native document's decoder wrote, as its record keeps them. A list out of order, overlapping or
    past the text is an index fault, since quoting would otherwise see the decoder's words; a rebuild repairs it."""
    if extraction is not None and 'generated' not in extraction:
        # The writer keeps the key for every native document, with no lines too; a record without it is damaged.
        raise SchemaMismatchError(
            "a native document's stored decoder lines are missing; run `daecore refresh --all`")
    stored = (extraction or {}).get('generated', [])
    lines, at = [], 0
    for line in stored if isinstance(stored, list) else [None]:
        if (not isinstance(line, list) or len(line) != 2 or not all(type(value) is int for value in line)
                or not at <= line[0] < line[1] <= length):
            raise SchemaMismatchError(
                "a native document's stored decoder lines are out of form; run `daecore refresh --all`")
        lines.append((line[0], line[1]))
        at = line[1]
    return tuple(lines)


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


def entry_from_row(row) -> OutlineEntry:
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


LINK_COLUMNS = (
    'ordinal, entry, start_byte, end_byte, form, kind, written, target_kind, target, '
    'fragment, section'
)


def link_from_row(row) -> WrittenLink:
    """Build a link from a positional row whose columns follow ``LINK_COLUMNS``."""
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
    held: str = 'starts',
) -> tuple[WrittenLink, ...]:
    """A bounded page of a file's links in the byte range from ``first`` to ``last``, in byte order. ``held`` says
    which links the range holds: those that start in it (a file or heading), those that touch it (a source
    passage, which a cut can end inside a link), or those wholly within it (an imported memory's own passage,
    which can end inside a line)."""
    if limit < 1:
        raise ValueError('a link page needs a positive limit')
    if held not in ('starts', 'touches', 'within'):
        raise ValueError(f'unknown link range rule: {held}')
    bounds, values = ('start_byte >= ?', [first])
    if held == 'touches':
        bounds, values = ('end_byte > ?', [first])
    if last is not None:
        bounds += ' AND start_byte < ?' + (' AND end_byte <= ?' if held == 'within' else '')
        values += [last, last] if held == 'within' else [last]
    rows = conn.execute(
        f'SELECT {LINK_COLUMNS} FROM document_links WHERE document_id = ? AND {bounds} '
        + ('AND (start_byte, ordinal) > (?, ?) ' if after is not None else '')
        + 'ORDER BY start_byte, ordinal LIMIT ?',
        (doc_id, *values, *(after or ()), limit),
    ).fetchall()
    return tuple(link_from_row(row) for row in rows)


def read_document_link_prefixes(conn, doc_ids: Sequence[str], *, limit: int):
    """One bounded indexed prefix per file, without reading each file's tail."""
    if limit < 1:
        raise ValueError('a document link prefix needs a positive limit')
    rows = conn.execute(
        'SELECT wanted.value,(SELECT json_group_array(json_array(' + LINK_COLUMNS + ')) FROM ('
        f'SELECT {LINK_COLUMNS} FROM document_links WHERE document_id=wanted.value '
        'ORDER BY start_byte,ordinal LIMIT ?)) FROM json_each(?) wanted',
        (limit, json.dumps(list(dict.fromkeys(doc_ids)))),
    )
    return {str(reference): tuple(link_from_row(row) for row in json.loads(encoded or '[]'))
            for reference, encoded in rows}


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
            'text_sha256_bytes, text_length, declared_name, extraction_json, recorded_at, time_basis, first_indexed_at '
            'FROM documents WHERE id = ?',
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
                f'SELECT {LINK_COLUMNS} FROM document_links WHERE document_id = ? ORDER BY ordinal',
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
        recorded_at=str(row[10]),
        time_basis=str(row[11]),
        first_indexed_at=str(row[12]),
        entries=tuple(entry_from_row(entry) for entry in entry_rows),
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


def read_whole_text(conn, doc_id: str) -> str | None:
    """Everything a document says: its normalized text, or a records file's units in parser order."""
    with _one_snapshot(conn, protect_payloads=True):
        row = conn.execute('SELECT format FROM documents WHERE id = ?', (doc_id,)).fetchone()
        if row is None:
            return None
        return _joined_units(conn, doc_id) if row[0] == 'records' else read_document_text(conn, doc_id)


def read_document_whole(conn, doc_id: str) -> tuple[StoredDocument, str | None] | None:
    """A document with everything it says, as ``read_whole_text`` gives it, both from one committed state."""
    with _one_snapshot(conn, protect_payloads=True):
        stored = read_document_by_id(conn, doc_id, include_text=True, include_navigation=False)
        if stored is None:
            return None
        return stored, _joined_units(conn, doc_id) if stored.format == 'records' else stored.text


def _joined_units(conn, doc_id: str) -> str:
    from daecore.documents.record_units import record_text

    return record_text(_record_units(conn, doc_id))


def _record_units(conn, doc_id: str) -> tuple[str, ...]:
    """Complete parser units, independent of search passage boundaries."""
    from daecore.documents.record_units import decode_record_units
    from daecore.storage.index.payloads import read_text_payloads

    with _one_snapshot(conn, protect_payloads=True):
        row = conn.execute('SELECT record_units_ref_bytes FROM documents WHERE id=?', (doc_id,)).fetchone()
        if row is None or row[0] is None:
            raise ValueError('a record document has no complete parser-unit text')
        return decode_record_units(read_text_payloads(conn, [bytes(row[0])])[0])


def read_record_opening(conn, doc_id: str, *, maximum: int) -> str:
    """A bounded opening from retained records in their parser order."""
    opening = ''
    for unit in _record_units(conn, doc_id):
        opening += ('\n\n' if opening else '') + unit[:maximum - len(opening)]
        if len(opening) >= maximum:
            break
    return opening[:maximum]


def _record_document_texts(conn, document: StoredDocument) -> Iterator[tuple[str, str, str]]:
    """Read complete parser units, never infer missing text from search fragments."""
    from daecore.documents.record_units import record_dependency_texts

    if document.format != 'records':
        raise ValueError('record text requires a records document')
    yield from record_dependency_texts(document.id, _record_units(conn, document.id))


def require_whole_documents(conn) -> None:
    """Refuse an index holding a passage without its document, which a read of its documents would leave out."""
    if conn.execute(
        'SELECT 1 FROM (SELECT DISTINCT workspace_id, source_path FROM chunks WHERE memory_id IS NULL) c '
        'WHERE NOT EXISTS (SELECT 1 FROM documents d WHERE d.workspace_id=c.workspace_id '
        'AND d.source_path=c.source_path) LIMIT 1',
    ).fetchone():
        raise ValueError('a retained source passage has no document')


def retained_document_texts(conn) -> Iterator[tuple[str, str, StoredFormat, str, str]]:
    """Complete retained source units: unit ID, document ID, format, digest, text.

    One SQL snapshot and shared-payload lease cover the entire traversal, including
    text documents whose exact body is stored independently of their passages.
    """
    with _one_snapshot(conn, protect_payloads=True):
        require_whole_documents(conn)
        yield from _document_units(conn, 'SELECT id FROM documents ORDER BY id')


def document_texts_spelling(conn, spelling: str) -> Iterator[tuple[str, str, StoredFormat, str, str]]:
    """``retained_document_texts`` of the documents alone that spell a memory ID starting with ``spelling``."""
    with _one_snapshot(conn, protect_payloads=True):
        # 'g' follows every hexadecimal digit, so the range ends after every longer spelling.
        yield from _document_units(
            conn, 'SELECT DISTINCT document_id FROM document_memory_names WHERE spelling >= ? AND spelling < ? '
            'ORDER BY document_id', (spelling, spelling + 'g'))


def _document_units(conn, identities: str, params: tuple = ()) -> Iterator[tuple[str, str, StoredFormat, str, str]]:
    from daecore.documents.record_units import text_dependency_texts

    for (identity,) in conn.execute(identities, params):
        # A text document's links count too: a native hyperlink keeps its destination outside the text.
        document = read_document_by_id(conn, identity, include_text=True)
        if document is None or document.format != 'records' and document.text is None:
            raise ValueError('a retained source could not be read completely')
        units = (_record_document_texts(conn, document) if document.format == 'records'
                 else text_dependency_texts(document.id, document.text, document.links))
        for unit, digest, text in units:
            yield unit, document.id, document.format, digest, text


def read_document(
    conn, workspace_id: str, source_path: str, *, include_text: bool = False,
) -> StoredDocument | None:
    """One file's document, or None when the index holds none."""
    return read_document_by_id(
        conn, document_id(workspace_id, source_path), include_text=include_text,
    )


def member_place(conn, memory_id: str) -> tuple[str, tuple[int, int]] | None:
    """The mirrored document holding an imported memory, and where the memory's own words lie in its text as
    UTF-8 byte offsets; None while no document holds it."""
    row = conn.execute(
        'SELECT document_id, words_start, words_end FROM document_members WHERE memory_id = ?', (memory_id,),
    ).fetchone()
    return (str(row[0]), (int(row[1]), int(row[2]))) if row is not None else None


def document_membership(conn):
    """Ordered ``document:<id>`` items, one per document row."""
    return (
        f'document:{row[0]}'
        for row in conn.execute("SELECT id FROM documents WHERE origin = 'corpus' ORDER BY id")
    )


def document_payload_membership(conn):
    """Ordered document items bound to every stored value of the row, outline,
    anchors, links, memory names and loose words."""
    for row in conn.execute(
        'SELECT id, workspace_id, source_path, format, corpus_state, input_sha256_bytes, '
        'text_sha256_bytes, text_length, declared_name, source_path_key, file_name_key, file_stem_key, declared_name_key, folder_key, '
        'extraction_json, record_units_ref_bytes, recorded_at, time_basis, first_indexed_at, source_uid_bytes, whole_length '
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
                f'SELECT {LINK_COLUMNS} FROM document_links WHERE document_id = ? ORDER BY ordinal',
                (doc_id,),
            )
        ]
        words = [
            [value for (value,) in conn.execute(f'SELECT {column} FROM {table} WHERE document_id = ? ORDER BY {column}', (doc_id,))]
            for table, column in (('document_memory_names', 'spelling'), ('document_loose_words', 'word'))
        ]
        payload = json.dumps(
            [
                [value.hex() if isinstance(value, bytes) else value for value in row],
                entries,
                anchors,
                links,
                *words,
            ],
            ensure_ascii=False,
            separators=(',', ':'),
        )
        yield f'document:{doc_id}\x00{payload}'


def document_input_digest(conn, doc_id: str) -> str | None:
    """The parser-input digest a stored document was built from, if it is stored."""
    row = conn.execute('SELECT input_sha256_bytes FROM documents WHERE id = ?', (doc_id,)).fetchone()
    return bytes(row[0]).hex() if row is not None else None


def document_links_of(conn, doc_ids: Sequence[str]) -> Iterator[tuple[str, WrittenLink]]:
    """The links written in each of ``doc_ids``, each with its document, in
    document and text order."""
    with closing(conn.execute(
        f'SELECT document_id, {LINK_COLUMNS} FROM document_links '
        'WHERE document_id IN (SELECT value FROM json_each(?)) ORDER BY document_id, ordinal',
        (json.dumps(list(doc_ids)),),
    )) as rows:
        for row in rows:
            yield str(row[0]), link_from_row(tuple(row)[1:])


__all__ = [
    'LINK_COLUMNS',
    'DocumentOrigin',
    'StoredDocument',
    'StoredFormat',
    'document_input_digest',
    'document_links_of',
    'document_membership',
    'document_payload_membership',
    'document_texts_spelling',
    'entry_from_row',
    'link_from_row',
    'member_place',
    'read_document',
    'read_document_by_id',
    'read_document_whole',
    'read_whole_text',
    'read_document_links',
    'read_document_link_prefixes',
    'read_document_text',
    'read_record_opening',
    'require_whole_documents',
    'retained_document_texts',
]
