"""Writes of indexed documents.

Each write changes a document row with its outline, anchors and written links, and
in the same transaction judges again every cached citation status the change can
decide (see ``storage.index.citation_reading``).
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from daecore.documents.hygiene import HygieneEvidence
from daecore.documents.identity import document_id, heading_id, normalize_path
from daecore.documents.outline import DocumentOutline
from daecore.documents.record_units import (
    document_dependency_texts,
    encode_record_units,
    record_text,
)
from daecore.documents.resolution import LinkSource, fold_path, link_keys
from daecore.documents.spelled_ids import spelled_memory_ids
from daecore.evidence_dates import FIRST_INDEXED, TIME_BASES, source_time
from daecore.storage.index.document_reads import DocumentOrigin, StoredFormat
from daecore.storage.index.link_revisions import document_links_key, links_changed
from daecore.storage.index.schema import stable_source_uid

# How much of a file's text is cut into words at once.
_CUT_CHARACTERS = 1 << 18


@dataclass(frozen=True, slots=True)
class IndexedDocument:
    """One projected file as the index records it."""

    workspace_id: str
    source_path: str
    corpus_state: str
    input_sha256: str
    outline: DocumentOutline | None
    # A workspace file, or a mirrored note file whose scope is its consent unit.
    origin: DocumentOrigin = 'corpus'
    # A native document's decoder, the place of each heading in the original
    # file and what was left out. None for every other format.
    extraction: dict | None = None
    # Full parser units precede both canonical sizing and passage projection.
    # Search fragments cannot prove that a written reference was absent.
    record_units: tuple[str, ...] | None = None
    # Date facts belong to this whole input revision, independently of passage dates.
    recorded_at: str | None = None
    time_basis: str = FIRST_INDEXED
    # Independent observation clock, retained when a source date takes precedence.
    first_indexed_at: str | None = None
    hygiene: HygieneEvidence | None = None

    @property
    def id(self) -> str:
        return document_id(self.workspace_id, self.source_path)

    @property
    def format(self) -> StoredFormat:
        return self.outline.format if self.outline is not None else 'records'

    @property
    def whole_text(self) -> str:
        """Everything the file says, as ``document_reads.read_whole_text`` reads it back."""
        return self.outline.text if self.outline is not None else record_text(self.record_units or ())


def _delete_children(conn, doc_id: str) -> None:
    conn.execute('DELETE FROM document_unit_postings WHERE file_id = '
                 '(SELECT file_id FROM document_hygiene WHERE document_id = ?)', (doc_id,))
    conn.execute('DELETE FROM document_hygiene WHERE document_id = ?', (doc_id,))
    conn.execute('DELETE FROM link_keys WHERE source_id = ?', (doc_id,))
    conn.execute('DELETE FROM document_links WHERE document_id = ?', (doc_id,))
    conn.execute('DELETE FROM document_anchors WHERE document_id = ?', (doc_id,))
    conn.execute('DELETE FROM document_memory_names WHERE document_id = ?', (doc_id,))
    conn.execute('DELETE FROM document_outline WHERE document_id = ?', (doc_id,))


@dataclass(frozen=True, slots=True)
class _Placement:
    """Where a stored document sits, as far as a reader's visibility is concerned."""

    scope: str
    origin: str
    folder: str


def _file_words(conn, doc_id: str) -> tuple[_Placement, bytes | None] | None:
    """A stored document's placement and the words a cited file is found again
    by: its whole text's fingerprint, or a records file's bytes. None when absent."""
    row = conn.execute(
        "SELECT d.workspace_id, d.origin, d.source_path, CASE WHEN d.format = 'records' "
        'THEN d.input_sha256_bytes ELSE o.subtree_fingerprint END FROM documents d LEFT JOIN document_outline o '
        'ON o.document_id = d.id AND o.ordinal = 0 WHERE d.id = ?',
        (doc_id,),
    ).fetchone()
    if row is None:
        return None
    placement = _Placement(str(row[0]), str(row[1]), str(row[2]).rpartition('/')[0])
    return placement, bytes(row[3]) if row[3] is not None else None


def _document_changed(conn, doc_id: str, scope: str, words, placements) -> None:
    """What one document's change moves: every cached citation it can decide,
    judged again, and the links revision of each place it was or now is."""
    from daecore.storage.index.citation_reading import refresh_citation_statuses

    refresh_citation_statuses(conn, doc_id, scope, words)
    for placement in set(placements):
        links_changed(conn, document_links_key(placement.scope, placement.origin, placement.folder))


def delete_document_by_id(conn, doc_id: str) -> bool:
    """Remove one document with its outline, anchors, links and members; False
    when absent. Every cached citation it can have decided is judged again."""
    previous = _file_words(conn, doc_id)
    members = [str(row[0]) for row in conn.execute(
        'SELECT memory_id FROM document_members WHERE document_id = ?', (doc_id,))]
    _delete_children(conn, doc_id)
    conn.execute('DELETE FROM document_members WHERE document_id = ?', (doc_id,))
    conn.execute('DELETE FROM document_loose_words WHERE document_id = ?', (doc_id,))
    removed = conn.execute('DELETE FROM documents WHERE id = ?', (doc_id,)).rowcount > 0
    if previous is not None:
        placement, words = previous
        _document_changed(conn, doc_id, placement.scope, (words,), (placement,))
    _placement_changed(conn, members)
    return removed


def delete_document(conn, workspace_id: str, source_path: str) -> bool:
    """Remove one file's document; False when the index held none."""
    return delete_document_by_id(conn, document_id(workspace_id, source_path))


_STORED_ROW = (
    'SELECT workspace_id, source_path, format, corpus_state, input_sha256_bytes, '
    'text_sha256_bytes, origin, source_path_key, file_name_key, file_stem_key, declared_name_key, folder_key, extraction_json, '
    'record_units_ref_bytes, recorded_at, time_basis, first_indexed_at '
    'FROM documents WHERE id = ?'
)


def _optional_bytes(value) -> bytes | None:
    return bytes(value) if value is not None else None


@dataclass(frozen=True, slots=True)
class _DocumentDates:
    recorded_at: str
    basis: str
    first_indexed_at: str


def _document_dates(document: IndexedDocument, existing, input_digest: bytes) -> _DocumentDates:
    """The dates this write records; unchanged input keeps the ones already stored."""
    same_input = existing is not None and bytes(existing[4]) == input_digest
    recorded_at, basis = document.recorded_at, document.time_basis
    first_indexed_at = document.first_indexed_at
    if first_indexed_at is None:
        from daecore.time_utils import format_time, utc_now

        first_indexed_at = str(existing[16]) if same_input else format_time(utc_now())
    if recorded_at is None:
        if same_input:
            recorded_at, basis = str(existing[14]), str(existing[15])
        else:
            # This transaction really records these bytes locally. Upstream
            # producers supply earlier captured provenance when it is known.
            recorded_at = first_indexed_at
    if (source_time(recorded_at) is None or source_time(first_indexed_at) is None
            or len(first_indexed_at) == 10 or basis not in TIME_BASES):
        raise ValueError('a document date must identify a valid captured day or UTC instant')
    return _DocumentDates(recorded_at, basis, first_indexed_at)


@dataclass(frozen=True, slots=True)
class _DocumentRow:
    """What one document's row holds, apart from its dates."""

    document: IndexedDocument
    source_path: str
    folder_key: str
    name_keys: tuple[str, str, str | None]
    declared: str | None
    input_digest: bytes
    text: bytes | None
    text_digest: bytes | None
    units: bytes | None
    units_digest: bytes | None
    extraction: str | None

    @classmethod
    def of(cls, document: IndexedDocument) -> _DocumentRow:
        source_path = normalize_path(document.source_path)
        filename = source_path.rsplit('/', 1)[-1]
        declared = document.outline.declared_name if document.outline is not None else None
        name_keys = (filename.casefold(), filename.rsplit('.', 1)[0].casefold(), declared.casefold() if declared else None)
        input_digest = bytes.fromhex(document.input_sha256)
        text = document.outline.text.encode('utf-8') if document.outline is not None else None
        units = encode_record_units(document.record_units) if document.format == 'records' else None
        if document.format != 'records' and document.record_units is not None:
            raise ValueError('only a records document can carry parser-unit text')
        recorded = document.extraction
        if recorded is None and document.outline is not None and document.outline.generated:
            raise ValueError('a document whose decoder wrote lines needs its extraction record to keep them')
        if recorded is not None and document.outline is not None:
            # Where the decoder's own lines lie is the outline's to say; the record keeps it beside the text.
            recorded = {**recorded, 'generated': [list(line) for line in document.outline.generated]}
        extraction = (json.dumps(recorded, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
                      if recorded is not None else None)
        return cls(
            document, source_path, fold_path(source_path.rpartition('/')[0]), name_keys, declared, input_digest,
            text, hashlib.sha256(text).digest() if text is not None else None,
            units, hashlib.sha256(units).digest() if units is not None else None, extraction,
        )

    def matches(self, existing, dates: _DocumentDates) -> bool:
        """Whether a stored row already says all of this."""
        document = self.document
        stored = (
            existing[6], existing[0], existing[1], existing[7], tuple(existing[8:11]), existing[11], existing[12],
            existing[2], existing[3], bytes(existing[4]), _optional_bytes(existing[5]), _optional_bytes(existing[13]),
            existing[14], existing[15], existing[16],
        )
        return stored == (
            document.origin, document.workspace_id, self.source_path, fold_path(self.source_path), self.name_keys,
            self.folder_key, self.extraction, document.format, document.corpus_state, self.input_digest,
            self.text_digest, self.units_digest, dates.recorded_at, dates.basis, dates.first_indexed_at,
        )

    def values(self, dates: _DocumentDates) -> tuple:
        """The row in the column order of the statements that write it."""
        document = self.document
        return (
            document.workspace_id,
            self.source_path,
            bytes.fromhex(stable_source_uid(document.workspace_id, self.source_path)),
            fold_path(self.source_path),
            self.folder_key,
            *self.name_keys,
            document.origin,
            document.format,
            document.corpus_state,
            self.input_digest,
            self.text_digest,
            len(self.text) if self.text is not None else None,
            len(document.whole_text),
            self.declared,
            self.extraction,
            self.units_digest,
            dates.recorded_at,
            dates.basis,
            dates.first_indexed_at,
        )


def write_document(conn, document: IndexedDocument, passages: Iterable[str] = ()) -> bool:
    """Record one file's document inside the caller's transaction, with the text of its ``passages``.

    A document whose parser input, format and state are unchanged is left as
    it is: its outline and links are a pure function of that input under the
    current resolver contract. Otherwise every cached citation the old or new
    document can decide is judged again. Returns whether anything but its loose words was written.
    """
    from daecore.storage.index.payloads import payloads

    doc_id = document.id
    if document.origin == 'corpus':
        _write_loose_words(conn, doc_id, document.whole_text, passages)
    row = _DocumentRow.of(document)
    existing = conn.execute(_STORED_ROW, (doc_id,)).fetchone()
    dates = _document_dates(document, existing, row.input_digest)
    evidence = document.hygiene
    measurements = ((json.dumps(evidence.features, separators=(',', ':'), sort_keys=True),
                     b''.join(evidence.units), evidence.spans) if evidence else None)
    if existing is not None and row.matches(existing, dates):
        if measurements is None:
            return False
        previous_evidence = conn.execute(
            'SELECT features, units, spans FROM document_hygiene WHERE document_id=?', (doc_id,)).fetchone()
        if previous_evidence is not None and tuple(previous_evidence) == measurements:
            return False
    if row.text is not None and payloads(conn).stage(row.text) != row.text_digest:
        raise ValueError('document text payload identity does not match its bytes')
    if row.units is not None and payloads(conn).stage(row.units) != row.units_digest:
        raise ValueError('record dependency text does not match its payload identity')
    previous = _file_words(conn, doc_id) if existing is not None else None
    _delete_children(conn, doc_id)
    values = row.values(dates)
    # A plain update, never an upsert: an upsert's conflict handling would
    # override the retention trigger's, and a text withdrawn again while its
    # first withdrawal still waits would then fail the write.
    if existing is None:
        conn.execute(
            'INSERT INTO documents(workspace_id, source_path, source_uid_bytes, source_path_key, folder_key, file_name_key, file_stem_key, declared_name_key, '
            'origin, format, corpus_state, '
            'input_sha256_bytes, text_sha256_bytes, text_length, whole_length, declared_name, extraction_json, '
            'record_units_ref_bytes, recorded_at, time_basis, first_indexed_at, id) '
            'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
            (*values, doc_id),
        )
    else:
        conn.execute(
            'UPDATE documents SET workspace_id = ?, source_path = ?, source_uid_bytes = ?, source_path_key = ?, folder_key = ?, '
            'file_name_key = ?, file_stem_key = ?, declared_name_key = ?, origin = ?, format = ?, '
            'corpus_state = ?, input_sha256_bytes = ?, text_sha256_bytes = ?, text_length = ?, whole_length = ?, '
            'declared_name = ?, extraction_json = ?, record_units_ref_bytes = ?, recorded_at = ?, time_basis = ?, '
            'first_indexed_at = ? WHERE id = ?',
            (*values, doc_id),
        )
    if evidence is not None:
        file_id = conn.execute(
            'INSERT INTO document_hygiene(document_id, features, units, spans) VALUES (?, ?, ?, ?)',
            (doc_id, *measurements),
        ).lastrowid
        conn.executemany(
            'INSERT INTO document_unit_postings(workspace_id, file_id, fingerprint, occurrences) VALUES (?, ?, ?, ?)',
            ((document.workspace_id, file_id, digest, count) for digest, count in Counter(evidence.units).items()),
        )
    conn.executemany('INSERT INTO document_memory_names(spelling, document_id) VALUES (?, ?)', [
        (spelling, doc_id) for spelling in sorted(set().union(*(
            spelled_memory_ids(text) for *_unit, text in document_dependency_texts(document))))])
    if document.outline is None:
        words = row.input_digest
    else:
        _write_outline(conn, doc_id, document)
        words = document.outline.entries[0].subtree_fingerprint
    placement = _Placement(document.workspace_id, document.origin, row.source_path.rpartition('/')[0])
    _document_changed(
        conn, doc_id, document.workspace_id, (words, previous[1] if previous is not None else None),
        (placement, *((previous[0],) if previous is not None else ())),
    )
    return True


def recut_loose_words(conn) -> None:
    """Cut every file's loose words again by this version's word rule, from the text the index holds."""
    from daecore.storage.index.document_reads import read_whole_text
    from daecore.storage.index.payloads import hydrate_text_rows

    files = conn.execute("SELECT id, workspace_id, source_path FROM documents WHERE origin = 'corpus'").fetchall()
    for doc_id, workspace_id, source_path in files:
        passages = conn.execute('SELECT content_ref FROM chunks WHERE workspace_id = ? AND source_path = ? '
                                'AND memory_id IS NULL', (workspace_id, source_path)).fetchall()
        _write_loose_words(conn, doc_id, read_whole_text(conn, doc_id),
                           (row['content'] for row in hydrate_text_rows(conn, passages)))


def _write_loose_words(conn, doc_id: str, whole_text: str, passages: Iterable[str]) -> None:
    """Record the words of a file's text that none of its ``passages`` holds, cut as the keyword index cuts them.

    A cut inside a long word leaves some. A file given no passages leaves every word, so a search still finds it.
    """
    from daecore.storage.index.lexical import index_tokens, tokenizer

    words, loose, start = tokenizer(conn), set(), 0
    while start < len(whole_text):
        # In pieces that end with a line, which ends every word: the words of a whole large file would take 25 times
        # its size at once.
        end = whole_text.find('\n', start + _CUT_CHARACTERS) + 1 or len(whole_text)
        loose.update(word for word, _, _ in index_tokens(words, whole_text[start:end]))
        start = end
    for passage in passages:
        if not loose:
            break
        loose.difference_update(word for word, _, _ in index_tokens(words, passage))
    stored = {str(row[0]) for row in conn.execute(
        'SELECT word FROM document_loose_words WHERE document_id = ?', (doc_id,))}
    conn.executemany('DELETE FROM document_loose_words WHERE word = ? AND document_id = ?',
                     [(word, doc_id) for word in sorted(stored - loose)])
    conn.executemany('INSERT INTO document_loose_words(word, document_id) VALUES (?, ?)',
                     [(word, doc_id) for word in sorted(loose - stored)])


def _write_outline(conn, doc_id: str, document: IndexedDocument) -> None:
    """A text document's outline entries, anchors, written links and their keys."""
    from daecore.documents.links import heading_key, heading_number

    conn.executemany(
        'INSERT INTO document_outline(id, document_id, ordinal, level, parent_ordinal, title, '
        'title_key, section_number, path, duplicate, slug, start_byte, heading_end_byte, own_end_byte, subtree_end_byte, '
        'own_fingerprint, body_fingerprint, body_text_fingerprint, subtree_fingerprint) '
        'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
        [
            (
                heading_id(document.workspace_id, document.source_path, entry.path, entry.duplicate),
                doc_id,
                entry.ordinal,
                entry.level,
                entry.parent,
                entry.title,
                heading_key(entry.title) if entry.title is not None else None,
                heading_number(entry.title) if entry.title is not None else None,
                json.dumps(list(entry.path), ensure_ascii=False, separators=(',', ':')),
                entry.duplicate,
                entry.slug,
                entry.start,
                entry.heading_end,
                entry.own_end,
                entry.subtree_end,
                entry.own_fingerprint,
                entry.body_fingerprint,
                entry.body_text_fingerprint,
                entry.subtree_fingerprint,
            )
            for entry in document.outline.entries
        ],
    )
    conn.executemany(
        'INSERT INTO document_anchors(document_id, name, kind, ordinal, offset_byte) '
        'VALUES (?, ?, ?, ?, ?)',
        sorted({
            (doc_id, anchor.name, anchor.kind, anchor.entry, anchor.offset)
            for anchor in document.outline.anchors
        }),
    )
    conn.executemany(
        'INSERT INTO document_links(document_id, ordinal, entry, start_byte, end_byte, form, '
        'kind, written, target_kind, target, fragment, section) '
        'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
        [
            (
                doc_id, link.ordinal, link.entry, link.start, link.end, link.form, link.kind,
                link.written, link.target_kind, link.target, link.fragment, link.section,
            )
            for link in document.outline.links
        ],
    )
    source = LinkSource(document.workspace_id, normalize_path(document.source_path))
    conn.executemany(
        'INSERT INTO link_keys(key, source_id, owner, ordinal) VALUES (?, ?, ?, ?)',
        [(key, doc_id, '', link.ordinal) for link in document.outline.links for key in link_keys(link, source)],
    )


def replace_workspace_documents(conn, workspace_id: str, documents) -> None:
    """Make one workspace's documents exactly ``documents``, inside the caller's transaction."""
    wanted = {document.id: document for document in documents}
    stale = [
        str(row[0])
        for row in conn.execute(
            "SELECT id FROM documents WHERE workspace_id = ? AND origin = 'corpus'", (workspace_id,),
        )
        if str(row[0]) not in wanted
    ]
    for doc_id in stale:
        delete_document_by_id(conn, doc_id)
    for document in wanted.values():
        if document.workspace_id != workspace_id:
            raise ValueError('a workspace document belongs to another workspace')
        write_document(conn, document)


def write_mirrored_document(conn, document: IndexedDocument, members: Sequence[tuple[str, int, int]]) -> None:
    """Record one imported file's document with its memories, each with where its own words lie in the text as
    UTF-8 byte offsets, inside the caller's transaction.

    A memory belongs to one document: one that moves here leaves any other. Every cached citation a document
    can decide is judged again once its members are in place, since a citation of an imported memory is judged
    inside that memory's own words; so are those of a document a memory leaves (see ``_members_left``).
    """
    doc_id = document.id
    wanted = {memory_id: (start, end) for memory_id, start, end in members}
    held = {str(row[0]): (int(row[1]), int(row[2])) for row in conn.execute(
        'SELECT memory_id, words_start, words_end FROM document_members WHERE document_id = ?', (doc_id,))}
    moved = held != wanted
    if moved:
        others = sorted({str(row[0]) for row in conn.execute(
            'SELECT document_id FROM document_members WHERE document_id <> ? '
            'AND memory_id IN (SELECT value FROM json_each(?))', (doc_id, json.dumps(sorted(wanted))))})
        conn.execute('DELETE FROM document_members WHERE document_id = ?', (doc_id,))
        conn.execute('DELETE FROM document_members WHERE memory_id IN (SELECT value FROM json_each(?))',
                     (json.dumps(sorted(wanted)),))
        conn.executemany(
            'INSERT INTO document_members(document_id, memory_id, words_start, words_end) VALUES (?, ?, ?, ?)',
            [(doc_id, memory_id, start, end) for memory_id, (start, end) in wanted.items()])
        _members_left(conn, others)
    if not write_document(conn, document) and moved:
        _members_changed(conn, doc_id)
    if moved:
        _placement_changed(conn, held.keys() ^ wanted.keys())


def remove_document_member(conn, memory_id: str) -> None:
    """Take an imported memory out of its mirrored document (see ``_members_left``)."""
    previous = [str(row[0]) for row in conn.execute(
        'SELECT document_id FROM document_members WHERE memory_id = ?', (memory_id,))]
    conn.execute('DELETE FROM document_members WHERE memory_id = ?', (memory_id,))
    _members_left(conn, previous)
    if previous:
        _placement_changed(conn, (memory_id,))


def _members_left(conn, doc_ids) -> None:
    """Delete each document that memories left holding none; judge again the citations of one that keeps others,
    since a citation of a memory that left reads differently there now."""
    for doc_id in doc_ids:
        if conn.execute('SELECT 1 FROM document_members WHERE document_id = ? LIMIT 1', (doc_id,)).fetchone() is None:
            delete_document_by_id(conn, doc_id)
        else:
            _members_changed(conn, doc_id)


def _placement_changed(conn, memory_ids) -> None:
    """Judge again the cached citations of imported memories that joined or left a document."""
    from daecore.storage.index.citation_reading import refresh_placed_citations

    refresh_placed_citations(conn, memory_ids)


def _members_changed(conn, doc_id: str) -> None:
    """What a change of a document's members alone moves, its bytes unchanged: as for a change of the document."""
    placement, words = _file_words(conn, doc_id)
    _document_changed(conn, doc_id, placement.scope, (words,), (placement,))


def clear_mirrored_documents(conn) -> None:
    """Remove every mirrored document with its members."""
    for (doc_id,) in conn.execute("SELECT id FROM documents WHERE origin = 'imported'").fetchall():
        delete_document_by_id(conn, str(doc_id))


__all__ = [
    'IndexedDocument',
    'clear_mirrored_documents',
    'delete_document',
    'delete_document_by_id',
    'recut_loose_words',
    'remove_document_member',
    'replace_workspace_documents',
    'write_document',
    'write_mirrored_document',
]
