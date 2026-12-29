"""The evidence the index holds for one source passage or document."""
from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import Any

from daecore.evidence_dates import CORPUS_DATE_BASIS_KEY, passage_basis, source_date
from daecore.memory._inspection_contract import StaleEvidenceReference
from daecore.memory.records.coordinates import governance as _governance
from daecore.request_deadline import ReadBudgetExceeded, current_read_budget, read_budget
from daecore.storage.database import DB_ERRORS, is_database_interruption, sql_read_budget
from daecore.time_utils import format_time

SOURCE_CONTEXT_UNAVAILABLE = 'Source context could not be read; surrounding passages are unknown here, not absent.'

_SIBLING_LIMIT = 8
_CONTEXT_EXCERPT_CHARS = 400
_SECTION_EXCERPT_CHARS = 1200
_IDENTITY_COLUMNS = ('qrel_target_id', 'source_uid', 'revision_occurrence_id', 'content_revision_id',
                     'content_blob_id', 'atom_identity', 'passage_content_hash')
_SOURCE_NOTE = (
    'This is the indexed snapshot, not a read of the current source. '
    'Use the stored source path and its workspace location with the host\'s '
    'source-access tools when currency or conflicting evidence matters. '
    'If a relative path has no workspace location, resolve its base explicitly; '
    'do not assume the current directory. '
    'Correct the source only within existing authority; if access or ownership '
    'blocks repair, report the unresolved conflict. An unchanged source can still be wrong.'
)


def chunk_row(index_conn, chunk_id: str):
    row = index_conn.execute(
        'SELECT rowid, * FROM chunks WHERE id = ?', (chunk_id,),
    ).fetchone()
    if row is None:
        return None
    from daecore.storage.index.payloads import hydrate_text_rows

    return hydrate_text_rows(index_conn, [row])[0]


def row_get(row, key):
    try:
        return row[key]
    except (KeyError, IndexError):
        return None


def _row_epoch_time(row, key) -> str | None:
    """An index row's epoch-second column as the ISO instant every tool emits.

    `chunks.created_at` is INTEGER epoch seconds while the canonical record
    columns are formatted strings. Both reach the caller under the same key,
    so the integer is converted here rather than making one inspection
    payload carry two shapes for one field name.
    """
    value = row_get(row, key)
    if value is None:
        return None
    try:
        return format_time(datetime.fromtimestamp(int(value), tz=UTC))
    except (OSError, OverflowError, TypeError, ValueError):
        return None


def _row_instant(row, key) -> str | None:
    """An index row's fixed-precision instant in the shape every tool emits."""
    value = row_get(row, key)
    if not value:
        return None
    try:
        return format_time(datetime.fromisoformat(str(value)))
    except ValueError:
        return None


def _shown_text(text: str | None, limit: int) -> dict[str, Any]:
    """``text`` whole as ``content``, or a prefix within ``limit`` characters,
    preferring whole words and marked ``shortened`` with the original length."""
    if text is None:
        return {}
    text = str(text)
    if len(text) <= limit:
        return {'content': text}
    from daecore.documents.excerpts import bounded_prefix

    return {'content': bounded_prefix(text, limit), 'shortened': True, 'original_chars': len(text)}


def _corpus_context(index_conn, row) -> dict[str, Any]:
    """Optional context may be unknown without retracting the exact passage, so it takes half the time left at most."""
    enclosing = current_read_budget()
    allowance = None if enclosing is None else enclosing.remaining() / 2
    try:
        with read_budget(within=allowance), sql_read_budget((index_conn,)):
            return _section_context(index_conn, row)
    except ReadBudgetExceeded:
        return {'unavailable': True}
    except DB_ERRORS as exc:
        if is_database_interruption(exc):
            raise
        return {'unavailable': True}


def _source_scope(row) -> tuple[Any, bytes | None, str]:
    """The workspace, source and passage a row's neighbors are read around."""
    source_uid = row_get(row, 'source_uid')
    return row_get(row, 'workspace_id'), bytes.fromhex(source_uid) if source_uid else None, str(row['id'])


def _section_context(index_conn, row) -> dict[str, Any]:
    """The passages nearest this one in its file, in the order the file gives them, and the section it is in.

    Nearest by place among the file's passages, not by when a row was written: a passage an edit inserts takes its
    place in the file's order, so the passages around one stay those its file sets beside it.
    """
    from daecore.storage.index.payloads import hydrate_text_rows

    context: dict[str, Any] = {'siblings': []}
    workspace_id, source_uid, chunk_id = _source_scope(row)
    if row_get(row, 'source_path'):
        # Here and below, the unary plus keeps the read on the file's own passages: without planner
        # statistics SQLite may walk every passage of the workspace instead.
        neighbors = index_conn.execute(
            'SELECT id, position, section_path, content_ref, corpus_date, metadata, updated_at FROM chunks '
            'WHERE +workspace_id IS ? AND source_uid_bytes IS ? AND id != ? AND memory_id IS NULL '
            'ORDER BY ABS(position - ?), position LIMIT ?',
            (workspace_id, source_uid, chunk_id, row_get(row, 'position') or 0, _SIBLING_LIMIT),
        ).fetchall()
        neighbors = sorted(hydrate_text_rows(index_conn, neighbors), key=lambda neighbor: neighbor['position'])
        context['siblings'] = [
            {
                'id': str(neighbor['id']),
                'section_path': row_get(neighbor, 'section_path'),
                **_shown_text(neighbor['content'], _CONTEXT_EXCERPT_CHARS),
                **source_date(neighbor),
            }
            for neighbor in neighbors
        ]
        if (section := _section_text(index_conn, row, workspace_id, source_uid)) is not None:
            context['section'] = _shown_text(section, _SECTION_EXCERPT_CHARS)
    context['section_path'] = row_get(row, 'section_path')
    return context


def _section_text(index_conn, row, workspace_id, source_uid: bytes | None) -> str | None:
    """The text of the section a passage is in, read from its document. None when the
    section is this one passage, which is shown already; in a records file, which has no sections; or when the
    document is gone."""
    from daecore.documents.identity import document_id
    from daecore.documents.source_maps import section_text
    from daecore.storage.index.document_reads import read_document_text

    maps = index_conn.execute(
        'SELECT source_map FROM chunks WHERE +workspace_id IS ? AND source_uid_bytes IS ? AND memory_id IS NULL '
        'AND section_path IS ? AND section_occurrence IS ?',
        (workspace_id, source_uid, row_get(row, 'section_path'), row_get(row, 'section_occurrence')),
    ).fetchall()
    if len(maps) < 2:
        return None
    doc_id = document_id(workspace_id, row['source_path'])
    stored = index_conn.execute('SELECT format FROM documents WHERE id = ?', (doc_id,)).fetchone()
    if stored is None or stored[0] == 'records' or (text := read_document_text(index_conn, doc_id)) is None:
        return None
    try:
        return section_text(text, [json.loads(found[0] or '[]') for found in maps])
    except ValueError:
        # A damaged map leaves the section unreadable from its document; the passage is still shown.
        return None


def _row_metadata(row) -> dict[str, Any]:
    try:
        metadata = json.loads(row_get(row, 'metadata') or '{}')
    except (ValueError, TypeError):
        return {}
    return metadata if isinstance(metadata, dict) else {}


def _row_governance(origin) -> str | None:
    try:
        return _governance(origin).value if origin else None
    except ValueError:
        return None


def inspect_corpus_occurrence(index_conn, row) -> dict[str, Any]:
    origin = row_get(row, 'origin')
    metadata = _row_metadata(row)
    source_document = metadata.get('source_document')
    return {
        'kind': 'evidence_inspection',
        'id': str(row['id']),
        'lane': 'source_projection',
        'occurrence': {
            **source_date({**dict(row), 'metadata': metadata}),
            'id': str(row['id']),
            'content': row['content'],
            'source': row_get(row, 'source'),
            'source_path': row_get(row, 'source_path'),
            'section_path': row_get(row, 'section_path'),
            'title': row_get(row, 'title'),
            'origin': origin,
            'origin_subtype': row_get(row, 'origin_subtype'),
            'governance': _row_governance(origin),
            'workspace_id': row_get(row, 'workspace_id'),
            'corpus_state': row_get(row, 'corpus_state'),
            # The document's date, a day or a UTC instant; when this text was
            # first indexed; and when the source's current revision was first seen.
            'corpus_date': row_get(row, 'corpus_date'),
            'corpus_date_basis': passage_basis('corpus_date', metadata.get(CORPUS_DATE_BASIS_KEY)),
            'created_at': _row_epoch_time(row, 'created_at'),
            'updated_at': _row_instant(row, 'updated_at'),
            **({'source_document': source_document} if isinstance(source_document, dict) else {}),
            'identities': {column: row_get(row, column) for column in _IDENTITY_COLUMNS},
        },
        'context': _corpus_context(index_conn, row),
        # Source projections carry no Daecore revision chain or per-occurrence
        # delivery history. Absence is stated, never fabricated.
        'delivered_queries': None,
        'lineage': None,
        'lineage_note': (
            'source projection — the source owns any history; Daecore keeps '
            'only the current projection'
        ),
        'source_note': _SOURCE_NOTE,
    }


def _indexed_document(conn, reference: str):
    """The stored document ``reference`` names, the text it selects and the heading entry, None for a whole
    records file: such a file has no headings, and its text is every record in parser order."""
    from daecore.storage.index.document_reads import read_document_whole

    placed = conn.execute('SELECT document_id FROM document_outline WHERE id = ?', (reference,)).fetchone()
    file_id = str(placed[0]) if placed is not None else reference
    found = read_document_whole(conn, file_id)
    if found is None:
        raise StaleEvidenceReference('the indexed document is no longer available')
    stored, text = found
    if stored.format == 'records' and reference == stored.id:
        return stored, text, None
    if stored.text is None or reference not in stored.entry_ids:
        raise StaleEvidenceReference('the indexed document or heading is no longer available')
    entry = stored.entries[stored.entry_ids.index(reference)]
    return stored, stored.text.encode('utf-8')[entry.start:entry.subtree_end].decode('utf-8'), entry


def inspect_document(conn, reference: str) -> dict[str, Any]:
    """Read a file or heading subtree from one indexed text revision."""
    stored, content, entry = _indexed_document(conn, reference)
    document = {
        'id': reference, 'workspace_id': stored.workspace_id, 'source_path': stored.source_path,
        'section_path': ' > '.join(entry.path) if entry is not None else '', 'corpus_state': stored.corpus_state,
        'content': content,
        # A records file keeps no normalized text of its own, so its revision is that of the joined records.
        'text_revision': stored.text_sha256 if entry is not None else hashlib.sha256(content.encode()).hexdigest(),
        'recorded_at': stored.recorded_at, 'time_basis': stored.time_basis,
    }
    if stored.extraction is not None:
        document['source_document'] = {key: value for key, value in stored.extraction.items()
                                       if key not in ('sections', 'generated')}
        if entry is not None and entry.ordinal:
            document['source_document']['locations'] = [section['location'] for section in stored.extraction['sections']
                                                       if section['heading'] == entry.title]
    return {'kind': 'evidence_inspection', 'id': reference, 'lane': 'source_document',
            'document': document}


__all__ = ['SOURCE_CONTEXT_UNAVAILABLE', 'chunk_row', 'inspect_corpus_occurrence', 'inspect_document', 'row_get']
