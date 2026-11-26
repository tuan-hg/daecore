"""The evidence the index holds for one source passage or document."""
from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import Any

from daecore.classifier.labels import label_payload
from daecore.evidence_dates import CORPUS_DATE_BASIS_KEY, passage_basis, source_date
from daecore.memory._inspection_contract import StaleEvidenceReference
from daecore.memory.records.coordinates import governance as _governance
from daecore.storage.database import DB_ERRORS, is_database_interruption
from daecore.time_utils import format_time

SOURCE_CONTEXT_UNAVAILABLE = 'Source context could not be read; surrounding passages are unknown here, not absent.'

_SIBLING_LIMIT = 8
_CONTEXT_EXCERPT_CHARS = 400
_PARENT_EXCERPT_CHARS = 1200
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
    try:
        row = index_conn.execute(
            'SELECT rowid, * FROM chunks WHERE id = ?', (chunk_id,),
        ).fetchone()
    except Exception:  # noqa: BLE001 — a missing table/column reads as absent
        return None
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
    """Optional context may be unknown without retracting the exact passage."""
    try:
        parent_id = row_get(row, 'parent_id')
        if parent_id and str(parent_id) != str(row['id']):
            return _parent_context(index_conn, row, str(parent_id))
        return _section_context(index_conn, row)
    except DB_ERRORS as exc:
        if is_database_interruption(exc):
            raise
        return {'unavailable': True}


def _source_scope(row) -> tuple[Any, bytes | None, str]:
    """The workspace, source and passage a row's neighbors are read around."""
    source_uid = row_get(row, 'source_uid')
    return row_get(row, 'workspace_id'), bytes.fromhex(source_uid) if source_uid else None, str(row['id'])


def _parent_context(index_conn, row, parent_id: str) -> dict[str, Any]:
    """The parent's text and the passages nearest this one inside it."""
    from daecore.storage.index.payloads import hydrate_text_rows, read_texts

    context: dict[str, Any] = {'siblings': []}
    workspace_id, source_uid, chunk_id = _source_scope(row)
    parent = index_conn.execute(
        'SELECT content_ref, date, corpus_date, metadata, updated_at FROM chunk_parents WHERE id = ?',
        (parent_id,),
    ).fetchone()
    if parent is not None and (shown := _shown_text(
            read_texts(index_conn, [parent['content_ref']])[0], _PARENT_EXCERPT_CHARS)):
        context['parent'] = {**shown, **source_date(parent)}
    # Surrounding, not leading: order by distance from THIS occurrence's
    # ordinal so a passage deep in a long parent gets its neighbours, then
    # restore reading order for presentation. Ordering by ordinal alone
    # would hand back the parent's opening passages every time.
    ordinal = row_get(row, 'passage_ordinal')
    siblings = index_conn.execute(
        'SELECT id, passage_ordinal, content_ref, date, corpus_date, metadata, updated_at FROM chunks '
        'WHERE parent_id = ? AND workspace_id IS ? AND source_uid_bytes IS ? '
        'AND id != ? AND memory_id IS NULL '
        'ORDER BY (passage_ordinal IS NULL), '
        'ABS(passage_ordinal - ?), passage_ordinal LIMIT ?',
        (parent_id, workspace_id, source_uid, chunk_id, ordinal or 0, _SIBLING_LIMIT),
    ).fetchall()
    siblings = sorted(
        hydrate_text_rows(index_conn, siblings),
        key=lambda sibling: (
            sibling['passage_ordinal'] is None,
            sibling['passage_ordinal'] or 0,
        ),
    )
    context['siblings'] = [
        {
            'id': str(sibling['id']),
            'passage_ordinal': row_get(sibling, 'passage_ordinal'),
            **_shown_text(sibling['content'], _CONTEXT_EXCERPT_CHARS),
            **source_date(sibling),
        }
        for sibling in siblings
    ]
    return context


def _section_context(index_conn, row) -> dict[str, Any]:
    """Fitting chunks have no parent row: surrounding context is the adjacent
    sections of the same current source document."""
    from daecore.storage.index.payloads import hydrate_text_rows

    context: dict[str, Any] = {'siblings': []}
    workspace_id, source_uid, chunk_id = _source_scope(row)
    source_path = row_get(row, 'source_path')
    if source_path:
        # Same rule as the parented branch: centre the window on this row's
        # document position rather than returning the document's opening.
        target_rowid = row_get(row, 'rowid') or 0
        neighbors = index_conn.execute(
            'SELECT rowid, id, section_path, content_ref, date, corpus_date, metadata, updated_at FROM chunks '
            'WHERE source_path = ? AND workspace_id IS ? AND source_uid_bytes IS ? '
            'AND id != ? AND memory_id IS NULL '
            'ORDER BY ABS(rowid - ?), rowid LIMIT ?',
            (str(source_path), workspace_id, source_uid, chunk_id, target_rowid, _SIBLING_LIMIT),
        ).fetchall()
        neighbors = sorted(hydrate_text_rows(index_conn, neighbors), key=lambda neighbor: neighbor['rowid'])
        context['siblings'] = [
            {
                'id': str(neighbor['id']),
                'section_path': row_get(neighbor, 'section_path'),
                **_shown_text(neighbor['content'], _CONTEXT_EXCERPT_CHARS),
                **source_date(neighbor),
            }
            for neighbor in neighbors
        ]
    context['section_path'] = row_get(row, 'section_path')
    return context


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


def inspect_corpus_occurrence(index_conn, row, *, store, contract: str | None,
                              classifier_installed: bool) -> dict[str, Any]:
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
            # The passage's own date and its document's date, each a day or a
            # UTC instant; when this text was first indexed; and when the
            # source's current revision was first seen.
            'date': row_get(row, 'date'),
            'corpus_date': row_get(row, 'corpus_date'),
            'corpus_date_basis': passage_basis('corpus_date', metadata.get(CORPUS_DATE_BASIS_KEY)),
            'created_at': _row_epoch_time(row, 'created_at'),
            'updated_at': _row_instant(row, 'updated_at'),
            **(label_payload(store, bytes(row['classifier_input_digest']), contract=contract)
               if classifier_installed else {}),
            **({'source_document': source_document} if isinstance(source_document, dict) else {}),
            'identities': {column: row_get(row, column) for column in _IDENTITY_COLUMNS},
            'passage_ordinal': row_get(row, 'passage_ordinal'),
            'passage_count': row_get(row, 'passage_count'),
        },
        'context': _corpus_context(index_conn, row),
        # Source projections carry no Daecore lifecycle, revision chain, or
        # per-occurrence delivery history. Absence is stated, never fabricated.
        'lifecycle': None,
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
        document['source_document'] = {key: value for key, value in stored.extraction.items() if key != 'sections'}
        if entry is not None and entry.ordinal:
            document['source_document']['locations'] = [section['location'] for section in stored.extraction['sections']
                                                       if section['heading'] == entry.title]
    return {'kind': 'evidence_inspection', 'id': reference, 'lane': 'source_document',
            'document': document}


__all__ = ['SOURCE_CONTEXT_UNAVAILABLE', 'chunk_row', 'inspect_corpus_occurrence', 'inspect_document', 'row_get']
