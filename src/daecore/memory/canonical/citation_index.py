"""Bounded citation candidates derived atomically from canonical payloads.

Rows identify citations, not their truth or resolved locations. Readers load
the selected owners from the canonical store and read those citations forward.
The scope and original file fingerprint find moved candidates without waiting
for the search index's memory projection.
"""
from __future__ import annotations

import heapq
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import groupby

from daecore.evidence_identity import EvidenceKind, sql_reference_check

_MEMORY_KINDS = (EvidenceKind.MEMORY, EvidenceKind.IMPORTED)

CITATION_INDEX_DDL = f"""CREATE TABLE IF NOT EXISTS canonical_citations (
    rowid INTEGER PRIMARY KEY,
    owner_kind TEXT NOT NULL CHECK (owner_kind IN ('record', 'event')),
    owner_id TEXT NOT NULL,
    holder_id TEXT NOT NULL CHECK ({sql_reference_check('holder_id', _MEMORY_KINDS)}),
    subject_id TEXT NOT NULL CHECK ({sql_reference_check('subject_id', _MEMORY_KINDS)}),
    owner TEXT NOT NULL,
    edge_id TEXT NOT NULL CHECK ({sql_reference_check('edge_id', EvidenceKind.EDGE)}),
    target_id TEXT NOT NULL CHECK ({sql_reference_check('target_id', (*_MEMORY_KINDS, EvidenceKind.CORPUS, EvidenceKind.DOCUMENT))}),
    document_id TEXT CHECK (document_id IS NULL OR ({sql_reference_check('document_id', EvidenceKind.DOCUMENT)})),
    scope TEXT CHECK (scope IS NULL OR length(scope) > 0),
    file_fingerprint BLOB CHECK (
        file_fingerprint IS NULL OR (typeof(file_fingerprint) = 'blob' AND length(file_fingerprint) = 32)
    ),
    correction_id TEXT,
    UNIQUE (owner_kind, owner_id, edge_id),
    CHECK ((document_id IS NULL) = (scope IS NULL) AND (scope IS NULL) = (file_fingerprint IS NULL)),
    CHECK (
        (owner_kind = 'record' AND ({sql_reference_check('owner_id', _MEMORY_KINDS)})
            AND holder_id = owner_id AND subject_id = owner_id AND correction_id IS NULL
            AND (owner = 'body' OR ({sql_reference_check('owner', EvidenceKind.EVENT)})))
        OR (owner_kind = 'event' AND ({sql_reference_check('owner_id', EvidenceKind.EVENT)})
            AND owner = 'correction' AND correction_id IS NOT NULL
            AND ({sql_reference_check('correction_id', EvidenceKind.CORRECTION)}))
    )
)"""

CITATION_INDEXES = (
    'CREATE INDEX IF NOT EXISTS idx_citations_target ON canonical_citations(target_id, holder_id, edge_id)',
    'CREATE INDEX IF NOT EXISTS idx_citations_document ON canonical_citations(document_id, holder_id, edge_id)',
    'CREATE INDEX IF NOT EXISTS idx_citations_file ON canonical_citations(scope, file_fingerprint, holder_id, edge_id)',
    'CREATE INDEX IF NOT EXISTS idx_citations_holder ON canonical_citations(holder_id, owner_kind, edge_id)',
)

CITATION_COLUMNS = ('owner_kind', 'owner_id', 'holder_id', 'subject_id', 'owner', 'edge_id', 'target_id',
                    'document_id', 'scope', 'file_fingerprint', 'correction_id')
_INSERT = ('INSERT INTO canonical_citations(' + ', '.join(CITATION_COLUMNS) + ') VALUES ('
           + ', '.join('?' for _ in CITATION_COLUMNS) + ')')


def _row(kind, owner_id, holder, subject, owner, entry, correction_id=None):
    from daecore.documents.identity import document_id
    from daecore.documents.locators import locator_from_binding

    binding = entry['target_binding']
    if 'scope' in binding:
        locator = locator_from_binding(binding, quote=entry['target_quote'], span=None)
        file_id, scope, fingerprint = document_id(locator.scope, locator.path), locator.scope, locator.file_fingerprint
    else:
        file_id = scope = fingerprint = None
    return (kind, owner_id, holder, subject, owner, entry['edge_id'], entry['target_id'],
            file_id, scope, fingerprint, correction_id)


def record_citation_rows(payload: Mapping) -> list[tuple]:
    """The current body's and active local notes' citation selectors."""
    record_id = payload['id']
    rows = [_row('record', record_id, record_id, record_id, 'body', entry)
            for entry in payload.get('citations') or ()]
    for note in (payload.get('metadata') or {}).get('annotations') or ():
        rows.extend(_row('record', record_id, record_id, record_id, note['event_id'], entry)
                    for entry in note.get('citations') or ())
    return rows


def event_citation_rows(payload: Mapping) -> list[tuple]:
    """A correction reason's candidates; standing state is checked on read."""
    if payload.get('event_type') != 'superseded':
        return []
    metadata = payload.get('metadata') or {}
    subject = payload['record_id']
    holder = metadata.get('winner_id') or subject
    return [_row('event', payload['event_id'], holder, subject, 'correction', entry, metadata['correction_id'])
            for entry in metadata.get('reason_citations') or ()]


def write_record_citations(conn, payload: Mapping) -> None:
    rows = record_citation_rows(payload)
    conn.execute("DELETE FROM canonical_citations WHERE owner_kind = 'record' AND owner_id = ?", (payload['id'],))
    conn.executemany(_INSERT, rows)


def write_event_citations(conn, payload: Mapping) -> None:
    # Canceling a correction removes its reason's citation candidates too.
    # Usage and note-version events still have no independent graph citations.
    if payload.get('event_type') not in {'superseded', 'canceled_correction'}:
        return
    rows = event_citation_rows(payload)
    conn.execute("DELETE FROM canonical_citations WHERE owner_kind = 'event' AND owner_id = ?", (payload['event_id'],))
    conn.executemany(_INSERT, rows)


@dataclass(frozen=True, slots=True)
class CitationCandidate:
    holder_id: str
    edge_id: str
    subject_id: str
    owner_kind: str
    owner_id: str
    owner: str

    @property
    def key(self) -> tuple[str, str]:
        return self.holder_id, self.edge_id


def _page(conn, clause, parameters, *, after, limit, selection) -> list[CitationCandidate]:
    eligible, eligibility_params = selection
    rows = conn.execute(
        'WITH candidates AS (SELECT MIN(c.rowid) AS chosen, c.holder_id, c.edge_id '
        'FROM canonical_citations c JOIN record_queries r ON r.id = c.holder_id '
        'JOIN record_queries subject ON subject.id = c.subject_id '
        f'WHERE {clause} AND {eligible} '
        "AND (c.owner_kind = 'record' OR (c.correction_id = subject.closed_by "
        'AND NOT EXISTS (SELECT 1 FROM record_holds h WHERE h.record_id = c.subject_id))) '
        + ('AND (c.holder_id, c.edge_id) > (?, ?) ' if after is not None else '')
        + 'GROUP BY c.holder_id, c.edge_id ORDER BY c.holder_id, c.edge_id LIMIT ?) '
        'SELECT c.holder_id, c.edge_id, c.subject_id, c.owner_kind, c.owner_id, c.owner '
        'FROM candidates chosen JOIN canonical_citations c ON c.rowid = chosen.chosen '
        'ORDER BY c.holder_id, c.edge_id',
        (*parameters, *eligibility_params, *(after or ()), limit),
    ).fetchall()
    return [CitationCandidate(*map(str, row)) for row in rows]


def incoming_candidates(conn, target_id, *, document, moved, after, limit, selection):
    """At most ``limit`` unique entries, in citing-memory then edge order.

    Each indexed target lane is bounded before lanes are merged. A merge's
    repeated reason events contribute one edge, with one surviving subject
    chosen for canonical validation.
    """
    lanes = [('c.document_id = ?' if document else 'c.target_id = ?', (target_id,))]
    if document and moved is not None:
        lanes.append(('c.scope = ? AND c.file_fingerprint = ?', moved))
    pages = [_page(conn, clause, params, after=after, limit=limit, selection=selection)
             for clause, params in lanes]
    merged = heapq.merge(*pages, key=lambda entry: entry.key)
    return [next(group) for _key, group in groupby(merged, key=lambda entry: entry.key)][:limit]


def reason_candidates(conn, holder_id, *, after, limit, selection):
    return _page(conn, "c.holder_id = ? AND c.owner_kind = 'event'", (holder_id,),
                 after=(holder_id, after) if after is not None else None, limit=limit, selection=selection)
