"""Bounded citation candidates derived atomically from canonical payloads.

Rows identify citations, not their truth or resolved locations. Readers load
the selected owners from the canonical store and read those citations forward.
The scope and original file fingerprint find moved candidates without waiting
for the search index's memory projection.
"""
from __future__ import annotations

import heapq
import json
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
            AND owner = 'body')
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
    """The current body's citation selectors."""
    record_id = payload['id']
    return [_row('record', record_id, record_id, record_id, 'body', entry)
            for entry in payload.get('citations') or ()]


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
    # Usage events have no independent graph citations.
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


def _standing_reason_sql(database: str = '') -> str:
    prefix = database + '.' if database else ''
    return (
        "c.owner_kind='event' AND c.correction_id=subject.closed_by "
        f'AND NOT EXISTS (SELECT 1 FROM {prefix}record_holds h WHERE h.record_id=c.subject_id) '
        "AND e.event_id=c.owner_id AND e.record_id=c.subject_id AND e.event_type='superseded' "
        "AND COALESCE(json_extract(e.payload, '$.metadata.winner_id'), e.record_id)=c.holder_id "
        "AND json_extract(e.payload, '$.metadata.correction_id')=c.correction_id"
    )


def _current_owner_sql(database: str = '') -> str:
    """A candidate still belongs to its canonical body or standing reason.

    Callers join the holder as ``r`` and the correction subject as
    ``subject``. This condition is shared by pages and batched existence
    reads; an index row alone cannot keep a removed assertion alive.
    """
    prefix = database + '.' if database else ''
    return (
        "((c.owner_kind='record' AND EXISTS ("
        f"SELECT 1 FROM {prefix}records owner, json_each(owner.payload, '$.citations') entry "
        "WHERE owner.id=c.holder_id AND json_extract(entry.value, '$.edge_id')=c.edge_id "
        "AND json_extract(entry.value, '$.target_id')=c.target_id)) OR ("
        f"EXISTS (SELECT 1 FROM {prefix}events e, json_each(e.payload, '$.metadata.reason_citations') entry "
        f"WHERE {_standing_reason_sql(database)} "
        "AND json_extract(entry.value, '$.edge_id')=c.edge_id "
        "AND json_extract(entry.value, '$.target_id')=c.target_id)))"
    )


def _assertions_sql(selector: str, database: str = '') -> str:
    """Read each selected body and standing reason once, not once per edge."""
    prefix = database + '.' if database else ''
    return (
        'WITH holders AS MATERIALIZED ('
        f'SELECT p.id,p.payload FROM {prefix}records p JOIN {prefix}record_queries r ON r.id=p.id '
        f'WHERE {selector}), reasons AS MATERIALIZED ('
        f'SELECT c.holder_id,MIN(e.event_id) AS owner_id FROM {prefix}canonical_citations c '
        'JOIN holders holder ON holder.id=c.holder_id '
        f'JOIN {prefix}record_queries subject ON subject.id=c.subject_id '
        f'JOIN {prefix}events e ON e.event_id=c.owner_id '
        f'WHERE {_standing_reason_sql(database)} GROUP BY c.holder_id,c.correction_id) '
        "SELECT holder.id AS memory_id,'body' AS owner,entry.value AS assertion "
        "FROM holders holder,json_each(holder.payload, '$.citations') entry UNION ALL "
        "SELECT reasons.holder_id,'correction',entry.value FROM reasons "
        f'JOIN {prefix}events e ON e.event_id=reasons.owner_id '
        "JOIN json_each(e.payload, '$.metadata.reason_citations') entry"
    )


def read_assertions(conn, references, *, selection, database: str = ''):
    """Yield ``(memory_id, owner, citation)`` for one admitted set of memories.

    Body and correction identities are already distinct in ``edge_id``.
    A merge's repeated reason events contribute their common assertion once.
    The cursor stays streaming and closes when its consumer stops early.
    """
    from contextlib import closing

    if not references:
        return
    eligible, parameters = selection
    sql = _assertions_sql(f'r.id IN (SELECT value FROM json_each(?)) AND {eligible}', database)
    with closing(conn.execute(sql, (json.dumps(sorted(set(references))), *parameters))) as rows:
        for reference, owner, entry in rows:
            yield str(reference), str(owner), json.loads(entry)


def assertion_count_sql(reference: str, *, payload: str, database: str = '') -> str:
    """Count the same assertions for an already admitted canonical record."""
    prefix = database + '.' if database else ''
    # Fix both leading index columns before deduplicating a merge's edges.
    # This streams edge identities in index order; ordinary browse pages do
    # not sort or materialize correction histories merely to count them.
    return (
        f"(COALESCE(json_array_length({payload}, '$.citations'),0) + (SELECT COUNT(*) FROM ("
        f'SELECT DISTINCT c.edge_id FROM {prefix}canonical_citations c '
        f'JOIN {prefix}record_queries subject ON subject.id=c.subject_id '
        f"WHERE c.holder_id={reference} AND c.owner_kind='event' AND {_current_owner_sql(database)})))"
    )


def _page(conn, clause, parameters, *, after, limit, selection) -> list[CitationCandidate]:
    eligible, eligibility_params = selection
    rows = conn.execute(
        'WITH candidates AS (SELECT MIN(c.rowid) AS chosen, c.holder_id, c.edge_id '
        'FROM canonical_citations c JOIN record_queries r ON r.id = c.holder_id '
        'JOIN record_queries subject ON subject.id = c.subject_id '
        f'WHERE {clause} AND {eligible} '
        f'AND {_current_owner_sql()} '
        + ('AND (c.holder_id, c.edge_id) > (?, ?) ' if after is not None else '')
        + 'GROUP BY c.holder_id, c.edge_id ORDER BY c.holder_id, c.edge_id LIMIT ?) '
        'SELECT c.holder_id, c.edge_id, c.subject_id, c.owner_kind, c.owner_id, c.owner '
        'FROM candidates chosen JOIN canonical_citations c ON c.rowid = chosen.chosen '
        'ORDER BY c.holder_id, c.edge_id',
        (*parameters, *eligibility_params, *(after or ()), limit),
    ).fetchall()
    return [CitationCandidate(*map(str, row)) for row in rows]


def cited_targets(conn, references, *, selection, database: str = '') -> set[str]:
    """Which selected targets have a visible current citer, in one query."""
    if not references:
        return set()
    prefix = database + '.' if database else ''
    eligible, parameters = selection
    return {str(row[0]) for row in conn.execute(
        'SELECT value FROM json_each(?) wanted WHERE EXISTS ('
        f'SELECT 1 FROM {prefix}canonical_citations c '
        f'JOIN {prefix}record_queries r ON r.id=c.holder_id '
        f'JOIN {prefix}record_queries subject ON subject.id=c.subject_id '
        f'WHERE c.target_id=wanted.value AND {eligible} AND {_current_owner_sql(database)})',
        (json.dumps(sorted(set(references))), *parameters),
    )}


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
