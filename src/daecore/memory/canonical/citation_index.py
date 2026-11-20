"""Bounded citation candidates derived atomically from canonical payloads.

Rows identify the citations memory bodies make, not their truth or resolved
locations; a body is the one place a citation is made. Readers load the
selected bodies from the canonical store and read those citations forward.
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
    holder_id TEXT NOT NULL CHECK ({sql_reference_check('holder_id', _MEMORY_KINDS)}),
    edge_id TEXT NOT NULL CHECK ({sql_reference_check('edge_id', EvidenceKind.EDGE)}),
    target_id TEXT NOT NULL CHECK ({sql_reference_check('target_id', (*_MEMORY_KINDS, EvidenceKind.CORPUS, EvidenceKind.DOCUMENT))}),
    document_id TEXT CHECK (document_id IS NULL OR ({sql_reference_check('document_id', EvidenceKind.DOCUMENT)})),
    scope TEXT CHECK (scope IS NULL OR length(scope) > 0),
    file_fingerprint BLOB CHECK (
        file_fingerprint IS NULL OR (typeof(file_fingerprint) = 'blob' AND length(file_fingerprint) = 32)
    ),
    UNIQUE (holder_id, edge_id),
    CHECK ((document_id IS NULL) = (scope IS NULL) AND (scope IS NULL) = (file_fingerprint IS NULL))
)"""

CITATION_INDEXES = (
    'CREATE INDEX IF NOT EXISTS idx_citations_target ON canonical_citations(target_id, holder_id, edge_id)',
    'CREATE INDEX IF NOT EXISTS idx_citations_document ON canonical_citations(document_id, holder_id, edge_id)',
    'CREATE INDEX IF NOT EXISTS idx_citations_file ON canonical_citations(scope, file_fingerprint, holder_id, edge_id)',
)

CITATION_COLUMNS = ('holder_id', 'edge_id', 'target_id', 'document_id', 'scope', 'file_fingerprint')
_INSERT = ('INSERT INTO canonical_citations(' + ', '.join(CITATION_COLUMNS) + ') VALUES ('
           + ', '.join('?' for _ in CITATION_COLUMNS) + ')')


def _row(holder: str, entry: Mapping) -> tuple:
    from daecore.documents.identity import document_id
    from daecore.documents.locators import locator_from_binding

    binding = entry['target_binding']
    if 'scope' in binding:
        locator = locator_from_binding(binding, quote=entry['target_quote'], span=None)
        file_id, scope, fingerprint = document_id(locator.scope, locator.path), locator.scope, locator.file_fingerprint
    else:
        file_id = scope = fingerprint = None
    return holder, entry['edge_id'], entry['target_id'], file_id, scope, fingerprint


def record_citation_rows(payload: Mapping) -> list[tuple]:
    """The current body's citation selectors."""
    return [_row(payload['id'], entry) for entry in payload.get('citations') or ()]


def write_record_citations(conn, payload: Mapping) -> None:
    rows = record_citation_rows(payload)
    conn.execute('DELETE FROM canonical_citations WHERE holder_id = ?', (payload['id'],))
    conn.executemany(_INSERT, rows)


@dataclass(frozen=True, slots=True)
class CitationCandidate:
    holder_id: str
    edge_id: str

    @property
    def key(self) -> tuple[str, str]:
        return self.holder_id, self.edge_id


def _current_owner_sql(database: str = '') -> str:
    """A candidate still belongs to its holder's canonical body.

    Callers join the holder as ``r``. This condition is shared by pages and
    batched existence reads; an index row alone cannot keep a removed
    assertion alive.
    """
    prefix = database + '.' if database else ''
    return (
        f"EXISTS (SELECT 1 FROM {prefix}records owner, json_each(owner.payload, '$.citations') entry "
        "WHERE owner.id=c.holder_id AND json_extract(entry.value, '$.edge_id')=c.edge_id "
        "AND json_extract(entry.value, '$.target_id')=c.target_id)"
    )


def read_assertions(conn, references, *, selection, database: str = ''):
    """Yield ``(memory_id, owner, citation)`` for one admitted set of memories:
    each citation its body, the owner, makes.

    Each selected body is read once, not once per edge, and in the order of
    its citations. The read starts from the named memories, so its cost
    follows how many are named, not how many are stored. The cursor stays
    streaming and closes when its consumer stops early.
    """
    from contextlib import closing

    if not references:
        return
    prefix = database + '.' if database else ''
    eligible, parameters = selection
    sql = (
        'WITH holders AS MATERIALIZED ('
        f'SELECT p.id,p.payload FROM json_each(?) wanted CROSS JOIN {prefix}record_queries r ON r.id=wanted.value '
        f'JOIN {prefix}records p ON p.id=r.id WHERE {eligible}) '
        "SELECT holder.id,entry.value FROM holders holder,json_each(holder.payload, '$.citations') entry"
    )
    with closing(conn.execute(sql, (json.dumps(sorted(set(references))), *parameters))) as rows:
        for reference, entry in rows:
            yield str(reference), 'body', json.loads(entry)


def assertion_count_sql(payload: str) -> str:
    """The citations an admitted canonical record's body makes, counted from its ``payload``."""
    return f"COALESCE(json_array_length({payload}, '$.citations'),0)"


def _page(conn, clause, parameters, *, after, limit, selection) -> list[CitationCandidate]:
    eligible, eligibility_params = selection
    rows = conn.execute(
        'SELECT c.holder_id, c.edge_id FROM canonical_citations c JOIN record_queries r ON r.id = c.holder_id '
        f'WHERE {clause} AND {eligible} AND {_current_owner_sql()} '
        + ('AND (c.holder_id, c.edge_id) > (?, ?) ' if after is not None else '')
        + 'ORDER BY c.holder_id, c.edge_id LIMIT ?',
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
        f'WHERE c.target_id=wanted.value AND {eligible} AND {_current_owner_sql(database)})',
        (json.dumps(sorted(set(references))), *parameters),
    )}


def incoming_candidates(conn, target_id, *, document, moved, after, limit, selection, other_ids=()):
    """At most ``limit`` unique entries, in citing-memory then edge order.

    Each indexed target lane is bounded before lanes are merged, and an entry
    two lanes both find is taken once.
    """
    lanes = [('c.document_id = ?' if document else 'c.target_id = ?', (target_id,))]
    if document and moved is not None:
        scopes, fingerprint = moved
        if other_ids:
            lanes.append(('c.document_id IN (SELECT value FROM json_each(?))', (json.dumps(other_ids),)))
        lanes.append(('c.scope IN (SELECT value FROM json_each(?)) AND c.file_fingerprint = ?',
                      (json.dumps(scopes), fingerprint)))
    pages = [_page(conn, clause, params, after=after, limit=limit, selection=selection)
             for clause, params in lanes]
    merged = heapq.merge(*pages, key=lambda entry: entry.key)
    return [next(group) for _key, group in groupby(merged, key=lambda entry: entry.key)][:limit]
