"""Bounded citation reads over the citations memory bodies make.

The canonical lookup selects individual entries by target or original file
fingerprint. Forward readings still decide where they land. A page examines
at most its citation budget, independent of citations per memory; hidden and
retired holders are filtered before paging.
"""
from __future__ import annotations

import json
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Any

from daecore.evidence_identity import EvidenceKind, parse_lookup
from daecore.memory.canonical.citation_index import (
    assertion_count_sql,
    cited_targets,
    read_assertions,
)
from daecore.memory.policy import record_is_consented
from daecore.memory.records.citations import quoted_source, record_citations
from daecore.storage.index.citation_reading import CitationReading, IndexCitationView
from daecore.storage.index.link_view import IndexLinkView

Resume = tuple[str, str]
"""Resume after one citation, ordered by its holder and edge identity."""


class CitationSnapshot:
    """The canonical records a paired link or citation read may observe. A link needs
    the writer's own words, notes and citations, so lookup cost is independent of corrections."""

    def __init__(self, reader):
        self.database = reader

    def get(self, record_id: str):
        return self.database.get_record(record_id, correction_facts=False)

    def observe(self, record_id: str):
        return self.database.observe_record(record_id, correction_facts=False)


@dataclass(frozen=True, slots=True)
class IncomingCitation:
    """A citation a memory's body makes."""

    memory_id: str
    owner: str
    entry: Mapping[str, Any]
    reading: CitationReading | None = None

    @property
    def key(self) -> Resume:
        return self.memory_id, str(self.entry['edge_id'])


def _entries(store, candidates, consent):
    """Read only the selected holders' bodies, once per holder in this page."""
    records, entries = {}, {}
    for candidate in candidates:
        holder_id = candidate.holder_id
        if holder_id not in records:
            records[holder_id] = store.get(holder_id)
        holder = records[holder_id]
        if holder is None or not holder.is_current or not record_is_consented(holder, consent):
            yield candidate, None
            continue
        if holder_id not in entries:
            entries[holder_id] = {str(entry['edge_id']): (owner, entry) for owner, entry in record_citations(holder)}
        yield candidate, entries[holder_id].get(candidate.edge_id)


def incoming_citations(
    store,
    conn,
    target: str,
    *,
    visible_scopes: Collection[str],
    consent: Mapping[str, Any],
    after: Resume | None = None,
    limit: int,
    examine: int | None = None,
    documents: IndexLinkView | None = None,
    citations: IndexCitationView | None = None,
) -> tuple[tuple[IncomingCitation, ...], Resume | None, int]:
    """A page, its next position, and the number of citations examined.

    Both databases must be in the same paired read snapshot. Each target lane
    fetches at most ``examine + 1`` selectors; at most ``examine`` canonical
    entries are read forward. The extra selector only detects another page.
    """
    examine = limit if examine is None else examine
    if limit < 1 or examine < 1:
        raise ValueError('an incoming page holds and examines at least one citation')
    document = parse_lookup(target).kind is EvidenceKind.DOCUMENT
    view = citations or IndexCitationView(conn, visible_scopes, documents=documents)
    other_ids = ()
    moved = None
    if document:
        row = conn.execute(
            'SELECT d.workspace_id, COALESCE(o.subtree_fingerprint, d.input_sha256_bytes), d.source_path '
            'FROM documents d LEFT JOIN document_outline o ON o.document_id = d.id AND o.ordinal = 0 '
            'WHERE d.id = ? AND d.workspace_id IN (SELECT value FROM json_each(?))',
            (target, json.dumps(sorted(visible_scopes))),
        ).fetchone()
        if row is not None:
            policy = view.visibility(str(row[0]))
            eligible, parameters = policy.sql()
            if conn.execute(f'SELECT 1 FROM documents WHERE id = ? AND {eligible}', (target, *parameters)).fetchone() is None:
                return (), None, 0
            from daecore.documents.identity import document_id

            scope = str(row[0])
            scopes = view.projects.originals(scope) if view.projects is not None else (scope,)
            other_ids = tuple(document_id(alias, row[2]) for alias in scopes[1:])
            moved = scopes, bytes(row[1])
        else:
            return (), None, 0
    candidates = store.database.incoming_citation_candidates(
        target, document=document, moved=moved, after=after, limit=examine + 1, consent=dict(consent), other_ids=other_ids,
    )
    found = []
    count = 0
    for candidate, cited in _entries(store, candidates[:examine], dict(consent)):
        count += 1
        if cited is None:
            continue
        owner, entry = cited
        if document and quoted_source(entry) is None:
            reading = view.read(entry['target_binding'], quote=entry['target_quote'], edge_id=entry['edge_id'],
                                target_id=entry['target_id'])
            lands = reading is not None and reading.document_id == target
        else:
            reading, lands = None, entry['target_id'] in (target, *other_ids)
        if lands:
            found.append(IncomingCitation(candidate.holder_id, owner, entry, reading))
            if len(found) == limit:
                break
    resume = candidates[count - 1].key if len(candidates) > count else None
    return tuple(found), resume, count


__all__ = [
    'IncomingCitation',
    'assertion_count_sql',
    'cited_targets',
    'incoming_citations',
    'read_assertions',
]
