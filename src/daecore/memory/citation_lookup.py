"""Bounded citation reads over canonical body and correction evidence.

The canonical lookup selects individual entries by target or original file
fingerprint. Forward readings still decide where they land. A page examines
at most its citation budget, independent of citations per memory or the size
of correction history; hidden and reverted owners are filtered before paging.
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
from daecore.memory.records.citations import record_citations
from daecore.storage.index.citation_reading import CitationReading, IndexCitationView
from daecore.storage.index.link_view import IndexLinkView

Resume = tuple[str, str]
"""Resume after one citation, ordered by its holder and edge identity."""


@dataclass(frozen=True, slots=True)
class IncomingCitation:
    """A citation made by a body or a standing correction reason."""

    memory_id: str
    owner: str
    entry: Mapping[str, Any]
    reading: CitationReading | None = None

    @property
    def key(self) -> Resume:
        return self.memory_id, str(self.entry['edge_id'])


def _entries(store, candidates, consent, history):
    """Read only selected canonical owners, once per owner in this page."""
    records, entries = {}, {}

    def record(record_id):
        if record_id not in records:
            records[record_id] = store.get(record_id)
        return records[record_id]

    for candidate in candidates:
        holder = record(candidate.holder_id)
        if holder is None or not record_is_consented(holder, consent) or not (
            holder.is_current or (history and holder.pending_winner_for is None)
        ):
            yield candidate, None
            continue
        owner_key = candidate.owner_kind, candidate.owner_id
        if owner_key not in entries:
            if candidate.owner_kind == 'record':
                entries[owner_key] = {str(entry['edge_id']): (owner, entry)
                                      for owner, entry in record_citations(holder)}
            else:
                event = store.database.get_event(candidate.owner_id)
                subject = record(candidate.subject_id)
                stands = event is not None and subject is not None and (
                    event.record_id == candidate.subject_id
                    and subject.closed_by == event.metadata.get('correction_id')
                    and (event.metadata.get('winner_id') or event.record_id) == holder.id
                )
                entries[owner_key] = {str(entry['edge_id']): ('correction', entry)
                                      for entry in event.metadata.get('reason_citations') or ()} if stands else {}
        cited = entries[owner_key].get(candidate.edge_id)
        yield candidate, cited if cited is not None and cited[0] == candidate.owner else None


def reason_citation_page(store, holder_id: str, *, consent: dict, history: bool,
                         after: str | None, examine: int):
    """One page of current correction evidence, without loading whole histories."""
    if examine < 1:
        raise ValueError('a reason page must examine at least one citation')
    candidates = store.database.reason_citation_candidates(
        holder_id, after=after, limit=examine + 1, consent=consent, history=history,
    )
    found = tuple(IncomingCitation(candidate.holder_id, *entry)
                  for candidate, entry in _entries(store, candidates[:examine], consent, history) if entry is not None)
    count = min(examine, len(candidates))
    return found, candidates[count - 1].edge_id if len(candidates) > count else None, count


def incoming_citations(
    store,
    conn,
    target: str,
    *,
    visible_scopes: Collection[str],
    consent: Mapping[str, Any],
    history: bool = False,
    after: Resume | None = None,
    limit: int,
    examine: int | None = None,
    documents: IndexLinkView | None = None,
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
    view = IndexCitationView(conn, visible_scopes, documents=documents)
    moved = None
    if document:
        row = conn.execute(
            'SELECT d.workspace_id, COALESCE(o.subtree_fingerprint, d.input_sha256_bytes) '
            'FROM documents d LEFT JOIN document_outline o ON o.document_id = d.id AND o.ordinal = 0 '
            'WHERE d.id = ? AND d.workspace_id IN (SELECT value FROM json_each(?))',
            (target, json.dumps(sorted(visible_scopes))),
        ).fetchone()
        if row is not None:
            policy = view.visibility(str(row[0]))
            eligible, parameters = policy.sql()
            if conn.execute(f'SELECT 1 FROM documents WHERE id = ? AND {eligible}', (target, *parameters)).fetchone() is None:
                return (), None, 0
            moved = str(row[0]), bytes(row[1])
        else:
            return (), None, 0
    candidates = store.database.incoming_citation_candidates(
        target, document=document, moved=moved, after=after, limit=examine + 1, consent=dict(consent), history=history,
    )
    found = []
    count = 0
    for candidate, cited in _entries(store, candidates[:examine], dict(consent), history):
        count += 1
        if cited is None:
            continue
        owner, entry = cited
        if document:
            reading = view.read(entry['target_binding'], quote=entry['target_quote'], edge_id=entry['edge_id'])
            lands = reading.document_id == target
        else:
            reading, lands = None, entry['target_id'] == target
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
    'reason_citation_page',
]
