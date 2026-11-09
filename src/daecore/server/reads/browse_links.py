"""Confirm link filters and count citations under paired admitted snapshots.

SQL narrows candidates; canonical assertion ownership, citation conditions,
written-link resolution and correction history each retain one owner. Cached
document conditions are pending until judged. Hidden or absent targets are
unresolved; a moved citation has its own exclusive condition.
"""

from __future__ import annotations

import json
import time
from collections.abc import Collection, Mapping, Sequence
from contextlib import closing
from itertools import batched
from typing import Any

from daecore.memory.filtering import CITATION_STATUSES
from daecore.storage.index.memory_links import current_link_owner_sql, incoming_memory_mentions_sql

_CHUNK = 500
_DEADLINE_EVERY = 256


def link_candidates_sql(links: Mapping[str, Any], *, consent: dict) -> tuple[str, list[Any]]:
    """A superset of possible matches; the shared readers decide membership.

    Absence cannot negate an approximate selector. Retired written text and
    retained correction events must remain candidates even without an index
    projection or surviving replacement route.
    """
    if links.get('absent'):
        return '1', []
    from daecore.memory.policy import canonical_selection_sql

    out, into = links['direction'] in ('out', 'both'), links['direction'] in ('in', 'both')
    kind = links['type']
    clauses, parameters = [], []
    if kind in ('cites', 'any'):
        if out:
            clauses.append('EXISTS (SELECT 1 FROM canonical_memory.canonical_citations c WHERE c.holder_id=rec.id)')
        if into:
            eligible, values = canonical_selection_sql(consent, current=True, alias='w', database='canonical_memory')
            clauses.append('EXISTS (SELECT 1 FROM canonical_memory.canonical_citations c '
                           'JOIN canonical_memory.record_queries w ON w.id=c.holder_id '
                           f'WHERE c.target_id=rec.id AND {eligible})')
            parameters.extend(values)
    if kind in ('links_to', 'any'):
        if out:
            clauses.append('(r.invalid_at IS NOT NULL OR r.superseded_by IS NOT NULL OR EXISTS ('
                           'SELECT 1 FROM memory_links l WHERE l.memory_id=rec.id))')
        if into:
            from daecore.memory.policy import indexed_memory_selection

            clause, values = incoming_memory_mentions_sql(indexed_memory_selection(consent, current=True),
                                                          targets=indexed_memory_selection(consent, current=False))
            clauses.append(clause)
            parameters.extend(values)
    if kind in ('replaced_by', 'any'):
        clauses.append('(r.invalid_at IS NOT NULL OR EXISTS ('
                       'SELECT 1 FROM canonical_memory.record_queries p WHERE p.superseded_by=rec.id) OR EXISTS ('
                       'SELECT 1 FROM canonical_memory.events e '
                       "WHERE e.event_type='superseded' AND json_extract(e.payload, '$.metadata.winner_id')=rec.id))")
    return '(' + ' OR '.join(clauses) + ')', parameters


class LinkFilterRead:
    """Confirm one filter under the page's paired snapshots and visibility.

    SQL only selects possible matches. Citation conditions, written target
    resolution and correction relationships stay with their existing owners.
    This object keeps their caches for the whole page or count.
    """

    PREFIX_LINKS = 16

    def __init__(self, conn, reader, *, filters, consent, workspaces, scopes, roots):
        from daecore.memory.citation_upkeep import citation_record_reader
        from daecore.memory.policy import indexed_memory_selection
        from daecore.storage.index.citation_reading import IndexCitationView
        from daecore.storage.index.link_view import IndexLinkView

        self.conn, self.database = conn, reader
        self.filters, self.consent = filters, consent
        self.scopes = scopes
        self._record_for = citation_record_reader(reader._connection(), consent) if reader is not None else lambda _id: None
        self._current_record = None
        self._written_prefixes = {}
        self.documents = IndexLinkView(
            conn, workspaces, roots=roots, imports=tuple(scope for scope in scopes if scope not in workspaces),
            memory_selection=indexed_memory_selection(consent, current=True) if reader is not None else None,
            memory_targets=indexed_memory_selection(consent, current=False) if reader is not None else None,
        )
        self.citations = IndexCitationView(conn, scopes, roots=roots, documents=self.documents)

    def prefetch(self, references):
        """Batch ordinary written-link reads; long owners continue by position."""
        from daecore.storage.index.memory_links import read_memory_link_prefixes

        if self.filters['type'] in ('links_to', 'any') and self.filters['direction'] in ('out', 'both'):
            self._written_prefixes = read_memory_link_prefixes(self.conn, references, limit=self.PREFIX_LINKS)

    def get(self, reference):
        if self._current_record is not None and self._current_record.id == reference:
            return self._current_record
        return self._record_for(reference)

    def _citations_out(self, record):
        from daecore.memory.citation_lookup import read_assertions
        from daecore.memory.policy import canonical_selection_sql

        with closing(read_assertions(self.database._connection(), [record.id],
                                      selection=canonical_selection_sql(self.consent))) as assertions:
            yield from ((owner, entry) for _reference, owner, entry in assertions)

    def _cites(self, record, *, out, into):
        from daecore.memory.citation_lookup import incoming_citations
        from daecore.memory.citation_upkeep import citation_state

        wanted = self.filters.get('status')
        wanted = {'stale': 'gone', 'modified': 'changed'}.get(wanted, wanted)
        if self.filters.get('moved'):
            wanted = 'moved'
        if out:
            for _owner, entry in self._citations_out(record):
                if wanted is None or citation_state(entry, self.citations, self.get, lambda _record: True) == wanted:
                    return True
        if into:
            after = None
            while True:
                rows, after, _examined = incoming_citations(
                    self, self.conn, record.id, visible_scopes=self.scopes, consent=self.consent,
                    history=False, after=after, limit=1, examine=64, documents=self.documents,
                )
                if rows:
                    return True
                if after is None:
                    break
        return False

    def _written(self, record, *, out, into):
        from daecore.documents.resolution import LinkSource, resolve_link
        from daecore.memory.index_projection import (
            current_memory_link_page,
            link_revisions,
            memory_link_owners,
        )

        if out:
            if record.is_current:
                after = None
                prefix = self._written_prefixes.pop(record.id, None)
                while True:
                    if prefix is not None:
                        rows, after = prefix, prefix[-1][0] if len(prefix) == self.PREFIX_LINKS else None
                        prefix = None
                    else:
                        rows, after = current_memory_link_page(self.conn, record, after=after, limit=64)
                    if any(link is not None and resolve_link(link, LinkSource(), self.documents).resolved
                           for _position, _owner, link in rows):
                        return True
                    if after is None:
                        break
            elif any(resolve_link(link, LinkSource(), self.documents).resolved
                     for _owner, _revision, links in memory_link_owners(record) for link in links):
                return True
        if into:
            after = None
            while True:
                rows, after, _examined = self.documents.incoming(record.id, after=after, examine=64)
                if any(row.owner is None or (source := self.get(row.source_id)) is not None
                       and source.is_current and link_revisions(source).get(row.owner) == row.revision
                       for row in rows):
                    return True
                if after is None:
                    break
        return False

    def _replaces(self, record, *, out, into):
        after = 0
        while True:
            page = self.database.correction_relationships(record.id, after=after, limit=64)
            for row in page.rows:
                winner = row['replacement'] or row['current_replacement']
                if winner is not None and ((out and row['predecessor'] == record.id)
                                           or (into and winner == record.id)):
                    return True
            if not page.rows or len(page.rows) < 64:
                return False
            after = page.rows[-1]['position']

    def matches(self, record):
        self._current_record = record
        out = self.filters['direction'] in ('out', 'both')
        into = self.filters['direction'] in ('in', 'both')
        kind = self.filters['type']
        matched = ((kind in ('cites', 'any') and self._cites(record, out=out, into=into))
                   or (kind in ('links_to', 'any') and self._written(record, out=out, into=into))
                   or (kind in ('replaced_by', 'any') and self._replaces(record, out=out, into=into)))
        return not matched if self.filters.get('absent') else bool(matched)


def cited_memories(conn, memory_ids: Collection[str], *, consent: dict) -> set[str]:
    """Targets cited by a current visible body or standing correction reason."""
    from daecore.memory.citation_lookup import cited_targets
    from daecore.memory.policy import canonical_selection_sql

    return cited_targets(conn, memory_ids, database='canonical_memory', selection=canonical_selection_sql(
        consent, current=True, database='canonical_memory',
    ))


def mentioned_memories(conn, memory_ids: Collection[str], *, consent: dict) -> set[str]:
    """Returned memories reached by current visible id mentions, in one read."""
    if not memory_ids:
        return set()
    from daecore.memory.policy import indexed_memory_selection

    predicate, params = incoming_memory_mentions_sql(indexed_memory_selection(consent, current=True),
                                                     targets=indexed_memory_selection(consent, current=False))
    return {str(row[0]) for row in conn.execute(
        f'SELECT rec.id FROM (SELECT value AS id FROM json_each(?)) rec WHERE {predicate}',
        (json.dumps(sorted(memory_ids)), *params),
    )}


# -- fetch_stats ---------------------------------------------------------------


class LinkCountDeadline(Exception):
    """The link counts passed the aggregate's deadline."""


def _chunks(values: Sequence[Any]):
    for start in range(0, len(values), _CHUNK):
        yield values[start:start + _CHUNK]


def citation_counts(
    store_conn, index_conn, memory_ids: Sequence[str], *, scopes: Collection[str], consent: dict, deadline: float,
    roots: Mapping[str, str], clock=time.monotonic,
) -> dict[str, Any]:
    """The citations ``memory_ids`` make, by status as this reader sees it,
    with how many probably moved. ``pending`` counts document citations the
    index has not judged yet. Raises :class:`LinkCountDeadline` past
    ``deadline``."""
    from daecore.memory.citation_lookup import read_assertions
    from daecore.memory.citation_upkeep import citation_record_reader, citation_state
    from daecore.memory.policy import canonical_selection_sql
    from daecore.storage.index.citation_reading import IndexCitationView

    statuses = dict.fromkeys((*CITATION_STATUSES, 'pending', 'moved'), 0)
    # The statistics reply still uses the persisted status vocabulary.
    vocabulary = {'gone': 'stale', 'changed': 'modified'}
    for chunk in _chunks(list(memory_ids)):
        if clock() >= deadline:
            raise LinkCountDeadline
        with closing(read_assertions(store_conn, chunk, selection=canonical_selection_sql(consent))) as assertions:
            for rows in batched(assertions, _CHUNK):
                batch = [entry for _reference, _owner, entry in rows]
                view = IndexCitationView(index_conn, scopes, roots=roots)
                view.prefetch(batch)
                record_for = citation_record_reader(store_conn, consent, references=[
                    str(entry['target_id']) for entry in batch if str(entry['target_id']).startswith(('mem_', 'imp_'))
                ])
                for entry in batch:
                    if clock() >= deadline:
                        raise LinkCountDeadline
                    state = citation_state(entry, view, record_for, lambda _target: True)
                    statuses[vocabulary.get(state, state)] += 1
    return statuses


def written_link_counts(
    index_conn, *, memory_ids: Sequence[str], files: Sequence[tuple[str, str]], selected: Sequence[str],
    imports: Sequence[str], roots: Mapping[str, str], deadline: float, clock=time.monotonic,
    consent: Mapping | None = None,
) -> dict[str, int]:
    """The written links of visible ``memory_ids`` and of ``files`` (workspace,
    path) by what each resolves to for this reader: ``resolved``, or the
    reason it does not. Forms that are not links, such as unqualified prose paths, are not
    counted. Raises :class:`LinkCountDeadline` past ``deadline``."""
    from daecore.documents.identity import document_id
    from daecore.documents.resolution import LinkSource, resolve_link
    from daecore.memory.policy import indexed_memory_selection
    from daecore.storage.index.document_reads import document_links_of
    from daecore.storage.index.link_view import IndexLinkView

    view = IndexLinkView(index_conn, selected, roots=roots, imports=imports,
                         memory_selection=indexed_memory_selection(dict(consent or {}), current=True),
                         memory_targets=indexed_memory_selection(dict(consent or {}), current=False))
    counts: dict[str, int] = {'resolved': 0, 'not available here': 0, 'ambiguous': 0, 'web address': 0}
    sources = {document_id(workspace, path): LinkSource(workspace, path) for workspace, path in files}

    def written():
        for chunk in _chunks(list(memory_ids)):
            from daecore.storage.index.document_reads import link_from_row

            with closing(index_conn.execute(
                'SELECT l.ordinal, 0, l.start_byte, l.end_byte, l.form, l.kind, l.written, '
                'l.target_kind, l.target, l.fragment, l.section FROM memory_links l '
                'JOIN memory_link_owners o ON o.memory_id = l.memory_id AND o.owner = l.owner '
                'JOIN canonical_memory.records rec ON rec.id = l.memory_id '
                f'WHERE l.memory_id IN (SELECT value FROM json_each(?)) AND {current_link_owner_sql()} '
                'ORDER BY l.memory_id, l.owner, l.ordinal', (json.dumps(chunk),),
            )) as rows:
                for row in rows:
                    yield LinkSource(), link_from_row(row)
        for chunk in _chunks(sorted(sources)):
            with closing(document_links_of(index_conn, chunk)) as links:
                for doc_id, link in links:
                    yield sources[doc_id], link

    if clock() >= deadline:
        raise LinkCountDeadline
    with closing(written()) as links:
        for seen, (source, link) in enumerate(links, 1):
            if seen % _DEADLINE_EVERY == 0 and clock() >= deadline:
                raise LinkCountDeadline
            resolution = resolve_link(link, source, view)
            if resolution.counted:
                counts['resolved' if resolution.resolved else str(resolution.reason)] += 1
    if clock() >= deadline:
        raise LinkCountDeadline
    return counts


__all__ = [
    'CITATION_STATUSES',
    'LinkCountDeadline',
    'citation_counts',
    'cited_memories',
    'mentioned_memories',
    'LinkFilterRead',
    'link_candidates_sql',
    'written_link_counts',
]
