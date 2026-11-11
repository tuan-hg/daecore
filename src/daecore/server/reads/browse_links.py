"""The links of the records an exact read selects, as rows, under paired admitted snapshots.

Every reader of links in ``browse`` and ``fetch_stats`` takes the same rows:
the links filter asks whether any row matches, and the counts fold the rows.
SQL narrows candidates; canonical assertion ownership, citation conditions,
written-link resolution and correction history each retain one owner. A
memory's written links come from the index where it holds the memory's text
at its current revision, and from the saved text otherwise: a retired memory,
or text saved since the index last caught up. A current memory's document
citations read the index's last judgment, pending until it has one; a retired
memory's, which the index keeps no judgment for, are judged as they are read.
Hidden or absent targets are unresolved; a moved citation has its own
exclusive condition.
"""

from __future__ import annotations

import json
import time
from collections.abc import Collection, Iterator, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from itertools import batched
from typing import Any

from daecore.link_contract import CITATION_STATUSES, LINK_RESOLUTIONS
from daecore.storage.index.memory_links import current_link_owner_sql, incoming_memory_mentions_sql

_CHUNK = 500
_DEADLINE_EVERY = 256


@dataclass(frozen=True, slots=True)
class LinkRow:
    """One link of a record as an exact read sees it.

    ``side`` is ``out`` when the record writes the link and ``in`` when
    another record writes it to the record. ``target`` is the held item the
    link lands on, or None where it reaches nothing held or was not resolved.
    A citation carries its ``status``; a written link carries ``resolution``,
    what it resolves to for this reader, and its text as ``written``.
    """

    kind: str
    side: str
    writer: str
    target: str | None
    owner: str | None = None
    status: str | None = None
    resolution: str | None = None
    written: str | None = None


def written_resolution(resolution) -> str | None:
    """What a resolved written link reaches for this reader, in the words of
    ``LINK_RESOLUTIONS``, or None for a form that is not a link. A target that
    is absent and one hidden from this reader read alike."""
    if not resolution.counted:
        return None
    if resolution.resolved:
        return 'held'
    return 'outside' if resolution.outside else 'ambiguous' if resolution.reason == 'ambiguous' else 'unresolved'


def citation_condition(entry, view, record_for, *, holder_current: bool) -> str:
    """A citation's condition for this reader: the index's last judgment when
    a current memory makes it, and a judgment made now when a retired one
    does, since the index keeps none for retired memories."""
    from daecore.memory.citation_upkeep import read_citation

    return read_citation(entry, view, record_for, lambda _record: True, fresh=not holder_current).status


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
    kind = links['kind']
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
    if kind in ('points_to', 'mentions', 'any'):
        if out:
            clauses.append('(r.invalid_at IS NOT NULL OR r.superseded_by IS NOT NULL OR EXISTS ('
                           'SELECT 1 FROM memory_links l WHERE l.memory_id=rec.id))')
        if into:
            from daecore.memory.policy import indexed_memory_selection

            clause, values = incoming_memory_mentions_sql(indexed_memory_selection(consent, current=True),
                                                          targets=indexed_memory_selection(consent, current=False))
            clauses.append(clause)
            parameters.extend(values)
    if kind in ('replaces', 'any'):
        clauses.append('(r.invalid_at IS NOT NULL OR EXISTS ('
                       'SELECT 1 FROM canonical_memory.record_queries p WHERE p.superseded_by=rec.id) OR EXISTS ('
                       'SELECT 1 FROM canonical_memory.events e '
                       "WHERE e.event_type='superseded' AND json_extract(e.payload, '$.metadata.winner_id')=rec.id))")
    return '(' + ' OR '.join(clauses) + ')', parameters


class LinkFilterRead:
    """The links of one memory at a time under the page's paired snapshots and visibility.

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

        if self.filters['kind'] in ('points_to', 'mentions', 'any') and self.filters['direction'] in ('out', 'both'):
            self._written_prefixes = read_memory_link_prefixes(self.conn, references, limit=self.PREFIX_LINKS)

    def get(self, reference):
        if self._current_record is not None and self._current_record.id == reference:
            return self._current_record
        return self._record_for(reference)

    # -- the rows of one memory, each read lazily so a match stops early -----

    def citations_out(self, record, *, judge: bool = True) -> Iterator[LinkRow]:
        """The citations the memory makes in its body and standing reasons; with ``judge``, each with
        its condition."""
        from daecore.memory.citation_lookup import read_assertions
        from daecore.memory.policy import canonical_selection_sql

        with closing(read_assertions(self.database._connection(), [record.id],
                                      selection=canonical_selection_sql(self.consent))) as assertions:
            for _reference, owner, entry in assertions:
                status = (citation_condition(entry, self.citations, self.get, holder_current=record.is_current)
                          if judge else None)
                yield LinkRow('cites', 'out', record.id, None, owner=owner, status=status)

    def citations_in(self, record) -> Iterator[LinkRow]:
        """The citations current visible memories make of this one."""
        from daecore.memory.citation_lookup import incoming_citations

        after = None
        while True:
            rows, after, _examined = incoming_citations(
                self, self.conn, record.id, visible_scopes=self.scopes, consent=self.consent,
                history=False, after=after, limit=1, examine=64, documents=self.documents,
            )
            for citation in rows:
                yield LinkRow('cites', 'in', citation.memory_id, record.id, owner=citation.owner)
            if after is None:
                return

    def written_out(self, record, *, kinds: Collection[str] = ('points_to', 'mentions'),
                    classify: bool = False) -> Iterator[LinkRow]:
        """The links of ``kinds`` the memory's own text writes, with what each resolves to.

        Without ``classify`` a link that reaches nothing held is not sorted
        into outside or unresolved, which a caller asking only for held links
        does not need.
        """
        from daecore.documents.resolution import LinkSource
        from daecore.memory.index_projection import memory_link_page

        after = None
        prefix = self._written_prefixes.pop(record.id, None) if record.is_current else None
        while True:
            if prefix is not None:
                rows, after = prefix, prefix[-1][0] if len(prefix) == self.PREFIX_LINKS else None
                prefix = None
            else:
                rows, after = memory_link_page(self.conn, record, after=after, limit=64)
            for _position, owner, link in rows:
                if link is None or link.relationship not in kinds:
                    continue
                resolution = self.documents.resolve(link, LinkSource(), classify_unheld=classify)
                reached = written_resolution(resolution) if classify else 'held' if resolution.resolved else None
                yield LinkRow(link.relationship, 'out', record.id, resolution.target,
                              owner=owner, resolution=reached, written=link.written)
            if after is None:
                return

    def written_in(self, record, *, kinds: Collection[str] = ('points_to', 'mentions')) -> Iterator[LinkRow]:
        """The written links of ``kinds`` landing on the memory from documents and from current
        memories' present text."""
        from daecore.memory.index_projection import link_revisions

        after = None
        while True:
            rows, after, _examined = self.documents.incoming(record.id, after=after, examine=64)
            for row in rows:
                if row.link.relationship not in kinds:
                    continue
                if (row.owner is None or (source := self.get(row.source_id)) is not None
                        and source.is_current and link_revisions(source).get(row.owner) == row.revision):
                    yield LinkRow(row.link.relationship, 'in', row.source_id, record.id, owner=row.owner,
                                  resolution='held', written=row.link.written)
            if after is None:
                return

    def replacements(self, record, *, out: bool, into: bool) -> Iterator[LinkRow]:
        """The corrections around the memory: one it replaced (out) and one that replaced it (in)."""
        from daecore.memory.read_facts import replacement_link

        after = 0
        while True:
            page = self.database.correction_relationships(record.id, after=after, limit=64)
            for row in page.rows:
                link = replacement_link(row)
                if link is None:
                    continue
                predecessor, winner, _detail = link
                if out and winner == record.id:
                    yield LinkRow('replaces', 'out', record.id, predecessor, owner='correction')
                if into and predecessor == record.id:
                    yield LinkRow('replaces', 'in', winner, record.id, owner='correction')
            if not page.rows or len(page.rows) < 64:
                return
            after = page.rows[-1]['position']

    # -- the questions the filter and recall's hint ask ----------------------

    def written_kind(self, record, *, out, into):
        """The kind of the first held written link the memory writes (out) or receives (into), or False."""
        kinds = ('points_to', 'mentions') if self.filters['kind'] == 'any' else (self.filters['kind'],)
        sources = (*((self.written_out(record, kinds=kinds),) if out else ()),
                   *((self.written_in(record, kinds=kinds),) if into else ()))
        for source in sources:
            for row in source:
                if row.resolution == 'held':
                    return row.kind
        return False

    def matches(self, record):
        self._current_record = record
        out = self.filters['direction'] in ('out', 'both')
        into = self.filters['direction'] in ('in', 'both')
        kind = self.filters['kind']
        wanted = self.filters.get('status')
        cited = (
            kind in ('cites', 'any')
            and ((out and any(wanted is None or row.status == wanted
                              for row in self.citations_out(record, judge=wanted is not None)))
                 or (into and any(True for _row in self.citations_in(record))))
        )
        matched = (cited
                   or (kind in ('points_to', 'mentions', 'any') and self.written_kind(record, out=out, into=into))
                   or (kind in ('replaces', 'any') and any(True for _row in self.replacements(record, out=out, into=into))))
        return not matched if self.filters.get('absent') else bool(matched)


def cited_memories(conn, memory_ids: Collection[str], *, consent: dict) -> set[str]:
    """Targets cited by a current visible body or standing correction reason."""
    from daecore.memory.citation_lookup import cited_targets
    from daecore.memory.policy import canonical_selection_sql

    return cited_targets(conn, memory_ids, database='canonical_memory', selection=canonical_selection_sql(
        consent, current=True, database='canonical_memory',
    ))


def incoming_written_kinds(conn, memory_ids: Collection[str], *, consent: dict) -> dict[str, set[str]]:
    """Current visible writers by written form, using the indexed ID predicate."""
    if not memory_ids:
        return {}
    from daecore.memory.policy import indexed_memory_selection

    found = {}
    for form, kind in (('explicit', 'points_to'), ('mention', 'mentions')):
        predicate, params = incoming_memory_mentions_sql(indexed_memory_selection(consent, current=True),
                                                         targets=indexed_memory_selection(consent, current=False), form=form)
        for row in conn.execute(
            f'SELECT rec.id FROM (SELECT value AS id FROM json_each(?)) rec WHERE {predicate}',
            (json.dumps(sorted(memory_ids)), *params),
        ):
            found.setdefault(str(row[0]), set()).add(kind)
    return found


# -- fetch_stats ---------------------------------------------------------------


class LinkCountDeadline(Exception):
    """The link counts passed the aggregate's deadline."""


def _chunks(values: Sequence[Any]):
    for start in range(0, len(values), _CHUNK):
        yield values[start:start + _CHUNK]


def citation_rows(
    store_conn, index_conn, memory_ids: Sequence[str], *, scopes: Collection[str], consent: dict, deadline: float,
    roots: Mapping[str, str], retired: Collection[str] = frozenset(), clock=time.monotonic,
) -> Iterator[LinkRow]:
    """The citations ``memory_ids`` make, each with its condition as this
    reader sees it, read in batches; ``retired`` names those of them that are
    retired. Raises :class:`LinkCountDeadline` past ``deadline``."""
    from daecore.memory.citation_lookup import read_assertions
    from daecore.memory.citation_upkeep import citation_record_reader
    from daecore.memory.policy import canonical_selection_sql
    from daecore.storage.index.citation_reading import IndexCitationView

    for chunk in _chunks(list(memory_ids)):
        if clock() >= deadline:
            raise LinkCountDeadline
        with closing(read_assertions(store_conn, chunk, selection=canonical_selection_sql(consent))) as assertions:
            for rows in batched(assertions, _CHUNK):
                batch = list(rows)
                view = IndexCitationView(index_conn, scopes, roots=roots)
                view.prefetch([entry for _reference, _owner, entry in batch])
                record_for = citation_record_reader(store_conn, consent, references=[
                    str(entry['target_id']) for _reference, _owner, entry in batch
                    if str(entry['target_id']).startswith(('mem_', 'imp_'))
                ])
                for reference, owner, entry in batch:
                    if clock() >= deadline:
                        raise LinkCountDeadline
                    yield LinkRow('cites', 'out', str(reference), None, owner=owner, status=citation_condition(
                        entry, view, record_for, holder_current=reference not in retired))


def citation_counts(
    store_conn, index_conn, memory_ids: Sequence[str], *, scopes: Collection[str], consent: dict, deadline: float,
    roots: Mapping[str, str], retired: Collection[str] = frozenset(), clock=time.monotonic,
) -> dict[str, Any]:
    """The citations ``memory_ids`` make, by status as this reader sees it.
    ``pending`` counts a current memory's document citations the index has
    not judged yet. Raises :class:`LinkCountDeadline` past ``deadline``."""
    statuses = dict.fromkeys(CITATION_STATUSES, 0)
    for row in citation_rows(store_conn, index_conn, memory_ids, scopes=scopes, consent=consent,
                             deadline=deadline, roots=roots, retired=retired, clock=clock):
        statuses[row.status] += 1
    return statuses


def written_rows(
    index_conn, *, memory_ids: Sequence[str], files: Sequence[tuple[str, str]], selected: Sequence[str],
    imports: Sequence[str], roots: Mapping[str, str], deadline: float, clock=time.monotonic,
    consent: Mapping | None = None, degradations: list[str] | None = None,
) -> Iterator[LinkRow]:
    """The written links of visible ``memory_ids``, current or retired, and of
    ``files`` (workspace, path), each with what it resolves to for this
    reader. A memory's links come from the index where it holds the memory's
    text at its present revision and from the saved text otherwise. Forms
    that are not links, such as unqualified prose paths, are left out. Raises
    :class:`LinkCountDeadline` past ``deadline``."""
    from daecore.documents.identity import document_id
    from daecore.documents.resolution import LinkSource
    from daecore.memory.index_projection import saved_links
    from daecore.memory.policy import indexed_memory_selection
    from daecore.memory.records.schema import MemoryRecord
    from daecore.storage.index.document_reads import document_links_of
    from daecore.storage.index.link_view import IndexLinkView
    from daecore.storage.index.memory_links import read_unindexed_link_owners

    view = IndexLinkView(index_conn, selected, roots=roots, imports=imports,
                         memory_selection=indexed_memory_selection(dict(consent or {}), current=True),
                         memory_targets=indexed_memory_selection(dict(consent or {}), current=False))
    sources = {document_id(workspace, path): LinkSource(workspace, path) for workspace, path in files}

    def written():
        from daecore.storage.index.document_reads import link_from_row

        for chunk in _chunks(list(memory_ids)):
            with closing(index_conn.execute(
                'SELECT l.ordinal, 0, l.start_byte, l.end_byte, l.form, l.kind, l.written, '
                'l.target_kind, l.target, l.fragment, l.section, l.memory_id, l.owner FROM memory_links l '
                'JOIN memory_link_owners o ON o.memory_id = l.memory_id AND o.owner = l.owner '
                'JOIN canonical_memory.records rec ON rec.id = l.memory_id '
                f'WHERE l.memory_id IN (SELECT value FROM json_each(?)) AND {current_link_owner_sql()} '
                'ORDER BY l.memory_id, l.owner, l.ordinal', (json.dumps(chunk),),
            )) as rows:
                for row in rows:
                    yield str(row[11]), str(row[12]), LinkSource(), link_from_row(row[:11])
            with closing(read_unindexed_link_owners(index_conn, chunk)) as unindexed:
                for memory_id, payload, owners in unindexed:
                    for owner, link in saved_links(MemoryRecord.from_dict(json.loads(payload)), owners):
                        yield memory_id, owner, LinkSource(), link
        for chunk in _chunks(sorted(sources)):
            with closing(document_links_of(index_conn, chunk)) as links:
                for doc_id, link in links:
                    yield doc_id, 'document', sources[doc_id], link

    if clock() >= deadline:
        raise LinkCountDeadline
    with closing(written()) as links:
        for seen, (writer, owner, source, link) in enumerate(links, 1):
            if seen % _DEADLINE_EVERY == 0 and clock() >= deadline:
                raise LinkCountDeadline
            resolution = view.resolve(link, source)
            reached = written_resolution(resolution)
            if reached is not None:
                yield LinkRow(link.relationship, 'out', writer, resolution.target,
                              owner=owner, resolution=reached, written=link.written)
    if clock() >= deadline:
        raise LinkCountDeadline
    if view.names_pending and degradations is not None:
        degradations.append('names_unchecked')


def written_link_counts(
    index_conn, *, memory_ids: Sequence[str], files: Sequence[tuple[str, str]], selected: Sequence[str],
    imports: Sequence[str], roots: Mapping[str, str], deadline: float, clock=time.monotonic,
    consent: Mapping | None = None, degradations: list[str] | None = None,
) -> dict[str, int]:
    """The written links of visible ``memory_ids`` and of ``files`` (workspace,
    path) by what each resolves to for this reader, in the words of
    ``LINK_RESOLUTIONS``. Forms that are not links, such as unqualified prose
    paths, are not counted. Raises :class:`LinkCountDeadline` past
    ``deadline``."""
    counts = dict.fromkeys(LINK_RESOLUTIONS, 0)
    for row in written_rows(index_conn, memory_ids=memory_ids, files=files, selected=selected, imports=imports,
                            roots=roots, deadline=deadline, clock=clock, consent=consent, degradations=degradations):
        counts[row.resolution] += 1
    return counts


__all__ = [
    'CITATION_STATUSES',
    'LinkCountDeadline',
    'LinkFilterRead',
    'LinkRow',
    'citation_counts',
    'citation_rows',
    'cited_memories',
    'incoming_written_kinds',
    'link_candidates_sql',
    'written_link_counts',
    'written_resolution',
    'written_rows',
]
