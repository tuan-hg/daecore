"""The links of the records an exact read selects, as rows, under paired admitted snapshots.

Every reader of links in ``browse`` and ``fetch_stats`` takes the same rows:
the links filter asks whether any row matches, and the counts fold the rows.
SQL narrows candidates; canonical assertion ownership, citation conditions,
written-link resolution and correction history each retain one owner. A
memory's written links come from the index where it holds the memory's text
at its current revision, and from the saved text otherwise: a retired memory,
or text saved since the index last caught up. The links such text of a current
memory writes are found on the items they land on as well, parsed once a read.
A current memory's document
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

from daecore.link_contract import CITATION_STATUSES, LINK_RESOLUTIONS, LinkOwner, public_owner
from daecore.memory.filter_request import WRITTEN_KINDS
from daecore.memory.filtering import requires_a_link
from daecore.storage.index.memory_links import current_link_owner_sql, incoming_memory_mentions_sql

_CHUNK = 500
_DEADLINE_EVERY = 256


@dataclass(frozen=True, slots=True)
class LinkRow:
    """One link of a record as an exact read sees it.

    ``side`` is ``out`` when the record writes the link and ``in`` when
    another record writes it to the record. ``target`` is the held item the
    link lands on, or None where it reaches nothing held or was not resolved.
    ``owner`` names the text the link is written in, with ``note_id`` for a
    note; a replaces link is written nowhere and has none. A citation
    carries its ``status``; a written link carries ``resolution``, what it
    resolves to for this reader, and its text as ``written``.
    """

    kind: str
    side: str
    writer: str
    target: str | None
    owner: LinkOwner | None = None
    note_id: str | None = None
    status: str | None = None
    resolution: str | None = None
    written: str | None = None
    # The file holding the target, when the target is a document, a heading or a passage.
    target_file: str | None = None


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


def link_candidates_sql(conditions: Sequence[Mapping[str, Any]], *, consent: dict,
                        landed=tuple) -> tuple[str, list[Any]]:
    """A superset of the memories that can meet every condition; the shared readers decide membership.

    A condition that a memory without links can meet, absence among them,
    narrows nothing. Retired text, text saved since the index last caught up
    and retained correction events stay candidates without an index
    projection or a surviving replacement route. ``landed`` gives the
    memories that such unindexed text links to, which no index row names;
    it is asked only when a condition reads written links into a memory.
    """
    clauses, parameters = [], []
    for condition in conditions:
        if requires_a_link(condition):
            clause, values = _condition_candidates_sql(condition, consent=consent, landed=landed)
            clauses.append(clause)
            parameters.extend(values)
    return ' AND '.join(clauses) or '1', parameters


def _condition_candidates_sql(condition: Mapping[str, Any], *, consent: dict, landed) -> tuple[str, list[Any]]:
    from daecore.memory.policy import canonical_selection_sql, indexed_memory_selection
    from daecore.storage.index.memory_links import unindexed_owner_sql

    out, into = condition['direction'] in ('out', 'both'), condition['direction'] in ('in', 'both')
    kinds = condition['kinds']
    clauses, parameters = [], []
    if 'cites' in kinds:
        if out:
            clauses.append('EXISTS (SELECT 1 FROM canonical_memory.canonical_citations c WHERE c.holder_id=rec.id)')
        if into:
            eligible, values = canonical_selection_sql(consent, current=True, alias='w', database='canonical_memory')
            clauses.append('EXISTS (SELECT 1 FROM canonical_memory.canonical_citations c '
                           'JOIN canonical_memory.record_queries w ON w.id=c.holder_id '
                           f'WHERE c.target_id=rec.id AND {eligible})')
            parameters.extend(values)
    if set(kinds) & set(WRITTEN_KINDS):
        if out:
            clauses.append(f'(EXISTS (SELECT 1 FROM memory_links l WHERE l.memory_id=rec.id) OR {unindexed_owner_sql()})')
        if into:
            clause, values = incoming_memory_mentions_sql(indexed_memory_selection(consent, current=True),
                                                          targets=indexed_memory_selection(consent, current=False))
            clauses.append(clause)
            parameters.extend(values)
            if unindexed := landed():
                clauses.append('rec.id IN (SELECT value FROM json_each(?))')
                parameters.append(json.dumps(unindexed))
    if 'replaces' in kinds:
        clauses.append(_may_replace_sql(database='canonical_memory', query='r', record='rec'))
    return '(' + ' OR '.join(clauses) + ')', parameters


def _may_replace_sql(*, database: str, query: str, record: str) -> str:
    """Whether a memory can be in a replacement: retired, replaced by another, or a correction's winner.
    ``query`` and ``record`` name its query row and its record."""
    prefix = f'{database}.' if database else ''
    return (f'({query}.invalid_at IS NOT NULL OR EXISTS ('
            f'SELECT 1 FROM {prefix}record_queries p WHERE p.superseded_by={record}.id) OR EXISTS ('
            f'SELECT 1 FROM {prefix}events e '
            f"WHERE e.event_type='superseded' AND json_extract(e.payload, '$.metadata.winner_id')={record}.id))")


def _holds(condition: Mapping[str, Any], items: int, occurrences: int) -> bool:
    """Whether a record whose links of the condition hold ``items`` distinct held items in
    ``occurrences`` links meets it."""
    from daecore.memory.filtering import within

    if condition.get('absent'):
        return occurrences == 0
    ranges = [(condition[name], value) for name, value in (('items', items), ('occurrences', occurrences))
              if name in condition]
    return all(within(value, bounds) for bounds, value in ranges) if ranges else occurrences > 0


@dataclass(frozen=True, slots=True)
class LinkedDocument:
    """A whole document as a link holder: its file writes links and receives them."""

    id: str
    workspace_id: str
    source_path: str


# What an unresolvable target or document names: nothing a link can land on.
_NOTHING = object()


def _counterpart(row: LinkRow) -> str | None:
    """The held item at the link's other end: what the record links to, or the record linking to it."""
    return row.target if row.side == 'out' else row.writer


class LinkFilterRead:
    """The links of one memory or whole document at a time under the page's paired snapshots and visibility.

    SQL only selects possible matches. Citation conditions, written target
    resolution and correction relationships stay with their existing owners.
    This object keeps their caches for the whole page or count. With
    ``counting`` it keeps each matched record's numbers for every condition.
    ``split`` names a count's link splits, in its group order, and the links
    they read compiled as a condition, so each bucket lists back by it.
    """

    PREFIX_LINKS = 16

    def __init__(self, conn, reader, *, conditions=(), consent, workspaces, scopes, roots, counting=False,
                 split: tuple[tuple[str, ...], Mapping[str, Any]] | None = None):
        from daecore.memory.citation_upkeep import citation_record_reader
        from daecore.memory.policy import indexed_memory_selection
        from daecore.storage.index.citation_reading import IndexCitationView
        from daecore.storage.index.link_view import IndexLinkView

        self.conn, self.database = conn, reader
        self.conditions, self.consent, self.counting = tuple(conditions), consent, counting
        self.split = split
        self.scopes = scopes
        self._record_for = citation_record_reader(reader._connection(), consent) if reader is not None else lambda _id: None
        self._current_record = None
        self._written_prefixes: dict[str, Any] = {}
        # The last prefetched batch: its body citations by memory, and, each beside the memories it
        # covers, those a current memory cites and those that can be in a replacement.
        self._cited: dict[str, list] = {}
        self._cited_in: tuple[frozenset[str], set[str]] = (frozenset(), set())
        self._replacing: tuple[frozenset[str], frozenset[str]] = (frozenset(), frozenset())
        self._pending: dict[str, frozenset[str]] = {}
        self._prefetched: frozenset[str] = frozenset()
        self._named: dict[str, Any] = {}
        self._held_items: dict[str, tuple[str | None, str | None]] = {}
        self._unindexed_in: dict[str, list[tuple[str, str, Any]]] | None = None
        self._counts: dict[str, tuple[tuple[int, int], ...]] = {}
        self.documents = IndexLinkView(
            conn, workspaces, roots=roots, imports=tuple(scope for scope in scopes if scope not in workspaces),
            memory_selection=indexed_memory_selection(consent, current=True) if reader is not None else None,
            memory_targets=indexed_memory_selection(consent, current=False) if reader is not None else None,
        )
        self.citations = IndexCitationView(conn, scopes, roots=roots, documents=self.documents)

    def prefetch(self, references):
        """Batch a batch of memories' link reads: what the canonical store says of them, each
        memory's indexed written-link prefix, and the owners whose text the index does not hold
        yet. Long owners continue by position.

        The canonical store is read only for what the conditions and the split ask of it, so a
        reader with neither, which reads written links alone, asks it nothing."""
        from daecore.storage.index.memory_links import (
            read_memory_link_prefixes,
            read_unindexed_link_owners,
        )

        read = (*self.conditions, *((self.split[1],) if self.split is not None else ()))
        out = [condition for condition in read if condition['direction'] in ('out', 'both')]
        into = [condition for condition in read if condition['direction'] in ('in', 'both')]
        if self.database is not None:
            self._prefetch_memory(references, cites_out=any('cites' in item['kinds'] for item in out),
                                  cites_in=any('cites' in item['kinds'] for item in into),
                                  replaces=any('replaces' in item['kinds'] for item in read))
        if read and not any(set(condition['kinds']) & set(WRITTEN_KINDS) for condition in out):
            return
        self._written_prefixes = read_memory_link_prefixes(self.conn, references, limit=self.PREFIX_LINKS)
        with closing(read_unindexed_link_owners(self.conn, references)) as unindexed:
            self._pending = {memory_id: owners for memory_id, _payload, owners in unindexed}
        self._prefetched = frozenset(references)

    def _prefetch_memory(self, references, *, cites_out: bool, cites_in: bool, replaces: bool):
        """What the canonical store says of a batch in one read each: the citations each body makes,
        which of them a current memory cites, and which can be in a replacement. A memory read
        alone is read as before."""
        from daecore.memory.citation_lookup import cited_targets, read_assertions
        from daecore.memory.policy import canonical_selection_sql

        conn = self.database._connection()
        if cites_out:
            cited: dict[str, list] = {reference: [] for reference in references}
            with closing(read_assertions(conn, references, selection=canonical_selection_sql(self.consent))) as rows:
                for reference, owner, entry in rows:
                    cited[reference].append((owner, entry))
            self._cited = cited
        if cites_in:
            self._cited_in = (frozenset(references), cited_targets(
                conn, references, selection=canonical_selection_sql(self.consent, current=True)))
        if replaces:
            found = conn.execute(
                'SELECT r.id FROM json_each(?) wanted CROSS JOIN record_queries r ON r.id=wanted.value WHERE '
                + _may_replace_sql(database='', query='r', record='r'), (json.dumps(sorted(set(references))),),
            )
            self._replacing = (frozenset(references), frozenset(str(row[0]) for row in found))

    def get(self, reference):
        if self._current_record is not None and self._current_record.id == reference:
            return self._current_record
        return self._record_for(reference)

    # -- the rows of one holder, each read lazily so a match stops early -----

    def citations_out(self, record, *, judge: bool = True, place: bool = False) -> Iterator[LinkRow]:
        """The citations the memory makes in its body; with ``judge``, each with
        its condition, and with ``place``, the held item it names and that item's file."""
        from daecore.memory.citation_lookup import read_assertions
        from daecore.memory.policy import canonical_selection_sql

        def assertions():
            # A batch prefetch read the body citations of every memory in it at once.
            if (cached := self._cited.get(record.id)) is not None:
                yield from cached
                return
            with closing(read_assertions(self.database._connection(), [record.id],
                                          selection=canonical_selection_sql(self.consent))) as read:
                for _reference, owner, entry in read:
                    yield owner, entry

        for owner, entry in assertions():
            status = (citation_condition(entry, self.citations, self.get, holder_current=record.is_current)
                      if judge else None)
            target, file = self._held(str(entry['target_id'])) if place else (None, None)
            yield LinkRow('cites', 'out', record.id, target, owner=owner, status=status, target_file=file)

    def citations_in(self, holder) -> Iterator[LinkRow]:
        """The citations current visible memories make of this memory, or of this document and what it holds."""
        from daecore.memory.citation_lookup import incoming_citations

        covered, cited = self._cited_in
        if holder.id in covered and holder.id not in cited:
            return
        after = None
        while True:
            rows, after, _examined = incoming_citations(
                self, self.conn, holder.id, visible_scopes=self.scopes, consent=self.consent,
                after=after, limit=1, examine=64, documents=self.documents,
            )
            for citation in rows:
                yield LinkRow('cites', 'in', citation.memory_id, holder.id, owner=citation.owner)
            if after is None:
                return

    def written_out(self, holder, *, kinds: Collection[str] = WRITTEN_KINDS,
                    classify: bool = False) -> Iterator[LinkRow]:
        """The links of ``kinds`` the holder's own text writes, with what each resolves to.

        Without ``classify`` a link that reaches nothing held is not sorted
        into outside or unresolved, which a caller asking only for held links
        does not need; with it, a written form that is no link is left out.
        """
        from daecore.documents.resolution import LinkSource

        if isinstance(holder, LinkedDocument):
            source, links = LinkSource(holder.workspace_id, holder.source_path), self._document_links(holder)
        else:
            source, links = LinkSource(), self._memory_links(holder)
        for owner, link in links:
            if link.relationship not in kinds:
                continue
            resolution = self.documents.resolve(link, source, classify_unheld=classify)
            reached = written_resolution(resolution) if classify else 'held' if resolution.resolved else None
            if classify and reached is None:
                continue
            word, note = public_owner(owner)
            yield LinkRow(link.relationship, 'out', holder.id, resolution.target, owner=word, note_id=note,
                          resolution=reached, written=link.written,
                          target_file=resolution.document.id if resolution.document is not None else None)

    def _memory_links(self, record):
        """(owner, link) for each link the memory's text writes: from the index
        where it holds the owner at its present revision, parsed from the
        saved text otherwise."""
        from daecore.memory.index_projection import memory_link_page, saved_links

        prefetched = record.id in self._prefetched
        after = None
        prefix = self._written_prefixes.pop(record.id, None) if record.is_current else None
        while True:
            if prefix is not None:
                rows, after = prefix, prefix[-1][0] if len(prefix) == self.PREFIX_LINKS else None
                prefix = None
            else:
                rows, after = memory_link_page(self.conn, record, after=after, limit=64)
            for _position, owner, link in rows:
                # A page marks an owner the index does not hold yet; a prefetched page named them already.
                if link is not None:
                    yield owner, link
                elif not prefetched:
                    yield from saved_links(record, (owner,))
            if after is None:
                break
        if prefetched and record.is_current:
            yield from saved_links(record, self._pending.get(record.id, ()))

    def _document_links(self, document: LinkedDocument):
        from daecore.storage.index.document_reads import document_links_of

        with closing(document_links_of(self.conn, [document.id])) as links:
            for _document_id, link in links:
                yield 'document', link

    def written_in(self, holder, *, kinds: Collection[str] = WRITTEN_KINDS) -> Iterator[LinkRow]:
        """The written links of ``kinds`` landing on the holder from documents and from current
        memories' present text. A link lands on a document by any path that names its file, and
        by naming anything the file holds."""
        from daecore.memory.index_projection import link_revisions

        landing = holder.id
        if isinstance(holder, LinkedDocument):
            # The file as this reader sees it: its paths find the links that its id alone would not.
            landing = self.documents.document(holder.workspace_id, holder.source_path)
            if landing is None:
                return
        after = None
        while True:
            rows, after, _examined = self.documents.incoming(landing, after=after, examine=64)
            for row in rows:
                if row.link.relationship not in kinds:
                    continue
                if (row.owner is None or (source := self.get(row.source_id)) is not None
                        and source.is_current and link_revisions(source).get(row.owner) == row.revision):
                    word, note = public_owner(row.owner)
                    yield LinkRow(row.link.relationship, 'in', row.source_id, holder.id, owner=word, note_id=note,
                                  resolution='held', written=row.link.written)
            if after is None:
                break
        for writer, owner, link in self._unindexed_incoming().get(holder.id, ()):
            if link.relationship in kinds:
                word, note = public_owner(owner)
                yield LinkRow(link.relationship, 'in', writer, holder.id, owner=word, note_id=note,
                              resolution='held', written=link.written)

    def _unindexed_incoming(self) -> dict[str, list[tuple[str, str, Any]]]:
        """``(writer, owner, link)`` by the held item it lands on, for each link a current visible
        memory writes in text the index does not hold at its present revision.

        The index finds a link by the keys stored beside it, so it cannot find these. Their text
        is parsed once a read, under the read's deadline: usually little, the text saved since
        the index last caught up. A link lands on the item it names and on the file holding it.
        """
        if self._unindexed_in is None:
            self._unindexed_in = {}
            if self.database is not None:
                self._read_unindexed_incoming(self._unindexed_in)
        return self._unindexed_in

    def _read_unindexed_incoming(self, landing: dict[str, list[tuple[str, str, Any]]]) -> None:
        from daecore.documents.resolution import LinkSource
        from daecore.memory.index_projection import saved_links
        from daecore.memory.policy import canonical_selection_sql
        from daecore.memory.records.schema import MemoryRecord
        from daecore.request_deadline import check_read_budget
        from daecore.storage.index.memory_links import (
            read_unindexed_link_owners,
            unindexed_owner_sql,
        )

        eligible, parameters = canonical_selection_sql(self.consent, current=True, database='canonical_memory')
        writers = [str(row[0]) for row in self.conn.execute(
            'SELECT rec.id FROM canonical_memory.record_queries r '
            'CROSS JOIN canonical_memory.records rec ON rec.id=r.id '
            f'WHERE {eligible} AND {unindexed_owner_sql()} ORDER BY rec.id', parameters)]
        for chunk in batched(writers, _CHUNK):
            with closing(read_unindexed_link_owners(self.conn, chunk)) as unindexed:
                for memory_id, payload, owners in unindexed:
                    check_read_budget()
                    for owner, link in saved_links(MemoryRecord.from_dict(json.loads(payload)), owners):
                        resolution = self.documents.resolve(link, LinkSource(), classify_unheld=False)
                        if not resolution.resolved:
                            continue
                        file = resolution.document.id if resolution.document is not None else None
                        for landed in dict.fromkeys((resolution.target, file)):
                            if landed is not None:
                                landing.setdefault(landed, []).append((memory_id, owner, link))

    def landed_memories(self) -> list[str]:
        """The memories that a current memory's unindexed text links to."""
        return sorted(item for item in self._unindexed_incoming() if item.startswith(('mem_', 'imp_')))

    def replacements(self, record, *, out: bool, into: bool) -> Iterator[LinkRow]:
        """The corrections around the memory: one it replaced (out) and one that replaced it (in)."""
        from daecore.memory.read_facts import replacement_link

        covered, replacing = self._replacing
        if record.id in covered and record.id not in replacing:
            return
        after = 0
        while True:
            page = self.database.correction_relationships(record.id, after=after, limit=64)
            for row in page.rows:
                link = replacement_link(row)
                if link is None:
                    continue
                predecessor, winner, _detail = link
                if out and winner == record.id:
                    yield LinkRow('replaces', 'out', record.id, predecessor)
                if into and predecessor == record.id:
                    yield LinkRow('replaces', 'in', winner, record.id)
            if not page.rows or len(page.rows) < 64:
                return
            after = page.rows[-1]['position']

    # -- the questions the filter and recall's hint ask ----------------------

    def _held(self, reference: str) -> tuple[str | None, str | None]:
        """The item ``reference`` names as this reader holds it, and the file that holds that item.
        Many links name the same item, so each is resolved once a read."""
        if (held := self._held_items.get(reference)) is None:
            resolution = self.documents.resolve_id(reference)
            held = ((resolution.target, resolution.document.id if resolution.document is not None else None)
                    if resolution.resolved else (None, None))
            self._held_items[reference] = held
        return held

    def _named_by(self, key: str, value: str):
        """What a condition's target, or the file of its target_in, names; nothing a link reaches if neither."""
        if (key, value) not in self._named:
            target, file = self._held(value)
            self._named[key, value] = (target if key == 'target' else file) or _NOTHING
        return self._named[key, value]

    def _rows(self, holder, condition: Mapping[str, Any], *, place: bool, judge: bool = False) -> Iterator[LinkRow]:
        """The holder's links of the condition's kinds and direction; with ``place``, each citation
        with the held item it names, and with ``judge`` with its status, which a status condition
        always reads."""
        kinds, direction = condition['kinds'], condition['direction']
        out, into = direction in ('out', 'both'), direction in ('in', 'both')
        document = isinstance(holder, LinkedDocument)
        # Without a memory store nothing cites anything.
        if 'cites' in kinds and self.database is not None:
            if out and not document:
                yield from self.citations_out(holder, judge=judge or 'status' in condition, place=place)
            if into:
                yield from self.citations_in(holder)
        written = tuple(kind for kind in kinds if kind in WRITTEN_KINDS)
        if written:
            if out:
                yield from self.written_out(holder, kinds=written, classify=True)
            if into:
                yield from self.written_in(holder, kinds=written)
        if 'replaces' in kinds and not document:
            yield from self.replacements(holder, out=out, into=into)

    def _fits(self, row: LinkRow, condition: Mapping[str, Any]) -> bool:
        # A reference to something outside Daecore is no link unless a resolution names it.
        return (('status' not in condition or row.status in condition['status'])
                and ('owner' not in condition or row.owner in condition['owner'])
                and (row.resolution in condition['resolution'] if 'resolution' in condition
                     else row.resolution != 'outside')
                and ('target' not in condition or row.target == self._named_by('target', condition['target']))
                and ('target_in' not in condition
                     or row.target_file == self._named_by('target_in', condition['target_in'])))

    def _measure(self, holder, condition: Mapping[str, Any]) -> tuple[int, int]:
        """The distinct held items the holder links as ``condition`` asks, and
        those links; the first link is enough when no number is asked for."""
        full = self.counting or 'items' in condition or 'occurrences' in condition
        place = self.counting or any(name in condition for name in ('items', 'target', 'target_in'))
        items, occurrences = set(), 0
        for row in self._rows(holder, condition, place=place):
            if not self._fits(row, condition):
                continue
            occurrences += 1
            if (counterpart := _counterpart(row)) is not None:
                items.add(counterpart)
            if not full:
                break
        return len(items), occurrences

    def split_keys(self, holder) -> frozenset[tuple]:
        """The values of the count's link splits for ``holder``, one tuple for each bucket it falls in.

        Two link splits take their values from one link. Items count the
        distinct held items among the links sharing the other split's value,
        or among all of them. A holder that no link split can describe reads
        inapplicable; one without a link the splits read falls in no bucket,
        unless only kind and items split it, which then read none and 0.
        """
        from daecore.memory.records.coordinates import Origin
        from daecore.read_vocabulary import INAPPLICABLE, LINK, LINK_GROUPS, NO_LINK, bucket, field

        dimensions, scope = self.split
        prefix = 'doc_' if isinstance(holder, LinkedDocument) else 'imp_' if holder.origin is Origin.IMPORTED else 'mem_'
        if any(prefix not in field(LINK, LINK_GROUPS[dimension]).carried_by for dimension in dimensions):
            return frozenset({(INAPPLICABLE,) * len(dimensions)})
        if not isinstance(holder, LinkedDocument):
            self._current_record = holder
        valued = tuple(dimension for dimension in dimensions if dimension != 'link_items')
        counterparts: dict[tuple, set[str]] = {}
        place = 'link_items' in dimensions or 'link_target' in dimensions
        for row in self._rows(holder, scope, place=place):
            if not self._fits(row, scope):
                continue
            value = tuple(getattr(row, LINK_GROUPS[dimension]) for dimension in valued)
            # A link that reaches no held item has no target to split by.
            if None in value:
                continue
            found = counterparts.setdefault(value, set())
            if (counterpart := _counterpart(row)) is not None:
                found.add(counterpart)
        if not counterparts:
            if set(dimensions) <= {'link_kind', 'link_items'}:
                none = {'link_kind': NO_LINK, 'link_items': bucket('items', 0)}
                return frozenset({tuple(none[dimension] for dimension in dimensions)})
            return frozenset()
        if 'link_items' not in dimensions:
            return frozenset(counterparts)
        at = dimensions.index('link_items')
        return frozenset((*value[:at], bucket('items', len(found)), *value[at:]) for value, found in counterparts.items())

    def links_of(self, holder, condition: Mapping[str, Any]) -> list[LinkRow]:
        """The holder's links that meet ``condition``, as a listing of links shows them: each citation
        judged and placed, in the order the holder's links are read."""
        if not isinstance(holder, LinkedDocument):
            self._current_record = holder
        return [row for row in self._rows(holder, condition, place=True, judge=True) if self._fits(row, condition)]

    def row_values(self, holder, condition: Mapping[str, Any], dimensions: Sequence[str]) -> list[tuple]:
        """Each link of ``holder`` that meets ``condition``, as its values of the link splits ``dimensions``.

        A status, a resolution and a target describe a link the record writes, so a link into the record
        has none of them, and a count of links leaves it out of those splits' buckets, as the condition
        that lists a bucket back reads direction out.
        """
        from daecore.read_vocabulary import LINK_GROUPS

        def value(row: LinkRow, dimension: str):
            key = LINK_GROUPS[dimension]
            return getattr(row, key) if row.side == 'out' or key in ('kind', 'owner') else None

        return [tuple(value(row, dimension) for dimension in dimensions) for row in self.links_of(holder, condition)]

    def matches(self, holder) -> bool:
        """Whether ``holder``, a memory or a whole document, meets every condition."""
        if not isinstance(holder, LinkedDocument):
            self._current_record = holder
        measured = []
        for condition in self.conditions:
            items, occurrences = self._measure(holder, condition)
            if not _holds(condition, items, occurrences):
                return False
            measured.append((items, occurrences))
        if self.counting:
            self._counts[holder.id] = tuple(measured)
        return True

    def link_counts(self, holder_id: str) -> tuple[tuple[int, int], ...] | None:
        """Each condition's held items and links for a matched holder, when counting."""
        return self._counts.get(holder_id)

    def held_written_kind(self, record) -> str | None:
        """The kind of the first held link the memory's own text writes, or None."""
        for row in self.written_out(record, classify=False):
            if row.resolution == 'held':
                return row.kind
        return None


def cited_memories(conn, memory_ids: Collection[str], *, consent: dict) -> set[str]:
    """Targets a current visible memory's body cites."""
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
                word, note = public_owner(owner)
                yield LinkRow(link.relationship, 'out', writer, resolution.target,
                              owner=word, note_id=note, resolution=reached, written=link.written,
                              target_file=resolution.document.id if resolution.document is not None else None)
    if clock() >= deadline:
        raise LinkCountDeadline
    if view.names_pending and degradations is not None:
        degradations.append('files_unchecked')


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
    'LinkedDocument',
    'citation_counts',
    'citation_rows',
    'cited_memories',
    'incoming_written_kinds',
    'link_candidates_sql',
    'written_link_counts',
    'written_resolution',
    'written_rows',
]
