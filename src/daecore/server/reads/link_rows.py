"""The links of one record at a time, as rows, under paired admitted snapshots.

Every reader of links in ``browse`` and ``fetch_stats`` takes the same rows:
the links filter asks whether any row matches, and the counts fold the rows.
Canonical assertion ownership, citation conditions, written-link resolution
and correction history each retain one owner. A memory's written links come
from the index where it holds the memory's text at its current revision, and
from the saved text otherwise: a retired memory, or text saved since the index
last caught up. The links such text of a current memory writes are found on
the items they land on as well, parsed once a read. A current memory's
document citations read the index's last judgment, pending until it has one;
a retired memory's, which the index keeps no judgment for, are judged as they
are read. Hidden or absent targets are unresolved; a moved citation has its
own exclusive condition.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Iterator
from contextlib import closing
from dataclasses import dataclass
from itertools import batched
from typing import Any

from daecore.link_contract import WRITTEN_KINDS, LinkOwner, public_owner

_CHUNK = 500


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


def may_replace_sql(*, database: str, query: str, record: str) -> str:
    """Whether a memory can be in a replacement: retired, replaced by another, or a correction's winner.
    ``query`` and ``record`` name its query row and its record."""
    from daecore.memory.canonical.correction_reads import named_as_winner_sql

    prefix = f'{database}.' if database else ''
    return (f'({query}.invalid_at IS NOT NULL OR EXISTS ('
            f'SELECT 1 FROM {prefix}record_queries p WHERE p.superseded_by={record}.id) OR '
            f'{named_as_winner_sql(database=database, record=record)})')


@dataclass(frozen=True, slots=True)
class LinkedDocument:
    """A whole document as a link holder: its file writes links and receives them."""

    id: str
    workspace_id: str
    source_path: str


class HolderLinks:
    """The links of one memory or whole document at a time, under the read's paired snapshots and visibility.

    Citation conditions, written target resolution and correction
    relationships stay with their existing owners. This object keeps their
    caches for the whole page or count, and each of its readers is lazy, so a
    caller that needs one link stops at the first.
    """

    PREFIX_LINKS = 16

    def __init__(self, conn, reader, *, consent, workspaces, scopes, roots):
        from daecore.memory.citation_upkeep import citation_record_reader
        from daecore.memory.policy import indexed_memory_selection
        from daecore.storage.index.citation_reading import IndexCitationView
        from daecore.storage.index.link_view import IndexLinkView

        self.conn, self.database = conn, reader
        self.consent, self.scopes = consent, scopes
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
        self._held_items: dict[str, tuple[str | None, str | None]] = {}
        self._unindexed_in: dict[str, list[tuple[str, str, Any]]] | None = None
        self.documents = IndexLinkView(
            conn, workspaces, roots=roots, imports=tuple(scope for scope in scopes if scope not in workspaces),
            memory_selection=indexed_memory_selection(consent, current=True) if reader is not None else None,
            memory_targets=indexed_memory_selection(consent, current=False) if reader is not None else None,
        )
        self.citations = IndexCitationView(conn, scopes, roots=roots, documents=self.documents)

    def prefetch(self, references, *, cites_out: bool = False, cites_in: bool = False, replaces: bool = False,
                 written: bool = True):
        """Batch a batch of memories' link reads: what the canonical store says of them, each
        memory's indexed written-link prefix, and the owners whose text the index does not hold
        yet. Long owners continue by position.

        The canonical store is read only for what the caller's questions ask of it, so a reader
        of written links alone asks it nothing."""
        from daecore.storage.index.memory_links import (
            read_memory_link_prefixes,
            read_unindexed_link_owners,
        )

        if self.database is not None:
            self._prefetch_memory(references, cites_out=cites_out, cites_in=cites_in, replaces=replaces)
        if not written:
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
                + may_replace_sql(database='', query='r', record='r'), (json.dumps(sorted(set(references))),),
            )
            self._replacing = (frozenset(references), frozenset(str(row[0]) for row in found))

    def get(self, reference):
        if self._current_record is not None and self._current_record.id == reference:
            return self._current_record
        return self._record_for(reference)

    def keep(self, holder) -> None:
        """Keep the memory a question is about, so that reading it by its id reads no store."""
        if not isinstance(holder, LinkedDocument):
            self._current_record = holder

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
            target, file = self.held(str(entry['target_id'])) if place else (None, None)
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
                after=after, limit=1, examine=64, documents=self.documents, citations=self.citations,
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
                if row.link.relationship in kinds and self._written_now(row):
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

    def _written_now(self, row) -> bool:
        """Whether an indexed link into a holder is still written: a document's always is, and a memory's
        when the memory is current and the index holds the text that writes it at its present revision."""
        from daecore.memory.index_projection import link_revisions

        if row.owner is None:
            return True
        source = self.get(row.source_id)
        return source is not None and source.is_current and link_revisions(source).get(row.owner) == row.revision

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
                        for landed in self._lands_on(self.documents.resolve(link, LinkSource(), classify_unheld=False)):
                            landing.setdefault(landed, []).append((memory_id, owner, link))

    @staticmethod
    def _lands_on(resolution) -> list[str]:
        """The held items a resolved link lands on: the item it names and the file holding that item."""
        if not resolution.resolved:
            return []
        file = resolution.document.id if resolution.document is not None else None
        return [landed for landed in dict.fromkeys((resolution.target, file)) if landed is not None]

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

    def held(self, reference: str) -> tuple[str | None, str | None]:
        """The item ``reference`` names as this reader holds it, and the file that holds that item.
        Many links name the same item, so each is resolved once a read."""
        if (held := self._held_items.get(reference)) is None:
            resolution = self.documents.resolve_id(reference)
            held = ((resolution.target, resolution.document.id if resolution.document is not None else None)
                    if resolution.resolved else (None, None))
            self._held_items[reference] = held
        return held

    def held_written_kind(self, record) -> str | None:
        """The kind of the first held link the memory's own text writes, or None."""
        for row in self.written_out(record, classify=False):
            if row.resolution == 'held':
                return row.kind
        return None
