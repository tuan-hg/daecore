"""The link graph one walk page reads: indexed documents and canonical memory together.

Items are memories -- owned ``mem_`` and imported ``imp_`` records -- and
documents: files and their headings, named by ``doc_`` ids. A memory is
expanded by what it cites, what cites it and the links written in its text and
notes, and, when the walk goes both ways, by the other memories citing the same
section: a shortcut through two citations, whose second one the walk pays for
too. A document is expanded by what cites it and the explicit links it writes
and receives; the structure option adds direct children, the enclosing heading
or file, and adjacent headings in file order. Documents reached through memories continue under the
same depth limit as every other item. The shared-evidence shortcut stays within
the same passage or section. Starting from a heading includes what
lands anywhere under it.

Mentions are counted and followed only when asked. A stale citation, a link
that does not resolve and the links of a memory the index has not caught up
with are counted and never followed; each such step still carries what it
names, for the inspection view that lists them. What the reader may not see is
neither followed nor counted, so hidden evidence changes nothing a page shows.
With history, retired memories are reachable too, and a memory is also expanded by its correction history: what replaced it and what
it replaced.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, replace
from typing import Any

from daecore.documents.locators import passage_span
from daecore.documents.resolution import LinkSource, resolve_link
from daecore.memory.citation_lookup import incoming_citations, reason_citation_page
from daecore.memory.index_projection import current_memory_link_page, link_revisions
from daecore.memory.records.citations import cites_document, record_citations
from daecore.memory.records.origin_rights import mirrored_header_length
from daecore.memory.records.schema import MemoryRecord
from daecore.server.reads.link_items import WalkDocument, WalkItems
from daecore.server.reads.link_presentation import ItemPresentation
from daecore.server.reads.link_walks import (
    Expanded,
    Link,
    Reached,
    Step,
    WalkRequest,
)
from daecore.storage.index.citation_reading import CitationReading
from daecore.storage.index.document_reads import read_document_links
from daecore.storage.index.link_view import IncomingLink


@dataclass(frozen=True, slots=True)
class _CoCitation:
    """One shortcut's first reading, reusable only while both snapshots agree.

    Keeping this small position lets a one-citation page read the two sides
    on successive pages. A changed revision requires a new first reading.
    """

    index: int = 0
    after: Any = None
    revision: int | None = None
    reading: CitationReading | None = None
    section: str | None = None


class IndexGraph:
    """One walk page's reading of the graph.

    ``roots`` maps every registered workspace to its root, for resolving links.
    ``scopes`` are the workspaces and import sources whose documents the reader
    may see, and ``consent`` the snapshot the visibility of imported memory
    follows; held and erased memories never come back from the store. The walk
    reaches a visible memory while it is current, or with history any committed
    revision. Use one graph inside one index read snapshot and one store read
    snapshot.
    """

    def __init__(
        self,
        *,
        conn,
        store,
        request: WalkRequest,
        roots: Mapping[str, str],
        scopes: Collection[str],
        consent: Mapping[str, Any],
        memory_selection: tuple[str, tuple],
        memory_available: bool = True,
    ) -> None:
        self._items = WalkItems(
            conn=conn, store=store, request=request, roots=roots, scopes=scopes, consent=consent,
            memory_selection=memory_selection, memory_available=memory_available,
        )
        self._shown = ItemPresentation(self._items)
        self._conn, self._store, self._request = conn, store, request
        self._consent, self._scopes = self._items.consent, self._items.scopes
        self._view, self._citations = self._items.view, self._items.citations

    # -- the walk's questions ------------------------------------------------

    def kind(self, item: str) -> str:
        return 'memory' if item.startswith(('mem_', 'imp_')) else 'document'

    def links_revision(self) -> int:
        return self._items.links_revision()

    def root(self, spec: str) -> tuple[str, str]:
        return self._items.root(spec)

    def resolve_reference(self, reference: str, *, memory_available: bool, current: bool | None = None) -> str:
        return self._items.resolve_reference(reference, memory_available=memory_available, current=current)

    def present(self, reached: Reached) -> Mapping[str, Any]:
        return self._shown.present(reached)

    def describe(self, item: str, kind: str) -> dict[str, Any]:
        return self._shown.describe(item, kind)

    def repair_for(self, link: Link) -> dict | None:
        return self._shown.repair_for(link)

    def phases(self, item: str, kind: str) -> tuple[str, ...]:
        return tuple(edge.name for edge in _EDGES[kind].values() if edge.applies(self._request, item))

    def expand(self, item: str, kind: str, phase: str, resume: Any, *, examine: int) -> Expanded:
        subject = self._items.memory(item) if kind == 'memory' else self._items.document(item)
        if subject is None:
            return Expanded((), 0)
        return _EDGES[kind][phase].expand(self, subject, resume, examine)

    # -- expansions ----------------------------------------------------------

    @staticmethod
    def _slice(made: list, start: int, examine: int, step: Callable[[Any, int], Step]) -> Expanded:
        chunk = made[start:start + examine]
        end = start + len(chunk)
        return Expanded(
            tuple(step(value, start + offset + 1) for offset, value in enumerate(chunk)),
            len(chunk), end if end < len(made) else None,
        )

    def _cites_out(self, record: MemoryRecord, resume: int | None, examine: int) -> Expanded:
        return self._slice(
            list(record_citations(record)), resume or 0, examine,
            lambda cited, position: self._cited(record.id, *cited, position),
        )

    def _reasons_out(self, record: MemoryRecord, start: str | None, examine: int) -> Expanded:
        found, after, examined = reason_citation_page(
            self._store, record.id, consent=self._consent, history=self._request.history, after=start, examine=examine,
        )
        steps = tuple(self._cited(record.id, citation.owner, citation.entry, citation.entry['edge_id'])
                      for citation in found)
        return Expanded(steps, examined, after)

    def _cited(self, memory_id: str, owner: str, entry: Mapping[str, Any], position: Any) -> Step:
        target = str(entry['target_id'])
        detail = {'edge': entry['edge_id'], 'owner': owner}
        if not cites_document(entry):
            # What the reader may not see reads as unresolved whatever its
            # state, before its currency is judged.
            cited = self._items.visible(target)
            if cited is None:
                return _unfollowed('unresolved', Link('cites', memory_id, target, {**detail, 'status': None}), position)
            if not cited.is_current:
                return _unfollowed('stale', Link('cites', memory_id, target, {**detail, 'status': 'stale'}), position)
            revision = entry['target_binding']['content_revision']
            status = 'current' if revision == str(cited.correction_revision_identity) else 'modified'
            return Step(position, (Link('cites', memory_id, target, {**detail, 'status': status}),), target)
        reading = self._citations.read(entry['target_binding'], quote=entry['target_quote'], edge_id=entry['edge_id'])
        named = {**detail, 'path': entry['target_binding'].get('path')}
        if reading.status is None:
            return _unfollowed('unresolved', Link('cites', memory_id, target, {**named, 'status': None}), position)
        if reading.status == 'stale':
            return _unfollowed('stale', Link('cites', memory_id, target, _read(named, reading)), position)
        landed = target if target.startswith('imp_') else self._items.section(reading)
        if landed is None or (landed.startswith('imp_') and self._items.memory(landed) is None):
            return _unfollowed('unresolved', Link('cites', memory_id, target, {**named, 'status': None}), position)
        return Step(position, (Link('cites', memory_id, landed, _read(detail, reading)),), landed)

    def _memory_links(self, record: MemoryRecord, start: Any, examine: int) -> Expanded:
        found, resume = current_memory_link_page(self._conn, record, after=start, limit=examine)
        steps = tuple(
            _unfollowed('pending', Link('links_to', record.id, '', {'owner': owner}), position)
            if link is None else self._linked(record.id, LinkSource(), link, position, owner=owner)
            for position, owner, link in found
        )
        return Expanded(steps, len(steps), resume)

    def _passage_links(self, record: MemoryRecord, start: Any, examine: int) -> Expanded:
        """An imported memory's links: those its mirrored note file writes
        inside the memory's own passage, when the reader may see that file."""
        placed = self._placed(record)
        if placed is None:
            return Expanded((), 0)
        document, (first, last) = placed
        return self._file_links(record.id, document, first, last, start, examine)

    def _placed(self, record: MemoryRecord) -> tuple[WalkDocument, tuple[int, int]] | None:
        """The visible mirrored file an imported memory belongs to, and the
        byte range its passage takes there; None while either is unknown."""
        member = self._conn.execute(
            'SELECT document_id FROM document_members WHERE memory_id = ?', (record.id,),
        ).fetchone()
        document = self._items.document(str(member[0])) if member is not None else None
        stored = self._items.text(document.visible.id) if document is not None else None
        outline = stored.outline() if stored is not None else None
        if outline is None:
            return None
        span = passage_span(outline, record.content[mirrored_header_length(record):])
        return (document, span) if span is not None else None

    def _document_links(self, document: WalkDocument, start: Any, examine: int) -> Expanded:
        if document.item.startswith('corp_') and document.span is None:
            # Repeated or unlocatable words do not identify which file links
            # belong to this exact passage. Never borrow its holder's links.
            return Expanded((), 0)
        first, last = (document.span if document.span is not None else
                       (document.entry.start, document.entry.subtree_end) if document.entry is not None else (0, None))
        return self._file_links(document.item, document, first, last, start, examine)

    def _file_links(self, item, document, first, last, start, examine) -> Expanded:
        links = read_document_links(
            self._conn, document.visible.id, first=first, last=last, after=start, limit=examine + 1,
        )
        source = LinkSource(document.visible.workspace_id, document.visible.path)
        steps = tuple(self._linked(item, source, link, (link.start, link.ordinal)) for link in links[:examine])
        return Expanded(steps, len(steps), steps[-1].position if len(links) > examine else None)

    def _linked(self, item: str, source: LinkSource, link, position: Any, *, owner: str | None = None) -> Step:
        resolution = resolve_link(link, source, self._view)
        detail = {'form': link.form, 'written': link.written, **({'owner': owner} if owner is not None else {})}
        if not resolution.resolved:
            if not resolution.counted:
                return Step(position)
            return _unfollowed('unresolved', Link('links_to', item, '', {**detail, 'reason': resolution.reason}), position)
        link_to = Link('links_to', item, resolution.target, {
            **detail, 'match': resolution.match,
            **({'path_case_fallback': True} if resolution.path_case_fallback else {}),
        })
        if link.form == 'mention' and not self._request.mentions:
            return _unfollowed('mention', link_to, position)
        return Step(position, (link_to,), resolution.target)

    def _replaced_out(self, record: MemoryRecord, resume: int | None, examine: int) -> Expanded:
        """The memory that replaced this one, when a correction did."""
        winners = [record.superseded_by] if record.superseded_by else []
        return self._slice(winners, resume or 0, examine, lambda winner, position: self._replaced(
            record.id, winner, winner, position,
        ))

    def _replaced_in(self, record: MemoryRecord, resume: str | None, examine: int) -> Expanded:
        """The memories this one replaced, in id order."""
        replaced = self._store.database.predecessor_ids(record.id, after=resume or '', limit=examine + 1, consent=self._consent)
        steps = tuple(self._replaced(predecessor, record.id, predecessor, predecessor) for predecessor in replaced[:examine])
        return Expanded(steps, len(steps), replaced[examine - 1] if len(replaced) > examine else None)

    def _replaced(self, retired: str, winner: str, reaches: str, position: int) -> Step:
        """``retired`` replaced by ``winner``, labeled a merge when the
        correction combined several memories; hidden ends are left out."""
        if self._items.memory(reaches) is None:
            return Step(position)
        from daecore.memory.records.succession import successor_matches

        subject = self._items.record(retired)
        if not successor_matches(subject, self._items.record(winner)):
            return Step(position)
        detail = self._store.database.replacement_details(
            retired, winner, subject.closed_by,
        )
        return Step(position, (Link('replaced_by', retired, winner, detail),), reaches)

    def _contains(self, document: WalkDocument, resume: int | None, examine: int) -> Expanded:
        parent = document.entry.ordinal if document.entry is not None else 0
        children = self._view.children(document.visible, parent, after=resume or 0, limit=examine + 1)
        steps = tuple(Step(entry.ordinal, (self._structural_link('contains', document.item, child),), child)
                      for entry, child in children[:examine])
        return Expanded(steps, len(steps), steps[-1].position if len(children) > examine else None)

    def _structural_link(self, kind: str, source: str, target: str) -> Link:
        # Each structural relation has its inverse. For a walk in both
        # directions the outgoing witness wins the same-neighbor tie.
        if self._request.direction == 'incoming':
            inverse = {'contains': 'part_of', 'part_of': 'contains', 'next': 'previous', 'previous': 'next'}
            return Link(inverse[kind], target, source)
        return Link(kind, source, target)

    @staticmethod
    def _neighbors(document: WalkDocument) -> list[tuple[int, str]]:
        """The outline positions around an item, in file order."""
        entry = document.entry
        if document.item.startswith('corp_'):
            # A passage's holder is the heading with its words, or its file.
            return [(entry.ordinal if entry is not None else 0, 'part_of')]
        if entry is None:
            return []
        neighbors = [(entry.parent, 'part_of')]
        if entry.ordinal > 1:
            neighbors.append((entry.ordinal - 1, 'previous'))
        neighbors.append((entry.ordinal + 1, 'next'))
        return sorted(neighbors, key=lambda item: item[0])

    def _structure(self, document: WalkDocument, resume: int | None, examine: int) -> Expanded:
        start = resume or 0
        neighbors = self._neighbors(document)
        steps = []
        for position, (ordinal, kind) in enumerate(neighbors[start:start + examine], start + 1):
            heading = self._view.outline_entry(document.visible, ordinal)
            steps.append(Step(position) if heading is None else Step(
                position, (self._structural_link(kind, document.item, heading[1]),), heading[1],
            ))
        end = start + len(steps)
        return Expanded(tuple(steps), len(steps), end if end < len(neighbors) else None)

    def _memory_links_in(self, record: MemoryRecord, resume: Any, examine: int) -> Expanded:
        return self._links_in(record.id, None, resume, examine)

    def _document_links_in(self, document: WalkDocument, resume: Any, examine: int) -> Expanded:
        return self._links_in(document.item, document, resume, examine)

    def _links_in(self, target: str, document: WalkDocument | None, resume: Any, examine: int) -> Expanded:
        exact = target.startswith(('mem_', 'imp_', 'corp_'))
        found, after, examined = self._view.incoming(
            target if exact else document.visible, reference=None if exact else target,
            after=resume, examine=examine,
        )
        section = document if not exact and document.entry is not None else None
        return Expanded(tuple(self._incoming_link(incoming, section) for incoming in found), max(1, examined), after)

    def _lands_in(self, incoming: IncomingLink, section: WalkDocument) -> bool:
        landed = (self._items.document(incoming.resolution.target)
                  if incoming.resolution.target.startswith('corp_') else None)
        heading = incoming.resolution.heading
        start = (landed.span[0] if landed is not None and landed.span is not None else
                 heading.start if heading is not None else None)
        return start is not None and section.holds(start)

    def _incoming_link(self, incoming: IncomingLink, section: WalkDocument | None) -> Step:
        position = (incoming.source_id, incoming.owner or '', incoming.link.ordinal)
        if section is not None and not self._lands_in(incoming, section):
            return Step(position)
        if incoming.owner is not None:
            record = self._items.memory(incoming.source_id)
            if record is None:
                return Step(position)
            if link_revisions(record).get(incoming.owner) != incoming.revision:
                # Found in an earlier revision: the memory's links are
                # pending, as its outgoing view counts them.
                pending = Link('links_to', incoming.source_id, incoming.resolution.target, {'owner': incoming.owner})
                return _unfollowed('pending', pending, position)
        detail = {
            'form': incoming.link.form, 'written': incoming.link.written, 'match': incoming.resolution.match,
            **({'path_case_fallback': True} if incoming.resolution.path_case_fallback else {}),
            **({'owner': incoming.owner} if incoming.owner is not None else {}),
        }
        link = Link('links_to', incoming.source_id, incoming.resolution.target, detail)
        if incoming.link.form == 'mention' and not self._request.mentions:
            return _unfollowed('mention', link, position)
        return Step(position, (link,), incoming.source_id)

    def _memory_cites_in(self, record: MemoryRecord, resume: Any, examine: int) -> Expanded:
        return self._cites_in(record.id, None, resume, examine)

    def _document_cites_in(self, document: WalkDocument, resume: Any, examine: int) -> Expanded:
        target = document.item if document.item.startswith('corp_') else document.visible.id
        return self._cites_in(target, document, resume, examine)

    def _cites_in(self, target: str, document: WalkDocument | None, resume: Any, examine: int) -> Expanded:
        found, after, examined = incoming_citations(
            self._store, self._conn, target, visible_scopes=self._scopes, consent=self._consent,
            history=self._request.history, after=resume, limit=examine, examine=examine,
            documents=self._view,
        )
        return Expanded(tuple(self._citing(citation, target, document) for citation in found), max(1, examined), after)

    def _citing(self, citation, target: str, document: WalkDocument | None) -> Step:
        detail = {'edge': citation.entry['edge_id'], 'owner': citation.owner}
        if citation.reading is None and not cites_document(citation.entry):
            # Judge the same binding in either direction. History admits a
            # retired root, but cannot make its supporting citation current.
            step = self._cited(citation.memory_id, citation.owner, citation.entry, citation.key)
            return replace(step, reaches=citation.memory_id) if step.skipped is None else step
        if citation.reading is None:
            # A mirrored memory, cited through a locator into its note file.
            reading = self._citations.read(
                citation.entry['target_binding'], quote=citation.entry['target_quote'],
                edge_id=citation.entry['edge_id'],
            )
            link = Link('cites', citation.memory_id, target, _read(detail, reading))
            if reading.status in (None, 'stale'):
                return _unfollowed(reading.status or 'unresolved', link, citation.key)
            return Step(citation.key, (link,), citation.memory_id)
        if document is not None and not self._items.inside(document, citation.reading):
            return Step(citation.key)
        if citation.reading.status == 'stale':
            link = Link('cites', citation.memory_id, target, _read(detail, citation.reading))
            return _unfollowed('stale', link, citation.key)
        landed = self._items.section(citation.reading) or target
        link = Link('cites', citation.memory_id, landed, _read(detail, citation.reading))
        return Step(citation.key, (link,), citation.memory_id)

    def _first_reading(self, state: _CoCitation, entry: Mapping[str, Any], revision: int) -> _CoCitation:
        reading = self._citations.read(
            entry['target_binding'], quote=entry['target_quote'], edge_id=entry['edge_id'],
        )
        section = self._items.section(reading) if reading.status in ('current', 'modified') else None
        return replace(state, revision=revision, reading=reading, section=section)

    def _co_cites(self, record: MemoryRecord, resume: _CoCitation | None, examine: int) -> Expanded:
        """Other memories citing the same passage or section."""
        resume = resume or _CoCitation()
        own = [(owner, entry) for owner, entry in record_citations(record)
               if cites_document(entry) and not str(entry['target_id']).startswith('imp_')]
        steps: list[Step] = []
        spent = 0
        revision = self.links_revision()
        for index in range(resume.index, len(own)):
            owner, entry = own[index]
            following = _CoCitation(index + 1) if index + 1 < len(own) else None
            state = resume if index == resume.index else _CoCitation(index)
            if state.reading is None or state.revision != revision:
                state = self._first_reading(state, entry, revision)
                spent += 1
            if state.section is None:
                if spent >= examine:
                    return Expanded(tuple(steps), spent, following)
                continue
            if spent >= examine:
                return Expanded(tuple(steps), spent, state)
            found, after, examined = incoming_citations(
                self._store, self._conn, state.reading.document_id, visible_scopes=self._scopes, consent=self._consent,
                history=self._request.history, after=state.after,
                limit=examine - spent, examine=examine - spent,
                documents=self._view,
            )
            spent += examined
            steps += [self._shared_evidence(record, owner, entry, state, citation) for citation in found]
            if after is not None:
                return Expanded(tuple(steps), spent, replace(state, after=after))
            if spent >= examine:
                return Expanded(tuple(steps), spent, following)
        return Expanded(tuple(steps), spent, None)

    def _shared_evidence(self, record: MemoryRecord, owner: str, entry: Mapping[str, Any], state: _CoCitation,
                         citation) -> Step:
        """Another memory's citation, as one step when it shares this one's passage or section."""
        position = replace(state, after=citation.key)
        reading, theirs = state.reading, citation.reading
        if citation.memory_id == record.id or theirs is None or theirs.status == 'stale':
            return Step(position)
        landed = self._items.section(theirs)
        if reading.span is not None and theirs.span is not None and (
            reading.span[0] < theirs.span[1] and theirs.span[0] < reading.span[1]
        ):
            shared = 'passage'
        elif landed == state.section:
            shared = 'section'
        else:
            return Step(position)
        links = (
            Link('cites', record.id, state.section, _read({'edge': entry['edge_id'], 'owner': owner}, reading)),
            Link('cites', citation.memory_id, landed or state.section, {
                **_read({'edge': citation.entry['edge_id'], 'owner': citation.owner}, theirs),
                'shared': shared,
            }),
        )
        return Step(position, links, citation.memory_id)


@dataclass(frozen=True, slots=True)
class _Edge:
    """One kind of step out of an item: when a walk follows it, and how it expands."""

    name: str
    applies: Callable[[WalkRequest, str], bool]
    expand: Callable[[IndexGraph, Any, Any, int], Expanded]


def _outgoing(request: WalkRequest, _item: str) -> bool:
    return request.direction in ('outgoing', 'both')


def _incoming(request: WalkRequest, _item: str) -> bool:
    return request.direction in ('incoming', 'both')


def _both_ways(request: WalkRequest, _item: str) -> bool:
    return request.direction == 'both'


def _outgoing_history(request: WalkRequest, item: str) -> bool:
    return _outgoing(request, item) and request.history


def _incoming_history(request: WalkRequest, item: str) -> bool:
    return _incoming(request, item) and request.history


def _outgoing_imported(request: WalkRequest, item: str) -> bool:
    return _outgoing(request, item) and item.startswith('imp_')


def _structural(request: WalkRequest, item: str) -> bool:
    return request.structure


def _holds_headings(request: WalkRequest, item: str) -> bool:
    return request.structure and not item.startswith('corp_')


# A page consumes an item's edges in this order and its results depend on it.
_EDGES = {
    'memory': {edge.name: edge for edge in (
        _Edge('cites_out', _outgoing, IndexGraph._cites_out),
        _Edge('reasons_out', _outgoing, IndexGraph._reasons_out),
        _Edge('links_out', _outgoing, IndexGraph._memory_links),
        _Edge('passage_links_out', _outgoing_imported, IndexGraph._passage_links),
        _Edge('replaced_out', _outgoing_history, IndexGraph._replaced_out),
        _Edge('cites_in', _incoming, IndexGraph._memory_cites_in),
        _Edge('links_in', _incoming, IndexGraph._memory_links_in),
        _Edge('replaced_in', _incoming_history, IndexGraph._replaced_in),
        _Edge('co_cites', _both_ways, IndexGraph._co_cites),
    )},
    'document': {edge.name: edge for edge in (
        _Edge('links_out', _outgoing, IndexGraph._document_links),
        _Edge('structure', _structural, IndexGraph._structure),
        _Edge('contains', _holds_headings, IndexGraph._contains),
        _Edge('cites_in', _incoming, IndexGraph._document_cites_in),
        _Edge('links_in', _incoming, IndexGraph._document_links_in),
    )},
}


def restore_position(value: Any) -> Any:
    """A phase's resume position read back from JSON, where tuples arrive as lists."""
    if value is None or isinstance(value, int | str):
        return value
    return tuple(value)


def _unfollowed(reason: str, link: Link, position: Any) -> Step:
    """A link the walk counts and does not follow, kept with what it names."""
    return Step(position, (link,), skipped=reason)


def _read(detail: dict[str, Any], reading: CitationReading) -> dict[str, Any]:
    """A citation link's detail from its reading: its status, where its file
    probably moved, and the byte span of its words now."""
    detail = {**detail, 'status': reading.status}
    if reading.moved:
        detail['moved_to'] = reading.path
    if reading.span is not None:
        detail['span'] = reading.span
    return detail


__all__ = ['IndexGraph', 'restore_position']
