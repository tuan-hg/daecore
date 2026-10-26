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
With history, retired memories and archived documents are reachable too, and a
memory is also expanded by its correction history: what replaced it and what
it replaced.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, replace
from typing import Any

from daecore.documents.locators import locate_citation, passage_span
from daecore.documents.outline import OutlineEntry
from daecore.documents.resolution import LinkSource, VisibleDocument, resolve_fragment, resolve_link
from daecore.memory.citation_lookup import incoming_citations, reason_citation_page
from daecore.memory.index_projection import current_memory_link_page, link_revisions
from daecore.memory.policy import record_is_consented
from daecore.memory.records.citations import cites_document, record_citations
from daecore.memory.records.origin_rights import mirrored_header_length
from daecore.memory.records.schema import MemoryRecord
from daecore.server.reads.link_walks import (
    Expanded,
    Link,
    Reached,
    Step,
    WalkRequest,
    WalkRootError,
)
from daecore.storage.index.citation_reading import CitationReading, IndexCitationView
from daecore.storage.index.document_state import (
    IndexLinkView,
    StoredDocument,
    links_revision,
    read_document_by_id,
    read_document_links,
    read_document_text,
)

EXCERPT_MIN = 256
EXCERPT_MAX = 512
OUTLINE_ENTRIES = 32
_LEADING_NEWLINES = re.compile(b'\n*')
_PASSAGE_SQL = (
    'SELECT rowid, * FROM chunks WHERE id = ? AND memory_id IS NULL '
    "AND invalid_at IS NULL AND (corpus_state = 'live' OR ? = 1) LIMIT 1"
)


def excerpt(text: str) -> tuple[str, bool]:
    """A bounded opening, ending on a word whenever one fits."""
    from daecore.documents.excerpts import bounded_prefix, whole_cut

    shown = bounded_prefix(text, EXCERPT_MAX)
    if len(text) > EXCERPT_MAX and len(shown) < EXCERPT_MIN:
        # No whole word ends inside the required coverage window: cut at the bound, never
        # between a character and a mark belonging to it.
        shown = text[:whole_cut(text, EXCERPT_MAX)]
    return shown, shown != text


@dataclass(frozen=True, slots=True)
class _Document:
    """A visible file, or one of its headings."""

    item: str
    visible: VisibleDocument
    entry: OutlineEntry | None
    span: tuple[int, int] | None = None

    def holds(self, start: int) -> bool:
        """Whether a byte offset lies under this item: anywhere in a file, or
        within a heading's section and its subsections."""
        if self.span is not None:
            return self.span[0] <= start < self.span[1]
        return self.entry is None or self.entry.start <= start < self.entry.subtree_end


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
        self._conn, self._store, self._request = conn, store, request
        self._memory_available = memory_available
        self._consent = dict(consent)
        self._scopes = tuple(scopes)
        imports = [scope for scope in self._scopes if scope not in request.workspaces]
        self._view = IndexLinkView(
            conn, request.workspaces, history=request.history, roots=roots, imports=imports,
            memory_selection=memory_selection,
        )
        self._history_view = self._view if request.history else IndexLinkView(
            conn, request.workspaces, history=True, roots=roots, imports=imports,
            memory_selection=memory_selection,
        )
        self._citations = IndexCitationView(conn, self._scopes, history=request.history, roots=roots, documents=self._view)
        from daecore.memory.read_facts import MemoryRead

        self._memory_read = MemoryRead(store.backend, citations=self._citations, admit=self._admit)
        self._observations = {}
        self._documents: dict[str, _Document | None] = {}
        self._stored: dict[str, StoredDocument | None] = {}
        self._texts: dict[str, bytes | None] = {}
        self._passages: dict[str, tuple[str, str]] = {}
        self._passage_bounds: dict[str, tuple[int, int] | None] = {}
        self._links_revision: int | None = None

    # -- what the reader may see -------------------------------------------

    def _record(self, memory_id: str) -> MemoryRecord | None:
        if memory_id not in self._observations:
            self._observations[memory_id] = self._store.observe(memory_id)
        observation = self._observations[memory_id]
        return observation.record if observation is not None else None

    def _admit(self, record: MemoryRecord) -> bool:
        return record_is_consented(record, self._consent)

    def _visible(self, memory_id: str) -> MemoryRecord | None:
        record = self._record(memory_id)
        return record if record is not None and self._admit(record) else None

    def _walkable(self, record: MemoryRecord) -> bool:
        """A visible memory the walk may reach: current, or with history any
        revision a committed correction left behind."""
        if not self._admit(record):
            return False
        return record.is_current or (self._request.history and record.pending_winner_for is None)

    def _memory(self, memory_id: str) -> MemoryRecord | None:
        record = self._record(memory_id)
        return record if record is not None and self._walkable(record) else None

    def _document(self, item: str) -> _Document | None:
        if item not in self._documents:
            self._documents[item] = self._find_document(item)
        return self._documents[item]

    def _find_document(self, item: str) -> _Document | None:
        if item.startswith('corp_'):
            try:
                holder = self._document(self._passage(item))
            except WalkRootError:
                return None
            return replace(holder, item=item, span=self._passage_bounds.get(item)) if holder is not None else None
        row = self._conn.execute(
            'SELECT document_id, ordinal FROM document_outline WHERE id = ?', (item,),
        ).fetchone()
        file_id, ordinal = (str(row[0]), int(row[1])) if row is not None else (item, 0)
        placed = self._conn.execute(
            'SELECT workspace_id, source_path FROM documents WHERE id = ?', (file_id,),
        ).fetchone()
        visible = self._view.document(str(placed[0]), str(placed[1])) if placed is not None else None
        if visible is None or visible.id != file_id:
            return None
        heading = self._view.outline_entry(visible, ordinal) if ordinal else None
        entry = heading[0] if heading is not None else None
        return _Document(item, visible, entry)

    def _text(self, file_id: str) -> StoredDocument | None:
        if file_id not in self._stored:
            self._stored[file_id] = read_document_by_id(
                self._conn, file_id, include_text=True, include_navigation=False,
            )
        return self._stored[file_id]

    def _section(self, reading: CitationReading) -> str | None:
        """The item a citation reading lands on: the heading holding its words
        or the cited heading, else the file. Headings of one title are told
        apart by their place in the outline."""
        document = self._document(reading.document_id) if reading.document_id else None
        if document is None:
            return None
        heading = self._view.outline_entry(document.visible, reading.entry) if reading.entry is not None else None
        if heading is not None:
            return heading[1]
        return document.item

    def _inside(self, document: _Document, reading: CitationReading) -> bool:
        """Whether a citation of ``document``'s file lands under ``document``."""
        if document.entry is None:
            return True
        if reading.span is not None:
            return document.holds(reading.span[0])
        if reading.entry is None:
            return False
        heading = self._view.outline_entry(document.visible, reading.entry)
        return heading is not None and document.holds(heading[0].start)

    # -- the walk's questions ------------------------------------------------

    def kind(self, item: str) -> str:
        return 'memory' if item.startswith(('mem_', 'imp_')) else 'document'

    def links_revision(self) -> int:
        """The watermark of what this reader may walk, read once per snapshot:
        a change the reader cannot see leaves it unchanged."""
        if self._links_revision is None:
            self._links_revision = (
                links_revision(self._conn, self._scopes, self._view.visibility)
                + self._store.backend.links_revision(self._scopes)
            )
        return self._links_revision

    def root(self, spec: str) -> tuple[str, str]:
        from daecore.evidence_identity import EvidenceKind, classify

        if classify(spec) not in (EvidenceKind.MEMORY, EvidenceKind.IMPORTED,
                                  EvidenceKind.DOCUMENT, EvidenceKind.CORPUS):
            return self._path(spec), 'document'
        spec = self._exact_root(spec)
        if spec.startswith(('mem_', 'imp_')):
            record = self._visible(spec)
            if record is None or record.pending_winner_for is not None:
                raise WalkRootError('not_available', 'root is not available here')
            if not self._walkable(record):
                raise WalkRootError('retired', 'root is retired; walk with history to start from it')
            return spec, 'memory'
        if spec.startswith('doc_'):
            if self._document(spec) is None:
                raise WalkRootError('not_available', 'root is not available here')
            return spec, 'document'
        if self._document(spec) is None:
            raise WalkRootError('not_available', 'root is not a current passage here')
        return spec, 'document'

    def _exact_root(self, spec: str) -> str:
        """The one id a shown or prefix id names among what this reader may
        see. A retired memory still resolves, so the refusal can say to walk
        with history rather than that nothing is there."""
        from daecore.evidence_identity import AmbiguousEvidenceReference, EvidenceIdentityError

        try:
            return self.resolve_reference(spec, memory_available=self._memory_available, current=False)
        except AmbiguousEvidenceReference as exc:
            raise WalkRootError('ambiguous_root', str(exc)) from exc
        except EvidenceIdentityError as exc:
            raise WalkRootError('not_available', 'root is not available here') from exc

    def resolve_reference(self, reference: str, *, memory_available: bool, current: bool | None = None) -> str:
        """Expand an inspection abbreviation only within this reader's evidence.
        Memory is matched among current records unless the walk reaches
        history, or ``current`` says otherwise."""
        from daecore.evidence_identity import EvidenceKind
        from daecore.memory.policy import canonical_selection_sql
        from daecore.memory.reference import resolve_evidence_reference

        if current is None:
            current = not self._request.history
        eligible, parameters = canonical_selection_sql(self._consent, current=current)
        documents, document_params = self._view.document_selection()
        memory = f'SELECT r.id FROM record_queries r WHERE {eligible}', parameters
        passages = (
            'SELECT c.id FROM chunks c JOIN documents d '
            'ON d.workspace_id=c.workspace_id AND d.source_path=c.source_path '
            "WHERE c.memory_id IS NULL AND c.invalid_at IS NULL AND (c.corpus_state='live' OR ?=1) "
            f'AND EXISTS (SELECT 1 FROM ({documents}) visible_document WHERE visible_document.id=d.id)',
            (int(self._request.history), *document_params),
        )
        return resolve_evidence_reference(reference, store=self._store if memory_available else None,
                                          index_conn=self._conn, selections={
            EvidenceKind.MEMORY: memory, EvidenceKind.IMPORTED: memory,
            EvidenceKind.CORPUS: passages, EvidenceKind.DOCUMENT: (documents, document_params),
        })

    def _passage(self, passage: str) -> str:
        """The heading holding an admitted passage's words, else its file."""
        from daecore.storage.index.payloads import hydrate_text_rows

        row = self._conn.execute(_PASSAGE_SQL, (passage, int(self._request.history))).fetchone()
        rows = hydrate_text_rows(self._conn, [row]) if row is not None else []
        visible = self._view.document(str(rows[0]['workspace_id']), str(rows[0]['source_path'])) if rows else None
        if visible is None:
            raise WalkRootError('not_available', 'root is not a current passage here')
        stored = self._text(visible.id)
        outline = stored.outline() if stored is not None else None
        body = rows[0]['content'][rows[0]['header_length']:]
        self._passages[passage] = (passage, body)
        self._passage_bounds[passage] = passage_span(outline, body) if outline is not None else None
        if outline is None:
            return visible.id
        try:
            locator = locate_citation(
                outline, scope=visible.workspace_id, path=visible.path,
                near=rows[0]['content'][rows[0]['header_length']:],
            )
        except ValueError:
            return visible.id
        if locator.heading is None:
            return visible.id
        for entry, entry_id in zip(stored.entries, stored.entry_ids, strict=True):
            if entry.path == locator.heading.path and entry.duplicate == locator.heading.duplicate:
                return entry_id
        return visible.id

    def _path(self, spec: str) -> str:
        """A workspace-relative path with an optional ``#heading`` anchor."""
        path, _, anchor = spec.partition('#')
        found = [
            document for document in (self._view.document(workspace, path) for workspace in self._request.workspaces)
            if document is not None
        ]
        if not found:
            if not self._request.history and any(
                self._history_view.document(workspace, path) is not None for workspace in self._request.workspaces
            ):
                raise WalkRootError('archived', 'root is an archived file; walk with history to start from it')
            raise WalkRootError('not_available', 'root names no indexed file of the selected workspaces')
        if len(found) > 1:
            raise WalkRootError(
                'ambiguous_root',
                'root names a file in several workspaces: ' + ', '.join(document.id for document in found),
            )
        if not anchor:
            return found[0].id
        landed = resolve_fragment(found[0], anchor, self._view)
        if landed is None or not landed.resolved:
            raise WalkRootError('not_available', 'root names a heading its file does not have')
        return landed.target

    def phases(self, item: str, kind: str) -> tuple[str, ...]:
        out = self._request.direction in ('outgoing', 'both')
        into = self._request.direction in ('incoming', 'both')
        history = self._request.history
        if kind == 'memory':
            wanted = (
                ('cites_out', out), ('reasons_out', out), ('links_out', out),
                ('passage_links_out', out and item.startswith('imp_')), ('replaced_out', out and history),
                ('cites_in', into), ('links_in', into), ('replaced_in', into and history),
                ('co_cites', self._request.direction == 'both'),
            )
        else:
            structure = self._request.structure and not item.startswith('corp_')
            wanted = (
                ('links_out', out), ('structure', structure), ('contains', structure),
                ('cites_in', into), ('links_in', into),
            )
        return tuple(phase for phase, on in wanted if on)

    def expand(self, item: str, kind: str, phase: str, resume: Any, *, examine: int) -> Expanded:
        if kind == 'memory':
            record = self._memory(item)
            if record is None:
                return Expanded((), 0)
            if phase == 'cites_out':
                return self._cites_out(record, resume or 0, examine)
            if phase == 'reasons_out':
                return self._reasons_out(record, resume, examine)
            if phase == 'links_out':
                return self._memory_links(record, resume, examine)
            if phase == 'passage_links_out':
                return self._passage_links(record, resume, examine)
            if phase == 'replaced_out':
                return self._replaced_out(record, resume or 0, examine)
            if phase == 'cites_in':
                return self._cites_in(item, None, resume, examine)
            if phase == 'links_in':
                return self._links_in(item, resume, examine)
            if phase == 'replaced_in':
                return self._replaced_in(record, resume or '', examine)
            return self._co_cites(record, resume or _CoCitation(), examine)
        document = self._document(item)
        if document is None:
            return Expanded((), 0)
        if phase == 'links_out':
            return self._document_links(document, resume, examine)
        if phase == 'contains':
            return self._contains(document, resume or 0, examine)
        if phase == 'structure':
            return self._structure(document, resume or 0, examine)
        if phase == 'cites_in':
            return self._cites_in(item if item.startswith('corp_') else document.visible.id, document, resume, examine)
        return self._links_in(document, resume, examine)

    # -- expansions ----------------------------------------------------------

    @staticmethod
    def _slice(made: list, start: int, examine: int, step: Callable[[Any, int], Step]) -> Expanded:
        chunk = made[start:start + examine]
        end = start + len(chunk)
        return Expanded(
            tuple(step(value, start + offset + 1) for offset, value in enumerate(chunk)),
            len(chunk), end if end < len(made) else None,
        )

    def _cites_out(self, record: MemoryRecord, start: int, examine: int) -> Expanded:
        return self._slice(
            list(record_citations(record)), start, examine, lambda cited, position: self._cited(record.id, *cited, position),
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
            cited = self._visible(target)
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
        landed = target if target.startswith('imp_') else self._section(reading)
        if landed is None or (landed.startswith('imp_') and self._memory(landed) is None):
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

    def _placed(self, record: MemoryRecord) -> tuple[_Document, tuple[int, int]] | None:
        """The visible mirrored file an imported memory belongs to, and the
        byte range its passage takes there; None while either is unknown."""
        member = self._conn.execute(
            'SELECT document_id FROM document_members WHERE memory_id = ?', (record.id,),
        ).fetchone()
        document = self._document(str(member[0])) if member is not None else None
        stored = self._text(document.visible.id) if document is not None else None
        outline = stored.outline() if stored is not None else None
        if outline is None:
            return None
        span = passage_span(outline, record.content[mirrored_header_length(record):])
        return (document, span) if span is not None else None

    def _document_links(self, document: _Document, start: Any, examine: int) -> Expanded:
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

    def _replaced_out(self, record: MemoryRecord, start: int, examine: int) -> Expanded:
        """The memory that replaced this one, when a correction did."""
        winners = [record.superseded_by] if record.superseded_by else []
        return self._slice(winners, start, examine, lambda winner, position: self._replaced(
            record.id, winner, winner, position,
        ))

    def _replaced_in(self, record: MemoryRecord, start: str, examine: int) -> Expanded:
        """The memories this one replaced, in id order."""
        replaced = self._store.backend.predecessor_ids(record.id, after=start, limit=examine + 1, consent=self._consent)
        steps = tuple(self._replaced(predecessor, record.id, predecessor, predecessor) for predecessor in replaced[:examine])
        return Expanded(steps, len(steps), replaced[examine - 1] if len(replaced) > examine else None)

    def _replaced(self, retired: str, winner: str, reaches: str, position: int) -> Step:
        """``retired`` replaced by ``winner``, labeled a merge when the
        correction combined several memories; hidden ends are left out."""
        if self._memory(reaches) is None:
            return Step(position)
        from daecore.memory.records.succession import successor_matches

        subject = self._record(retired)
        if not successor_matches(subject, self._record(winner)):
            return Step(position)
        detail = self._store.backend.replacement_details(
            retired, winner, subject.closed_by,
        )
        return Step(position, (Link('replaced_by', retired, winner, detail),), reaches)

    def _contains(self, document: _Document, start: int, examine: int) -> Expanded:
        parent = document.entry.ordinal if document.entry is not None else 0
        children = self._view.children(document.visible, parent, after=start, limit=examine + 1)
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

    def _structure(self, document: _Document, start: int, examine: int) -> Expanded:
        if document.entry is None:
            return Expanded((), 0)
        entry = document.entry
        neighbors = [(entry.parent, 'part_of')]
        if entry.ordinal > 1:
            neighbors.append((entry.ordinal - 1, 'previous'))
        neighbors.append((entry.ordinal + 1, 'next'))
        neighbors.sort(key=lambda item: item[0])
        steps = []
        for position, (ordinal, kind) in enumerate(neighbors[start:start + examine], start + 1):
            heading = self._view.outline_entry(document.visible, ordinal)
            steps.append(Step(position) if heading is None else Step(
                position, (self._structural_link(kind, document.item, heading[1]),), heading[1],
            ))
        end = start + len(steps)
        return Expanded(tuple(steps), len(steps), end if end < len(neighbors) else None)

    def _links_in(self, document: _Document | str, resume: Any, examine: int) -> Expanded:
        target = document if isinstance(document, str) else document.item
        exact = target.startswith(('mem_', 'imp_', 'corp_'))
        found, after, examined = self._view.incoming(
            target if exact else document.visible, reference=None if exact else target,
            after=resume, examine=examine,
        )
        steps = []
        for incoming in found:
            position = (incoming.source_id, incoming.owner or '', incoming.link.ordinal)
            heading = incoming.resolution.heading
            landed = (self._document(incoming.resolution.target)
                      if incoming.resolution.target.startswith('corp_') else None)
            start = (landed.span[0] if landed is not None and landed.span is not None else
                     heading.start if heading is not None else None)
            if not exact and document.entry is not None and (start is None or not document.holds(start)):
                steps.append(Step(position))
                continue
            if incoming.owner is not None:
                record = self._memory(incoming.source_id)
                if record is None:
                    steps.append(Step(position))
                    continue
                if link_revisions(record).get(incoming.owner) != incoming.revision:
                    # Found in an earlier revision: the memory's links are
                    # pending, as its outgoing view counts them.
                    pending = Link('links_to', incoming.source_id, incoming.resolution.target, {'owner': incoming.owner})
                    steps.append(_unfollowed('pending', pending, position))
                    continue
            detail = {
                'form': incoming.link.form, 'written': incoming.link.written, 'match': incoming.resolution.match,
                **({'path_case_fallback': True} if incoming.resolution.path_case_fallback else {}),
                **({'owner': incoming.owner} if incoming.owner is not None else {}),
            }
            link = Link('links_to', incoming.source_id, incoming.resolution.target, detail)
            if incoming.link.form == 'mention' and not self._request.mentions:
                steps.append(_unfollowed('mention', link, position))
                continue
            steps.append(Step(position, (link,), incoming.source_id))
        return Expanded(tuple(steps), max(1, examined), after)

    def _cites_in(self, target: str, document: _Document | None, resume: Any, examine: int) -> Expanded:
        found, after, examined = incoming_citations(
            self._store, self._conn, target, visible_scopes=self._scopes, consent=self._consent,
            history=self._request.history, after=resume, limit=examine, examine=examine,
            documents=self._view,
        )
        steps = []
        for citation in found:
            detail = {'edge': citation.entry['edge_id'], 'owner': citation.owner}
            if citation.reading is None and not cites_document(citation.entry):
                # Judge the same binding in either direction. History admits a
                # retired root, but cannot make its supporting citation current.
                step = self._cited(citation.memory_id, citation.owner, citation.entry, citation.key)
                steps.append(replace(step, reaches=citation.memory_id) if step.skipped is None else step)
                continue
            if citation.reading is None:
                # A mirrored memory, cited through a locator into its note file.
                reading = self._citations.read(
                    citation.entry['target_binding'], quote=citation.entry['target_quote'],
                    edge_id=citation.entry['edge_id'],
                )
                link = Link('cites', citation.memory_id, target, _read(detail, reading))
                if reading.status in (None, 'stale'):
                    steps.append(_unfollowed(reading.status or 'unresolved', link, citation.key))
                    continue
                steps.append(Step(citation.key, (link,), citation.memory_id))
                continue
            if document is not None and not self._inside(document, citation.reading):
                steps.append(Step(citation.key))
                continue
            if citation.reading.status == 'stale':
                link = Link('cites', citation.memory_id, target, _read(detail, citation.reading))
                steps.append(_unfollowed('stale', link, citation.key))
                continue
            landed = self._section(citation.reading) or target
            link = Link('cites', citation.memory_id, landed, _read(detail, citation.reading))
            steps.append(Step(citation.key, (link,), citation.memory_id))
        return Expanded(tuple(steps), max(1, examined), after)

    def _co_cites(self, record: MemoryRecord, resume: _CoCitation, examine: int) -> Expanded:
        """Other memories citing the same passage or section."""
        own = [(owner, entry) for owner, entry in record_citations(record)
               if cites_document(entry) and not str(entry['target_id']).startswith('imp_')]
        steps: list[Step] = []
        spent = 0
        revision = self.links_revision()
        for index in range(resume.index, len(own)):
            owner, entry = own[index]
            state = resume if index == resume.index else _CoCitation(index)
            if state.reading is None or state.revision != revision:
                reading = self._citations.read(
                    entry['target_binding'], quote=entry['target_quote'], edge_id=entry['edge_id'],
                )
                spent += 1
                section = self._section(reading) if reading.status in ('current', 'modified') else None
                state = _CoCitation(index, state.after, revision, reading, section)
            reading, section = state.reading, state.section
            if section is None:
                if spent >= examine:
                    return Expanded(tuple(steps), spent, _CoCitation(index + 1) if index + 1 < len(own) else None)
                continue
            if spent >= examine:
                return Expanded(tuple(steps), spent, state)
            found, after, examined = incoming_citations(
                self._store, self._conn, reading.document_id, visible_scopes=self._scopes, consent=self._consent,
                history=self._request.history, after=state.after,
                limit=examine - spent, examine=examine - spent,
                documents=self._view,
            )
            spent += examined
            for citation in found:
                position = _CoCitation(index, citation.key, revision, reading, section)
                theirs = citation.reading
                if citation.memory_id == record.id or theirs is None or theirs.status == 'stale':
                    steps.append(Step(position))
                    continue
                landed = self._section(theirs)
                if reading.span is not None and theirs.span is not None and (
                    reading.span[0] < theirs.span[1] and theirs.span[0] < reading.span[1]
                ):
                    shared = 'passage'
                elif landed == section:
                    shared = 'section'
                else:
                    steps.append(Step(position))
                    continue
                links = (
                    Link('cites', record.id, section, _read({'edge': entry['edge_id'], 'owner': owner}, reading)),
                    Link('cites', citation.memory_id, landed or section, {
                        **_read({'edge': citation.entry['edge_id'], 'owner': citation.owner}, theirs),
                        'shared': shared,
                    }),
                )
                steps.append(Step(position, links, citation.memory_id))
            if after is not None:
                return Expanded(tuple(steps), spent, _CoCitation(index, after, revision, reading, section))
            if spent >= examine:
                return Expanded(tuple(steps), spent, _CoCitation(index + 1) if index + 1 < len(own) else None)
        return Expanded(tuple(steps), spent, None)

    # -- presentation --------------------------------------------------------

    def repair_for(self, link: Link) -> dict | None:
        """An inspection row's actionable body/note repair, whichever direction it faces."""
        from daecore.memory.citation_upkeep import SUPPORT_PRIORITY, citation_repair, support_state

        if link.kind != 'cites' or link.detail.get('owner') == 'correction':
            return None
        status = support_state(link.detail.get('status'), moved=bool(link.detail.get('moved_to')))
        record = self._visible(link.source)
        if status not in SUPPORT_PRIORITY or record is None or not record.is_current:
            return None
        found = next(((owner, entry) for owner, entry in record_citations(record)
                      if entry['edge_id'] == link.detail.get('edge')), None)
        return citation_repair(self._observations[record.id], *found, status) if found is not None else None

    def describe(self, item: str, kind: str) -> dict[str, Any]:
        """One item as the inspection view names it: its id and kind, for a
        document its file and heading, and for a current owned memory the
        ``citations_revision`` its citation repair needs."""
        shown: dict[str, Any] = {'id': item, 'kind': kind}
        if kind == 'memory' and self._visible(item) is not None:
            shown['memory_revision'] = self._observations[item].memory_revision
        if kind == 'memory' and item.startswith('mem_'):
            from daecore.memory.records.citations import citations_revision_for

            record = self._visible(item)
            if record is not None and record.is_current:
                shown['citations_revision'] = citations_revision_for(record)
        document = self._document(item) if kind == 'document' else None
        if document is not None:
            shown['file'] = document.visible.path
            if document.visible.archived:
                shown['archived'] = True
            if document.entry is not None:
                shown['heading'] = list(document.entry.path)
        return shown

    def present(self, reached: Reached) -> Mapping[str, Any]:
        # ``via``: the ids from its root to it, one shortest way it was found.
        shown: dict[str, Any] = {
            'id': reached.item, 'kind': reached.kind, 'depth': reached.depth, 'via': list(reached.path),
        }
        if reached.links:
            shown['links'] = [_shown_link(link) for link in reached.links]
        if reached.kind == 'memory':
            record = self._record(reached.item)
            if record is not None:
                shown['memory_revision'] = self._observations[reached.item].memory_revision
                shown.update(self._memory_read.facts(self._observations[reached.item]))
            text, cut = excerpt(record.content if record is not None else '')
            if record is not None and not record.is_current:
                shown['retired'] = True
            if record is not None and reached.item.startswith('imp_'):
                shown['workspace_id'] = record.workspace_id
        else:
            text, cut = self._document_excerpt(reached, shown)
        if text is not None:
            shown['content'] = text
        if cut:
            shown['shortened'] = True
        return shown

    def _document_excerpt(self, reached: Reached, shown: dict[str, Any]) -> tuple[str | None, bool]:
        document = self._document(reached.item)
        if document is None:
            return '', False
        shown['workspace_id'] = document.visible.workspace_id
        shown['file'] = document.visible.path
        if document.visible.archived:
            shown['archived'] = True
        if document.entry is not None:
            shown['heading'] = list(document.entry.path)
        file_id = document.visible.id
        if reached.item.startswith('corp_'):
            passage = self._passages[reached.item]
            shown['passage'] = passage[0]
            return excerpt(passage[1])
        if document.visible.format == 'records':
            return None, False
        from pathlib import PurePosixPath

        from daecore.document_formats import DOCUMENT_EXTRACTION_SUFFIXES

        if PurePosixPath(document.visible.path).suffix.lower() in DOCUMENT_EXTRACTION_SUFFIXES:
            stored = self._text(file_id)
            if stored is not None and stored.extraction is not None:
                shown['source_document'] = {
                    key: value for key, value in stored.extraction.items() if key != 'sections'
                }
                if document.entry is not None:
                    shown['source_document']['locations'] = [
                        section['location'] for section in stored.extraction['sections']
                        if section['heading'] == document.entry.title
                    ]
        if file_id not in self._texts:
            stored = self._stored.get(file_id)
            text = stored.text if stored is not None else read_document_text(self._conn, file_id)
            self._texts[file_id] = text.encode('utf-8') if text is not None else None
        raw = self._texts[file_id]
        if raw is None:
            return '', False
        cited = next((
            link.detail['span'] for link in reached.links
            if link.kind == 'cites' and link.target == reached.item and link.detail.get('span')
        ), None)
        if cited is not None:
            return raw[cited[0]:cited[1]].decode('utf-8'), False
        if self._request.structure:
            parent = document.entry.ordinal if document.entry is not None else 0
            children = [
                {'id': entry_id, 'title': entry.title}
                for entry, entry_id in self._view.children(document.visible, parent, after=0, limit=OUTLINE_ENTRIES)
            ]
            shown['outline'] = {'entries': children, 'total': self._view.child_count(document.visible, parent)}
        start, end = (
            (document.entry.heading_end, document.entry.subtree_end) if document.entry is not None else (0, len(raw))
        )
        start = _LEADING_NEWLINES.match(raw, start, end).end()
        # At most four UTF-8 bytes per character: this prefix contains enough
        # characters to decide truncation without decoding the whole section.
        stop = min(end, start + 4 * (EXCERPT_MAX + 1))
        while stop < end and raw[stop] & 0xC0 == 0x80:
            stop -= 1
        return excerpt(raw[start:stop].decode('utf-8'))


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
    if reading.archived:
        detail['archived'] = True
    if reading.span is not None:
        detail['span'] = reading.span
    return detail


def _shown_link(link: Link) -> dict[str, Any]:
    return {
        'kind': link.kind, 'from': link.source, 'to': link.target,
        **{key: value for key, value in link.detail.items() if key not in ('span', 'edge') and value is not None},
    }


__all__ = ['EXCERPT_MAX', 'EXCERPT_MIN', 'IndexGraph', 'excerpt', 'restore_position']
