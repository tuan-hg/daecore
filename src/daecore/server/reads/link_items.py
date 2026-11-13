"""What one walk page may see: memories, documents and headings, and where a walk starts.

A memory is visible while its source's consent admits it; current and
retired records remain reachable, while held and pending records do not. A document is a visible file, one of its headings, or a passage.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass, replace
from typing import Any

from daecore.documents.locators import locate_citation, passage_span
from daecore.documents.outline import OutlineEntry
from daecore.documents.resolution import VisibleDocument, fold_path, resolve_fragment
from daecore.evidence_dates import ContentDate, source_date
from daecore.memory.policy import record_is_consented
from daecore.memory.records.schema import MemoryRecord
from daecore.server.reads.link_walks import WalkRequest, WalkRootError
from daecore.storage.index.citation_reading import CitationReading, IndexCitationView
from daecore.storage.index.document_reads import (
    StoredDocument,
    read_document_by_id,
    read_document_text,
)
from daecore.storage.index.link_revisions import links_revision
from daecore.storage.index.link_view import IndexLinkView

_PASSAGE_SQL = (
    'SELECT rowid, * FROM chunks WHERE id = ? AND memory_id IS NULL '
    'AND invalid_at IS NULL LIMIT 1'
)


@dataclass(frozen=True, slots=True)
class WalkDocument:
    """A visible file, or one of its headings."""

    item: str
    visible: VisibleDocument
    entry: OutlineEntry | None
    dates: ContentDate
    revision: str
    span: tuple[int, int] | None = None

    def holds(self, start: int) -> bool:
        """Whether a byte offset lies under this item: anywhere in a file, or
        within a heading's section and its subsections."""
        if self.span is not None:
            return self.span[0] <= start < self.span[1]
        return self.entry is None or self.entry.start <= start < self.entry.subtree_end


class WalkItems:
    """What the reader of one walk page may see.

    ``roots`` maps every registered workspace to its root, for resolving links.
    ``scopes`` are the workspaces and import sources whose documents the reader
    may see, and ``consent`` the snapshot the visibility of imported memory
    follows; held and erased memories never come back from the store.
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
        self.conn, self.store, self.request = conn, store, request
        self._memory_available = memory_available
        self.consent = dict(consent)
        self.scopes = tuple(scopes)
        imports = [scope for scope in self.scopes if scope not in request.workspaces]
        from daecore.memory.policy import indexed_memory_selection

        self.view = IndexLinkView(
            conn, request.workspaces, roots=roots, imports=imports, memory_selection=memory_selection,
            memory_targets=indexed_memory_selection(self.consent, current=False) if memory_available else memory_selection,
        )
        self.citations = IndexCitationView(conn, self.scopes, roots=roots, documents=self.view)
        from daecore.memory.read_facts import MemoryRead
        from daecore.retrieval.name_history import current_name_support

        self.memory_read = MemoryRead(store.database, citations=self.citations, admit=self._admit, names=current_name_support(store.database, conn))
        self.observations = {}
        self._documents: dict[str, WalkDocument | None] = {}
        self._stored: dict[str, StoredDocument | None] = {}
        self._passages: dict[str, tuple[str, str, ContentDate]] = {}
        self._passage_bounds: dict[str, tuple[int, int] | None] = {}
        self._links_revision: int | None = None

    def record(self, memory_id: str) -> MemoryRecord | None:
        if memory_id not in self.observations:
            self.observations[memory_id] = self.store.observe(memory_id)
        observation = self.observations[memory_id]
        return observation.record if observation is not None else None

    def _admit(self, record: MemoryRecord) -> bool:
        return record_is_consented(record, self.consent)

    def visible(self, memory_id: str) -> MemoryRecord | None:
        record = self.record(memory_id)
        return record if record is not None and self._admit(record) else None

    def _walkable(self, record: MemoryRecord) -> bool:
        """A visible current or retired memory, never an uncommitted winner."""
        if not self._admit(record):
            return False
        return record.pending_winner_for is None

    def memory(self, memory_id: str) -> MemoryRecord | None:
        record = self.record(memory_id)
        return record if record is not None and self._walkable(record) else None

    def document(self, item: str) -> WalkDocument | None:
        if item not in self._documents:
            self._documents[item] = self._find_document(item)
        return self._documents[item]

    def _find_document(self, item: str) -> WalkDocument | None:
        if item.startswith('corp_'):
            try:
                holder = self.document(self._passage(item))
            except WalkRootError:
                return None
            return (replace(holder, item=item, span=self._passage_bounds.get(item), dates=self._passages[item][2])
                    if holder is not None else None)
        row = self.conn.execute(
            'SELECT document_id, ordinal FROM document_outline WHERE id = ?', (item,),
        ).fetchone()
        file_id, ordinal = (str(row[0]), int(row[1])) if row is not None else (item, 0)
        placed = self.conn.execute(
            'SELECT workspace_id, source_path, recorded_at, time_basis, input_sha256_bytes FROM documents WHERE id = ?', (file_id,),
        ).fetchone()
        visible = self.view.document(str(placed[0]), str(placed[1])) if placed is not None else None
        if visible is None or visible.id != file_id:
            return None
        heading = self.view.outline_entry(visible, ordinal) if ordinal else None
        entry = heading[0] if heading is not None else None
        return WalkDocument(item, visible, entry, {'recorded_at': placed[2], 'time_basis': placed[3]}, bytes(placed[4]).hex())

    def text(self, file_id: str) -> StoredDocument | None:
        if file_id not in self._stored:
            self._stored[file_id] = read_document_by_id(
                self.conn, file_id, include_text=True, include_navigation=False,
            )
        return self._stored[file_id]

    def section(self, reading: CitationReading) -> str | None:
        """The item a citation reading lands on: the heading holding its words
        or the cited heading, else the file. Headings of one title are told
        apart by their place in the outline."""
        document = self.document(reading.document_id) if reading.document_id else None
        if document is None:
            return None
        heading = self.view.outline_entry(document.visible, reading.entry) if reading.entry is not None else None
        if heading is not None:
            return heading[1]
        return document.item

    def inside(self, document: WalkDocument, reading: CitationReading) -> bool:
        """Whether a citation of ``document``'s file lands under ``document``."""
        if document.entry is None:
            return True
        if reading.span is not None:
            return document.holds(reading.span[0])
        if reading.entry is None:
            return False
        heading = self.view.outline_entry(document.visible, reading.entry)
        return heading is not None and document.holds(heading[0].start)

    def passage(self, item: str) -> tuple[str, str, ContentDate]:
        """A passage already reached: its id, its words and its date."""
        return self._passages[item]

    def file_text(self, file_id: str) -> str | None:
        """A file's normalized text, from its stored document once that was read."""
        stored = self._stored.get(file_id)
        return stored.text if stored is not None else read_document_text(self.conn, file_id)

    def links_revision(self) -> int:
        """The watermark of what this reader may walk, read once per snapshot:
        a change the reader cannot see leaves it unchanged."""
        if self._links_revision is None:
            self._links_revision = (
                links_revision(self.conn, self.scopes, self.view.visibility)
                + self.store.database.links_revision(self.scopes)
            )
        return self._links_revision

    def root(self, spec: str) -> tuple[str, str]:
        from daecore.evidence_identity import EvidenceKind, classify

        walkable = (EvidenceKind.MEMORY, EvidenceKind.IMPORTED, EvidenceKind.DOCUMENT, EvidenceKind.CORPUS)
        if classify(spec) not in walkable:
            try:
                return self._path(spec), 'document'
            except WalkRootError as exc:
                # No file has this name, and it reads as a mistyped id rather than a path.
                if (exc.code == 'not_indexed' and spec.startswith(tuple(kind.prefix for kind in walkable))
                        and not any(character in spec for character in '/\\.')):
                    raise WalkRootError('invalid_id', 'root is not an id a read tool returned') from exc
                raise
        spec = self._exact_root(spec)
        if spec.startswith(('mem_', 'imp_')):
            record = self.visible(spec)
            if record is None or record.pending_winner_for is not None:
                raise WalkRootError('not_found', 'root is not available here')
            return spec, 'memory'
        if spec.startswith('doc_'):
            if self.document(spec) is None:
                raise WalkRootError('not_found', 'root is not available here')
            return spec, 'document'
        if self.document(spec) is None:
            raise WalkRootError('stale_id', 'root is not a current passage here')
        return spec, 'document'

    def _exact_root(self, spec: str) -> str:
        """The one id a shown or prefix id names among what this reader may
        see, including retired memory."""
        from daecore.evidence_identity import EvidenceIdentityError

        try:
            return self.resolve_reference(spec, memory_available=self._memory_available, current=False)
        except EvidenceIdentityError as exc:
            # Malformed, unknown or ambiguous: the cause's own code, as every tool reports it.
            raise WalkRootError(exc.code, str(exc) if exc.code == 'ambiguous_id' else 'root is not available here') from exc

    def resolve_reference(self, reference: str, *, memory_available: bool, current: bool | None = None) -> str:
        """Expand an inspection abbreviation only within this reader's evidence.
        Memory includes retired records unless ``current`` explicitly restricts it."""
        from daecore.evidence_identity import EvidenceKind
        from daecore.memory.policy import canonical_selection_sql
        from daecore.memory.reference import resolve_evidence_reference

        if current is None:
            current = False
        eligible, parameters = canonical_selection_sql(self.consent, current=current)
        documents, document_params = self.view.document_selection()
        memory = f'SELECT r.id FROM record_queries r WHERE {eligible}', parameters
        passages = (
            'SELECT c.id FROM chunks c JOIN documents d '
            'ON d.workspace_id=c.workspace_id AND d.source_path=c.source_path '
            'WHERE c.memory_id IS NULL AND c.invalid_at IS NULL '
            f'AND EXISTS (SELECT 1 FROM ({documents}) visible_document WHERE visible_document.id=d.id)',
            document_params,
        )
        return resolve_evidence_reference(reference, store=self.store if memory_available else None,
                                          index_conn=self.conn, selections={
            EvidenceKind.MEMORY: memory, EvidenceKind.IMPORTED: memory,
            EvidenceKind.CORPUS: passages, EvidenceKind.DOCUMENT: (documents, document_params),
        })

    def _passage(self, passage: str) -> str:
        """The heading holding an admitted passage's words, else its file."""
        from daecore.storage.index.payloads import hydrate_text_rows

        row = self.conn.execute(_PASSAGE_SQL, (passage,)).fetchone()
        rows = hydrate_text_rows(self.conn, [row]) if row is not None else []
        visible = self.view.document(str(rows[0]['workspace_id']), str(rows[0]['source_path'])) if rows else None
        if visible is None:
            raise WalkRootError('stale_id', 'root is not a current passage here')
        stored = self.text(visible.id)
        outline = stored.outline() if stored is not None else None
        body = rows[0]['content'][rows[0]['header_length']:]
        self._passages[passage] = (passage, body, source_date(rows[0]))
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
        """Exact path, unique suffix, then unique filename in selected roots."""
        import posixpath

        path, _, anchor = spec.partition('#')
        path = posixpath.normpath(path.replace('\\', '/'))
        workspaces = self.request.workspaces
        absolute = path.startswith('/') or len(path) >= 3 and path[1:3] == ':/'
        if absolute:
            located = self.view.locate(None, path)
            if located is None:
                raise WalkRootError('not_indexed', 'No indexed document matches this path in the selected workspaces.')
            workspace, path = located
            workspaces = (workspace,)
        found = []
        for kind, value, folded in (('path', path, False), ('path', fold_path(path), True),
                                     ('suffix', fold_path(path), True),
                                     ('any_file', fold_path(posixpath.basename(path)), True)):
            found = [document for workspace in workspaces
                     for document in self.view.find_documents(workspace, '', kind, (value,), case_insensitive=folded)]
            if found:
                break
        if not found:
            raise WalkRootError('not_indexed', 'No indexed document matches this path in the selected workspaces.')
        if len(found) > 1:
            raise WalkRootError(
                'ambiguous_name',
                'root matches several paths: ' + ', '.join(document.path for document in found[:3])
                + '; select one workspace or give a longer path',
            )
        if not anchor:
            return found[0].id
        landed = resolve_fragment(found[0], anchor, self.view)
        if landed is None or not landed.resolved:
            raise WalkRootError('not_found', 'root names a heading its file does not have')
        return landed.target


__all__ = ['WalkDocument', 'WalkItems']
