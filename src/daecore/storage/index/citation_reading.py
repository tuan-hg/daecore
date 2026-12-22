"""Document citations read against the index: where the cited file is now and what happened to its words.

The index caches each judgement for a projected memory's citations. Every writer judges again the rows its change can
alter, inside that change's transaction, so a reader can trust a row that still describes the citation and its document.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, NamedTuple

from daecore.documents.identity import document_id
from daecore.documents.locators import (
    CitationStatus,
    DocumentLocator,
    locator_from_binding,
    read_locator,
)
from daecore.documents.outline import DocumentOutline
from daecore.source_identity import is_native_source_id
from daecore.storage.index.document_reads import StoredDocument, member_place, read_document_by_id
from daecore.storage.index.document_visibility import DocumentVisibility
from daecore.storage.index.link_revisions import LINKS_MEMORY, links_changed, links_key
from daecore.storage.index.link_view import IndexLinkView


@dataclass(frozen=True, slots=True)
class CitationReading:
    """One document citation as read now. ``heading``, its outline ordinal ``entry`` and ``span`` place the cited words."""

    # None when the reader may not see the cited scope, who then learns nothing else.
    status: CitationStatus | None
    document_id: str | None = None
    # Where the cited file was judged; ``moved`` when that is not the path the citation names.
    path: str | None = None
    moved: bool = False
    heading: tuple[str, ...] | None = None
    span: tuple[int, int] | None = None
    entry: int | None = None


NOT_AVAILABLE = CitationReading(None)

_CACHED_SQL = (
    'SELECT s.edge_id, s.locator, s.quote, s.cited_memory_id, s.status, s.cited_document_id, s.resolved_document_id, '
    's.target_revision, s.heading, s.span_start, s.span_end, s.heading_entry, r.source_path, '
    'r.input_sha256_bytes, s.visibility, r.origin, r.source_path_key, '
    'c.origin, c.source_path, c.source_path_key '
    'FROM citation_statuses s LEFT JOIN documents r ON r.id = s.resolved_document_id '
    'LEFT JOIN documents c ON c.id = s.cited_document_id '
)
_JUDGED_COLUMNS = (
    'edge_id, visibility, scope, locator, quote, cited_memory_id, status, resolved_document_id, target_revision, heading, '
    'span_start, span_end, heading_entry'
)


class _CachedStatus(NamedTuple):
    """One cached judgement, with its documents as they are now, in the order ``_CACHED_SQL`` selects them."""

    locator: str
    quote: str | None
    memory: str | None
    status: CitationStatus | None
    cited: str
    resolved: str | None
    revision: bytes | None
    heading: str | None
    start: int | None
    end: int | None
    entry: int | None
    path: str | None
    revision_now: bytes | None
    visibility: str
    origin: str | None
    folded_path: str | None
    cited_origin: str | None
    cited_path: str | None
    cited_folded_path: str | None

    @property
    def unchanged(self) -> bool:
        """Whether the document it was judged in still holds the same bytes."""
        return self.revision_now is not None and bytes(self.revision_now) == bytes(self.revision)

    def reading(self) -> CitationReading:
        return CitationReading(
            self.status,
            document_id=self.resolved,
            path=self.path,
            moved=self.resolved != self.cited,
            heading=tuple(json.loads(self.heading)) if self.heading is not None else None,
            span=(self.start, self.end) if self.start is not None else None,
            entry=self.entry,
        )


def _cited_memory(target_id: str | None) -> str | None:
    """The imported memory a citation names, whose own words it is judged in; None for any other target."""
    return target_id if target_id is not None and target_id.startswith('imp_') else None


def _binding_text(binding: Mapping[str, Any]) -> str:
    """A locator binding as the cache stores and compares it."""
    return json.dumps(binding, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


class IndexCitationView:
    """Document citations as one reader may read them, inside one read transaction: documents it reads are kept.

    ``visible_scopes`` are the workspaces and import sources the request selects; None selects all, as cache writers do.
    """

    def __init__(self, conn, visible_scopes: Collection[str] | None, *,
                 roots: Mapping[str, str] | None = None, documents: IndexLinkView | None = None) -> None:
        self._conn = conn
        self._visible = frozenset(visible_scopes) if visible_scopes is not None else None
        self._stored: dict[str, StoredDocument | None] = {}
        self._statuses: dict[str, _CachedStatus | None] = {}
        self._roots, self._documents = roots or {}, documents
        self.projects = getattr(roots, 'projects', None)
        # The source files this reader's citations quote, kept by the reader that opens them.
        self.sources: Any = None
        self._policies: dict[str, DocumentVisibility] = {}
        self._admitted: dict[tuple[str, str], bool] = {}

    @property
    def conn(self):
        return self._conn

    @property
    def roots(self) -> Mapping[str, str]:
        return self._roots

    def visibility(self, scope: str) -> DocumentVisibility:
        """The same per-document admission used by written-link navigation."""
        if scope not in self._policies:
            view = self._documents
            if view is None:
                imported = is_native_source_id(scope)
                view = IndexLinkView(self._conn, () if imported else (scope,),
                                     imports=(scope,) if imported else (), roots=self._roots)
            self._policies[scope] = view.visibility(scope)
        return self._policies[scope]

    def read(
        self, binding: Mapping[str, Any], *, quote: str | None, edge_id: str | None = None,
        target_id: str | None = None,
    ) -> CitationReading | None:
        """Read one stored document citation, from the cached judgement of its ``edge_id`` while that still describes it.

        None while it cannot be judged yet: its imported memory is no member of its file's document in search.
        """
        locator = self._locate(binding, quote)
        if locator is None:
            return NOT_AVAILABLE
        memory = _cited_memory(target_id)
        cached = self._cached(edge_id, locator, _binding_text(binding), memory) if edge_id is not None else None
        return cached if cached is not None else self._judge(locator, memory=memory)[0]

    def cached(self, binding: Mapping[str, Any], *, quote: str | None, edge_id: str,
               target_id: str | None = None) -> CitationReading | None:
        """The cached judgement alone, for a read that must never judge a document afresh; None when the cache holds
        none that still describes this citation, as while its memory waits to be projected."""
        locator = self._locate(binding, quote)
        if locator is None:
            return NOT_AVAILABLE
        return self._cached(edge_id, locator, _binding_text(binding), _cited_memory(target_id))

    def cited_text(self, binding: Mapping[str, Any], *, quote: str | None,
                   reading: CitationReading) -> tuple[DocumentLocator, DocumentOutline] | None:
        """A citation's locator and the text it was judged in; None for a records file, which keeps none."""
        locator = self._locate(binding, quote)
        if locator is None or reading.document_id is None:
            return None
        stored = self._document(reading.document_id, self.visibility(locator.scope))
        outline = stored.outline() if stored is not None else None
        return None if outline is None else (locator, outline)

    def prefetch(self, citations: Iterable[Mapping[str, Any]]) -> None:
        """Load the visible citations' cache rows together, remembering the missing ones; ``cached`` still checks each."""
        edges = {str(entry['edge_id']) for entry in citations
                 if 'scope' in entry['target_binding'] and self.admits_scope(entry['target_binding']['scope'])} - self._statuses.keys()
        if not edges:
            return
        rows = self._conn.execute(
            _CACHED_SQL + 'WHERE s.edge_id IN (SELECT value FROM json_each(?))',
            (json.dumps(sorted(edges)),),
        ).fetchall()
        self._statuses.update(dict.fromkeys(edges))
        self._statuses.update((str(row[0]), _CachedStatus(*tuple(row)[1:])) for row in rows)

    def effective_scope(self, original: str) -> str:
        return self.projects.scope(original) if self.projects is not None else original

    def selects(self, original: str) -> bool:
        """Whether the request selected the scope, so that a walk may open what lies there."""
        return self._visible is None or self.effective_scope(original) in self._visible

    def admits_scope(self, original: str) -> bool:
        """Whether evidence there is judged. Any enabled project counts: memory belongs to the whole installation, so a
        selection decides which documents are searched and opened, never whether a memory's evidence stands. An import
        source counts only while the request may see it."""
        if self.projects is None:
            return self.selects(original)
        return self.projects.accessible(original) and (
            self.selects(original) or self.effective_scope(original) in self.projects.registered)

    def _locate(self, binding: Mapping[str, Any], quote: str | None) -> DocumentLocator | None:
        """The citation's locator, or None when the reader may not see its scope."""
        locator = locator_from_binding(binding, quote=quote, span=None)
        return replace(locator, scope=self.effective_scope(locator.scope)) if self.admits_scope(locator.scope) else None

    def _judge(self, locator: DocumentLocator, visibility: DocumentVisibility | None = None, *,
               memory: str | None = None) -> tuple[CitationReading | None, bytes | None]:
        """The locator judged now, and the revision of the document it was judged in."""
        if memory is None and is_native_source_id(locator.scope):
            raise ValueError('a citation of an imported memory is judged with the memory it names')
        visibility = visibility or self.visibility(locator.scope)
        if memory is not None:
            return self._judge_memory(locator, visibility, memory)
        stored = self._document(document_id(locator.scope, locator.path), visibility)
        moved = stored is None
        if moved:
            stored = self._moved(locator.scope, locator.file_fingerprint, visibility)
        if stored is None:
            return CitationReading('stale', path=locator.path), None
        return _read_in(locator, stored, moved=moved)

    def _judge_memory(self, locator: DocumentLocator, visibility: DocumentVisibility,
                      memory: str) -> tuple[CitationReading | None, bytes | None]:
        """A citation of an imported memory, judged only inside that memory's own words in the file it names, so words a
        neighbouring memory holds never keep it current. Nothing is judged while search places the memory nowhere, or in
        a file this reader may not see: an update is on its way, or the memory is about to be withdrawn."""
        place = member_place(self._conn, memory)
        if place is not None and place[0] != document_id(locator.scope, locator.path):
            # Carried from another device, it names that device's file, which does not hold the memory here.
            return CitationReading('stale', path=locator.path), None
        stored = self._document(place[0], visibility) if place is not None else None
        return (None, None) if stored is None else _read_in(locator, stored, passage=place[1])

    def _status(self, edge_id: str) -> _CachedStatus | None:
        if edge_id not in self._statuses:
            row = self._conn.execute(_CACHED_SQL + 'WHERE s.edge_id = ?', (edge_id,)).fetchone()
            self._statuses[edge_id] = _CachedStatus(*tuple(row)[1:]) if row is not None else None
        return self._statuses[edge_id]

    def _cached(self, edge_id: str, locator: DocumentLocator, binding: str, memory: str | None) -> CitationReading | None:
        row = self._status(edge_id)
        if row is None or row.status is None or (row.locator, row.quote, row.memory) != (binding, locator.quote, memory):
            return None
        visibility = self.visibility(locator.scope)
        if (row.cited, row.visibility) != (document_id(locator.scope, locator.path), visibility.key):
            return None
        present = visibility.admits(row.cited_origin, row.cited_path, row.cited_folded_path)
        if row.resolved is None:
            # Judged missing: it still is unless its own file came back.
            return None if present else CitationReading(row.status, path=locator.path)
        returned = present and row.resolved != row.cited
        if returned or not row.unchanged or not visibility.admits(row.origin, row.path, row.folded_path):
            return None
        return row.reading()

    def held_document(self, scope: str, path: str) -> str | None:
        """The id of the document at a path, when the index holds it for this reader."""
        doc_id = document_id(scope, path)
        return doc_id if self._holds(doc_id, self.visibility(scope)) else None

    def _holds(self, doc_id: str, visibility: DocumentVisibility) -> bool:
        key = doc_id, visibility.key
        if key not in self._admitted:
            eligible, params = visibility.sql()
            self._admitted[key] = self._conn.execute(
                f'SELECT 1 FROM documents WHERE id = ? AND {eligible}', (doc_id, *params),
            ).fetchone() is not None
        return self._admitted[key]

    def _document(self, doc_id: str, visibility: DocumentVisibility) -> StoredDocument | None:
        if not self._holds(doc_id, visibility):
            return None
        if doc_id not in self._stored:
            self._stored[doc_id] = read_document_by_id(
                self._conn, doc_id, include_text=True, include_navigation=False,
            )
        return self._stored[doc_id]

    def _moved(self, scope: str, file_fingerprint: bytes, visibility: DocumentVisibility) -> StoredDocument | None:
        """The one eligible file holding the cited normalized text (or record-file bytes)."""
        eligible, params = visibility.sql(alias='d')
        # Records files have no text payload, so these branches are disjoint.
        # UNION ALL stops at two admitted matches without collecting all copies.
        query = (
            'SELECT d.id FROM documents d '
            f'WHERE d.text_sha256_bytes = ? AND d.workspace_id = ? AND {eligible} '
            'UNION ALL SELECT d.id FROM documents d '
            f"WHERE d.workspace_id = ? AND d.format = 'records' AND d.input_sha256_bytes = ? AND {eligible} LIMIT 2"
        )
        rows = self._conn.execute(query, (file_fingerprint, scope, *params, scope, file_fingerprint, *params)).fetchall()
        return self._document(str(rows[0][0]), visibility) if len(rows) == 1 else None


def _read_in(locator: DocumentLocator, stored: StoredDocument, *, moved: bool = False,
             passage: tuple[int, int] | None = None) -> tuple[CitationReading, bytes]:
    """The locator judged in one stored document, and that document's revision."""
    revision = bytes.fromhex(stored.input_sha256)
    reading = read_locator(locator, stored.outline(), revision, passage=passage)
    return CitationReading(
        reading.status,
        document_id=stored.id,
        path=stored.source_path,
        moved=moved,
        heading=reading.heading,
        span=reading.span,
        entry=reading.entry,
    ), revision


def _judged(reading: CitationReading | None, revision: bytes | None) -> tuple:
    """What a judgement stores: status, document, revision, heading, span and heading entry, all empty for a citation
    not judged yet."""
    if reading is None:
        return (None,) * 7
    heading = json.dumps(list(reading.heading), ensure_ascii=False) if reading.heading is not None else None
    start, end = reading.span if reading.span is not None else (None, None)
    return reading.status, reading.document_id, revision, heading, start, end, reading.entry


def citation_status_keys(citations: Iterable[tuple[str, Mapping[str, Any]]], *, roots=None) -> dict:
    """Each edge's owner, assertion and current document eligibility."""
    view = IndexCitationView(None, None, roots=roots)
    return {
        str(entry['edge_id']): (
            owner, _binding_text(entry['target_binding']), entry['target_quote'],
            view.visibility(view.effective_scope(entry['target_binding']['scope'])).key,
            view.effective_scope(entry['target_binding']['scope']), _cited_memory(entry['target_id']),
        )
        for owner, entry in citations
    }


def read_citation_status_keys(conn, identities=None) -> dict[str, dict]:
    """Every projected memory's cached citations, keyed as ``citation_status_keys`` keys them."""
    cached: dict[str, dict] = {}
    for memory_id, edge_id, owner, locator, quote, visibility, scope, cited_memory in conn.execute(
        'SELECT memory_id, edge_id, owner, locator, quote, visibility, scope, cited_memory_id FROM citation_statuses'
        + (' WHERE memory_id IN (SELECT value FROM json_each(?))' if identities is not None else ''),
        (json.dumps(identities),) if identities is not None else (),
    ):
        cached.setdefault(str(memory_id), {})[str(edge_id)] = (
            str(owner), str(locator), quote, str(visibility), scope, cited_memory)
    return cached


_STATUS_COLUMNS = (
    'edge_id, visibility, memory_id, citing_scope, owner, scope, cited_document_id, file_fingerprint, locator, '
    'quote, status, resolved_document_id, target_revision, heading, span_start, span_end, heading_entry, '
    'cited_memory_id'
)

_INSERT_STATUS = f'INSERT INTO citation_statuses({_STATUS_COLUMNS}) VALUES ({", ".join("?" * 18)})'


def judged_statuses(conn, memory_id, citations, *, citing_scope, roots):
    view = IndexCitationView(conn, None, roots=roots)
    rows = []
    for owner, entry in citations:
        locator = locator_from_binding(entry['target_binding'], quote=entry['target_quote'], span=None)
        accessible = view.admits_scope(locator.scope)
        locator = replace(locator, scope=view.effective_scope(locator.scope))
        visibility = view.visibility(locator.scope)
        memory = _cited_memory(entry['target_id'])
        reading, revision = (view._judge(locator, visibility, memory=memory) if accessible
                             else (CitationReading('stale'), None))
        rows.append((
            entry['edge_id'], visibility.key, memory_id, citing_scope, owner, locator.scope,
            document_id(locator.scope, locator.path), locator.file_fingerprint,
            _binding_text(entry['target_binding']), locator.quote,
            *_judged(reading, revision), memory,
        ))
    return rows


def read_judged_statuses(conn, identities):
    rows = conn.execute(f'SELECT {_STATUS_COLUMNS} FROM citation_statuses '
                        'WHERE memory_id IN (SELECT value FROM json_each(?))', (json.dumps(identities),))
    return {tuple(row) for row in rows}


def _served_statuses(conn, holders, *, scopes, roots) -> tuple[set, set]:
    """The judgements the served memories among ``holders`` should hold for citations into ``scopes``, and their edges."""
    served = {row[0] for row in conn.execute(
        'SELECT memory_id FROM chunks WHERE memory_id IN (SELECT value FROM json_each(?))',
        (json.dumps([identity for identity, _, _ in holders]),))}
    expected, edges = set(), set()
    for identity, scope, entries in holders:
        if identity in served:
            citations = [(owner, entry) for owner, entry in entries if entry['target_binding']['scope'] in scopes]
            expected.update(judged_statuses(conn, identity, citations, citing_scope=scope, roots=roots))
            edges.update(entry['edge_id'] for _, entry in citations)
    return expected, edges


def linked_citation_statuses(conn, holders, *, scopes, roots, verify):
    """Rejudge selected edges of already-served holders without consuming pending memory updates."""
    expected, edges = _served_statuses(conn, holders, scopes=scopes, roots=roots)
    held = read_judged_statuses(conn, [identity for identity, _, _ in holders])
    differing = expected ^ {row for row in held if row[0] in edges}
    if not differing:
        return expected
    if verify:
        raise RuntimeError('the saved citation judgements differ from the confirmed project links')
    changed = {row[0] for row in differing}
    conn.executemany('DELETE FROM citation_statuses WHERE edge_id=?', ((key,) for key in changed))
    conn.executemany(_INSERT_STATUS, (row for row in expected if row[0] in changed))
    for scope in {row[3] for row in expected | held if row[0] in changed}:
        links_changed(conn, links_key(scope))
    return expected


def write_citation_statuses(
    conn, memory_id: str, citations: Sequence[tuple[str, Mapping[str, Any]]], *,
    citing_scope: str | None, fresh: bool = False, roots: Mapping[str, str] | None = None,
) -> None:
    """Make one projected memory's cached statuses exactly those of ``citations``, inside the caller's transaction.

    Rows already held for exactly these citations stay, since every document change judges them again. ``citing_scope``,
    None for owned memory, is whose links revision the change advances. ``fresh`` says a full projection already cleared
    the statuses and advanced their revisions in this transaction.
    """
    before = {} if fresh else {
        str(row[0]): (str(row[1]), str(row[2]), row[3], row[4], row[5], row[6]) for row in conn.execute(
            'SELECT edge_id, owner, locator, quote, visibility, scope, cited_memory_id FROM citation_statuses '
            'WHERE memory_id = ?', (memory_id,),
        )
    }
    if before == citation_status_keys(citations, roots=roots):
        return
    if not fresh:
        delete_citation_statuses(conn, memory_id)
        links_changed(conn, links_key(citing_scope))
    conn.executemany(
        _INSERT_STATUS,
        judged_statuses(conn, memory_id, citations, citing_scope=citing_scope, roots=roots),
    )


def refresh_citation_statuses(
    conn, doc_id: str, scope: str, words: Iterable[bytes | None],
) -> None:
    """Judge again every cached citation one document's change can alter, inside that change's transaction.

    Those name the document, or are of its scope and cited a file with the words it held before or holds after the
    change, so a move is followed both ways.
    """
    held = sorted({word for word in words if word is not None})
    queries = [f'SELECT {_JUDGED_COLUMNS} FROM citation_statuses WHERE cited_document_id = ?']
    if held:
        queries.append(
            f'SELECT {_JUDGED_COLUMNS} FROM citation_statuses WHERE scope = ? '
            f'AND file_fingerprint IN ({", ".join("?" for _ in held)})'
        )
    _judge_again(conn, conn.execute(' UNION '.join(queries), (doc_id, *((scope, *held) if held else ()))).fetchall())


def refresh_placed_citations(conn, memory_ids: Iterable[str]) -> None:
    """Judge again every cached citation of imported memories that joined or left a document, which can be another file
    than the one the citation names. Inside the transaction that changed the placement, once documents are written."""
    wanted = sorted(set(memory_ids))
    if wanted:
        _judge_again(conn, conn.execute(
            f'SELECT {_JUDGED_COLUMNS} FROM citation_statuses WHERE cited_memory_id IN (SELECT value FROM json_each(?))',
            (json.dumps(wanted),)).fetchall())


def _judge_again(conn, rows) -> None:
    """Update each selected cached judgement that reads differently now."""
    if not rows:
        return
    view = IndexCitationView(conn, None)
    for edge_id, visibility, effective_scope, locator, quote, memory, *stored in rows:
        reading, revision = view._judge(replace(locator_from_binding(json.loads(locator), quote=quote, span=None), scope=effective_scope),
                                        DocumentVisibility.from_key(visibility), memory=memory)
        judged = _judged(reading, revision)
        if judged != (*stored[:2], bytes(stored[2]) if stored[2] is not None else None, *stored[3:]):
            conn.execute(
                'UPDATE citation_statuses SET status = ?, resolved_document_id = ?, target_revision = ?, '
                'heading = ?, span_start = ?, span_end = ?, heading_entry = ? WHERE edge_id = ?',
                (*judged, edge_id),
            )


def delete_citation_statuses(conn, memory_id: str) -> None:
    """Remove one memory's cached statuses, advancing the links revision its readers walk."""
    _advance_citing(conn, 'WHERE memory_id = ?', (memory_id,))
    conn.execute('DELETE FROM citation_statuses WHERE memory_id = ?', (memory_id,))


def clear_citation_statuses(conn) -> None:
    """Remove every cached status, as a whole memory projection does first."""
    _advance_citing(conn, '', ())
    links_changed(conn, LINKS_MEMORY)
    conn.execute('DELETE FROM citation_statuses')


def _advance_citing(conn, where: str, parameters: tuple) -> None:
    """Advance the links revision of every citing scope the selected rows hold."""
    for (citing_scope,) in conn.execute(
        f'SELECT DISTINCT citing_scope FROM citation_statuses {where}', parameters,
    ).fetchall():
        links_changed(conn, links_key(citing_scope))


__all__ = [
    'NOT_AVAILABLE',
    'CitationReading',
    'IndexCitationView',
    'citation_status_keys',
    'clear_citation_statuses',
    'delete_citation_statuses',
    'judged_statuses',
    'read_citation_status_keys',
    'read_judged_statuses',
    'refresh_citation_statuses',
    'refresh_placed_citations',
    'write_citation_statuses',
]
