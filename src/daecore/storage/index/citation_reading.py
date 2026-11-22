"""Document citations read against the index: where the cited file is now and what happened to its words.

A citation's locator names a document by its scope -- a workspace, or the import
source of a mirrored note file -- and its path. Reading it finds that document;
a file missing from its path is looked for at another path of the same scope
holding exactly the normalized text of the file that was cited, and read there as
probably moved when exactly one does. Two such files, or a file moved and
edited in one change, leave the citation stale, and a file that returns to its
path recovers its citations. The locator is then judged against the document
as indexed now. A citation of an imported memory is judged inside that
memory's own words, where the document's members place them; while the document
holds no such member, as while the memory's own search update is on its way, the
citation is not judged, and a reader sees it as pending. Nothing is rewritten: the
stored locator stays as the agent wrote it. A reader who may not see the cited
scope learns nothing about it.

The index caches that judgement for every document citation of a projected
memory's body. Each writer judges the rows its change can
alter, in the transaction that makes the change: projecting a memory judges
its citations, and writing or removing a document judges every citation that
names it or was judged in it, and every citation of its scope whose cited file
had its words before or after the change, so a move is followed both ways. A
reader serves a row only while it
describes the stored citation, its document is unchanged, and the reader's
document eligibility matches.
An uncached read judges now; cache-only readers wait for projection to catch up.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from daecore.documents.identity import document_id
from daecore.documents.locators import (
    CitationStatus,
    DocumentLocator,
    locator_from_binding,
    read_locator,
)
from daecore.source_identity import is_native_source_id
from daecore.storage.index.document_reads import StoredDocument, member_place, read_document_by_id
from daecore.storage.index.document_visibility import DocumentVisibility
from daecore.storage.index.link_revisions import LINKS_MEMORY, links_changed, links_key
from daecore.storage.index.link_view import IndexLinkView


@dataclass(frozen=True, slots=True)
class CitationReading:
    """One document citation as read now.

    ``status`` is None when the cited scope is not available to the reader,
    who then learns nothing else. ``path`` is where the cited file was judged,
    and ``moved`` says it is not the path the citation names: the file
    probably moved there, which only an agent re-citing confirms. ``heading``,
    its outline ordinal ``entry`` and ``span`` place the cited words or heading
    in that file now.
    """

    status: CitationStatus | None
    document_id: str | None = None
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


def _cited_memory(target_id: str | None) -> str | None:
    """The imported memory a citation names, whose own words it is judged in; None for any other target."""
    return target_id if target_id is not None and target_id.startswith('imp_') else None


def _binding_text(binding: Mapping[str, Any]) -> str:
    """A locator binding as the cache stores and compares it."""
    return json.dumps(binding, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def citation_visibility_keys(scopes: Iterable[str], roots: Mapping[str, str] | None = None) -> dict[str, str]:
    """Compile normal-read policy keys without reading document content or rows."""
    view = IndexCitationView(None, None, roots=roots)
    return {scope: view.visibility(scope).key for scope in scopes}


class IndexCitationView:
    """Document citations as one reader may read them.

    ``visible_scopes`` are the workspaces and import sources the reader may
    see; None sees every scope, as the writers of the cache judge them. Use
    one view inside one read transaction: documents it reads are cached for
    its lifetime.
    """

    def __init__(self, conn, visible_scopes: Collection[str] | None, *,
                 roots: Mapping[str, str] | None = None, documents: IndexLinkView | None = None) -> None:
        self._conn = conn
        self._visible = frozenset(visible_scopes) if visible_scopes is not None else None
        self._stored: dict[str, StoredDocument | None] = {}
        self._statuses: dict[str, tuple | None] = {}
        self._roots, self._documents = roots or {}, documents
        self.projects = getattr(roots, 'projects', None)
        self._policies: dict[str, DocumentVisibility] = {}
        self._admitted: dict[tuple[str, str], bool] = {}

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
        """Read one stored document citation: its locator binding, quote and target.

        Given the citation's ``edge_id``, the cached judgement serves while it
        describes this locator, quote and target and its document is unchanged.
        None while the citation cannot be judged yet: its imported memory is no
        member of its file's document in search.
        """
        locator = self._locate(binding, quote)
        if locator is None:
            return NOT_AVAILABLE
        memory = _cited_memory(target_id)
        cached = self._cached(edge_id, locator, _binding_text(binding), memory) if edge_id is not None else None
        return cached if cached is not None else self._judge(locator, memory=memory)[0]

    def cached(self, binding: Mapping[str, Any], *, quote: str | None, edge_id: str,
               target_id: str | None = None) -> CitationReading | None:
        """The cached judgement alone: None when the cache holds none that
        still describes this citation, as while its memory waits to be
        projected. For a read that must never judge a document afresh."""
        locator = self._locate(binding, quote)
        if locator is None:
            return NOT_AVAILABLE
        return self._cached(edge_id, locator, _binding_text(binding), _cited_memory(target_id))

    def prefetch(self, citations: Iterable[Mapping[str, Any]]) -> None:
        """Load the visible citations' cache rows together inside this snapshot.

        Missing rows are remembered too. ``cached`` still checks each binding,
        quote and target revision; prefetch never judges source text afresh.
        """
        edges = {str(entry['edge_id']) for entry in citations
                 if 'scope' in entry['target_binding'] and self.admits_scope(entry['target_binding']['scope'])} - self._statuses.keys()
        if not edges:
            return
        rows = self._conn.execute(
            _CACHED_SQL + 'WHERE s.edge_id IN (SELECT value FROM json_each(?))',
            (json.dumps(sorted(edges)),),
        ).fetchall()
        self._statuses.update(dict.fromkeys(edges))
        self._statuses.update((str(row[0]), tuple(row)[1:]) for row in rows)

    def effective_scope(self, original: str) -> str:
        return self.projects.scope(original) if self.projects is not None else original

    def admits_scope(self, original: str) -> bool:
        return ((self.projects is None or self.projects.accessible(original))
                and (self._visible is None or self.effective_scope(original) in self._visible))

    def _locate(self, binding: Mapping[str, Any], quote: str | None) -> DocumentLocator | None:
        """The citation's locator, or None when the reader may not see its scope."""
        locator = locator_from_binding(binding, quote=quote, span=None)
        return replace(locator, scope=self.effective_scope(locator.scope)) if self.admits_scope(locator.scope) else None

    def _judge(self, locator: DocumentLocator, visibility: DocumentVisibility | None = None, *,
               memory: str | None = None) -> tuple[CitationReading | None, bytes | None]:
        """The locator judged now, and the revision of the document it was judged in.

        ``memory`` is the imported memory the citation names, which is judged only in the file the citation names
        and only inside the memory's own words there, so a citation never reads as current from words a
        neighbouring memory holds. A memory's identity includes its file, so it is never placed in another file
        of its source; a citation carried from another device names that device's file, which does not hold it
        here, and reads as stale. While search places the memory nowhere, or in a file this reader may not see,
        nothing is judged (None): its file or its own search update is still to be published, or it left its
        file and is about to be withdrawn, which the memory's own state tells.
        """
        if memory is None and is_native_source_id(locator.scope):
            raise ValueError('a citation of an imported memory is judged with the memory it names')
        visibility = visibility or self.visibility(locator.scope)
        passage = None
        if memory is not None:
            place = member_place(self._conn, memory)
            if place is None:
                return None, None
            if place[0] != document_id(locator.scope, locator.path):
                return CitationReading('stale', path=locator.path), None
            stored = self._document(place[0], visibility)
            if stored is None:
                return None, None
            passage, moved = place[1], False
        else:
            stored = self._document(document_id(locator.scope, locator.path), visibility)
            moved = stored is None
            if stored is None:
                stored = self._moved(locator.scope, locator.file_fingerprint, visibility)
                if stored is None:
                    return CitationReading('stale', path=locator.path), None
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

    def _cached(self, edge_id: str, locator: DocumentLocator, binding: str, memory: str | None) -> CitationReading | None:
        if edge_id not in self._statuses:
            row = self._conn.execute(_CACHED_SQL + 'WHERE s.edge_id = ?', (edge_id,)).fetchone()
            self._statuses[edge_id] = tuple(row)[1:] if row is not None else None
        row = self._statuses[edge_id]
        if row is None or row[0] != binding or row[1] != locator.quote or row[2] != memory:
            return None
        (status, cited, resolved, revision, heading, start, end, entry, path, now, policy,
         origin, folded_path, cited_origin, cited_path, cited_folded_path) = tuple(row)[3:]
        if status is None:
            return None
        visibility = self.visibility(locator.scope)
        if cited != document_id(locator.scope, locator.path) or policy != visibility.key:
            return None
        present = visibility.admits(cited_origin, cited_path, cited_folded_path)
        if resolved is None:
            # Judged missing: it still is unless its own file came back.
            return None if present else CitationReading(status, path=locator.path)
        if (now is None or bytes(now) != bytes(revision) or (resolved != cited and present)
                or not visibility.admits(origin, path, folded_path)):
            return None
        return CitationReading(
            status,
            document_id=resolved,
            path=path,
            moved=resolved != cited,
            heading=tuple(json.loads(heading)) if heading is not None else None,
            span=(start, end) if start is not None else None,
            entry=entry,
        )

    def _document(self, doc_id: str, visibility: DocumentVisibility) -> StoredDocument | None:
        key = doc_id, visibility.key
        if key not in self._admitted:
            eligible, params = visibility.sql()
            self._admitted[key] = self._conn.execute(
                f'SELECT 1 FROM documents WHERE id = ? AND {eligible}', (doc_id, *params),
            ).fetchone() is not None
        if not self._admitted[key]:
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


def _judged(reading: CitationReading | None, revision: bytes | None) -> tuple:
    """What a judgement stores: status, document, revision, heading, span and heading entry; nothing but the
    row itself for a citation not judged yet."""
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


def linked_citation_statuses(conn, holders, *, scopes, roots, verify):
    """Rejudge selected edges of already-served holders without consuming pending memory updates."""
    ids = [identity for identity, _, _ in holders]
    served = {row[0] for row in conn.execute(
        'SELECT memory_id FROM chunks WHERE memory_id IN (SELECT value FROM json_each(?))', (json.dumps(ids),))}
    expected = set()
    edges = set()
    for identity, scope, entries in holders:
        if identity not in served:
            continue
        citations = [(owner, entry) for owner, entry in entries
                     if entry['target_binding']['scope'] in scopes]
        expected.update(judged_statuses(conn, identity, citations, citing_scope=scope, roots=roots))
        edges.update(entry['edge_id'] for _, entry in citations)
    actual = {row for row in read_judged_statuses(conn, ids) if row[0] in edges}
    if actual == expected:
        return expected
    if verify:
        raise RuntimeError('the saved citation judgements differ from the confirmed project links')
    changed = {row[0] for row in actual ^ expected}
    conn.executemany('DELETE FROM citation_statuses WHERE edge_id=?', ((key,) for key in changed))
    conn.executemany(_INSERT_STATUS, (row for row in expected if row[0] in changed))
    for scope in {row[3] for row in expected | actual if row[0] in changed}:
        links_changed(conn, links_key(scope))
    return expected


def write_citation_statuses(
    conn, memory_id: str, citations: Sequence[tuple[str, Mapping[str, Any]]], *,
    citing_scope: str | None, fresh: bool = False, roots: Mapping[str, str] | None = None,
) -> None:
    """Make one projected memory's cached statuses exactly those of ``citations``.

    Each is its owner (``body``) and its stored entry, judged now. ``citing_scope`` is the import source of an imported memory,
    None for owned memory: whose links revision the change advances. Rows
    already held for exactly these citations are left as they are: every
    document change judges them again as it happens. Inside the caller's transaction,
    after the memory's own row. ``fresh`` is for a full projection that already
    cleared statuses and advanced their revisions in this transaction; no
    prior rows remain to read or remove.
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
    """Judge again every cached citation one document's change can alter.

    Those are the citations naming the document, and those of its scope whose
    cited file had the words it held before or holds after the change. A
    citation judged in another file than the one it names was judged there
    because that file held exactly those words, so this finds it too. Inside
    the transaction that changed the document.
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
    """Judge again every cached citation of imported memories that joined or left a document.

    A citation of an imported memory is judged by where search places that memory, which can change in another
    file than the one the citation names, as for a citation carried from another device. Inside the transaction
    that changed the placement, once the documents are written.
    """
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
    'citation_visibility_keys',
    'clear_citation_statuses',
    'delete_citation_statuses',
    'judged_statuses',
    'read_citation_status_keys',
    'read_judged_statuses',
    'refresh_citation_statuses',
    'refresh_placed_citations',
    'write_citation_statuses',
]
