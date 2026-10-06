"""Document citations read against the index: where the cited file is now and what happened to its words.

A citation's locator names a document by its scope -- a workspace, or the import
source of a mirrored note file -- and its path. Reading it finds that document;
a file missing from its path is looked for at another path of the same scope
holding exactly the normalized text of the file that was cited, and read there as
probably moved when exactly one does. Two such files, or a file moved and
edited in one change, leave the citation stale, and a file that returns to its
path recovers its citations. The locator is then judged against the document
as indexed now. Nothing is rewritten: the stored locator stays as the agent
wrote it. A reader who may not see the cited scope learns nothing about it.

The index caches that judgement for every document citation of a projected
memory's body and active notes. Each writer judges the rows its change can
alter, in the transaction that makes the change: projecting a memory judges
its citations, and writing or removing a document judges every citation that
names it or was judged in it, and every citation of its scope whose cited file
had its words before or after the change, so a move is followed both ways. A
row keeps the time its citation was first seen stale until it recovers; a
rebuilt cache starts observing again. A reader serves a row only while it
describes the stored citation, its document is unchanged, and the reader's
document eligibility matches. Normal and history reads have separate rows.
An uncached read judges now; cache-only readers wait for projection to catch up.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from daecore.documents.identity import document_id
from daecore.documents.locators import (
    CitationStatus,
    DocumentLocator,
    locator_from_binding,
    read_locator,
)
from daecore.source_identity import is_native_source_id
from daecore.storage.index.document_state import (
    LINKS_MEMORY,
    IndexLinkView,
    StoredDocument,
    links_changed,
    links_key,
    read_document_by_id,
)
from daecore.storage.index.document_visibility import DocumentVisibility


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
    archived: bool = False
    heading: tuple[str, ...] | None = None
    span: tuple[int, int] | None = None
    entry: int | None = None


NOT_AVAILABLE = CitationReading(None)

_CACHED_SQL = (
    'SELECT s.edge_id, s.locator, s.quote, s.status, s.cited_document_id, s.resolved_document_id, '
    's.target_revision, s.heading, s.span_start, s.span_end, s.heading_entry, r.source_path, r.corpus_state, '
    'r.input_sha256_bytes, s.visibility, r.origin, r.source_path_key, '
    'c.origin, c.corpus_state, c.source_path, c.source_path_key '
    'FROM citation_statuses s LEFT JOIN documents r ON r.id = s.resolved_document_id '
    'LEFT JOIN documents c ON c.id = s.cited_document_id '
)
_JUDGED_COLUMNS = (
    'edge_id, history, visibility, locator, quote, status, resolved_document_id, target_revision, heading, '
    'span_start, span_end, heading_entry, stale_since'
)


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

    def __init__(self, conn, visible_scopes: Collection[str] | None, *, history: bool = False,
                 roots: Mapping[str, str] | None = None, documents: IndexLinkView | None = None) -> None:
        self._conn = conn
        self._visible = frozenset(visible_scopes) if visible_scopes is not None else None
        self._stored: dict[str, StoredDocument | None] = {}
        self._statuses: dict[str, tuple | None] = {}
        self._history, self._roots, self._documents = history, roots or {}, documents
        self._policies: dict[tuple[str, bool], DocumentVisibility] = {}
        self._admitted: dict[tuple[str, str], bool] = {}

    def visibility(self, scope: str, *, history: bool | None = None) -> DocumentVisibility:
        """The same per-document admission used by written-link navigation."""
        history = self._history if history is None else history
        key = scope, history
        if key not in self._policies:
            view = self._documents
            if view is None or history != self._history:
                imported = is_native_source_id(scope)
                view = IndexLinkView(self._conn, () if imported else (scope,),
                                     imports=(scope,) if imported else (), roots=self._roots, history=history)
            self._policies[key] = view.visibility(scope)
        return self._policies[key]

    def read(
        self, binding: Mapping[str, Any], *, quote: str | None, edge_id: str | None = None,
    ) -> CitationReading:
        """Read one stored document citation: its locator binding and quote.

        Given the citation's ``edge_id``, the cached judgement serves while it
        describes this locator and quote and its document is unchanged.
        """
        locator = self._locate(binding, quote)
        if locator is None:
            return NOT_AVAILABLE
        cached = self._cached(edge_id, locator, _binding_text(binding)) if edge_id is not None else None
        return cached if cached is not None else self._judge(locator)[0]

    def cached(self, binding: Mapping[str, Any], *, quote: str | None, edge_id: str) -> CitationReading | None:
        """The cached judgement alone: None when the cache holds none that
        still describes this citation, as while its memory waits to be
        projected. For a read that must never judge a document afresh."""
        locator = self._locate(binding, quote)
        if locator is None:
            return NOT_AVAILABLE
        return self._cached(edge_id, locator, _binding_text(binding))

    def prefetch(self, citations: Iterable[Mapping[str, Any]]) -> None:
        """Load the visible citations' cache rows together inside this snapshot.

        Missing rows are remembered too. ``cached`` still checks each binding,
        quote and target revision; prefetch never judges source text afresh.
        """
        edges = {str(entry['edge_id']) for entry in citations
                 if 'scope' in entry['target_binding'] and (
                     self._visible is None or entry['target_binding']['scope'] in self._visible
                 )} - self._statuses.keys()
        if not edges:
            return
        rows = self._conn.execute(
            _CACHED_SQL + 'WHERE s.history = ? AND s.edge_id IN (SELECT value FROM json_each(?))',
            (int(self._history), json.dumps(sorted(edges))),
        ).fetchall()
        self._statuses.update(dict.fromkeys(edges))
        self._statuses.update((str(row[0]), tuple(row)[1:]) for row in rows)

    def _locate(self, binding: Mapping[str, Any], quote: str | None) -> DocumentLocator | None:
        """The citation's locator, or None when the reader may not see its scope."""
        locator = locator_from_binding(binding, quote=quote, span=None)
        return locator if self._visible is None or locator.scope in self._visible else None

    def _judge(self, locator: DocumentLocator, visibility: DocumentVisibility | None = None) -> tuple[CitationReading, bytes | None]:
        """The locator judged now, and the revision of the document it was judged in."""
        visibility = visibility or self.visibility(locator.scope)
        stored = self._document(document_id(locator.scope, locator.path), visibility)
        moved = stored is None
        if stored is None:
            stored = self._moved(locator.scope, locator.file_fingerprint, visibility)
            if stored is None:
                return CitationReading('stale', path=locator.path), None
        revision = bytes.fromhex(stored.input_sha256)
        reading = read_locator(locator, stored.outline(), revision)
        return CitationReading(
            reading.status,
            document_id=stored.id,
            path=stored.source_path,
            moved=moved,
            archived=stored.corpus_state == 'sealed',
            heading=reading.heading,
            span=reading.span,
            entry=reading.entry,
        ), revision

    def _cached(self, edge_id: str, locator: DocumentLocator, binding: str) -> CitationReading | None:
        if edge_id not in self._statuses:
            row = self._conn.execute(_CACHED_SQL + 'WHERE s.edge_id = ? AND s.history = ?',
                                     (edge_id, int(self._history))).fetchone()
            self._statuses[edge_id] = tuple(row)[1:] if row is not None else None
        row = self._statuses[edge_id]
        if row is None or row[0] != binding or row[1] != locator.quote:
            return None
        (status, cited, resolved, revision, heading, start, end, entry, path, state, now, policy,
         origin, folded_path, cited_origin, cited_state, cited_path, cited_folded_path) = tuple(row)[2:]
        visibility = self.visibility(locator.scope)
        if policy != visibility.key:
            return None
        present = visibility.admits(cited_origin, cited_state, cited_path, cited_folded_path)
        if resolved is None:
            # Judged missing: it still is unless its own file came back.
            return None if present else CitationReading(status, path=locator.path)
        if (now is None or bytes(now) != bytes(revision) or (resolved != cited and present)
                or not visibility.admits(origin, state, path, folded_path)):
            return None
        return CitationReading(
            status,
            document_id=resolved,
            path=path,
            moved=resolved != cited,
            archived=state == 'sealed',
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


def _judged(reading: CitationReading, revision: bytes | None) -> tuple:
    """What a judgement stores: status, document, revision, heading, span and heading entry."""
    heading = json.dumps(list(reading.heading), ensure_ascii=False) if reading.heading is not None else None
    start, end = reading.span if reading.span is not None else (None, None)
    return reading.status, reading.document_id, revision, heading, start, end, reading.entry


def _stale_since(status: str, before: int | None, now: int) -> int | None:
    """When a stale citation was first seen stale; kept while it stays stale."""
    if status != 'stale':
        return None
    return before if before is not None else now


def citation_status_keys(citations: Iterable[tuple[str, Mapping[str, Any]]], *, roots=None) -> dict:
    """Each edge's owner, assertion and current document eligibility, for both views."""
    view = IndexCitationView(None, None, roots=roots)
    return {
        (str(entry['edge_id']), history): (
            owner, _binding_text(entry['target_binding']), entry['target_quote'],
            view.visibility(entry['target_binding']['scope'], history=bool(history)).key,
        )
        for owner, entry in citations
        for history in (0, 1)
    }


def read_citation_status_keys(conn) -> dict[str, dict]:
    """Every projected memory's cached citations, keyed as ``citation_status_keys`` keys them."""
    cached: dict[str, dict] = {}
    for memory_id, edge_id, history, owner, locator, quote, visibility in conn.execute(
        'SELECT memory_id, edge_id, history, owner, locator, quote, visibility FROM citation_statuses',
    ):
        cached.setdefault(str(memory_id), {})[(str(edge_id), int(history))] = (str(owner), str(locator), quote, str(visibility))
    return cached


def write_citation_statuses(
    conn, memory_id: str, citations: Sequence[tuple[str, Mapping[str, Any]]], *, now: int,
    citing_scope: str | None, fresh: bool = False, roots: Mapping[str, str] | None = None,
) -> None:
    """Make one projected memory's cached statuses exactly those of ``citations``.

    Each is its owner (``body`` or a note's event id) and its stored entry,
    judged now. ``citing_scope`` is the import source of an imported memory,
    None for owned memory: whose links revision the change advances. Rows
    already held for exactly these citations are left as they are: every
    document change judges them again as it happens. An edge that was stale
    and still is keeps its first observation. Inside the caller's transaction,
    after the memory's own row. ``fresh`` is for a full projection that already
    cleared statuses and advanced their revisions in this transaction; no
    prior rows remain to read or remove, and observations start here.
    """
    view = IndexCitationView(conn, None, roots=roots)
    before = {} if fresh else {
        (str(row[0]), int(row[1])): (row[2], (str(row[3]), str(row[4]), row[5], row[6])) for row in conn.execute(
            'SELECT edge_id, history, stale_since, owner, locator, quote, visibility FROM citation_statuses WHERE memory_id = ?',
            (memory_id,),
        )
    }
    if {edge: key for edge, (_since, key) in before.items()} == citation_status_keys(citations, roots=roots):
        return
    if not fresh:
        delete_citation_statuses(conn, memory_id)
        links_changed(conn, links_key(citing_scope))
    rows = []
    for owner, entry in citations:
        locator = locator_from_binding(entry['target_binding'], quote=entry['target_quote'], span=None)
        for history in (0, 1):
            visibility = view.visibility(locator.scope, history=bool(history))
            reading, revision = view._judge(locator, visibility)
            prior_since, prior_key = before.get((entry['edge_id'], history), (None, (None,) * 4))
            rows.append((
                entry['edge_id'], history, visibility.key, memory_id, citing_scope, owner, locator.scope,
                document_id(locator.scope, locator.path), locator.file_fingerprint,
                _binding_text(entry['target_binding']), locator.quote,
                *_judged(reading, revision),
                _stale_since(reading.status, prior_since if prior_key[3] == visibility.key else None, now),
            ))
    conn.executemany(
        'INSERT INTO citation_statuses(edge_id, history, visibility, memory_id, citing_scope, owner, scope, cited_document_id, '
        'file_fingerprint, locator, quote, status, resolved_document_id, target_revision, heading, '
        'span_start, span_end, heading_entry, stale_since) '
        'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
        rows,
    )


def lasting_stale_citations(conn, *, since: int, selection: tuple[str, tuple],
                           admits_scope: Callable[[str], bool],
                           roots: Mapping[str, str] | None = None) -> tuple[int, int]:
    """How many cached citations were first seen stale at ``since`` or
    earlier and are stale still, and how many citations the cache holds, over
    the canonical population selected by the caller. Held or otherwise hidden
    records must not reappear through an older index row.

    Stale covers every citation that does not resolve here: its quoted words,
    section or file are gone, or its scope is not indexed on this machine.
    A citation into a scope ``admits_scope`` refuses -- a workspace or import
    source the reader cannot access -- is neither checked nor stale: whether
    its target is present is not the reader's to learn, so it is left out
    before anything is counted, as a link read leaves it out.
    """
    selected, parameters = selection
    scopes = [row[0] for row in conn.execute('SELECT DISTINCT scope FROM citation_statuses WHERE history = 0')]
    policies = json.dumps(citation_visibility_keys([scope for scope in scopes if admits_scope(scope)], roots))
    row = conn.execute(
        'SELECT COALESCE(SUM(s.stale_since <= ?), 0), COUNT(*) FROM citation_statuses s '
        'WHERE s.history = 0 AND s.visibility = (SELECT value FROM json_each(?) WHERE key=s.scope) '
        f'AND EXISTS (SELECT 1 FROM ({selected}) visible WHERE visible.id=s.memory_id)',
        (since, policies, *parameters),
    ).fetchone()
    return int(row[0]), int(row[1])


def refresh_citation_statuses(
    conn, doc_id: str, scope: str, words: Iterable[bytes | None], *, now: int | None = None,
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
    rows = conn.execute(' UNION '.join(queries), (doc_id, *((scope, *held) if held else ()))).fetchall()
    if not rows:
        return
    stamp = int(time.time()) if now is None else now
    view = IndexCitationView(conn, None)
    for edge_id, history, visibility, locator, quote, *stored, stale_since in rows:
        reading, revision = view._judge(locator_from_binding(json.loads(locator), quote=quote, span=None),
                                        DocumentVisibility.from_key(visibility))
        judged = (*_judged(reading, revision), _stale_since(reading.status, stale_since, stamp))
        if judged != (*stored[:2], bytes(stored[2]) if stored[2] is not None else None, *stored[3:], stale_since):
            conn.execute(
                'UPDATE citation_statuses SET status = ?, resolved_document_id = ?, target_revision = ?, '
                'heading = ?, span_start = ?, span_end = ?, heading_entry = ?, stale_since = ? WHERE edge_id = ? AND history = ?',
                (*judged, edge_id, history),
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
    'lasting_stale_citations',
    'read_citation_status_keys',
    'refresh_citation_statuses',
    'write_citation_statuses',
]
