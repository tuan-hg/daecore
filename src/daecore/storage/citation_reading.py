"""Document citations read against the index: where the cited file is now and what happened to its words.

A citation's locator names a document by its scope -- a workspace, or the import
source of a mirrored note file -- and its path. Reading it finds that document;
a file missing from its path is looked for at another path of the same scope
holding exactly the words of the file that was cited, and read there as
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
describes the stored citation and the document it was judged in is unchanged,
and otherwise judges now.
"""

from __future__ import annotations

import json
import time
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from daecore.documents import CitationStatus, DocumentLocator, locator_from_binding, read_locator
from daecore.storage.documents import (
    LINKS_MEMORY,
    StoredDocument,
    document_id,
    links_changed,
    links_key,
    read_document_by_id,
)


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

# The whole-file fingerprint of every text document is its outline root's
# subtree fingerprint; a records file is fingerprinted by its bytes. The
# branches are disjoint: records files have no outline. UNION ALL lets the
# LIMIT stop at two matches instead of collecting every identical file.
_MOVED_SQL = (
    'SELECT d.id FROM document_outline o JOIN documents d ON d.id = o.document_id '
    'WHERE o.ordinal = 0 AND o.subtree_fingerprint = ? AND d.workspace_id = ? '
    'UNION ALL SELECT id FROM documents '
    "WHERE workspace_id = ? AND format = 'records' AND input_sha256_bytes = ? "
    'LIMIT 2'
)
_CACHED_SQL = (
    'SELECT s.edge_id, s.locator, s.quote, s.status, s.cited_document_id, s.resolved_document_id, '
    's.target_revision, s.heading, s.span_start, s.span_end, s.heading_entry, r.source_path, r.corpus_state, '
    'r.input_sha256_bytes, EXISTS (SELECT 1 FROM documents c WHERE c.id = s.cited_document_id) '
    'FROM citation_statuses s LEFT JOIN documents r ON r.id = s.resolved_document_id '
)
_JUDGED_COLUMNS = (
    'edge_id, locator, quote, status, resolved_document_id, target_revision, heading, '
    'span_start, span_end, heading_entry, stale_since'
)


def _binding_text(binding: Mapping[str, Any]) -> str:
    """A locator binding as the cache stores and compares it."""
    return json.dumps(binding, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


class IndexCitationView:
    """Document citations as one reader may read them.

    ``visible_scopes`` are the workspaces and import sources the reader may
    see; None sees every scope, as the writers of the cache judge them. Use
    one view inside one read transaction: documents it reads are cached for
    its lifetime.
    """

    def __init__(self, conn, visible_scopes: Collection[str] | None) -> None:
        self._conn = conn
        self._visible = frozenset(visible_scopes) if visible_scopes is not None else None
        self._stored: dict[str, StoredDocument | None] = {}
        self._statuses: dict[str, tuple | None] = {}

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
            _CACHED_SQL + 'WHERE s.edge_id IN (SELECT value FROM json_each(?))', (json.dumps(sorted(edges)),),
        ).fetchall()
        self._statuses.update(dict.fromkeys(edges))
        self._statuses.update((str(row[0]), tuple(row)[1:]) for row in rows)

    def _locate(self, binding: Mapping[str, Any], quote: str | None) -> DocumentLocator | None:
        """The citation's locator, or None when the reader may not see its scope."""
        locator = locator_from_binding(binding, quote=quote, span=None)
        return locator if self._visible is None or locator.scope in self._visible else None

    def _judge(self, locator: DocumentLocator) -> tuple[CitationReading, bytes | None]:
        """The locator judged now, and the revision of the document it was judged in."""
        stored = self._document(document_id(locator.scope, locator.path))
        moved = stored is None
        if stored is None:
            stored = self._moved(locator.scope, locator.file_fingerprint)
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
            row = self._conn.execute(_CACHED_SQL + 'WHERE s.edge_id = ?', (edge_id,)).fetchone()
            self._statuses[edge_id] = tuple(row)[1:] if row is not None else None
        row = self._statuses[edge_id]
        if row is None or row[0] != binding or row[1] != locator.quote:
            return None
        status, cited, resolved, revision, heading, start, end, entry, path, state, now, present = tuple(row)[2:]
        if resolved is None:
            # Judged missing: it still is unless its own file came back.
            return None if present else CitationReading(status, path=locator.path)
        if now is None or bytes(now) != bytes(revision) or (resolved != cited and present):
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

    def _document(self, doc_id: str) -> StoredDocument | None:
        if doc_id not in self._stored:
            self._stored[doc_id] = read_document_by_id(
                self._conn, doc_id, include_text=True, include_navigation=False,
            )
        return self._stored[doc_id]

    def _moved(self, scope: str, file_fingerprint: bytes) -> StoredDocument | None:
        """The one document of the scope holding exactly the cited file's words."""
        rows = self._conn.execute(_MOVED_SQL, (file_fingerprint, scope, scope, file_fingerprint)).fetchall()
        return self._document(str(rows[0][0])) if len(rows) == 1 else None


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


def citation_status_keys(citations: Iterable[tuple[str, Mapping[str, Any]]]) -> dict[str, tuple[str, str, str | None]]:
    """What the cache holds for these citations: each edge's owner, locator and quote."""
    return {
        str(entry['edge_id']): (owner, _binding_text(entry['target_binding']), entry['target_quote'])
        for owner, entry in citations
    }


def read_citation_status_keys(conn) -> dict[str, dict[str, tuple[str, str, str | None]]]:
    """Every projected memory's cached citations, keyed as ``citation_status_keys`` keys them."""
    cached: dict[str, dict[str, tuple[str, str, str | None]]] = {}
    for memory_id, edge_id, owner, locator, quote in conn.execute(
        'SELECT memory_id, edge_id, owner, locator, quote FROM citation_statuses',
    ):
        cached.setdefault(str(memory_id), {})[str(edge_id)] = (str(owner), str(locator), quote)
    return cached


def write_citation_statuses(
    conn, memory_id: str, citations: Sequence[tuple[str, Mapping[str, Any]]], *, now: int,
    citing_scope: str | None, fresh: bool = False,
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
    before = {} if fresh else {
        str(row[0]): (row[1], (str(row[2]), str(row[3]), row[4])) for row in conn.execute(
            'SELECT edge_id, stale_since, owner, locator, quote FROM citation_statuses WHERE memory_id = ?',
            (memory_id,),
        )
    }
    if {edge: key for edge, (_since, key) in before.items()} == citation_status_keys(citations):
        return
    if not fresh:
        delete_citation_statuses(conn, memory_id)
        links_changed(conn, links_key(citing_scope))
    view = IndexCitationView(conn, None)
    rows = []
    for owner, entry in citations:
        locator = locator_from_binding(entry['target_binding'], quote=entry['target_quote'], span=None)
        reading, revision = view._judge(locator)
        rows.append((
            entry['edge_id'], memory_id, citing_scope, owner, locator.scope,
            document_id(locator.scope, locator.path), locator.file_fingerprint,
            _binding_text(entry['target_binding']), locator.quote,
            *_judged(reading, revision),
            _stale_since(reading.status, before.get(entry['edge_id'], (None, None))[0], now),
        ))
    conn.executemany(
        'INSERT INTO citation_statuses(edge_id, memory_id, citing_scope, owner, scope, cited_document_id, '
        'file_fingerprint, locator, quote, status, resolved_document_id, target_revision, heading, '
        'span_start, span_end, heading_entry, stale_since) '
        'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
        rows,
    )


def lasting_stale_citations(conn, *, since: int, selection: tuple[str, tuple]) -> tuple[int, int]:
    """How many cached citations were first seen stale at ``since`` or
    earlier and are stale still, and how many citations the cache holds, over
    the canonical population selected by the caller. Held or otherwise hidden
    records must not reappear through an older index row.

    Stale covers every citation that does not resolve here: its quoted words,
    section or file are gone, or its scope is not indexed on this machine.
    """
    selected, parameters = selection
    row = conn.execute(
        'SELECT COALESCE(SUM(s.stale_since <= ?), 0), COUNT(*) FROM citation_statuses s '
        f'WHERE EXISTS (SELECT 1 FROM ({selected}) visible WHERE visible.id=s.memory_id)',
        (since, *parameters),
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
    for edge_id, locator, quote, *stored, stale_since in rows:
        reading, revision = view._judge(locator_from_binding(json.loads(locator), quote=quote, span=None))
        judged = (*_judged(reading, revision), _stale_since(reading.status, stale_since, stamp))
        if judged != (*stored[:2], bytes(stored[2]) if stored[2] is not None else None, *stored[3:], stale_since):
            conn.execute(
                'UPDATE citation_statuses SET status = ?, resolved_document_id = ?, target_revision = ?, '
                'heading = ?, span_start = ?, span_end = ?, heading_entry = ?, stale_since = ? WHERE edge_id = ?',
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
    'lasting_stale_citations',
    'read_citation_status_keys',
    'refresh_citation_statuses',
    'write_citation_statuses',
]
