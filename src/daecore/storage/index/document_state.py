"""Indexed documents: one row per indexed file, its outline, anchors and written links.

Every file the index projects has a document row keyed by a ``doc_`` id derived
from its workspace and normalized path. A text document (Markdown or plain
text) also stores its normalized text as a shared catalog payload, the name its
front matter declares, its outline entries -- the file itself at ordinal 0, then
every heading -- its anchors, and its written links with their unresolved
targets. A record file (JSON, JSON Lines, CSV, logs) is a document with no
stored text: its records are its passages. Rows are derived and rebuildable;
``storage.index.document_writers`` writes them in the same transaction as the
file's passages.

The root outline entry shares the file's ``doc_`` id, so every walk handle a
document offers -- the file and each heading -- lives in the one outline table.
``IndexLinkView`` shows one reader the documents it may see, for resolving
links when they are read.

An owned memory's body and each of its notes have their written links too,
recorded with the revision they were found in, in the transaction that
projects the memory. The status of every document citation a projected memory
makes is cached beside them and judged again by each change to a document it
can depend on, in the same transaction (see ``storage.index.citation_reading``).
"""

from __future__ import annotations

import heapq
import json
import os
import posixpath
import sys
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from itertools import groupby, islice
from typing import Literal

from daecore.documents.identity import document_id
from daecore.documents.links import PROSE_PATHS_QUALIFIED, WrittenLink
from daecore.documents.outline import DocumentOutline, OutlineAnchor, OutlineEntry
from daecore.documents.resolution import (
    LinkSource,
    Resolution,
    VisibleDocument,
    fold_path,
    id_keys,
    incoming_keys,
    link_keys,
    resolve_link,
)
from daecore.evidence_identity import (
    MINIMUM_LOOKUP_LENGTH,
    AmbiguousEvidenceReference,
    EvidenceIdentityError,
    EvidenceKind,
    parse_lookup,
    resolve,
)
from daecore.storage.index.document_visibility import DocumentVisibility

StoredFormat = Literal['markdown', 'text', 'records']
DocumentOrigin = Literal['corpus', 'imported']


@dataclass(frozen=True, slots=True)
class StoredDocument:
    """A document row with its outline, anchors and written links, and its text
    when it was asked for."""

    id: str
    workspace_id: str
    source_path: str
    format: StoredFormat
    corpus_state: str
    input_sha256: str
    text_sha256: str | None
    text_length: int | None
    declared_name: str | None
    recorded_at: str
    time_basis: str
    first_indexed_at: str
    entries: tuple[OutlineEntry, ...]
    entry_ids: tuple[str, ...]
    anchors: tuple[OutlineAnchor, ...]
    links: tuple[WrittenLink, ...]
    text: str | None = None
    extraction: dict | None = None

    def outline(self) -> DocumentOutline | None:
        """The text document read with its text; None for a records file, which keeps none."""
        if self.text is None:
            if self.format != 'records':
                raise ValueError('a text document was read without its text')
            return None
        return DocumentOutline(self.format, self.text, self.entries, self.anchors, self.links, self.declared_name)


@contextmanager
def _one_snapshot(conn, *, protect_payloads: bool):
    """Every statement of one multi-part read sees the same committed state.

    A caller already inside a transaction owns the snapshot. Otherwise the read
    opens one and ends it, and shared payloads it hydrates stay protected for
    the whole read, beginning before its first statement.
    """
    from daecore.storage.index.payloads import payloads

    with ExitStack() as stack:
        if protect_payloads:
            stack.enter_context(payloads(conn).lease())
        own = not conn.in_transaction
        if own:
            conn.execute('BEGIN')
        try:
            yield
        finally:
            if own:
                conn.rollback()


LINKS_MEMORY = 'links:memory'
"""The links revision of owned memory, which every reader walks."""
_DOCUMENT_LINKS = 'links:document:'


def links_scope(scope: str) -> str:
    """The links revision of imported memory from one import source."""
    return 'links:scope:' + scope


def links_key(citing_scope: str | None) -> str:
    """The links revision a memory's own changes advance: owned memory's, or,
    for imported memory, its import source's, which only a reader whose
    consent admits that source walks."""
    return LINKS_MEMORY if citing_scope is None else links_scope(citing_scope)


def document_links_key(scope: str, origin: str, folder: str) -> str:
    """The links revision of one folder's documents of one scope and origin:
    the units a reader's visibility admits or leaves out."""
    return _DOCUMENT_LINKS + json.dumps(
        [scope, origin, folder], ensure_ascii=False, separators=(',', ':'),
    )


def links_changed(conn, key: str) -> None:
    """Advance one links revision, inside the transaction that changed its links."""
    conn.execute(
        'INSERT INTO search_scope_revisions(scope, revision) VALUES (?, 1) '
        'ON CONFLICT(scope) DO UPDATE SET revision = revision + 1',
        (key,),
    )


def links_revision(conn, scopes, visibility) -> int:
    """A watermark of what a reader of ``scopes`` can walk: it rises when a
    document that reader may see changes, when owned memory's links, citations
    or notes do, and when those of imported memory from one of those scopes do.

    ``visibility`` gives each scope's document eligibility. Folders a nested
    workspace owns never count for its enclosing scope, so a change the reader
    cannot see leaves the watermark as it was.
    """
    keys = [LINKS_MEMORY, *(links_scope(scope) for scope in sorted(set(scopes)))]
    row = conn.execute(
        'SELECT COALESCE(sum(revision), 0) FROM search_scope_revisions '
        'WHERE scope IN (SELECT value FROM json_each(?))',
        (json.dumps(keys),),
    ).fetchone()
    total = int(row[0])
    for scope in sorted(set(scopes)):
        admitted = visibility(scope)
        # Every folder key of this scope and origin, and nothing else: the
        # folder is the one JSON string after this prefix.
        prefix = _DOCUMENT_LINKS + json.dumps(
            [scope, admitted.origin], ensure_ascii=False, separators=(',', ':'),
        )[:-1] + ',"'
        bounds = (prefix, prefix[:-1] + '#')
        if not admitted.excluded:
            total += int(conn.execute(
                'SELECT COALESCE(sum(revision), 0) FROM search_scope_revisions WHERE scope >= ? AND scope < ?',
                bounds,
            ).fetchone()[0])
            continue
        for key, revision in conn.execute(
            'SELECT scope, revision FROM search_scope_revisions WHERE scope >= ? AND scope < ?', bounds,
        ):
            folder = json.loads(key[len(_DOCUMENT_LINKS):])[2]
            if admitted.admits_folder(admitted.origin, folder):
                total += int(revision)
    return total


def _entry_from_row(row) -> OutlineEntry:
    return OutlineEntry(
        ordinal=int(row['ordinal']),
        level=int(row['level']),
        title=row['title'],
        path=tuple(json.loads(row['path'])),
        duplicate=int(row['duplicate']),
        slug=row['slug'],
        parent=row['parent_ordinal'],
        start=int(row['start_byte']),
        heading_end=int(row['heading_end_byte']),
        own_end=int(row['own_end_byte']),
        subtree_end=int(row['subtree_end_byte']),
        own_fingerprint=bytes(row['own_fingerprint']),
        body_fingerprint=bytes(row['body_fingerprint']),
        body_text_fingerprint=bytes(row['body_text_fingerprint']),
        subtree_fingerprint=bytes(row['subtree_fingerprint']),
    )


_LINK_COLUMNS = (
    'ordinal, entry, start_byte, end_byte, form, kind, written, target_kind, target, '
    'fragment, section'
)


def link_from_row(row) -> WrittenLink:
    """Build a link from a positional row whose columns follow ``_LINK_COLUMNS``."""
    return WrittenLink(
        ordinal=int(row[0]),
        entry=int(row[1]),
        start=int(row[2]),
        end=int(row[3]),
        form=row[4],
        kind=row[5],
        written=str(row[6]),
        target_kind=row[7],
        target=str(row[8]),
        fragment=row[9],
        section=row[10],
    )


def read_document_links(
    conn, doc_id: str, *, first: int, last: int | None, after: tuple[int, int] | None, limit: int,
) -> tuple[WrittenLink, ...]:
    """A bounded page of links starting in a file or passage, in byte order."""
    if limit < 1:
        raise ValueError('a link page needs a positive limit')
    rows = conn.execute(
        f'SELECT {_LINK_COLUMNS} FROM document_links WHERE document_id = ? AND start_byte >= ? '
        + ('AND start_byte < ? ' if last is not None else '')
        + ('AND (start_byte, ordinal) > (?, ?) ' if after is not None else '')
        + 'ORDER BY start_byte, ordinal LIMIT ?',
        (doc_id, first, *((last,) if last is not None else ()), *(after or ()), limit),
    ).fetchall()
    return tuple(link_from_row(row) for row in rows)


def _anchors(conn, doc_id: str) -> tuple[OutlineAnchor, ...]:
    return tuple(
        OutlineAnchor(str(anchor[0]), anchor[1], int(anchor[2]), int(anchor[3]))
        for anchor in conn.execute(
            'SELECT name, kind, ordinal, offset_byte FROM document_anchors '
            'WHERE document_id = ? ORDER BY offset_byte, ordinal, kind, name',
            (doc_id,),
        ).fetchall()
    )


def read_document_by_id(
    conn, doc_id: str, *, include_text: bool = False, include_navigation: bool = True,
) -> StoredDocument | None:
    """One document with its outline, anchors and links, all from one committed state.

    ``include_text`` also hydrates a text document's normalized text inside
    that same read, so the text and the byte ranges always belong to one
    revision of the file. Citation-only reads omit navigation: anchors and
    written links cannot affect a locator's status.
    """
    with _one_snapshot(conn, protect_payloads=include_text):
        row = conn.execute(
            'SELECT id, workspace_id, source_path, format, corpus_state, input_sha256_bytes, '
            'text_sha256_bytes, text_length, declared_name, extraction_json, recorded_at, time_basis, first_indexed_at '
            'FROM documents WHERE id = ?',
            (doc_id,),
        ).fetchone()
        if row is None:
            return None
        entry_rows = conn.execute(
            'SELECT * FROM document_outline WHERE document_id = ? ORDER BY ordinal',
            (doc_id,),
        ).fetchall()
        anchors = _anchors(conn, doc_id) if include_navigation else ()
        links = tuple(
            link_from_row(link)
            for link in conn.execute(
                f'SELECT {_LINK_COLUMNS} FROM document_links WHERE document_id = ? ORDER BY ordinal',
                (doc_id,),
            ).fetchall()
        ) if include_navigation else ()
        text = None
        if include_text and row[6] is not None:
            from daecore.storage.index.payloads import read_text_payloads

            text = read_text_payloads(conn, [bytes(row[6])])[0]
    return StoredDocument(
        id=str(row[0]),
        workspace_id=str(row[1]),
        source_path=str(row[2]),
        format=row[3],
        corpus_state=str(row[4]),
        input_sha256=bytes(row[5]).hex(),
        text_sha256=bytes(row[6]).hex() if row[6] is not None else None,
        text_length=int(row[7]) if row[7] is not None else None,
        declared_name=row[8],
        recorded_at=str(row[10]),
        time_basis=str(row[11]),
        first_indexed_at=str(row[12]),
        entries=tuple(_entry_from_row(entry) for entry in entry_rows),
        entry_ids=tuple(str(entry['id']) for entry in entry_rows),
        anchors=anchors,
        links=links,
        text=text,
        extraction=json.loads(row[9]) if row[9] is not None else None,
    )


def read_document_text(conn, doc_id: str) -> str | None:
    """Normalized text alone for an excerpt, without hydrating the outline."""
    from daecore.storage.index.payloads import read_text_payloads

    with _one_snapshot(conn, protect_payloads=True):
        row = conn.execute('SELECT text_sha256_bytes FROM documents WHERE id = ?', (doc_id,)).fetchone()
        return read_text_payloads(conn, [bytes(row[0])])[0] if row is not None and row[0] is not None else None


def _record_document_texts(conn, document: StoredDocument) -> Iterator[tuple[str, str, str]]:
    """Read complete parser units, never infer missing text from search fragments."""
    from daecore.documents.record_units import decode_record_units, record_dependency_texts
    from daecore.storage.index.payloads import read_text_payloads

    if document.format != 'records':
        raise ValueError('record text requires a records document')
    with _one_snapshot(conn, protect_payloads=True):
        row = conn.execute('SELECT record_units_ref_bytes FROM documents WHERE id=?', (document.id,)).fetchone()
        if row is None or row[0] is None:
            raise ValueError('a record document has no complete parser-unit text')
        units = decode_record_units(read_text_payloads(conn, [bytes(row[0])])[0])
        yield from record_dependency_texts(document.id, units)


def retained_document_texts(conn) -> Iterator[tuple[str, str, StoredFormat, str, str]]:
    """Complete retained source units: unit ID, document ID, format, digest, text.

    A passage without its document cannot be silently excluded. One SQL
    snapshot and shared-payload lease cover the entire traversal, including
    text documents whose exact body is stored independently of their passages.
    """
    with _one_snapshot(conn, protect_payloads=True):
        if conn.execute(
            'SELECT 1 FROM chunks c WHERE c.memory_id IS NULL AND NOT EXISTS ('
            'SELECT 1 FROM documents d WHERE d.workspace_id=c.workspace_id '
            'AND d.source_path=c.source_path) LIMIT 1',
        ).fetchone():
            raise ValueError('a retained source passage has no document')
        if conn.execute(
            'SELECT 1 FROM chunk_parents p WHERE p.memory_id IS NULL AND ('
            'NOT EXISTS (SELECT 1 FROM documents d WHERE d.workspace_id=p.workspace_id '
            'AND d.source_path=p.source_path) OR NOT EXISTS ('
            'SELECT 1 FROM chunks c WHERE c.parent_id=p.id AND c.memory_id IS NULL '
            'AND c.workspace_id=p.workspace_id AND c.source_path=p.source_path)) LIMIT 1',
        ).fetchone():
            raise ValueError('a retained source parent has no document or child group')
        for (identity,) in conn.execute('SELECT id FROM documents ORDER BY id'):
            document = read_document_by_id(conn, identity, include_text=True, include_navigation=False)
            if document is None or document.format != 'records' and document.text is None:
                raise ValueError('a retained source could not be read completely')
            units = (_record_document_texts(conn, document) if document.format == 'records'
                     else [(document.id, document.text_sha256, document.text)])
            for unit, digest, text in units:
                yield unit, document.id, document.format, digest, text


def read_document(
    conn, workspace_id: str, source_path: str, *, include_text: bool = False,
) -> StoredDocument | None:
    """One file's document, or None when the index holds none."""
    return read_document_by_id(
        conn, document_id(workspace_id, source_path), include_text=include_text,
    )


def document_membership(conn):
    """Ordered ``document:<id>`` items, one per document row."""
    return (
        f'document:{row[0]}'
        for row in conn.execute("SELECT id FROM documents WHERE origin = 'corpus' ORDER BY id")
    )


def document_payload_membership(conn):
    """Ordered document items bound to every stored value of the row, outline,
    anchors and links."""
    for row in conn.execute(
        'SELECT id, workspace_id, source_path, format, corpus_state, input_sha256_bytes, '
        'text_sha256_bytes, text_length, declared_name, source_path_key, file_name_key, file_stem_key, declared_name_key, folder_key, '
        'extraction_json, record_units_ref_bytes, recorded_at, time_basis, first_indexed_at '
        "FROM documents WHERE origin = 'corpus' ORDER BY id"
    ):
        doc_id = str(row[0])
        entries = [
            [value.hex() if isinstance(value, bytes) else value for value in entry]
            for entry in conn.execute(
                'SELECT id, ordinal, level, parent_ordinal, title, title_key, section_number, path, duplicate, slug, '
                'start_byte, heading_end_byte, own_end_byte, subtree_end_byte, own_fingerprint, '
                'body_fingerprint, body_text_fingerprint, subtree_fingerprint FROM document_outline '
                'WHERE document_id = ? ORDER BY ordinal',
                (doc_id,),
            )
        ]
        anchors = [
            list(anchor)
            for anchor in conn.execute(
                'SELECT name, kind, ordinal, offset_byte FROM document_anchors '
                'WHERE document_id = ? ORDER BY offset_byte, kind, name',
                (doc_id,),
            )
        ]
        links = [
            list(link)
            for link in conn.execute(
                f'SELECT {_LINK_COLUMNS} FROM document_links WHERE document_id = ? ORDER BY ordinal',
                (doc_id,),
            )
        ]
        payload = json.dumps(
            [
                [value.hex() if isinstance(value, bytes) else value for value in row],
                entries,
                anchors,
                links,
            ],
            ensure_ascii=False,
            separators=(',', ':'),
        )
        yield f'document:{doc_id}\x00{payload}'


def document_input_digest(conn, doc_id: str) -> str | None:
    """The parser-input digest a stored document was built from, if it is stored."""
    row = conn.execute('SELECT input_sha256_bytes FROM documents WHERE id = ?', (doc_id,)).fetchone()
    return bytes(row[0]).hex() if row is not None else None


def write_memory_links(
    conn, memory_id: str, owners: Sequence[tuple[str, str, Sequence[WrittenLink]]],
    *, citing_scope: str | None = None, fresh: bool = False,
) -> None:
    """Make one memory's local link owners exactly ``owners``: each its owner
    (``body`` or a note's event id), the revision its links were found in, and
    those links. Links follow their revision, so owners already stored at the
    same revisions are left as they are. Inside the caller's transaction.
    ``fresh`` is for a full projection that already cleared the link tables
    and advanced their revisions in this transaction; insert without rereading
    those empty rows or advancing the revision for each record again."""
    stored = set() if fresh else {(owner, revision, scope) for owner, revision, scope in conn.execute(
        'SELECT owner, revision, citing_scope FROM memory_link_owners WHERE memory_id = ?', (memory_id,),
    )}
    if stored == {(owner, revision, citing_scope) for owner, revision, _links in owners}:
        return
    if not fresh:
        delete_memory_links(conn, memory_id)
        links_changed(conn, links_key(citing_scope))
    conn.executemany(
        'INSERT INTO memory_link_owners(memory_id, owner, revision, citing_scope) VALUES (?, ?, ?, ?)',
        [(memory_id, owner, revision, citing_scope) for owner, revision, _links in owners],
    )
    conn.executemany(
        'INSERT INTO memory_links(memory_id, owner, ordinal, start_byte, end_byte, form, kind, '
        'written, target_kind, target, fragment, section) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
        [
            (
                memory_id, owner, link.ordinal, link.start, link.end, link.form, link.kind,
                link.written, link.target_kind, link.target, link.fragment, link.section,
            )
            for owner, _revision, links in owners
            for link in links
        ],
    )
    conn.executemany(
        'INSERT INTO link_keys(key, source_id, owner, ordinal) VALUES (?, ?, ?, ?)',
        [
            (key, memory_id, owner, link.ordinal)
            for owner, _revision, links in owners
            for link in links
            for key in link_keys(link, LinkSource())
        ],
    )


def delete_memory_links(conn, memory_id: str) -> None:
    scopes = conn.execute(
        'SELECT DISTINCT citing_scope FROM memory_link_owners WHERE memory_id = ?', (memory_id,),
    ).fetchall()
    conn.execute('DELETE FROM link_keys WHERE source_id = ?', (memory_id,))
    conn.execute('DELETE FROM memory_links WHERE memory_id = ?', (memory_id,))
    conn.execute('DELETE FROM memory_link_owners WHERE memory_id = ?', (memory_id,))
    for (scope,) in scopes:
        links_changed(conn, links_key(scope))


def clear_memory_links(conn) -> None:
    """Remove every memory's links, as a whole memory projection does first."""
    scopes = conn.execute('SELECT DISTINCT citing_scope FROM memory_link_owners').fetchall()
    conn.execute("DELETE FROM link_keys WHERE source_id GLOB 'mem_*' OR source_id GLOB 'imp_*'")
    conn.execute('DELETE FROM memory_links')
    conn.execute('DELETE FROM memory_link_owners')
    for (scope,) in scopes:
        links_changed(conn, links_key(scope))


def matching_memory_link_owners(conn, memory_id: str, revisions: Mapping[str, str]) -> set[str]:
    """Which requested owners have been projected at their current revision."""
    if not revisions:
        return set()
    return {str(row[0]) for row in conn.execute(
        'SELECT o.owner FROM json_each(?) wanted JOIN memory_link_owners o '
        'ON o.memory_id = ? AND o.owner = wanted.key AND o.revision = wanted.value',
        (json.dumps(revisions), memory_id),
    )}


def read_memory_links(conn, memory_id: str, owner: str, *, after: int, limit: int) -> tuple[WrittenLink, ...]:
    """One indexed owner's link page, after its revision was checked."""
    if limit < 1:
        raise ValueError('a memory link page needs a positive limit')
    rows = conn.execute(
        'SELECT ordinal, 0, start_byte, end_byte, form, kind, written, target_kind, target, fragment, section '
        'FROM memory_links WHERE memory_id = ? AND owner = ? AND ordinal > ? ORDER BY ordinal LIMIT ?',
        (memory_id, owner, after, limit),
    ).fetchall()
    return tuple(link_from_row(row) for row in rows)


def memories_writing_links(conn, owners: Sequence[tuple[str, str, str]]) -> set[str]:
    """The memories among ``owners`` whose current owner revisions write a link
    to a path, heading or name, in one read. A web address is not a link a walk
    follows, and prose paths count only once they qualify."""
    if not owners:
        return set()
    prose = '' if PROSE_PATHS_QUALIFIED else " AND l.kind <> 'prose'"
    return {str(row[0]) for row in conn.execute(
        'SELECT DISTINCT o.memory_id FROM json_each(?) wanted JOIN memory_link_owners o '
        "ON o.memory_id = json_extract(wanted.value, '$[0]') AND o.owner = json_extract(wanted.value, '$[1]') "
        "AND o.revision = json_extract(wanted.value, '$[2]') "
        'WHERE EXISTS (SELECT 1 FROM memory_links l WHERE l.memory_id = o.memory_id AND l.owner = o.owner '
        f"AND l.target_kind <> 'address'{prose})",
        (json.dumps(owners),),
    )}


def document_links_of(conn, doc_ids: Sequence[str]) -> Iterator[tuple[str, WrittenLink]]:
    """The links written in each of ``doc_ids``, each with its document, in
    document and text order."""
    with closing(conn.execute(
        f'SELECT document_id, {_LINK_COLUMNS} FROM document_links '
        'WHERE document_id IN (SELECT value FROM json_each(?)) ORDER BY document_id, ordinal',
        (json.dumps(list(doc_ids)),),
    )) as rows:
        for row in rows:
            yield str(row[0]), link_from_row(tuple(row)[1:])


def read_memory_link_revisions(conn) -> dict[str, dict[str, str]]:
    """Every projected memory's link owners and their revisions."""
    revisions: dict[str, dict[str, str]] = {}
    for memory_id, owner, revision in conn.execute(
        'SELECT memory_id, owner, revision FROM memory_link_owners',
    ):
        revisions.setdefault(str(memory_id), {})[str(owner)] = str(revision)
    return revisions


# Roots compare the way the platform's default filesystem does: Windows and
# macOS fold case, other systems do not.
_FOLD_ROOT_CASE = os.name == 'nt' or sys.platform == 'darwin'
_VISIBLE_COLUMNS = 'id, workspace_id, source_path, format, declared_name'


def _absolute_form(path: str) -> str:
    return posixpath.normpath(path.replace('\\', '/'))


def current_link_owner_sql(record_alias: str = 'rec') -> str:
    """The projected owner ``o`` still describes this canonical record payload."""
    if not record_alias.isidentifier():
        raise ValueError('invalid record alias')
    payload = f'{record_alias}.payload'
    return (
        f"((o.owner = 'body' AND o.revision = json_extract({payload}, '$.correction_revision_identity')) OR "
        f"EXISTS (SELECT 1 FROM json_each({payload}, '$.metadata.annotations') n "
        "WHERE json_extract(n.value, '$.note_id') = o.owner "
        "AND json_extract(n.value, '$.revision') = o.revision))"
    )


def incoming_memory_mentions_sql(selection: tuple[str, tuple]) -> tuple[str, tuple]:
    """A visible, uniquely named memory ``rec.id`` with a current referring owner.

    The same predicate serves population filters and batched recall hints.
    Candidate buckets narrow the lookup; full spelling, ambiguity, canonical
    eligibility and owner revision are checked before it can match.
    """
    selected, parameters = selection
    query = (
        'EXISTS (SELECT 1 FROM link_keys k JOIN memory_links l '
        'ON l.memory_id=k.source_id AND l.owner=k.owner AND l.ordinal=k.ordinal '
        'JOIN memory_link_owners o ON o.memory_id=l.memory_id AND o.owner=l.owner '
        'JOIN canonical_memory.records written ON written.id=l.memory_id '
        f"WHERE k.key='id' || char(9) || substr(rec.id,1,instr(rec.id,'_')+{MINIMUM_LOOKUP_LENGTH}) "
        "AND l.target_kind='id' AND substr(rec.id,1,length(l.target))=l.target "
        f'AND {current_link_owner_sql("written")} '
        f'AND EXISTS (SELECT 1 FROM ({selected}) source WHERE source.id=l.memory_id) '
        f'AND EXISTS (SELECT 1 FROM ({selected}) target WHERE target.id=rec.id) '
        f'AND NOT EXISTS (SELECT 1 FROM ({selected}) candidate WHERE candidate.id<>rec.id '
        "AND candidate.id>=l.target AND candidate.id<l.target || 'g'))"
    )
    return query, parameters * 3


class IndexLinkView:
    """The documents one reader may see, for resolving written links.

    ``selected`` names the reader's workspaces and ``imports`` the import
    sources its consent admits, whose mirrored note files are documents too.
    ``roots`` holds every registered workspace's root. A path belongs to the
    deepest registered root that holds it, however the link spelled it, so a
    path into a registered workspace that is not selected is unavailable
    rather than found in an enclosing selected one. Paths try exact spelling, then a unique
    case-insensitive fallback; roots compare as the platform's filesystem does. Use one view inside one read
    transaction: its lookups are cached for its lifetime.
    """

    def __init__(
        self,
        conn,
        selected: Sequence[str],
        *,
        roots: Mapping[str, str] | None = None,
        imports: Sequence[str] = (),
        fold_case: bool = _FOLD_ROOT_CASE,
        memory_selection: tuple[str, tuple] | None = None,
        memory_targets: tuple[str, tuple] | None = None,
    ) -> None:
        self._conn = conn
        self._selected = tuple(dict.fromkeys(selected))
        self._imports = frozenset(imports)
        self._visible_workspaces = frozenset(self._selected) | self._imports
        self._memory_selection = memory_selection
        self._memory_targets = memory_targets if memory_targets is not None else memory_selection
        self._fold_case = fold_case
        self._roots = {
            workspace_id: _absolute_form(root).rstrip('/')
            for workspace_id, root in (roots or {}).items()
        }
        self._compared_roots = {
            workspace_id: self._compared(root) for workspace_id, root in self._roots.items()
        }
        self._documents: dict[tuple[str, str], VisibleDocument | None] = {}
        self._case_documents: dict[tuple[str, str], tuple[VisibleDocument, ...]] = {}
        self._named_documents: dict[tuple[str, str, str, tuple[str, ...], bool], tuple[VisibleDocument, ...]] = {}
        self._admissions: dict[str, DocumentVisibility] = {}
        self._entries: dict[tuple[str, int], tuple[OutlineEntry, str] | None] = {}
        self._heading_matches: dict[tuple[str, str, str], tuple[tuple[OutlineEntry, str], ...]] = {}
        self._anchor_matches: dict[tuple[str, str], tuple[OutlineEntry, str] | None] = {}

    def _visible(self, row) -> VisibleDocument:
        return VisibleDocument(
            id=str(row[0]),
            workspace_id=str(row[1]),
            path=str(row[2]),
            format=str(row[3]),
            declared_name=row[4],
        )

    def selected(self) -> Sequence[str]:
        return self._selected

    def _owner(self, workspace_id: str, path: str) -> tuple[str, str] | None:
        """The selected workspace owning a workspace-relative path, and the path
        within it; None when the owner is not selected."""
        if workspace_id not in self._roots:
            return (workspace_id, path) if workspace_id in self._visible_workspaces else None
        located = self.locate(workspace_id, path or '.')
        if located is None:
            return None
        owner, relative = located
        return owner, '' if relative == './' else relative

    def document(self, workspace_id: str, path: str) -> VisibleDocument | None:
        key = (workspace_id, path)
        if key not in self._documents:
            found = None
            owned = self._owner(workspace_id, path)
            if owned is not None and owned[1]:
                row = self._conn.execute(
                    f'SELECT {_VISIBLE_COLUMNS} FROM documents '
                    'WHERE workspace_id = ? AND source_path = ? AND origin = ?',
                    (*owned, self._origin(owned[0])),
                ).fetchone()
                found = self._visible(row) if row is not None else None
            self._documents[key] = found
        return self._documents[key]

    def case_matches(self, workspace_id: str, path: str) -> Sequence[VisibleDocument]:
        key = (workspace_id, path)
        if key not in self._case_documents:
            owned = self._owner(workspace_id, path)
            if owned is None:
                found = ()
            else:
                eligible, params = self._admission(owned[0])
                rows = self._conn.execute(
                    f'SELECT {_VISIBLE_COLUMNS} FROM documents '
                    f'WHERE workspace_id = ? AND source_path_key = ? AND {eligible} ORDER BY source_path LIMIT 2',
                    (owned[0], fold_path(owned[1]), *params),
                ).fetchall()
                found = tuple(self._visible(row) for row in rows)
            self._case_documents[key] = found
        return self._case_documents[key]

    def _admission(self, workspace_id: str) -> tuple[str, tuple[str, ...]]:
        """Archive and nested workspace ownership, before a candidate limit."""
        return self.visibility(workspace_id).sql()

    def visibility(self, workspace_id: str) -> DocumentVisibility:
        """The shared, serializable eligibility of documents in this scope."""
        if workspace_id not in self._admissions:
            root = self._compared_roots.get(workspace_id)
            nested = tuple(sorted({other[len(root) + 1:] for other in self._compared_roots.values()
                                   if root is not None and other.startswith(root + '/')}))
            self._admissions[workspace_id] = DocumentVisibility(
                self._origin(workspace_id), self._fold_case, nested,
            )
        return self._admissions[workspace_id]

    def find_documents(
        self, workspace_id: str, folder: str, kind: str, names: Sequence[str], *, case_insensitive: bool = False,
    ) -> Sequence[VisibleDocument]:
        key = workspace_id, folder, kind, tuple(names), case_insensitive
        if key not in self._named_documents:
            rows = []
            owned = self._owner(workspace_id, folder)
            if owned is not None:
                workspace_id, folder = owned
                name_column = {'file': 'file_name_key', 'stem': 'file_stem_key', 'declared': 'declared_name_key'}[kind]
                eligible, params = self._admission(workspace_id)
                lookup = (
                    f'SELECT {_VISIBLE_COLUMNS} FROM documents '
                    f'WHERE workspace_id = ? AND folder_key = ? AND {name_column} = ? AND {eligible} '
                )
                exact_folder, bounds = '', ()
                if folder and not case_insensitive:
                    # The folder key excludes descendants; these bounds retain
                    # exact folder spelling before considering a case fallback.
                    exact_folder = 'AND source_path > ? AND source_path < ? '
                    bounds = (f'{folder}/', f'{folder}0')
                # Names are in preference order. Stop at the first visible name:
                # only a second match of that name can make the target ambiguous.
                # Each query seeks one folder/name and hydrates at most two rows.
                for name in names:
                    rows = self._conn.execute(
                        lookup + exact_folder + 'ORDER BY source_path LIMIT 2',
                        (workspace_id, fold_path(folder), name, *params, *bounds),
                    ).fetchall()
                    if rows:
                        break
            self._named_documents[key] = tuple(self._visible(row) for row in rows)
        return self._named_documents[key]

    def _compared(self, path: str) -> str:
        """A path as roots compare it: folded where the filesystem folds case."""
        return fold_path(path) if self._fold_case else path

    def _origin(self, scope: str) -> str:
        """Where the documents of a visible scope come from: an admitted import
        source's are its mirrored note files, a workspace's are indexed."""
        return 'imported' if scope in self._imports else 'corpus'

    @property
    def roots(self) -> Mapping[str, str]:
        """Every registered workspace's root, normalized."""
        return self._roots

    def locate(self, workspace_id: str | None, path: str) -> tuple[str, str] | None:
        if workspace_id is None:
            written = _absolute_form(path)
        else:
            base = self._roots.get(workspace_id)
            if base is None:
                return None
            written = _absolute_form(f'{base}/{path}')
        compared = self._compared(written)
        holder: tuple[str, str] | None = None
        for candidate, root in self._roots.items():
            root_compared = self._compared_roots[candidate]
            if compared == root_compared:
                relative = './'
            elif compared.startswith(root_compared + '/'):
                relative = written[len(root) + 1:]
            else:
                continue
            if holder is None or len(root) > len(self._roots[holder[0]]):
                holder = (candidate, relative)
        if holder is None or holder[0] not in self._visible_workspaces:
            return None
        return holder

    def outline_entry(self, document: VisibleDocument, ordinal: int) -> tuple[OutlineEntry, str] | None:
        key = document.id, ordinal
        if key not in self._entries:
            row = self._conn.execute('SELECT * FROM document_outline WHERE document_id = ? AND ordinal = ?', key).fetchone()
            self._entries[key] = (_entry_from_row(row), str(row['id'])) if row is not None else None
        return self._entries[key]

    def find_headings(self, document: VisibleDocument, kind: str, value: str) -> tuple[tuple[OutlineEntry, str], ...]:
        column = {'slug': 'slug', 'title': 'title', 'key': 'title_key', 'number': 'section_number'}[kind]
        key = document.id, kind, value
        if key not in self._heading_matches:
            rows = self._conn.execute(
                f'SELECT * FROM document_outline WHERE document_id = ? AND {column} = ? '
                'AND ordinal > 0 ORDER BY ordinal LIMIT 2', (document.id, value),
            ).fetchall()
            self._heading_matches[key] = tuple((_entry_from_row(row), str(row['id'])) for row in rows)
        return self._heading_matches[key]

    def anchor(self, document: VisibleDocument, name: str) -> tuple[OutlineEntry, str] | None:
        key = document.id, name
        if key not in self._anchor_matches:
            row = self._conn.execute(
                'SELECT o.* FROM document_anchors a JOIN document_outline o '
                'ON o.document_id = a.document_id AND o.ordinal = a.ordinal '
                'WHERE a.document_id = ? AND a.name = ? ORDER BY a.offset_byte, a.ordinal, a.kind LIMIT 1', key,
            ).fetchone()
            self._anchor_matches[key] = (_entry_from_row(row), str(row['id'])) if row is not None else None
        return self._anchor_matches[key]

    def children(self, document: VisibleDocument, parent: int, *, after: int, limit: int) -> tuple[tuple[OutlineEntry, str], ...]:
        rows = self._conn.execute(
            'SELECT * FROM document_outline WHERE document_id = ? AND parent_ordinal = ? '
            'AND ordinal > ? ORDER BY ordinal LIMIT ?', (document.id, parent, after, limit),
        ).fetchall()
        return tuple((_entry_from_row(row), str(row['id'])) for row in rows)

    def child_count(self, document: VisibleDocument, parent: int) -> int:
        return int(self._conn.execute(
            'SELECT COUNT(*) FROM document_outline WHERE document_id = ? AND parent_ordinal = ?', (document.id, parent),
        ).fetchone()[0])

    def document_selection(self) -> tuple[str, tuple]:
        """Visible file ids, for bounded lookups that must filter before paging."""
        admitted, parameters = [], []
        for scope in sorted(self._visible_workspaces):
            eligible, params = self._admission(scope)
            admitted.append(f'(workspace_id = ? AND {eligible})')
            parameters.extend((scope, *params))
        return 'SELECT id FROM documents WHERE ' + (' OR '.join(admitted) or '0'), tuple(parameters)

    def reference(self, reference: str) -> str:
        """One exact visible id, with eligibility applied before a bounded lookup.

        Memory selection comes from the attached canonical snapshot, never the
        potentially stale chunk projection. No stored text or target is changed.
        """
        parsed = parse_lookup(reference)
        documents, params = self.document_selection()
        if parsed.kind in (EvidenceKind.MEMORY, EvidenceKind.IMPORTED):
            selected, parameters = self._memory_targets or ('SELECT NULL AS id WHERE 0', ())
        elif parsed.kind is EvidenceKind.DOCUMENT:
            selected = (f'SELECT id FROM documents WHERE id IN ({documents}) UNION '
                        f'SELECT id FROM document_outline WHERE document_id IN ({documents})')
            parameters = (*params, *params)
        elif parsed.kind is EvidenceKind.CORPUS:
            selected = (
                'SELECT c.id FROM chunks c JOIN documents d '
                'ON d.workspace_id=c.workspace_id AND d.source_path=c.source_path '
                'WHERE c.memory_id IS NULL AND c.invalid_at IS NULL '
                f'AND d.id IN ({documents})'
            )
            parameters = params
        else:
            raise EvidenceIdentityError('this id kind is not a link target')
        upper = parsed.text[:-1] + chr(ord(parsed.text[-1]) + 1)
        matches = self._conn.execute(
            f'SELECT id FROM ({selected}) WHERE id >= ? AND id < ? ORDER BY id LIMIT 6',
            (*parameters, parsed.text, upper),
        ).fetchall()
        return resolve(parsed.text, (str(row[0]) for row in matches), operation='link resolution')

    def resolve_id(self, reference: str) -> Resolution:
        """A mention's exact target; unknown or hidden targets contribute nothing."""
        try:
            target = self.reference(reference)
        except AmbiguousEvidenceReference:
            return Resolution(counted=True, reason='ambiguous')
        except EvidenceIdentityError:
            return Resolution(counted=False)
        if target.startswith('corp_'):
            placed = self._conn.execute('SELECT workspace_id, source_path FROM chunks WHERE id=?', (target,)).fetchone()
            document = self.document(str(placed[0]), str(placed[1])) if placed is not None else None
            return Resolution(counted=True, target=target, document=document, match='exact')
        if not target.startswith('doc_'):
            return Resolution(counted=True, target=target, match='exact')
        row = self._conn.execute(
            'SELECT document_id, ordinal FROM document_outline WHERE id = ?', (target,),
        ).fetchone()
        file_id, ordinal = (str(row[0]), int(row[1])) if row is not None else (target, 0)
        placed = self._conn.execute(
            'SELECT workspace_id, source_path FROM documents WHERE id = ?', (file_id,),
        ).fetchone()
        document = self.document(str(placed[0]), str(placed[1])) if placed is not None else None
        if document is None:
            return Resolution(counted=False)
        heading = self.outline_entry(document, ordinal) if ordinal else None
        return Resolution(counted=True, target=target, document=document,
                          heading=heading[0] if heading else None, match='exact')

    def incoming(
        self,
        document: VisibleDocument | str,
        *,
        examine: int,
        after: LinkPosition | None = None,
        reference: str | None = None,
    ) -> tuple[tuple[IncomingLink, ...], LinkPosition | None, int]:
        """The written links that land on ``document`` for this reader, after
        ``after`` in source order, examining at most ``examine`` candidates;
        the position the next page resumes after (None when the candidates
        are exhausted); and how many candidates were examined.

        The keys stored beside each link find the candidates; each is then
        resolved forward exactly as its reader would, so incoming links always
        agree with outgoing ones. A link from a document the reader may not see
        is never returned. A memory's links are returned with the revision they
        were found in: whether that memory and revision are current is the
        caller's to judge against the store.
        """
        if examine < 1:
            raise ValueError('incoming examination allowance must be positive')
        keys = (id_keys(document) if isinstance(document, str) else
                incoming_keys(document, self._roots, fold_case=self._fold_case))
        if reference is not None:
            keys = tuple(dict.fromkeys((*keys, *id_keys(reference))))
        # A link from a document the reader may not see is left out before the
        # page is cut, so it costs the reader nothing; a memory's links are
        # every reader's, and whether the memory is current is the caller's.
        memory_sql, memory_params = self._memory_selection or ('', ())
        document_sql, admission_params = self.document_selection()
        admission = (
            f" AND (source_id NOT GLOB 'doc_*' OR EXISTS (SELECT 1 FROM ({document_sql}) visible_document "
            + 'WHERE visible_document.id = link_keys.source_id))'
            + (f" AND (source_id GLOB 'doc_*' OR EXISTS (SELECT 1 FROM ({memory_sql}) visible_memory "
               'WHERE visible_memory.id = link_keys.source_id))' if memory_sql else '')
            + (' AND (source_id, owner, ordinal) > (?, ?, ?)' if after is not None else '')
            + ' ORDER BY source_id, owner, ordinal LIMIT ?'
        )
        query = 'SELECT source_id, owner, ordinal FROM link_keys WHERE key = ?' + admission
        # Each key seeks an already ordered range. Bound every read before
        # merging duplicate candidates; never sort the file's entire fan-in.
        pages = [
            [tuple(row) for row in self._conn.execute(query, (
                key, *admission_params, *memory_params, *(after or ()), examine,
            ))]
            for key in keys
        ]
        if not isinstance(document, str):
            # A file/heading walk includes exact id mentions of its members.
            # Keep the candidate ranges in SQL and hydrate only this page.
            targets = (
                'SELECT id FROM document_outline WHERE document_id=? UNION SELECT ? AS id UNION '
                'SELECT id FROM chunks WHERE workspace_id=? AND source_path=? AND memory_id IS NULL '
                'AND invalid_at IS NULL'
            )
            bucket = f"'id' || char(9) || substr(id, 1, instr(id, '_') + {MINIMUM_LOOKUP_LENGTH})"
            pages.append([tuple(row) for row in self._conn.execute(
                'SELECT source_id, owner, ordinal FROM link_keys WHERE key IN ('
                f'SELECT {bucket} FROM ({targets}))' + admission,
                (document.id, document.id, document.workspace_id, document.path,
                 *admission_params, *memory_params, *(after or ()), examine),
            )])
        rows = list(islice((row for row, _ in groupby(heapq.merge(*pages))), examine))
        found: list[IncomingLink] = []
        examined: LinkPosition | None = None
        for source_id, owner, ordinal in rows:
            position = (str(source_id), str(owner), int(ordinal))
            confirmed = self._confirmed(document, *position)
            if confirmed is not None:
                found.append(confirmed)
            examined = position
        return tuple(found), examined if len(rows) == examine else None, len(rows)

    def _confirmed(
        self, document: VisibleDocument | str, source_id: str, owner: str, ordinal: int,
    ) -> IncomingLink | None:
        """One candidate link, when this reader resolves it to ``document``."""
        if source_id.startswith('doc_'):
            row = self._conn.execute(
                'SELECT workspace_id, source_path FROM documents WHERE id = ?', (source_id,),
            ).fetchone()
            visible = self.document(str(row[0]), str(row[1])) if row is not None else None
            if visible is None or visible.id != source_id:
                return None
            stored = self._conn.execute(
                f'SELECT {_LINK_COLUMNS} FROM document_links WHERE document_id = ? AND ordinal = ?',
                (source_id, ordinal),
            ).fetchone()
            source, revision = LinkSource(visible.workspace_id, visible.path), None
        else:
            stored = self._conn.execute(
                'SELECT l.ordinal, 0, l.start_byte, l.end_byte, l.form, l.kind, l.written, '
                'l.target_kind, l.target, l.fragment, l.section, o.revision FROM memory_links l '
                'JOIN memory_link_owners o ON o.memory_id = l.memory_id AND o.owner = l.owner '
                'WHERE l.memory_id = ? AND l.owner = ? AND l.ordinal = ?',
                (source_id, owner, ordinal),
            ).fetchone()
            source, revision = LinkSource(), (str(stored[11]) if stored is not None else None)
        if stored is None:
            return None
        link = link_from_row(stored)
        resolution = resolve_link(link, source, self)
        matches = (resolution.target == document if isinstance(document, str) else
                   resolution.document is not None and resolution.document.id == document.id)
        if not resolution.resolved or not matches:
            return None
        return IncomingLink(source_id, owner or None, revision, link, resolution)


LinkPosition = tuple[str, str, int]
"""Where an incoming link stands in source order: its source id, owner
(empty for a document) and ordinal."""


@dataclass(frozen=True, slots=True)
class IncomingLink:
    """One written link landing on a document: from a document (``owner`` None)
    or from an owned memory's body or note, with the revision it was found in."""

    source_id: str
    owner: str | None
    revision: str | None
    link: WrittenLink
    resolution: Resolution


__all__ = [
    'read_document_links',
    'read_document_text',
    'DocumentOrigin',
    'IncomingLink',
    'IndexLinkView',
    'LINKS_MEMORY',
    'LinkPosition',
    'StoredDocument',
    'StoredFormat',
    'clear_memory_links',
    'delete_memory_links',
    'document_input_digest',
    'document_links_key',
    'document_links_of',
    'document_membership',
    'document_payload_membership',
    'current_link_owner_sql',
    'incoming_memory_mentions_sql',
    'links_changed',
    'links_key',
    'links_revision',
    'links_scope',
    'read_document',
    'read_document_by_id',
    'read_memory_link_revisions',
    'read_memory_links',
    'matching_memory_link_owners',
    'memories_writing_links',
    'write_memory_links',
]
