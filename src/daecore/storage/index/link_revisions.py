"""The revisions that rise when links change, and the watermark one reader walks under."""

from __future__ import annotations

import json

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


__all__ = [
    'LINKS_MEMORY',
    'document_links_key',
    'links_changed',
    'links_key',
    'links_revision',
    'links_scope',
]
