"""What the serving index resolves a document citation to, built from a text."""
from __future__ import annotations

import hashlib

from daecore.documents.outline import outline_document


def document_target(
    target_id: str,
    text: str,
    *,
    scope: str = 'ws-docs',
    path: str = 'docs/notes.md',
    near: str | None = None,
    entry: int | None = None,
) -> dict:
    """A ``corp_`` passage or ``doc_`` handle placed in its file.

    ``near`` is a cited passage's own words; ``entry`` a cited heading's
    outline ordinal. The file's outline is computed from ``text`` exactly as
    indexing computes it.
    """
    return {
        'id': target_id,
        'content': near or '',
        'scope': scope,
        'path': path,
        'outline': outline_document(text, markdown=path.endswith('.md')),
        'input_digest': hashlib.sha256(text.encode('utf-8')).hexdigest(),
        'near': near,
        'entry': entry,
    }


__all__ = ['document_target']
