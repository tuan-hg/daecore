"""What the serving index resolves a document citation to, built from a text."""
from __future__ import annotations

import hashlib

from daecore.documents.outline import outline_document


def placed(text: str, words: str) -> tuple[int, int]:
    """The UTF-8 byte range of ``words``, which occur exactly once in ``text``: where a build's source map would
    place a passage of those words."""
    start = text.find(words)
    assert start >= 0 and text.find(words, start + 1) < 0, 'a fixture passage occurs exactly once in its text'
    begin = len(text[:start].encode('utf-8'))
    return begin, begin + len(words.encode('utf-8'))


def document_target(
    target_id: str,
    text: str,
    *,
    scope: str = 'ws-docs',
    path: str = 'docs/notes.md',
    words: str | None = None,
    entry: int | None = None,
) -> dict:
    """A ``corp_`` passage or ``doc_`` handle placed in its file.

    ``words`` are a cited passage's own words, placed where they occur in ``text``; ``entry`` a cited heading's
    outline ordinal. The file's outline is computed from ``text`` exactly as indexing computes it.
    """
    return {
        'id': target_id,
        'content': words or '',
        'scope': scope,
        'path': path,
        'outline': outline_document(text, markdown=path.endswith('.md')),
        'input_digest': hashlib.sha256(text.encode('utf-8')).hexdigest(),
        'passage': placed(text, words) if words is not None else None,
        'entry': entry,
    }


__all__ = ['document_target', 'placed']
