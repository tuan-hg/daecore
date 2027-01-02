"""Whether search can find every passage by its words and by its meaning, without reading all of them each time.

Every write keeps passages, keywords and sign codes together, and publication and Doctor compare the whole index.
These checks look for a part that was lost since, because a search would return nothing for it and say nothing.
"""
from __future__ import annotations

import json
import time

from daecore.storage import native
from daecore.storage.index import lexical
from daecore.storage.index.errors import SchemaMismatchError
from daecore.storage.index.held_workspaces import held_workspaces
from daecore.storage.index.search_atoms import DENSE_BLOCK_ROWS, scope_codes_missing

_PER_BLOCK = 4
_PER_WORKSPACE = 8
# How long one comparison of the whole index counts.
WHOLE_SECONDS = 24 * 60 * 60


def _sampled_texts(conn) -> str:
    """A few texts of every block and of every workspace, and a few memories, as a JSON list."""
    last = conn.execute('SELECT max(atom_id) FROM chunk_search_atoms').fetchone()[0]
    places = range(0, int(last or 0) + 1, native.BLOCK_ROWS // _PER_BLOCK)
    texts = {atom for (atom,) in conn.execute(
        'SELECT (SELECT min(atom_id) FROM chunk_search_atoms WHERE atom_id>=p.value) FROM json_each(?) p',
        (json.dumps(list(places)),))}
    for workspace in held_workspaces(conn, 'chunk_search_atoms'):
        texts.update(atom for (atom,) in conn.execute(
            'SELECT atom_id FROM chunk_search_atoms INDEXED BY search_occurrence_activity '
            'WHERE workspace_id=? ORDER BY updated_at DESC, chunk_id DESC LIMIT ?', (workspace, _PER_WORKSPACE)))
    texts.update(atom for (atom,) in conn.execute(
        # A range, unlike IS NOT NULL, makes SQLite use the index on memories.
        "SELECT r.atom_id FROM chunks c JOIN chunk_search_atoms r ON r.chunk_id=c.id WHERE c.memory_id>'' LIMIT ?", (_PER_WORKSPACE,)))
    return json.dumps(sorted(texts - {None}))


def sample_lacks_codes(conn) -> bool:
    """Whether a sampled passage that has a vector lacks the code that search compares."""
    return scope_codes_missing(conn, 'r.atom_id IN (SELECT value FROM json_each(?))', (_sampled_texts(conn),))


def require_sampled_keywords(conn) -> None:
    """Refuse an index whose keywords are unpublished or leave out a sampled text."""
    lexical.read_state(conn)
    if not lexical._has_native_index(conn) or conn.execute(
            'SELECT 1 FROM json_each(?) t WHERE NOT EXISTS (SELECT 1 FROM lexical_documents d WHERE d.atom_id=t.value)',
            (_sampled_texts(conn),)).fetchone():
        raise _incomplete_keywords()


def _incomplete_keywords() -> SchemaMismatchError:
    return SchemaMismatchError('Index keyword coverage is incomplete; run `daecore refresh --all`.')


def _require_block_keywords(conn, block: int) -> None:
    """Refuse a block whose texts, keyword rows and recorded count disagree."""
    start = block * native.BLOCK_ROWS
    texts, documents, covered, recorded = conn.execute(
        'SELECT (SELECT count(*) FROM search_atoms WHERE atom_id>=?1 AND atom_id<?2), '
        '(SELECT count(*) FROM lexical_documents WHERE atom_id>=?1 AND atom_id<?2), '
        '(SELECT count(*) FROM search_atoms a JOIN lexical_documents d ON d.atom_id=a.atom_id WHERE a.atom_id>=?1 AND a.atom_id<?2), '
        '(SELECT coalesce(sum(documents), 0) FROM lexical_blocks WHERE block=?3)',
        (start, start + native.BLOCK_ROWS, block)).fetchone()
    if not texts == documents == covered == recorded:
        raise _incomplete_keywords()


class CheckedCoverage:
    """What one process has compared of one index, so a later check reads only the blocks changed since."""

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._seen: dict[str, int] | None = None
        self._whole_at = 0.0

    def is_incomplete(self, conn) -> bool:
        """Whether search would miss a passage. Call it inside one read snapshot."""
        now, current = self._clock(), dict(conn.execute(
            "SELECT scope, revision FROM search_scope_revisions WHERE scope GLOB 'codes:*' OR scope GLOB 'dense-block:*' "
            "UNION ALL SELECT 'keywords:' || block, documents FROM lexical_blocks"))
        whole = self._seen is None or now - self._whole_at >= WHOLE_SECONDS
        try:
            found = _whole_is_incomplete(conn) if whole else self._changes_are_incomplete(conn, current)
        except SchemaMismatchError:
            return True
        if not found:
            self._seen = current
            self._whole_at = now if whole else self._whole_at
        return found

    def _changes_are_incomplete(self, conn, current: dict[str, int]) -> bool:
        """Compare every block of texts whose codes, vectors or keywords have another revision than at the last check."""
        changed = {name for name in current.keys() | self._seen.keys() if current.get(name) != self._seen.get(name)}
        for block in sorted({_text_block(name) for name in changed}):
            _require_block_keywords(conn, block)
            start = block * native.BLOCK_ROWS
            if scope_codes_missing(conn, 'r.atom_id>=? AND r.atom_id<?', (start, start + native.BLOCK_ROWS)):
                return True
        return False


def _whole_is_incomplete(conn) -> bool:
    lexical.require_coverage(conn)
    return scope_codes_missing(conn)


def _text_block(name: str) -> int:
    kind, _, number = name.rpartition(':')
    return int(number) * DENSE_BLOCK_ROWS // native.BLOCK_ROWS if kind == 'dense-block' else int(number)
