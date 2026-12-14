"""Changes to the served memory index during an unsealed rebuild.

Only the projection writer receives a window token. Each committed write
records the affected identity and both search revisions in that same
encrypted transaction. A crash needs no replay from this journal. The next
unsealed build reads canonical memory afresh, under a new token.
"""
from __future__ import annotations

import json
from contextlib import closing, contextmanager
from dataclasses import dataclass
from uuid import uuid4

from daecore.storage.index import connections, metadata

_PREFIX = 'building_memory/'
_RANGE = (_PREFIX, _PREFIX + '~')


@dataclass(frozen=True)
class ProjectionJournal:
    """Only the builder and the worker it admitted share this attempt's token."""

    token: str | None

    @contextmanager
    def write(self, conn, memory_id: str):
        if self.token is None:
            yield
            return
        conn.execute('BEGIN IMMEDIATE')
        before = metadata.get_meta(conn, 'search_revision')
        yield
        after = metadata.get_meta(conn, 'search_revision')
        if not conn.in_transaction:
            raise RuntimeError('a memory projection committed outside its journal')
        metadata.set_meta(conn, f'{_PREFIX}{self.token}/{uuid4().hex}', json.dumps([before, after, memory_id]))

    def changes(self, serving, revision, expected):
        """Check every step before accepting the predecessor's new revision."""
        prefix = f'{_PREFIX}{self.token}/'
        for row in serving.execute('SELECT value FROM daecore_meta WHERE key >= ? AND key < ? ORDER BY rowid',
                                   (prefix, prefix + '~')):
            before, after, identity = json.loads(row[0])
            if before != revision or not isinstance(identity, str) or not identity:
                raise ValueError('unaccounted change to the served index during memory projection')
            revision = after
            yield identity
        if revision != expected:
            raise ValueError('the served index changed outside memory projection')

    def discard(self, serving, path, target):
        """After closing the window, remove receipts, including any left by a killed builder."""
        query = ' FROM daecore_meta WHERE key >= ? AND key < ?'
        if target.execute('SELECT 1' + query + ' LIMIT 1', _RANGE).fetchone():
            target.execute('DELETE' + query, _RANGE)
            target.commit()
        if serving.execute('SELECT 1' + query + ' LIMIT 1', _RANGE).fetchone():
            with closing(connections.open_db(path)) as writer:
                writer.execute('DELETE' + query, _RANGE)
                writer.commit()
