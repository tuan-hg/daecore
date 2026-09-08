"""Canonical occurrence eligibility, applied before unique-text candidate limits.

Selections compose on the same occurrence. Intersecting two sets of text IDs
would admit a text when one copy is in the workspace and a different copy is
current, even though no single copy satisfies both requirements.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ChunkSelection:
    """An internal SQL predicate over the canonical chunk alias ``c``.

    Only module constructors create predicates; user values are parameters.
    Keeping the predicate in SQLite avoids corpus-sized Python membership sets.
    """

    sql: str = '1'
    parameters: tuple = ()

    def __and__(self, other: ChunkSelection) -> ChunkSelection:
        return ChunkSelection(
            f'({self.sql}) AND ({other.sql})', self.parameters + other.parameters,
        )

    def __or__(self, other: ChunkSelection) -> ChunkSelection:
        return ChunkSelection(
            f'({self.sql}) OR ({other.sql})', self.parameters + other.parameters,
        )

    def count(self, conn) -> int:
        if conn is None:
            raise ValueError('selection counts require an open index')
        return int(conn.execute(
            f'SELECT count(*) FROM chunks c WHERE {self.sql}', self.parameters,
        ).fetchone()[0])

    def exists(self, conn) -> bool:
        if conn is None:
            raise ValueError('selection membership requires an open index')
        return conn.execute(
            f'SELECT 1 FROM chunks c WHERE {self.sql} LIMIT 1', self.parameters,
        ).fetchone() is not None

    @classmethod
    def none(cls) -> ChunkSelection:
        return cls('0')

    @classmethod
    def memory(cls) -> ChunkSelection:
        return cls('c.memory_id IS NOT NULL AND c.invalid_at IS NULL AND c.served_to IS NULL')

    @classmethod
    def corpus(cls, *, state: str | None = 'live', content_types=()) -> ChunkSelection:
        result = cls('c.memory_id IS NULL AND c.invalid_at IS NULL AND c.served_to IS NULL')
        if state is not None:
            result &= cls('c.corpus_state=?', (state,))
        if content_types:
            values = tuple(sorted(set(content_types)))
            placeholders = ','.join('?' for _ in values)
            result &= cls(
                'EXISTS (SELECT 1 FROM json_each(c.content_types) ct '
                f'WHERE ct.value IN ({placeholders}))', values,
            )
        return result

    @classmethod
    def workspaces(cls, workspace_ids) -> ChunkSelection:
        values = tuple(sorted(set(workspace_ids)))
        if not values:
            return cls.none()
        placeholders = ','.join('?' for _ in values)
        return cls(f'c.workspace_id IN ({placeholders})', values)

    @classmethod
    def source(cls, source: str) -> ChunkSelection:
        return cls('c.source=?', (source,))

    def atom_predicate(self, atom_column: str) -> str:
        """The column name belongs to the caller's static SQL, never user input."""
        return (
            'EXISTS (SELECT 1 FROM search_occurrences c '
            f'WHERE c.atom_id={atom_column} AND ({self.sql}))'
        )
