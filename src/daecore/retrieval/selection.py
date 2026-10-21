"""Canonical occurrence eligibility, applied before unique-text candidate limits.

Selections compose on the same occurrence. Intersecting two sets of text IDs
would admit a text when one copy is in the workspace and a different copy is
current, even though no single copy satisfies both requirements.

A selection also names the search scopes it can reach (``memory`` and
``corpus:<workspace>`` partitions) so dense discovery scans only those code
partitions; the SQL predicate then decides the exact occurrence eligibility.
"""
from __future__ import annotations

from dataclasses import dataclass

# Wildcard for every corpus partition; ``None`` scopes mean every partition.
CORPUS_SCOPES = 'corpus:*'
MEMORY_SCOPE = 'memory'


def scope_matches(scope: str, patterns) -> bool:
    """Whether one partition name is reachable under a scope set."""
    if patterns is None:
        return True
    for pattern in patterns:
        if pattern == scope or (pattern == CORPUS_SCOPES and scope.startswith('corpus:')):
            return True
    return False


def _intersect(left, right):
    if left is None:
        return right
    if right is None:
        return left
    kept = set()
    for scope in left | right:
        if scope == CORPUS_SCOPES:
            if CORPUS_SCOPES in left and CORPUS_SCOPES in right:
                kept.add(scope)
        elif scope_matches(scope, left) and scope_matches(scope, right):
            kept.add(scope)
    return frozenset(kept)


def _union(left, right):
    if left is None or right is None:
        return None
    merged = set(left | right)
    if CORPUS_SCOPES in merged:
        merged = {scope for scope in merged if not scope.startswith('corpus:') or scope == CORPUS_SCOPES}
    return frozenset(merged)


@dataclass(frozen=True)
class ChunkSelection:
    """An internal SQL predicate over the canonical chunk alias ``c``.

    Only module constructors create predicates; user values are parameters.
    Keeping the predicate in SQLite avoids corpus-sized Python membership sets.
    ``scopes`` bounds the code partitions dense discovery reads; it never widens
    the SQL predicate.
    """

    sql: str = '1'
    parameters: tuple = ()
    scopes: frozenset | None = None

    def __and__(self, other: ChunkSelection) -> ChunkSelection:
        return ChunkSelection(
            f'({self.sql}) AND ({other.sql})', self.parameters + other.parameters,
            _intersect(self.scopes, other.scopes),
        )

    def __or__(self, other: ChunkSelection) -> ChunkSelection:
        return ChunkSelection(
            f'({self.sql}) OR ({other.sql})', self.parameters + other.parameters,
            _union(self.scopes, other.scopes),
        )

    def count(self, conn) -> int:
        if conn is None:
            raise ValueError('selection counts require an open index')
        return int(conn.execute(
            f'SELECT count(*) FROM search_occurrences c WHERE {self.sql}', self.parameters,
        ).fetchone()[0])

    def exists(self, conn) -> bool:
        if conn is None:
            raise ValueError('selection membership requires an open index')
        return conn.execute(
            f'SELECT 1 FROM search_occurrences c WHERE {self.sql} LIMIT 1', self.parameters,
        ).fetchone() is not None

    def revision(self, conn, *, include_vectors=True) -> int:
        """The existing watermark for this selection's reachable scopes."""
        from daecore.storage.index.search_atoms import search_revision

        if self.scopes is None or CORPUS_SCOPES in self.scopes:
            return search_revision(conn)
        return search_revision(
            conn, workspace_ids=tuple(scope[len('corpus:'):] for scope in self.scopes if scope.startswith('corpus:')),
            include_memory=MEMORY_SCOPE in self.scopes, include_vectors=include_vectors,
        )

    @classmethod
    def none(cls) -> ChunkSelection:
        return cls('0', (), frozenset())

    @classmethod
    def memory(cls, prefixes: tuple[str, ...] = ('mem_', 'imp_')) -> ChunkSelection:
        """Current memory rows whose ids begin with one of ``prefixes``."""
        if not prefixes:
            return cls.none()
        result = cls('c.memory_id IS NOT NULL AND c.invalid_at IS NULL',
                     (), frozenset({MEMORY_SCOPE}))
        if set(prefixes) != {'mem_', 'imp_'}:
            result &= cls(' OR '.join('substr(c.memory_id, 1, ?)=?' for _ in prefixes),
                          tuple(value for prefix in prefixes for value in (len(prefix), prefix)))
        return result

    @classmethod
    def corpus(cls, *, state: str | None = 'live', content_types=()) -> ChunkSelection:
        result = cls('c.memory_id IS NULL AND c.invalid_at IS NULL',
                     (), frozenset({CORPUS_SCOPES}))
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
        # Corpus occurrences only: the declared scopes are corpus partitions,
        # so the predicate must not admit memory occurrences that carry a
        # workspace attribution, or the lexical lane would return rows the
        # dense lane never reads.
        return cls(f'c.memory_id IS NULL AND c.workspace_id IN ({placeholders})', values,
                   frozenset('corpus:' + workspace for workspace in values))

    @classmethod
    def source(cls, source: str) -> ChunkSelection:
        return cls('c.source=?', (source,))

    @classmethod
    def recorded_between(cls, lower: str | None, upper: str | None) -> ChunkSelection:
        """Occurrences dated inside inclusive sortable UTC bounds: a memory by when
        it was saved or its imported text was written, a passage by its own or
        its document's date. A passage
        known only by when it was indexed has no date, so it falls outside."""
        from daecore.storage.index.search_atoms import dated_position_sql

        position = dated_position_sql('c')
        given = [(f'{position} {operator} ?', bound)
                 for operator, bound in (('>=', lower), ('<=', upper)) if bound is not None]
        if not given:
            return cls(f'{position} IS NOT NULL')
        return cls(' AND '.join(clause for clause, _bound in given), tuple(bound for _clause, bound in given))

    def atom_predicate(self, atom_column: str) -> str:
        """The column name belongs to the caller's static SQL, never user input."""
        return (
            'EXISTS (SELECT 1 FROM search_occurrences c '
            f'WHERE c.atom_id={atom_column} AND ({self.sql}))'
        )
