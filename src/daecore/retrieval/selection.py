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

from daecore.time_utils import DateSelection

# Wildcard for every corpus partition; ``None`` scopes mean every partition.
CORPUS_SCOPES = 'corpus:*'
MEMORY_SCOPE = 'memory'
# Every indexed memory row, found by its own index: few rows, however many file passages the index holds.
MEMORY_ROWS_SQL = ('(SELECT o.* FROM chunks held INDEXED BY idx_chunks_memory_id '
                   'CROSS JOIN search_occurrences o ON o.id=held.id WHERE held.memory_id IS NOT NULL)')


# Which file passages of its scopes a selection admits: every one, every live one, or some the predicate picks.
EVERY_FILE, LIVE_FILES, SOME_FILES = 'every', 'live', 'some'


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


def _files_of_both(left: str, right: str) -> str:
    for narrowest in (SOME_FILES, LIVE_FILES):
        if narrowest in (left, right):
            return narrowest
    return EVERY_FILE


@dataclass(frozen=True)
class ChunkSelection:
    """An internal SQL predicate over the canonical chunk alias ``c``.

    Only module constructors create predicates; user values are parameters.
    Keeping the predicate in SQLite avoids corpus-sized Python membership sets.
    ``scopes`` bounds the code partitions dense discovery reads; it never widens
    the SQL predicate. ``files`` says what the predicate does to the file passages of those scopes,
    so a search of whole workspaces can take its texts from the partitions instead.
    """

    sql: str = '1'
    parameters: tuple = ()
    scopes: frozenset | None = None
    files: str = SOME_FILES

    def __and__(self, other: ChunkSelection) -> ChunkSelection:
        return ChunkSelection(
            f'({self.sql}) AND ({other.sql})', self.parameters + other.parameters,
            _intersect(self.scopes, other.scopes), _files_of_both(self.files, other.files),
        )

    def __or__(self, other: ChunkSelection) -> ChunkSelection:
        # A side without file passages says nothing about those of the other.
        files = {side.files for side in (self, other) if not side._memory_only}
        return ChunkSelection(
            f'({self.sql}) OR ({other.sql})', self.parameters + other.parameters,
            _union(self.scopes, other.scopes), files.pop() if len(files) == 1 else SOME_FILES,
        )

    @property
    def _memory_only(self) -> bool:
        return self.scopes is not None and self.scopes <= {MEMORY_SCOPE}

    def count(self, conn) -> int:
        if conn is None:
            raise ValueError('selection counts require an open index')
        rows = 'search_occurrences c'
        if self._memory_only:
            rows = f'{MEMORY_ROWS_SQL} c'
        elif self.scopes is not None and MEMORY_SCOPE not in self.scopes:
            # The one index that holds what decides whether a file passage is live.
            rows = 'chunks c INDEXED BY idx_chunks_workspace_source'
        return int(conn.execute(f'SELECT count(*) FROM {rows} WHERE {self.sql}', self.parameters).fetchone()[0])

    def exists(self, conn) -> bool:
        if conn is None:
            raise ValueError('selection membership requires an open index')
        return conn.execute(
            f"SELECT 1 FROM {MEMORY_ROWS_SQL if self._memory_only else 'search_occurrences'} c WHERE {self.sql} LIMIT 1",
            self.parameters,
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
    def corpus(cls) -> ChunkSelection:
        return cls("c.memory_id IS NULL AND c.invalid_at IS NULL AND c.corpus_state='live'",
                   (), frozenset({CORPUS_SCOPES}), LIVE_FILES)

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
                   frozenset('corpus:' + workspace for workspace in values), EVERY_FILE)

    @classmethod
    def file(cls, workspace_ids, source_path: str, *, seek: bool = True) -> ChunkSelection:
        """The passages of the file at ``source_path`` in each workspace, found by the file's identity.

        Naming the workspace as well would let SQLite, which has no planner statistics, read all of it instead.
        Without ``seek`` this only tests the rows another lookup finds.
        """
        from daecore.storage.index.schema import stable_source_uid

        values = tuple(sorted(set(workspace_ids)))
        if not values:
            return cls.none()
        column = f'{"" if seek else "+"}c.source_uid_bytes'
        return cls(f"c.memory_id IS NULL AND {column} IN ({','.join('?' for _ in values)})",
                   tuple(bytes.fromhex(stable_source_uid(workspace, source_path)) for workspace in values),
                   frozenset('corpus:' + workspace for workspace in values))

    @classmethod
    def source(cls, source: str) -> ChunkSelection:
        return cls('c.source=?', (source,))

    @classmethod
    def recorded_between(cls, dates: DateSelection) -> ChunkSelection:
        """Occurrences dated within ``dates``: a memory by when it was saved or its
        imported text was written, a passage by its document's date,
        and a date known only to the day by that day itself. A passage known only
        by when it was indexed has no date, so it falls outside."""
        from daecore.storage.index.search_atoms import dated_within_sql

        sql, parameters = dated_within_sql('c', dates)
        return cls(sql, parameters)

    def atom_predicate(self, atom_column: str) -> str:
        """The column name belongs to the caller's static SQL, never user input."""
        return (
            'EXISTS (SELECT 1 FROM search_occurrences c '
            f'WHERE c.atom_id={atom_column} AND ({self.sql}))'
        )


def with_current_memories(selection: ChunkSelection, consent) -> ChunkSelection:
    """The selection with the memories the store still holds as eligible, so both lanes judge them before any limit."""
    from daecore.memory.policy import canonical_selection_sql

    eligible, parameters = canonical_selection_sql(
        consent, current=True, database='canonical_memory',
    )
    return selection & ChunkSelection(
        'c.memory_id IS NULL OR EXISTS ('
        'SELECT 1 FROM canonical_memory.record_queries r '
        'WHERE r.id=c.memory_id AND (' + eligible + ') '
        'AND r.content_sha256=(SELECT lower(hex(a.text_sha256_bytes)) '
        'FROM chunk_search_atoms reference JOIN search_atoms a '
        'INDEXED BY search_atom_hash_lookup ON a.atom_id=reference.atom_id '
        'WHERE reference.chunk_id=c.id))', parameters, files=EVERY_FILE,
    )
