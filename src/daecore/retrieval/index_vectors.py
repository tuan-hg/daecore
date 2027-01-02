"""The vectors and their sign codes as search reads them from the index, block by block."""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from daecore.retrieval import search_cache
from daecore.retrieval.selection import MEMORY_SCOPE
from daecore.storage import native
from daecore.storage.index.errors import SchemaMismatchError
from daecore.storage.index.search_atoms import DENSE_BLOCK_ROWS
from daecore.storage.index.vector_encoding import code_bytes, encoded_vector_size

NO_TEXT_IDENTITY = 'contains vectors without valid text identities'


def damaged(detail: str) -> SchemaMismatchError:
    return SchemaMismatchError(f'Index {detail}. Run `daecore refresh --all` to rebuild.')


def code_directory(conn):
    """Read every partition revision in one statement: epochs and scope -> {block: revision}."""
    epochs = {'vectors': 0, 'codes': 0}
    blocks = {}
    for scope, revision in conn.execute(
        "SELECT scope, revision FROM search_scope_revisions WHERE scope IN ('vectors', 'codes') OR scope GLOB 'codes:*'",
    ):
        if scope in epochs:
            epochs[scope] = int(revision)
            continue
        try:
            name, block = _partition(scope)
            blocks.setdefault(name, {})[block] = int(revision)
        except (TypeError, ValueError) as exc:
            raise damaged('sign-code directory is malformed') from exc
    return epochs, blocks


def _partition(scope: str) -> tuple[str, int]:
    name, block = scope[len('codes:'):].rsplit(':', 1)
    known = name == MEMORY_SCOPE or name.startswith('corpus:')
    if not known or not block.isdecimal():
        raise ValueError('invalid scope or block')
    return name, int(block)


@dataclass(frozen=True)
class CodeBlock:
    """One search scope's sign codes within one block of texts."""

    start: int
    offsets: np.ndarray
    codes: np.ndarray
    prefixes: np.ndarray

    @property
    def ids(self):
        # Local offsets fit uint16 even when SQLite identities approach int64.
        return self.offsets.astype(np.int64) + self.start

    @property
    def nbytes(self):
        return self.offsets.nbytes + self.codes.nbytes + self.prefixes.nbytes + 256


def load_code_block(conn, scope, block, width) -> CodeBlock:
    start = block * native.BLOCK_ROWS
    # The hash prefix comes from the stored digest bytes so the covering index
    # serves it; the hex column is virtual and would force a row read.
    rows = conn.execute(
        'SELECT c.atom_id, c.code, substr(a.text_sha256_bytes,1,2) FROM search_scope_codes c '
        'LEFT JOIN search_atoms a INDEXED BY search_atom_hash_lookup ON a.atom_id=c.atom_id '
        'WHERE c.scope=? AND c.atom_id>=? AND c.atom_id<=? ORDER BY c.atom_id',
        (scope, start, start + native.BLOCK_ROWS - 1),
    ).fetchall()
    if not rows:
        return CodeBlock(start, np.empty(0, dtype=np.uint16),
                         np.empty((0, width // 8), dtype='<u8'), np.empty(0, dtype=np.uint16))
    stored = _one_width([row[1] for row in rows])
    if stored is None:
        raise damaged('contains malformed sign codes')
    if stored != width:
        # A consistent stored width that differs from the query's is a geometry
        # mismatch between query and index, not damage to the index.
        raise ValueError('query and index vector dimensions differ')
    if _one_width([row[2] for row in rows]) != 2:
        raise damaged('contains sign codes without valid text identities')
    prefixes = np.array([int.from_bytes(row[2], 'big') for row in rows], dtype=np.uint16)
    offsets = np.array([int(row[0]) - start for row in rows], dtype=np.uint16)
    codes = np.frombuffer(b''.join(row[1] for row in rows), dtype='<u8').reshape(len(rows), width // 8)
    return CodeBlock(start, *_frozen(offsets, codes, prefixes))


def _one_width(values) -> int | None:
    """The length every value shares, or None when one is missing or differs."""
    widths = {len(value) if isinstance(value, bytes) else None for value in values}
    return widths.pop() if len(widths) == 1 else None


def _frozen(*arrays):
    for value in arrays:
        value.flags.writeable = False
    return arrays


class CodePartitions:
    """The sign codes one search reads, kept under the revision of each scope and block."""

    def __init__(self, conn, owner, width: int | None = None):
        self._conn, self._owner, self._width = conn, owner, width
        self.epochs, self._directory = code_directory(conn)

    def scopes(self) -> list[str]:
        return sorted(self._directory)

    def blocks(self, scope: str) -> dict[int, int]:
        """The revision of each block in which this scope holds codes."""
        return self._directory.get(scope, {})

    def revisions(self, block: int) -> tuple:
        """What changes with every code of the block, whatever its scope."""
        return tuple(blocks.get(block) for _, blocks in sorted(self._directory.items()))

    def _key(self, scope, block):
        return (self._owner, 'codes', scope, block, self.epochs['codes'], self._directory[scope][block])

    def codes(self, scope: str, block: int) -> CodeBlock:
        def load():
            return load_code_block(self._conn, scope, block, self._width)

        if self._owner is None:
            return load()
        return search_cache.DENSE_CACHE.get(self._key(scope, block), load, lambda value: value.nbytes)

    def offsets(self, scope: str, block: int) -> np.ndarray:
        """Where in the block this scope's texts lie. Only a search that compares codes loads them for it."""
        if self._width is not None:
            return self.codes(scope, block).offsets
        if held := search_cache.DENSE_CACHE.lookup([self._key(scope, block)]):
            return next(iter(held.values())).offsets
        start = block * native.BLOCK_ROWS
        return np.fromiter((atom - start for atom, in self._conn.execute(
            'SELECT atom_id FROM search_scope_codes WHERE scope=? AND atom_id>=? AND atom_id<=?',
            (scope, start, start + native.BLOCK_ROWS - 1))), dtype=np.uint16)


def every_text_coded(conn, block: int) -> bool:
    """Whether each text of the block has a sign code, so that the codes name every live text there."""
    start = block * native.BLOCK_ROWS
    texts, codes = conn.execute(
        'SELECT (SELECT count(*) FROM search_atoms WHERE atom_id>=?1 AND atom_id<=?2), '
        '(SELECT count(*) FROM vec_codes WHERE rowid>=?1 AND rowid<=?2)', (start, start + native.BLOCK_ROWS - 1)).fetchone()
    return texts == codes


@dataclass(frozen=True)
class RowBlock:
    """One dense block of encoded vectors kept resident for corpora that fit.

    Only the rows the block holds are stored, packed; ``slots`` maps every
    offset in the block to its packed row, or -1 where the block has none.
    Rows are decoded on demand with the same arithmetic as the per-row path,
    so a resident block and a freshly read row score identically.
    """

    start: int
    slots: np.ndarray
    values: np.ndarray
    peaks: np.ndarray
    hashes: np.ndarray

    @property
    def nbytes(self):
        return self.slots.nbytes + self.values.nbytes + self.peaks.nbytes + self.hashes.nbytes + 256


def row_block_bytes(dimension: int) -> int:
    """Resident bytes per row: one signed byte per dimension, the peak, the hash and its slot."""
    return dimension + 4 + 32 + 4


def packed_bytes(rows: int, dimension: int) -> int:
    """What a block with this many rows takes. It keeps a slot for every offset, used or not."""
    return DENSE_BLOCK_ROWS * 4 + rows * (row_block_bytes(dimension) - 4) + 256


def code_row_bytes(dimension: int) -> int:
    return code_bytes(dimension) + 6


def row_blocks(conn) -> int:
    """Dense blocks spanned by the stored vectors, gaps included."""
    last = conn.execute('SELECT max(rowid) FROM vec_chunks').fetchone()[0]
    return 0 if last is None else int(last) // DENSE_BLOCK_ROWS + 1


def row_block_revisions(conn, blocks):
    revisions = dict(conn.execute(
        'SELECT scope, revision FROM search_scope_revisions WHERE scope IN (SELECT value FROM json_each(?))',
        (json.dumps(['dense-block:' + str(block) for block in blocks]),),
    ))
    return {block: int(revisions.get('dense-block:' + str(block), 0)) for block in blocks}


def row_block_key(owner, block, vector_epoch, revision):
    return (owner, 'rows', block, vector_epoch, revision)


def _vector_rows(conn, rows, dimension):
    """The stored vectors behind ``(atom, reference, digest)`` rows, in order.

    Vectors of one wrong width are a dimension mismatch between query and
    index; a missing payload, mixed widths or a digest that is not 32 bytes
    is index damage.
    """
    from daecore.storage.index.payloads import payloads

    if not rows:
        return []
    values = payloads(conn).read(row[1] for row in rows)
    if len(values) != len(rows):
        raise damaged('contains malformed vector bytes')
    require_vector_width(values, dimension)
    if _one_width([row[2] for row in rows]) != 32:
        raise damaged(NO_TEXT_IDENTITY)
    return values


def require_vector_width(values, dimension: int) -> None:
    if not values:
        return
    width = _one_width(values)
    if width is None:
        raise damaged('contains malformed vector bytes')
    if width != encoded_vector_size(dimension):
        raise ValueError('query and index vector dimensions differ')


def block_rows(conn, block: int) -> list:
    """Each vector of one block: its text, its payload's reference and the text's hash."""
    start = block * DENSE_BLOCK_ROWS
    return conn.execute(
        'SELECT v.rowid, v.embedding_ref, a.text_sha256_bytes FROM vec_chunks v '
        'JOIN search_atoms a INDEXED BY search_atom_hash_lookup ON a.atom_id=v.rowid '
        'WHERE v.rowid>=? AND v.rowid<=? ORDER BY v.rowid', (start, start + DENSE_BLOCK_ROWS - 1),
    ).fetchall()


def text_hashes(values) -> np.ndarray:
    if values and _one_width(values) != 32:
        raise damaged(NO_TEXT_IDENTITY)
    return np.array(values, dtype='S32')


def pack_block(block: int, offsets: np.ndarray, values: bytes, hashes: np.ndarray, dimension: int) -> RowBlock:
    """One block's encoded vectors with their texts' hashes, ready for gathering."""
    decoded = np.frombuffer(values, dtype=np.dtype([('peak', '<f4'), ('values', 'i1', (dimension,))]))
    slots = np.full(DENSE_BLOCK_ROWS, -1, dtype=np.int32)
    slots[offsets] = np.arange(len(offsets), dtype=np.int32)
    return RowBlock(block * DENSE_BLOCK_ROWS, *_frozen(
        slots, np.ascontiguousarray(decoded['values']), np.ascontiguousarray(decoded['peak']), hashes))


def load_rows(conn, atom_ids, dimension):
    """Encoded vectors with their exact-text identity, read once per atom."""
    rows = conn.execute(
        'SELECT v.rowid, v.embedding_ref, a.text_sha256_bytes FROM vec_chunks v '
        'JOIN search_atoms a INDEXED BY search_atom_hash_lookup ON a.atom_id=v.rowid '
        'WHERE v.rowid IN (SELECT value FROM json_each(?))', (json.dumps([int(atom) for atom in atom_ids]),),
    ).fetchall()
    values = _vector_rows(conn, rows, dimension)
    return {int(row[0]): (payload, bytes(row[2])) for row, payload in zip(rows, values, strict=True)}
