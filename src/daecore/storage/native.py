"""The compiled storage/search companion and its shared block geometry.

Database connections and transactions stay with their Python owners. Keyword
callers use the returned Reader and Writer directly; dense retrieval uses the
Hamming operation below. Importing this module loads no native dependencies.
"""
from __future__ import annotations

BLOCK_ROWS = 65536
# The widest sign-code sweep the native kernel accepts; refuse a mismatched
# companion before keyword or dense callers can use it.
SWEEP_THREADS_MAX = 64


def load():
    """Load the compiled storage/search companion and check its shared contracts.

    Returns the module itself: its file path is what loads the SQLite
    tokenizer extension.
    """
    from daecore_core import _native as module

    if module.BLOCK_ROWS != BLOCK_ROWS:
        raise RuntimeError('Native keyword block geometry differs from Daecore; reinstall the matching package.')
    if getattr(module, 'SWEEP_THREADS_MAX', None) != SWEEP_THREADS_MAX:
        raise RuntimeError('Native sign-code kernel is missing or differs from Daecore; reinstall the matching package.')
    return module


def hamming_distances(matrix, query_codes, width: int, threads: int):
    """Exact Hamming distances of every query form against one code block, form-major uint64.

    ``matrix`` holds the block's packed codes as ``<u8`` words and
    ``query_codes`` one row per form in the same layout; ``width`` is the
    code width in bytes and ``threads`` the sweep width, at most
    ``SWEEP_THREADS_MAX``. Equal to popcount(matrix ^ query).sum(axis=1)
    per form; the kernel scores the block once for all forms.
    """
    import numpy as np

    # Whole cached blocks already own immutable bytes. Borrow them directly;
    # filtered or joined arrays need an immutable snapshot before native
    # workers release the interpreter. A read-only array flag alone cannot
    # prevent another alias from changing its underlying buffer.
    backing = matrix
    while isinstance(backing, np.ndarray) and backing.base is not None:
        backing = backing.base
    codes = backing if (isinstance(backing, bytes) and matrix.flags.c_contiguous
                        and len(backing) == matrix.nbytes) else matrix.tobytes()
    packed = load().hamming_distances(codes, width, query_codes.tobytes(), threads)
    return np.frombuffer(packed, dtype='<u8').reshape(len(query_codes), len(matrix))
