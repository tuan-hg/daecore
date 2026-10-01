"""Compact search vectors with float32 accumulation at the retrieval boundary.

Each payload stores its float32 peak magnitude followed by one signed byte per
dimension. Nonzero components keep their sign, so the discovery code and the
accurate rescore describe the same vector across copies and repairs. The index
schema owns this format; predecessor formats are rebuilt, never guessed here.
"""
from __future__ import annotations

import math
import struct

PEAK_BYTES = 4


def encoded_vector_size(dimension: int) -> int:
    if type(dimension) is not int or dimension < 1:
        raise ValueError('embedding dimension must be a positive integer')
    return PEAK_BYTES + dimension


def pack_embedding(values) -> bytes:
    """Encode numeric values once, or preserve an already encoded payload.

    Packed bytes come from this index format, including vector reuse during a
    build. Returning those bytes unchanged prevents repeated quantization.
    """
    if isinstance(values, bytes | bytearray | memoryview):
        packed = bytes(values)
        if len(packed) <= PEAK_BYTES:
            raise ValueError('packed embedding has no dimensions')
        peak = struct.unpack_from('<f', packed)[0]
        if not math.isfinite(peak) or peak < 0:
            raise ValueError('packed embedding has an invalid peak magnitude')
        return packed

    import numpy as np

    vector = np.asarray(values, dtype='<f4')
    if vector.ndim != 1 or not vector.size:
        raise ValueError('embedding must be a nonempty one-dimensional vector')
    if not np.isfinite(vector).all():
        raise ValueError('embedding contains non-finite values')
    peak = float(np.max(np.abs(vector)))
    if peak == 0:
        encoded = np.zeros(vector.size, dtype='i1')
    else:
        scaled = np.rint(vector / peak * 127)
        scaled[(scaled == 0) & (vector > 0)] = 1
        scaled[(scaled == 0) & (vector < 0)] = -1
        encoded = scaled.astype('i1')
    return struct.pack('<f', peak) + encoded.tobytes()


def decode_rows(values, peaks):
    """Signed-byte rows with their float32 peaks to one float32 matrix: the one decoding arithmetic."""
    import numpy as np

    matrix = values.astype('<f4')
    matrix /= 127
    with np.errstate(invalid='ignore', over='ignore'):
        matrix *= peaks[:, None]
    return matrix


def unpack_embeddings(payloads, dimension: int):
    """Decode a bounded batch into one contiguous float32 matrix.

    Non-finite persisted peaks remain non-finite: callers can exclude or repair
    a malformed row without mistaking it for a healthy embedding.
    """
    import numpy as np

    width = encoded_vector_size(dimension)
    payloads = tuple(payloads)
    if any(len(payload) != width for payload in payloads):
        raise ValueError('query and index vector dimensions differ')
    rows = np.frombuffer(b''.join(payloads), dtype=np.dtype([
        ('peak', '<f4'), ('values', 'i1', (dimension,)),
    ]))
    return decode_rows(rows['values'], rows['peak'])


def unpack_embedding(payload: bytes):
    """Decode one payload; use ``unpack_embeddings`` to enforce a known width."""
    return unpack_embeddings([payload], len(payload) - PEAK_BYTES)[0]


def code_bytes(embed_dim: int) -> int:
    """Sign-code width: one bit per dimension, padded to whole 64-bit words."""
    if type(embed_dim) is not int or embed_dim < 1:
        raise ValueError('embedding dimension must be a positive integer')
    return -(-embed_dim // 64) * 8


def sign_codes(vectors, embed_dim: int):
    """Little-endian packed sign bits, one row per vector, as a uint8 matrix."""
    import numpy as np

    matrix = np.asarray(vectors, dtype='<f4')
    if matrix.ndim == 1:
        matrix = matrix[None, :]
    if matrix.ndim != 2 or matrix.shape[1] != embed_dim:
        raise ValueError('sign codes require vectors of the index dimension')
    packed = np.packbits(matrix > 0, axis=1, bitorder='little')
    width = code_bytes(embed_dim)
    if packed.shape[1] < width:
        packed = np.concatenate((packed, np.zeros((len(packed), width - packed.shape[1]), dtype=np.uint8)), axis=1)
    return np.ascontiguousarray(packed)


def _vector_dimension(conn) -> int:
    from daecore.storage.index.errors import SchemaMismatchError

    row = conn.execute("SELECT value FROM daecore_meta WHERE key='embedder_dim'").fetchone()
    try:
        dimension = int(row[0]) if row else 0
    except (TypeError, ValueError):
        dimension = 0
    if dimension < 1:
        raise SchemaMismatchError('Index vector dimensions are missing or invalid; rebuild the search index.')
    return dimension
