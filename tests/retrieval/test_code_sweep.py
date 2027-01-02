"""The native comparison of sign codes, and the threads it may use."""
import os

import numpy as np
import pytest

from daecore.retrieval import (
    dense,
)
from daecore.storage import native


@pytest.mark.parametrize('rows,forms', [(1, 1), (7, 3), (2048, 1), (2049, 3), (70_000, 3)])
def test_native_sweep_matches_the_array_chain_bit_for_bit(rows, forms):
    rng = np.random.default_rng(rows * 7 + forms)
    width = 96
    matrix = rng.integers(0, 2 ** 63, size=(rows, width // 8), dtype=np.int64).astype('<u8')
    queries = rng.integers(0, 2 ** 63, size=(forms, width // 8), dtype=np.int64).astype('<u8')
    expected = np.stack([np.bitwise_count(matrix ^ query).sum(axis=1) for query in queries])
    actual = native.hamming_distances(matrix, queries, width, dense.sweep_threads())
    assert actual.dtype == expected.dtype == np.dtype('<u8')
    assert actual.shape == (forms, rows)
    assert np.array_equal(actual, expected)


def test_native_sweep_refuses_a_ragged_or_misaligned_buffer():
    matrix = np.zeros((3, 12), '<u8')
    threads = dense.sweep_threads()
    with pytest.raises(ValueError, match='whole rows'):
        native.hamming_distances(matrix, np.zeros(95, np.uint8), 96, threads)
    with pytest.raises(ValueError, match='multiple of eight'):
        native.hamming_distances(matrix, np.zeros(12, np.uint8), 12, threads)
    with pytest.raises(ValueError, match=f'between one and {native.SWEEP_THREADS_MAX}'):
        native.hamming_distances(matrix, np.zeros((1, 12), '<u8'), 96, 0)


def test_native_sweep_refuses_buffers_that_can_change_while_the_interpreter_is_released():
    # A read-only view is still mutable through another alias of its owner.
    mutable = bytearray(8)
    for buffer in (mutable, memoryview(mutable).toreadonly(), np.zeros(8, dtype=np.uint8)):
        with pytest.raises(TypeError):
            native.load().hamming_distances(buffer, 8, bytes(8), 1)
    assert native.load().hamming_distances(bytes(8), 8, bytes(8), 1) == bytes(8)


def test_sweep_borrows_a_whole_immutable_block_and_copies_only_other_views(monkeypatch):
    data = bytes(range(64))
    matrix = np.frombuffer(data, dtype='<u8').reshape(4, 2)
    queries = np.zeros((1, 2), dtype='<u8')
    original = native.load().hamming_distances
    received = []

    def record(codes, width, query_codes, threads):
        received.append(codes)
        return original(codes, width, query_codes, threads)

    monkeypatch.setattr(native.load(), 'hamming_distances', record)
    for rows in (matrix, matrix[1:3], matrix[::2], matrix.copy()):
        actual = native.hamming_distances(rows, queries, 16, 1)
        assert np.array_equal(actual[0], np.bitwise_count(rows).sum(axis=1))
    assert received[0] is data, 'cached full blocks cross the native boundary without a copy'
    assert all(isinstance(value, bytes) for value in received)


def test_sweep_thread_policy_honours_the_override_and_a_physical_core_floor(monkeypatch):
    monkeypatch.setenv('DAECORE_SEARCH_THREADS', '3')
    assert dense.sweep_threads() == 3
    monkeypatch.setenv('DAECORE_SEARCH_THREADS', str(native.SWEEP_THREADS_MAX + 10))
    assert dense.sweep_threads() == native.SWEEP_THREADS_MAX
    monkeypatch.setenv('DAECORE_SEARCH_THREADS', '0')
    automatic = dense.sweep_threads()
    try:
        import psutil

        physical = psutil.cpu_count(logical=False) or max(1, (os.cpu_count() or 2) // 2)
    except ImportError:
        physical = max(1, (os.cpu_count() or 2) // 2)
    assert automatic == max(1, min(physical // 2, native.SWEEP_THREADS_MAX))
    assert dense.sweep_threads() == automatic
