"""Read handle ownership survives concurrent requests, retirement and open failure."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from daecore.storage.database.read_pool import ReadPool, ReadPoolUnavailable


class Reader:
    def __init__(self):
        self.closes = 0

    def close(self):
        self.closes += 1


def test_readers_are_reused_but_never_shared_or_closed_while_leased():
    pool = ReadPool(Reader, capacity=2)
    with pool.acquire() as first:
        with pool.acquire() as second:
            assert first is not second
            with pytest.raises(ReadPoolUnavailable), pool.acquire():
                pass
    with pool.acquire() as reused:
        assert reused is first
        pool.close()
        assert reused.closes == 0
        assert second.closes == 1
    assert first.closes == 1
    with pytest.raises(ReadPoolUnavailable), pool.acquire():
        pass


def test_a_failed_query_discards_its_handle_and_returns_capacity():
    pool = ReadPool(Reader, capacity=1)
    with pytest.raises(ValueError), pool.acquire() as first:
        raise ValueError('query failed')
    assert first.closes == 1
    with pool.acquire() as second:
        assert second is not first
    pool.close()
    assert second.closes == 1


@pytest.mark.parametrize('query_failed', [False, True])
def test_close_failure_preserves_the_original_query_error(query_failed):
    class BrokenClose(Reader):
        def close(self):
            super().close()
            raise OSError('reader close failed')

    failure = ValueError('query must be retried')
    readers = iter((BrokenClose(), Reader()))
    pool = ReadPool(lambda: next(readers), capacity=1)
    with pytest.raises(ValueError if query_failed else OSError) as raised:
        with pool.acquire() as reader:
            if query_failed:
                raise failure
            pool.close()
    assert reader.closes == 1
    if query_failed:
        assert raised.value is failure
        assert 'reader close failed' in failure.__notes__[0]
        # Cleanup failure must still release the occupied slot.
        with pool.acquire() as next_reader:
            assert next_reader is not reader
        pool.close()


def test_retirement_during_open_never_publishes_or_leaks_the_reader():
    opening, finish = Event(), Event()
    reader = Reader()

    def factory():
        opening.set()
        assert finish.wait(2)
        return reader

    pool = ReadPool(factory)

    def borrow():
        with pool.acquire():
            pytest.fail('a retired owner cannot publish its reader')

    with ThreadPoolExecutor(1) as executor:
        future = executor.submit(borrow)
        assert opening.wait(2)
        pool.close()
        finish.set()
        with pytest.raises(ReadPoolUnavailable):
            future.result(timeout=2)
    assert reader.closes == 1
