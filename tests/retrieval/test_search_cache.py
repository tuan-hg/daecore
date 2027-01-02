"""The search cache: one load per key, one byte limit and no entry from a closed reader."""
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event

import numpy as np
import pytest

from daecore.retrieval import (
    search_cache,
)
from daecore.retrieval.searcher import _DenseCacheOwner


def _cache_value():
    # ByteCache accepts caller-sized values; code-block layout has its own loader test.
    return np.zeros(1, dtype=np.uint8)


def test_failed_block_load_is_not_cached_and_does_not_strand_waiters():
    cache = search_cache.ByteCache(1 << 20)
    key = (_DenseCacheOwner(), 'memory', 0, 0, 1)

    def fail():
        raise OSError('encrypted block unavailable')

    with pytest.raises(OSError, match='encrypted block unavailable'):
        cache.get(key, fail, lambda value: value.nbytes)
    assert cache.bytes == 0
    block = _cache_value()
    assert cache.get(key, lambda: block, lambda value: value.nbytes) is block


def test_cache_byte_bound_and_owner_retirement():
    block = _cache_value()
    cache = search_cache.ByteCache(2 * block.nbytes)
    owner = _DenseCacheOwner()
    loaded = []

    def load():
        loaded.append(1)
        return block

    for number in range(3):
        cache.get((owner, 'memory', number, 0, 1), load, lambda value: value.nbytes)
        assert cache.bytes <= cache.capacity
    cache.get((owner, 'memory', 2, 0, 1), load, lambda value: value.nbytes)
    assert len(loaded) == 3
    cache.get((owner, 'memory', 0, 0, 1), load, lambda value: value.nbytes)
    assert len(loaded) == 4
    owner.retired = True
    cache.discard(owner)
    assert cache.bytes == 0
    cache.get((owner, 'memory', 0, 0, 1), load, lambda value: value.nbytes)
    assert cache.bytes == 0


def test_a_new_hot_working_set_can_replace_old_resident_blocks():
    block = _cache_value()
    cache = search_cache.ByteCache(2 * block.nbytes)
    owner = _DenseCacheOwner()
    loads = []
    for batch in ((0, 1), (2, 3), (2, 3), (2, 3)):
        for block_id in batch:
            def load(block_id=block_id):
                loads.append(block_id)
                return block
            cache.get((owner, 'memory', block_id, 0, 1), load, lambda value: value.nbytes)
    assert loads == [0, 1, 2, 3]
    assert cache.bytes <= cache.capacity


def test_concurrent_cold_readers_share_one_block_load():
    cache = search_cache.ByteCache(1 << 20)
    owner = _DenseCacheOwner()
    start = Barrier(4)
    entered, finish = Event(), Event()
    loads = []

    def load():
        loads.append(1)
        entered.set()
        assert finish.wait(3)
        return _cache_value()

    def read():
        start.wait(timeout=3)
        return cache.get((owner, 'memory', 0, 0, 1), load, lambda value: value.nbytes)

    with ThreadPoolExecutor(3) as executor:
        futures = [executor.submit(read) for _ in range(3)]
        start.wait(timeout=3)
        assert entered.wait(3)
        finish.set()
        blocks = [future.result(timeout=3) for future in futures]
    assert len(loads) == 1
    assert all(block is blocks[0] for block in blocks)


@pytest.mark.parametrize('failure', ['reader', 'sizing'])
def test_a_waiter_retries_its_own_reader_after_a_shared_load_fails(monkeypatch, failure):
    from concurrent.futures import Future

    entered, waiting, release = Event(), Event(), Event()

    class ObservedFuture(Future):
        def result(self, timeout=None):
            waiting.set()
            return super().result(timeout)

    monkeypatch.setattr(search_cache, 'Future', ObservedFuture)
    cache, owner = search_cache.ByteCache(1 << 20), _DenseCacheOwner()
    key = (owner, 'memory', 0, 0, 1)

    def failing_reader():
        entered.set()
        assert release.wait(3)
        if failure == 'reader':
            raise OSError('only this reader failed')
        return _cache_value()

    def failing_size(_):
        raise ValueError('sizing failed')

    healthy = _cache_value()
    with ThreadPoolExecutor(2) as pool:
        leader = pool.submit(cache.get, key, failing_reader, failing_size)
        assert entered.wait(3)
        waiter = pool.submit(cache.get, key, lambda: healthy, lambda value: value.nbytes)
        assert waiting.wait(3)
        release.set()
        with pytest.raises((OSError, ValueError)):
            leader.result(timeout=3)
        assert waiter.result(timeout=3) is healthy
    assert cache.get(key, lambda: pytest.fail('healthy load was not cached'), lambda value: value.nbytes) is healthy


def test_old_inflight_load_cannot_displace_a_newer_block_or_repopulate_a_closed_owner():
    for close_owner in (False, True):
        cache = search_cache.ByteCache(1 << 20)
        owner = _DenseCacheOwner()
        entered, finish = Event(), Event()
        old, new = _cache_value(), _cache_value()

        def load_old(entered=entered, finish=finish, old=old):
            entered.set()
            assert finish.wait(3)
            return old

        with ThreadPoolExecutor(1) as executor:
            future = executor.submit(cache.get, (owner, 'memory', 0, 0, 1), load_old, lambda value: value.nbytes)
            assert entered.wait(3)
            cache.get((owner, 'memory', 0, 0, 2), lambda new=new: new, lambda value: value.nbytes)
            if close_owner:
                owner.retired = True
                cache.discard(owner)
            finish.set()
            assert future.result(timeout=3) is old
        if close_owner:
            assert cache.bytes == 0
        else:
            assert cache.get((owner, 'memory', 0, 0, 2), lambda: pytest.fail('newer block was discarded'),
                             lambda value: value.nbytes) is new
            assert cache.bytes == new.nbytes


def test_replaced_revision_retires_its_predecessor_at_once():
    cache = search_cache.ByteCache(1 << 20)
    owner = _DenseCacheOwner()
    cache.get((owner, 'memory', 0, 0, 1), _cache_value, lambda value: value.nbytes)
    cache.get((owner, 'memory', 0, 0, 2), _cache_value, lambda value: value.nbytes)
    assert cache.snapshot()['entries'] == 1
    assert cache.bytes == _cache_value().nbytes


def test_a_shared_load_spends_only_its_waiters_deadline():
    import time

    from daecore.request_deadline import RequestDeadline, RequestDeadlineExceeded, bind_deadline

    cache, owner = search_cache.ByteCache(1024), _DenseCacheOwner()
    entered, finish = Event(), Event()
    key = (owner, 'blocked', 0, 1)

    def loader():
        entered.set()
        assert finish.wait(3)
        return b'value'

    with ThreadPoolExecutor(1) as executor:
        first = executor.submit(cache.get, key, loader, len)
        try:
            assert entered.wait(1)
            with bind_deadline(RequestDeadline(time.perf_counter(), .02)):
                with pytest.raises(RequestDeadlineExceeded):
                    cache.get(key, lambda: pytest.fail('waiter started a duplicate load'), len)
            assert not first.done()
        finally:
            finish.set()
        assert first.result(timeout=1) == b'value'
    assert cache.get(key, lambda: pytest.fail('completed load was lost'), len) == b'value'


def test_a_shared_load_outlasting_five_seconds_still_serves_its_waiter():
    import time
    from concurrent.futures import TimeoutError

    from daecore.request_deadline import RequestDeadline, bind_deadline

    cache, owner = search_cache.ByteCache(1024), _DenseCacheOwner()
    entered, finish = Event(), Event()
    key = (owner, 'slow', 0, 1)

    def loader():
        entered.set()
        assert finish.wait(10)
        return b'value'

    def join():
        with bind_deadline(RequestDeadline(time.perf_counter(), 10)):
            return cache.get(key, lambda: pytest.fail('coalesced request loaded twice'), len)

    with ThreadPoolExecutor(2) as workers:
        first = workers.submit(cache.get, key, loader, len)
        assert entered.wait(2)
        second = workers.submit(join)
        try:
            with pytest.raises(TimeoutError):
                second.result(timeout=5.1)
            assert not second.done()
        finally:
            finish.set()
        assert first.result(2) == second.result(2) == b'value'
