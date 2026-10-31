"""Query vectors are reusable; model identity and mutable call state are not."""
from __future__ import annotations

import gc
import hashlib
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from daecore.inference.execution import inference_request, request_budget
from daecore.request_deadline import (
    RequestDeadline,
    RequestDeadlineExceeded,
    bind_deadline,
    current_deadline,
)
from daecore.retrieval.query_cache import QueryEmbeddingCache
from daecore.retrieval.searcher import query_variant_pairs


class Model:
    def __init__(self, offset=0):
        self.calls = []
        self.offset = offset

    def embed(self, texts, *, input_role):
        assert input_role == 'query'
        self.calls.append(tuple(texts))
        return [np.frombuffer(hashlib.sha256(text.encode()).digest(), dtype=np.uint8).astype(np.float32)
                + self.offset for text in texts]


def test_cached_forms_match_uncached_bytes_without_rebatching():
    model = Model()
    query = 'What changed? How are retries handled? Why did the process stop?'
    uncached = query_variant_pairs(model, query)
    cache = QueryEmbeddingCache()
    first = query_variant_pairs(model, query, cache=cache)
    second = query_variant_pairs(model, query, cache=cache)
    assert len(model.calls) == 2
    assert model.calls[0] == model.calls[1] and len(model.calls[0]) == 3
    for original, loaded, reused in zip(uncached, first, second, strict=True):
        assert original[0] == loaded[0] == reused[0]
        assert original[1].tobytes() == loaded[1].tobytes() == reused[1].tobytes()
        assert original[1].dtype == loaded[1].dtype == reused[1].dtype
    first[0][1][:] = 999
    third = query_variant_pairs(model, query, cache=cache)
    np.testing.assert_array_equal(third[0][1], uncached[0][1])
    assert cache.snapshot()['hits'] == 2


def test_key_keeps_exact_unicode_text_and_form_boundaries():
    model, cache = Model(), QueryEmbeddingCache()
    forms = [('a', 'bc'), ('ab', 'c'), ('é',), ('e\u0301',), ('A',), ('a',)]
    for batch in forms:
        cache.embed(model, batch)
    assert len(model.calls) == len(forms)
    assert all(isinstance(key, bytes) and len(key) == 32 for key in cache._entries)
    assert all(isinstance(value, int) for value in cache.snapshot().values())


def test_replacement_model_cannot_reuse_or_be_retained_by_the_cache():
    old, cache = Model(), QueryEmbeddingCache()
    before = cache.embed(old, ['question'])[0]
    new = Model(offset=1)
    after = cache.embed(new, ['question'])[0]
    np.testing.assert_array_equal(after, before + 1)
    assert len(new.calls) == 1
    ref = weakref.ref(new)
    del new
    gc.collect()
    assert ref() is None
    assert cache.snapshot()['entries'] == cache.snapshot()['bytes'] == 0


def test_byte_bound_evicts_old_vectors_and_oversized_entries_are_not_saved():
    model = Model()
    probe = QueryEmbeddingCache()
    probe.embed(model, ['one'])
    one_entry = probe.snapshot()['bytes']
    cache = QueryEmbeddingCache(capacity=one_entry)
    for text in ('one', 'two', 'one'):
        cache.embed(model, [text])
        assert cache.snapshot()['bytes'] <= one_entry
    assert cache.snapshot()['evictions'] == 2
    too_small = QueryEmbeddingCache(capacity=one_entry - 1)
    too_small.embed(model, ['one'])
    assert too_small.snapshot()['entries'] == too_small.snapshot()['bytes'] == 0
    disabled = QueryEmbeddingCache(capacity=0)
    disabled.embed(model, ['one'])
    disabled.embed(model, ['one'])
    assert disabled.snapshot()['misses'] == 2 and disabled.snapshot()['bytes'] == 0


def _wait_for(predicate):
    until = time.monotonic() + 5
    while time.monotonic() < until:
        if predicate():
            return
        time.sleep(.005)
    pytest.fail('concurrent query did not reach its expected boundary')


@pytest.mark.parametrize('fail', [False, True])
def test_identical_calls_share_one_inference_and_never_cache_failure(fail):
    entered, release = threading.Event(), threading.Event()
    cache = QueryEmbeddingCache()

    class BlockedModel(Model):
        def embed(self, texts, **kwargs):
            entered.set()
            assert release.wait(5)
            if fail:
                raise RuntimeError('provider failed')
            return super().embed(texts, **kwargs)

    model = BlockedModel()
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(cache.embed, model, ['same question']) for _ in range(4)]
        try:
            assert entered.wait(5)
            _wait_for(lambda: cache.snapshot()['coalesced'] == 3)
        finally:
            release.set()
        if fail:
            for future in futures:
                with pytest.raises(RuntimeError, match='provider failed'):
                    future.result(timeout=5)
            assert cache.snapshot()['entries'] == cache.snapshot()['in_flight'] == 0
        else:
            results = [future.result(timeout=5)[0].tobytes() for future in futures]
            assert results == [results[0]] * 4 and len(model.calls) == 1


def test_old_inflight_completion_cannot_repopulate_a_replacement_session():
    entered, release = threading.Event(), threading.Event()
    cache = QueryEmbeddingCache()

    class BlockedModel(Model):
        def embed(self, texts, **kwargs):
            entered.set()
            assert release.wait(5)
            return super().embed(texts, **kwargs)

    old, new = BlockedModel(), Model(offset=1)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(cache.embed, old, ['same'])
        try:
            assert entered.wait(5)
            expected = cache.embed(new, ['same'])[0]
        finally:
            release.set()
        pending.result(timeout=5)
    np.testing.assert_array_equal(cache.embed(new, ['same'])[0], expected)
    assert len(new.calls) == 1


def test_shared_session_retirement_invalidates_a_live_views_cached_vectors():
    model, cache = Model(), QueryEmbeddingCache()
    model.execution_identity = ('session', 0)
    before = cache.embed(model, ['same'])[0]
    model.execution_identity = None
    model.offset = 1
    after = cache.embed(model, ['same'])[0]
    np.testing.assert_array_equal(after, before + 1)
    assert cache.snapshot()['entries'] == 0
    model.execution_identity = ('session', 1)
    cache.embed(model, ['same'])
    cache.embed(model, ['same'])
    assert len(model.calls) == 3


def test_native_generation_change_during_inference_prevents_cache_publication():
    cache = QueryEmbeddingCache()

    class Recovering(Model):
        execution_identity = ('session', 0)

        def embed(self, texts, **kwargs):
            result = super().embed(texts, **kwargs)
            self.execution_identity = ('session', len(self.calls))
            return result

    model = Recovering()
    cache.embed(model, ['same'])
    cache.embed(model, ['same'])
    assert len(model.calls) == 2
    assert cache.snapshot()['entries'] == 0


@pytest.mark.parametrize('bad', ['count', 'dimension', 'nan', 'object'])
def test_bad_output_preserves_unrelated_cached_queries_and_next_call_retries(bad):
    cache = QueryEmbeddingCache()

    class BrokenModel(Model):
        broken = False

        def embed(self, texts, **kwargs):
            result = super().embed(texts, **kwargs)
            if self.broken:
                if bad == 'count':
                    result.pop()
                elif bad == 'dimension':
                    result[-1] = np.zeros(3)
                elif bad == 'nan':
                    result[-1][0] = np.nan
                else:
                    result[-1] = np.asarray(['not numeric'])
            return result

    model = BrokenModel()
    cache.embed(model, ['warm'])
    model.broken = True
    with pytest.raises(ValueError):
        cache.embed(model, ['a', 'b'])
    assert cache.snapshot()['entries'] == 1
    model.broken = False
    cache.embed(model, ['warm'])
    assert len(model.calls) == 2
    cache.embed(model, ['a', 'b'])
    assert len(model.calls) == 3


def test_pending_limit_does_not_grow_with_distinct_queries(monkeypatch):
    monkeypatch.setattr('daecore.retrieval.query_cache._MAX_PENDING', 1)
    entered, release = threading.Event(), threading.Event()
    cache = QueryEmbeddingCache()

    class ModelWithSlowQuery(Model):
        def embed(self, texts, **kwargs):
            if texts == ['slow']:
                entered.set()
                assert release.wait(5)
            return super().embed(texts, **kwargs)

    model = ModelWithSlowQuery()
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(cache.embed, model, ['slow'])
        try:
            assert entered.wait(5)
            cache.embed(model, ['fast'])
            assert cache.snapshot()['in_flight'] == 1
            assert cache.snapshot()['entries'] == 0
            assert cache.snapshot()['bypasses'] == 1
        finally:
            release.set()
        pending.result(timeout=5)


def test_cache_accepts_unicode_and_form_counts_supported_by_the_embedder():
    class UnicodeModel(Model):
        def embed(self, texts, *, input_role):
            self.calls.append(tuple(texts))
            return [np.array([len(text), ord(text[-1])], dtype=np.float32) for text in texts]

    model, cache = UnicodeModel(), QueryEmbeddingCache()
    forms = ['deploy \ud800', 'literal \\ud800', 'third', 'fourth']
    first = cache.embed(model, forms)
    second = cache.embed(model, forms)
    assert len(model.calls) == 1
    assert first[0].tobytes() != first[1].tobytes()
    assert [row.tobytes() for row in first] == [row.tobytes() for row in second]


def test_optional_cache_does_not_require_weak_references():
    class SlottedModel:
        __slots__ = ()

        def embed(self, texts, *, input_role):
            return [np.array([1.], dtype=np.float32) for _ in texts]

    cache = QueryEmbeddingCache()
    assert cache.embed(SlottedModel(), ['query'])[0].tolist() == [1.]
    assert cache.snapshot()['bypasses'] == 1 and cache.snapshot()['entries'] == 0


def test_one_failed_query_preserves_other_inflight_waiters():
    entered, release = threading.Event(), threading.Event()
    cache = QueryEmbeddingCache()

    class ConcurrentModel(Model):
        def embed(self, texts, *, input_role):
            if texts == ['slow']:
                entered.set()
                assert release.wait(5)
            if texts == ['broken']:
                raise RuntimeError('one query failed')
            return super().embed(texts, input_role=input_role)

    model = ConcurrentModel()
    cache.embed(model, ['warm'])
    with ThreadPoolExecutor(max_workers=2) as pool:
        leader = pool.submit(cache.embed, model, ['slow'])
        try:
            assert entered.wait(5)
            follower = pool.submit(cache.embed, model, ['slow'])
            _wait_for(lambda: cache.snapshot()['coalesced'] == 1)
            with pytest.raises(RuntimeError, match='one query failed'):
                cache.embed(model, ['broken'])
            assert cache.snapshot()['in_flight'] == 1
            assert cache.snapshot()['entries'] == 1
        finally:
            release.set()
        assert leader.result(timeout=5)[0].tobytes() == follower.result(timeout=5)[0].tobytes()
    cache.embed(model, ['slow'])
    assert model.calls.count(('slow',)) == 1


def _request(cache, model, deadline, forms=('same question',)):
    with bind_deadline(deadline), inference_request(deadline=deadline.deadline):
        return query_variant_pairs(model, forms[0], cache=cache)


def test_expired_follower_leaves_shared_work_and_live_peer_running():
    entered, release = threading.Event(), threading.Event()
    cache = QueryEmbeddingCache()

    class Blocked(Model):
        def embed(self, texts, **kwargs):
            entered.set()
            assert release.wait(5)
            return super().embed(texts, **kwargs)

    model = Blocked()
    long = RequestDeadline(time.perf_counter(), 5)
    with ThreadPoolExecutor(max_workers=3) as pool:
        leader = pool.submit(_request, cache, model, long)
        try:
            assert entered.wait(5)
            short = RequestDeadline(time.perf_counter(), .15)
            expired = pool.submit(_request, cache, model, short)
            peer = pool.submit(_request, cache, model, long)
            _wait_for(lambda: cache.snapshot()['coalesced'] == 2)
            with pytest.raises(RequestDeadlineExceeded):
                expired.result(timeout=2)
            assert not leader.done() and not peer.done()
            assert cache.snapshot()['in_flight'] == 1
        finally:
            release.set()
        assert leader.result(timeout=5)[0][1].tobytes() == peer.result(timeout=5)[0][1].tobytes()
    assert len(model.calls) == 1
    assert cache.snapshot()['entries'] == 1


@pytest.mark.parametrize('failure', ['provider', 'deadline', 'cancel', 'invalid'])
@pytest.mark.parametrize('retry_fails', [False, True])
def test_failed_leader_retries_live_peers_separately_with_their_original_budgets(failure, retry_fails):
    entered, release = threading.Event(), threading.Event()
    cache = QueryEmbeddingCache()
    attempts = []
    fault = {'provider': RuntimeError('shared provider failure'),
             'deadline': RequestDeadlineExceeded(.1, 100),
             'cancel': KeyboardInterrupt(), 'invalid': None}[failure]

    class FailedLeader(Model):
        def embed(self, texts, **kwargs):
            attempts.append((current_deadline(), request_budget(), tuple(texts)))
            if len(attempts) == 1:
                entered.set()
                assert release.wait(5)
                if fault is None:
                    return []
                raise fault
            if retry_fails:
                raise ValueError('own retry failed')
            return super().embed(texts, **kwargs)

    model = FailedLeader()
    deadlines = [RequestDeadline(time.perf_counter(), 5 + i) for i in range(3)]
    original_ends = [deadline.deadline for deadline in deadlines]
    with ThreadPoolExecutor(max_workers=3) as pool:
        leader = pool.submit(_request, cache, model, deadlines[0])
        try:
            assert entered.wait(5)
            peers = [pool.submit(_request, cache, model, d) for d in deadlines[1:]]
            _wait_for(lambda: cache.snapshot()['coalesced'] == 2)
        finally:
            release.set()
        with pytest.raises(type(fault) if fault is not None else ValueError):
            leader.result(timeout=5)
        for peer in peers:
            if retry_fails:
                with pytest.raises(ValueError, match='own retry failed'):
                    peer.result(timeout=5)
            else:
                assert peer.result(timeout=5)[0][1].shape == (32,)
    assert len(attempts) == 3, 'one failed shared call and exactly one separate attempt per live peer'
    assert len({id(budget) for _, budget, _ in attempts}) == 3
    assert {deadline for deadline, _, _ in attempts} == set(deadlines)
    assert [deadline.deadline for deadline in deadlines] == original_ends
    assert all(budget.deadline == deadline.deadline and forms == ('same question',)
               for deadline, budget, forms in attempts)
    assert cache.snapshot()['entries'] == cache.snapshot()['in_flight'] == 0


@pytest.mark.parametrize('path', ['miss', 'hit', 'identityless', 'slotted', 'disabled'])
def test_expired_caller_cannot_use_a_hit_or_bypass(path):
    calls = []

    class Slotted:
        __slots__ = ()

        def embed(self, texts, **kwargs):
            calls.append(tuple(texts))
            return [[1.] for _ in texts]

    model = Slotted() if path == 'slotted' else Model()
    cache = QueryEmbeddingCache(capacity=0) if path == 'disabled' else QueryEmbeddingCache()
    if path == 'identityless':
        model.execution_identity = None
    if path == 'hit':
        cache.embed(model, ['same question'])
    with bind_deadline(RequestDeadline(time.perf_counter() - 1, .1)):
        with pytest.raises(RequestDeadlineExceeded):
            cache.embed(model, ['same question'])
    assert len(calls if path == 'slotted' else model.calls) == (1 if path == 'hit' else 0)


def test_completed_native_work_is_not_returned_or_cached_after_its_caller_expires():
    deadline = RequestDeadline(time.perf_counter(), 5)

    class Late(Model):
        def embed(self, texts, **kwargs):
            # Advance only this request's deadline, without changing global clocks.
            deadline.deadline = time.perf_counter() - 1
            return super().embed(texts, **kwargs)

    model, cache = Late(), QueryEmbeddingCache()
    with bind_deadline(deadline), pytest.raises(RequestDeadlineExceeded):
        cache.embed(model, ['same question'])
    assert len(model.calls) == 1
    assert cache.snapshot()['entries'] == cache.snapshot()['in_flight'] == 0


def test_shutdown_while_waiting_does_not_cancel_or_retry_shared_work():
    entered, release, stopping = threading.Event(), threading.Event(), threading.Event()
    cache = QueryEmbeddingCache()

    class Blocked(Model):
        def embed(self, texts, **kwargs):
            entered.set()
            assert release.wait(5)
            return super().embed(texts, **kwargs)

    def check_wait():
        if stopping.is_set():
            raise RuntimeError('service stopping')

    model = Blocked()
    deadline = RequestDeadline(time.perf_counter(), 5, check_wait=check_wait)
    with ThreadPoolExecutor(max_workers=2) as pool:
        leader = pool.submit(cache.embed, model, ['same question'])
        try:
            assert entered.wait(5)
            peer = pool.submit(_request, cache, model, deadline)
            _wait_for(lambda: cache.snapshot()['coalesced'] == 1)
            stopping.set()
            with pytest.raises(RuntimeError, match='service stopping'):
                peer.result(timeout=2)
            assert not leader.done()
        finally:
            release.set()
        assert leader.result(timeout=5)[0].shape == (32,)
    assert len(model.calls) == 1
