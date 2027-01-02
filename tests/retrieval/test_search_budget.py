"""The search envelope adapts to the host without changing any result.

The floor is the minimum-host contract, a larger host earns a larger envelope,
memory pressure only evicts, and every eviction leaves recall identical.
"""
from __future__ import annotations

import numpy as np
import pytest

from daecore.retrieval import capacity, resource_budget, search_cache
from daecore.retrieval.resource_budget import (
    DENSE_CACHE_BYTES,
    HEADROOM_FRACTION,
    SEARCH_CACHE_LIMIT_BYTES,
    plan_search_budget,
)
from tests.retrieval.test_unique_text_ranking import _put

GIB = 1 << 30
RESERVE = 2 << 30


def test_minimum_host_keeps_the_contract_floor():
    budget = plan_search_budget(16 * GIB, 6 * GIB, ram_reserve_bytes=RESERVE)
    assert budget.limit_bytes == SEARCH_CACHE_LIMIT_BYTES
    assert budget.dense_bytes == DENSE_CACHE_BYTES
    assert budget.source == 'floor'
    unknown = plan_search_budget(None, None, ram_reserve_bytes=RESERVE)
    assert (unknown.limit_bytes, unknown.dense_bytes, unknown.source) == (SEARCH_CACHE_LIMIT_BYTES, DENSE_CACHE_BYTES, 'floor')


def test_a_larger_host_earns_half_of_its_memory_above_the_minimum_up_to_a_share():
    grown = plan_search_budget(32 * GIB, 20 * GIB, ram_reserve_bytes=RESERVE)
    assert grown.source == 'host'
    assert grown.limit_bytes == SEARCH_CACHE_LIMIT_BYTES + 8 * GIB
    assert grown.dense_bytes == DENSE_CACHE_BYTES + int(8 * GIB * (1 - HEADROOM_FRACTION))
    capped = plan_search_budget(128 * GIB, 100 * GIB, ram_reserve_bytes=RESERVE)
    assert capped.limit_bytes == int(128 * GIB * resource_budget.HOST_SHARE_CAP)


def test_startup_memory_bounds_the_initial_allocation_without_lowering_the_host_ceiling():
    tight = plan_search_budget(32 * GIB, 5 * GIB, ram_reserve_bytes=RESERVE)
    assert tight.source == 'host'
    assert tight.limit_bytes == SEARCH_CACHE_LIMIT_BYTES + 8 * GIB
    assert tight.initial_dense_bytes == resource_budget.dense_share(3 * GIB)
    for available in (0, 1 * GIB):
        starved = plan_search_budget(32 * GIB, available, ram_reserve_bytes=RESERVE)
        assert starved.limit_bytes == tight.limit_bytes
        assert starved.initial_dense_bytes == DENSE_CACHE_BYTES


def test_a_busy_startup_can_recover_to_the_host_ceiling(isolated_cache):
    budget = plan_search_budget(32 * GIB, 0, ram_reserve_bytes=RESERVE)
    search_cache.activate_search_budget(budget)
    assert isolated_cache.capacity == DENSE_CACHE_BYTES < isolated_cache.configured == budget.dense_bytes
    for tick in range(1000, 2000):
        search_cache.observe_memory_pressure(now=float(tick), available_bytes=24 * GIB, reserve_bytes=RESERVE)
        if isolated_cache.capacity == isolated_cache.configured:
            break
    assert isolated_cache.capacity == budget.dense_bytes


def test_an_operator_override_fixes_the_envelope_without_going_below_the_floor():
    fixed = plan_search_budget(64 * GIB, 50 * GIB, ram_reserve_bytes=RESERVE, override_bytes=4 * GIB)
    assert (fixed.limit_bytes, fixed.source) == (4 * GIB, 'override')
    low = plan_search_budget(64 * GIB, 50 * GIB, ram_reserve_bytes=RESERVE, override_bytes=1 << 20)
    assert low.limit_bytes == SEARCH_CACHE_LIMIT_BYTES


def test_derived_budget_reads_the_registry_override(monkeypatch):
    monkeypatch.setenv('DAECORE_SEARCH_CACHE_MB', '4096')
    budget = resource_budget.derive_search_budget()
    assert budget.limit_bytes == 4096 << 20 and budget.source == 'override'
    assert resource_budget.dense_share(budget.limit_bytes) == budget.dense_bytes


@pytest.fixture
def isolated_cache(monkeypatch):
    """A fresh cache serving a floor envelope, so pressure sampling is live and isolated."""
    cache = search_cache.ByteCache(DENSE_CACHE_BYTES)
    cache.budget = plan_search_budget(None, None, ram_reserve_bytes=RESERVE)
    monkeypatch.setattr(search_cache, 'DENSE_CACHE', cache)
    return cache


def test_shrink_evicts_single_rows_masks_and_the_reader_before_row_blocks_and_codes(isolated_cache):
    """A whole resident row block costs a block of vector reads to restore; single
    rows, masks and the reader are cheap to reload and go first."""
    from daecore.retrieval.searcher import _DenseCacheOwner
    from daecore.retrieval.selection import ChunkSelection

    cache = isolated_cache
    owner = _DenseCacheOwner()
    entries = [
        ((owner, 'codes', 'corpus:x', 0, 0, 1), 'codes', 400),
        ((owner, 'row', 7, 0, 1), 'row', 100),
        ((owner, 'mask', ChunkSelection.corpus(), 0, 1, 0), 'mask', 100),
        ((owner, 'rows', 0, 0, 1), 'block', 100),
        ((owner, 'lexical-reader', 0, 1), 'reader', 100),
    ]
    cache.store(entries)
    assert cache.bytes == 800
    cache.resize(650)
    kept = {value for _, (value, _) in cache._entries.items()}
    assert kept == {'codes', 'block', 'reader'}
    cache.resize(500)
    kept = {value for _, (value, _) in cache._entries.items()}
    assert kept == {'codes', 'block'}
    cache.resize(450)
    kept = {value for _, (value, _) in cache._entries.items()}
    assert kept == {'codes'}, 'the row block leaves before the codes every query scans'
    cache.resize(300)
    assert cache.bytes == 0 and cache.capacity == 300


def test_an_entry_of_unknown_kind_is_refused_loudly_when_the_cache_shrinks(isolated_cache):
    from daecore.retrieval.searcher import _DenseCacheOwner

    cache = isolated_cache
    cache.store([((_DenseCacheOwner(), 'someday', 0, 0, 1), 'value', 100)])
    with pytest.raises(KeyError, match='someday'):
        cache.resize(50)


def test_pressure_needs_three_low_samples_a_second_apart_and_shrinks_by_a_quarter(isolated_cache):
    cache = isolated_cache
    start = cache.capacity
    reserve = 2 << 30
    low, fine = reserve - 1, reserve + 1
    assert not search_cache.observe_memory_pressure(now=10.0, available_bytes=low, reserve_bytes=reserve)
    assert not search_cache.observe_memory_pressure(now=10.5, available_bytes=low, reserve_bytes=reserve), 'memoized inside one second'
    assert not search_cache.observe_memory_pressure(now=11.0, available_bytes=low, reserve_bytes=reserve)
    assert not search_cache.observe_memory_pressure(now=12.0, available_bytes=fine, reserve_bytes=reserve), 'a healthy reading resets'
    for tick in (13.0, 14.0):
        assert not search_cache.observe_memory_pressure(now=tick, available_bytes=low, reserve_bytes=reserve)
    assert search_cache.observe_memory_pressure(now=15.0, available_bytes=low, reserve_bytes=reserve)
    assert cache.capacity == int(start * (1 - search_cache.PRESSURE_STEP))
    assert cache.pressure_events == 1 and cache.configured == start
    cache.resize(search_cache.PRESSURE_FLOOR_BYTES)
    for tick in (16.0, 17.0, 18.0):
        search_cache.observe_memory_pressure(now=tick, available_bytes=low, reserve_bytes=reserve)
    assert cache.capacity == search_cache.PRESSURE_FLOOR_BYTES, 'never below the floor'


def test_sustained_room_restores_the_ceiling_one_step_at_a_time_and_never_above_the_plan(isolated_cache):
    cache = isolated_cache
    reserve = 2 << 30
    shrunk = int(cache.configured * (1 - search_cache.PRESSURE_STEP))
    cache.resize(shrunk)
    cache.pressure_low_at = 99.0
    step = cache.configured - shrunk
    tight = reserve + step - 1
    for tick in range(100, 100 + 2 * search_cache.RECOVERY_SAMPLES):
        assert not search_cache.observe_memory_pressure(now=float(tick), available_bytes=tight, reserve_bytes=reserve)
    assert cache.capacity == shrunk, 'room below one step never restores'
    roomy = reserve + step
    for tick in range(200, 200 + search_cache.RECOVERY_SAMPLES - 1):
        assert not search_cache.observe_memory_pressure(now=float(tick), available_bytes=roomy, reserve_bytes=reserve)
    assert search_cache.observe_memory_pressure(now=230.0, available_bytes=roomy, reserve_bytes=reserve)
    assert cache.capacity == cache.configured
    for tick in range(300, 300 + search_cache.RECOVERY_SAMPLES + 1):
        assert not search_cache.observe_memory_pressure(now=float(tick), available_bytes=roomy << 4, reserve_bytes=reserve)
    assert cache.capacity == cache.configured, 'never above the configured ceiling'


def test_a_quiet_stretch_restores_one_step_without_thirty_samples(isolated_cache):
    cache = isolated_cache
    reserve = 2 << 30
    for tick in (10.0, 11.0, 12.0):
        search_cache.observe_memory_pressure(now=tick, available_bytes=reserve - 1, reserve_bytes=reserve)
    shrunk = cache.capacity
    assert shrunk < cache.configured and cache.pressure_low_at == 12.0
    roomy = reserve + (cache.configured - shrunk)
    quiet = 12.0 + search_cache.RECOVERY_SECONDS
    assert not search_cache.observe_memory_pressure(now=quiet - 1, available_bytes=roomy, reserve_bytes=reserve)
    assert search_cache.observe_memory_pressure(now=quiet, available_bytes=roomy, reserve_bytes=reserve)
    assert cache.capacity == cache.configured


def test_a_process_without_an_activated_envelope_never_samples_pressure(isolated_cache):
    isolated_cache.budget = None
    reserve = 2 << 30
    for tick in (10.0, 11.0, 12.0, 13.0):
        assert not search_cache.observe_memory_pressure(now=tick, available_bytes=0, reserve_bytes=reserve)
    assert isolated_cache.capacity == isolated_cache.configured and isolated_cache.pressure_low_samples == 0


def test_activation_sizes_the_dense_cache_and_health_reports_the_live_envelope(isolated_cache, monkeypatch):
    isolated_cache.budget = None
    floor = capacity.assess_capacity(0).as_dict()['search_cache_budget']
    assert (floor['limit_bytes'], floor['source'], floor['ram_total_bytes']) == (SEARCH_CACHE_LIMIT_BYTES, 'floor', None)
    monkeypatch.setenv('DAECORE_SEARCH_CACHE_MB', '4096')
    budget = search_cache.activate_search_budget()
    assert search_cache.DENSE_CACHE.budget is budget and budget.source == 'override'
    assert isolated_cache.configured == isolated_cache.capacity == budget.dense_bytes
    assert capacity.capacity_snapshot(None)['capacity_bytes'] == budget.dense_bytes
    live = capacity.assess_capacity(0).as_dict()['search_cache_budget']
    assert (live['limit_bytes'], live['source'], live['components']['dense']) == (4096 << 20, 'override', budget.dense_bytes)
    assert live['ram_total_bytes'] == budget.ram_total_bytes
    assert live['headroom_bytes'] >= live['limit_bytes'] // 4
    # A pressure shrink shows in the live component while the plan stays.
    isolated_cache.resize(budget.dense_bytes // 2)
    shrunk = capacity.assess_capacity(0).as_dict()['search_cache_budget']
    assert shrunk['components']['dense'] == budget.dense_bytes // 2 and shrunk['dense_planned_bytes'] == budget.dense_bytes


def test_a_pressure_shrink_never_changes_results(native_text_searcher, isolated_cache):
    searcher = native_text_searcher
    rng = np.random.default_rng(99)
    for i in range(60):
        _put(searcher, f'{i}.md', f'pressure passage {i}', vector=rng.normal(size=3).astype(np.float32))
    queries = np.array([[.9, .1, .2], [-.3, .8, .1]], dtype=np.float32)
    with searcher.read_snapshot():
        before = searcher._dense_retrieve_many(queries, 8)
    isolated_cache.pressure_low_samples = search_cache.PRESSURE_SAMPLES - 1
    shrunk = search_cache.observe_memory_pressure(now=1e6, available_bytes=0, reserve_bytes=1 << 30)
    assert shrunk and isolated_cache.capacity < isolated_cache.configured
    with searcher.read_snapshot():
        after = searcher._dense_retrieve_many(queries, 8)
    assert after == before


def test_activation_starts_the_pressure_sampler_over(isolated_cache):
    """Readings taken under the envelope an activation replaces say nothing about the new one."""
    from daecore.retrieval.searcher import _DenseCacheOwner

    cache = isolated_cache
    reserve = 2 << 30
    for tick in (10.0, 11.0):
        assert not search_cache.observe_memory_pressure(now=tick, available_bytes=reserve - 1, reserve_bytes=reserve)
    assert cache.pressure_low_samples == 2
    owner = _DenseCacheOwner()
    cache.store([((owner, 'lexical-reader', 0, 1), 'reader', 100), ((owner, 'codes', 'memory', 0, 0, 1), 'codes', 100)])
    search_cache.configure_capacity(cache.configured, budget=cache.budget)
    assert cache.pressure_low_samples == 0 and cache.pressure_low_at == 0.0
    assert {key[1] for key in cache._entries} == {'codes'}, 'a reader built before activation reloads at its share'
    assert not search_cache.observe_memory_pressure(now=12.0, available_bytes=reserve - 1, reserve_bytes=reserve)
    assert cache.capacity == cache.configured, 'one low reading under the new envelope never shrinks it'


def test_a_regrown_ceiling_drops_the_keyword_reader_so_it_returns_at_the_recovered_share(isolated_cache):
    """The reader sizes its page cache from the live ceiling when it is built; after
    a regrow it reloads once, at the larger share, while everything else stays."""
    from daecore.retrieval.searcher import _DenseCacheOwner

    cache = isolated_cache
    owner = _DenseCacheOwner()
    reserve = 2 << 30
    for tick in (10.0, 11.0, 12.0):
        search_cache.observe_memory_pressure(now=tick, available_bytes=reserve - 1, reserve_bytes=reserve)
    shrunk = cache.capacity
    assert shrunk < cache.configured
    cache.store([((owner, 'lexical-reader', 0, 1), 'reader', 100), ((owner, 'codes', 'memory', 0, 0, 1), 'codes', 100)])
    roomy = reserve + (cache.configured - shrunk)
    assert search_cache.observe_memory_pressure(now=12.0 + search_cache.RECOVERY_SECONDS, available_bytes=roomy, reserve_bytes=reserve)
    assert cache.capacity == cache.configured
    assert {key[1] for key in cache._entries} == {'codes'}, 'the reader reloads at the recovered share; the codes stay'


def test_a_shrunk_ceiling_drops_the_keyword_reader_even_when_cheaper_entries_covered_the_cut(isolated_cache):
    """A shrink that single rows already satisfy would leave the reader holding the
    share of the ceiling it was built under; it reloads once, at the live share."""
    from daecore.retrieval.searcher import _DenseCacheOwner

    cache = isolated_cache
    owner = _DenseCacheOwner()
    reserve = 2 << 30
    cache.store([((owner, 'row', 7, 0, 1), 'row', 100), ((owner, 'lexical-reader', 0, 1), 'reader', 100),
                 ((owner, 'codes', 'memory', 0, 0, 1), 'codes', 100)])
    for tick in (10.0, 11.0):
        assert not search_cache.observe_memory_pressure(now=tick, available_bytes=reserve - 1, reserve_bytes=reserve)
    assert search_cache.observe_memory_pressure(now=12.0, available_bytes=reserve - 1, reserve_bytes=reserve)
    assert cache.capacity < cache.configured and cache.bytes <= cache.capacity
    assert {key[1] for key in cache._entries} == {'row', 'codes'}, 'only the reader moves; it reloads at the live share'
