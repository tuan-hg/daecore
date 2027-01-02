"""What one search touches, reported against the memory it may use."""


from daecore.retrieval import (
    capacity,
    search_cache,
)
from daecore.retrieval.searcher import _DenseCacheOwner
from daecore.retrieval.selection import ChunkSelection
from daecore.storage import native
from tests.retrieval.test_unique_text_ranking import _put


def test_capacity_history_belongs_to_its_reader_owner(monkeypatch):
    left, right = _DenseCacheOwner(), _DenseCacheOwner()
    monkeypatch.setattr(search_cache.DENSE_CACHE, 'capacity', 8)
    capacity.observe_working_set(left, 20, 1)
    capacity.observe_working_set(right, 4, 1)
    assert capacity.capacity_snapshot(left)['blocked'] is True
    assert capacity.capacity_snapshot(left)['budget_misses'] == 1
    assert capacity.capacity_snapshot(right)['blocked'] is False
    assert capacity.capacity_snapshot(right)['budget_misses'] == 0
    assert capacity.capacity_snapshot(right)['peak_working_set_bytes'] == 4


def test_working_set_beyond_the_code_budget_is_reported_as_blocked(native_text_searcher, monkeypatch):
    searcher = native_text_searcher
    _put(searcher, 'a.md', 'budget text')
    assert searcher._dense_retrieve([1., 0., 0.], 1)
    assert capacity.capacity_snapshot(searcher._dense_cache_owner)['blocked'] is False
    monkeypatch.setattr(search_cache.DENSE_CACHE, 'capacity', 8)
    assert searcher._dense_retrieve([1., 0., 0.], 1)
    assert capacity.capacity_snapshot(searcher._dense_cache_owner)['blocked'] is True
    assert capacity.capacity_snapshot(searcher._dense_cache_owner)['working_set_bytes'] > 8


def test_a_full_replacement_resets_the_capacity_latch(native_text_searcher, monkeypatch):
    searcher = native_text_searcher
    _put(searcher, 'a.md', 'budget text')
    monkeypatch.setattr(search_cache.DENSE_CACHE, 'capacity', 8)
    assert searcher._dense_retrieve([1., 0., 0.], 1)
    assert capacity.capacity_snapshot(searcher._dense_cache_owner)['blocked'] is True
    monkeypatch.setattr(search_cache.DENSE_CACHE, 'capacity', search_cache.DENSE_CACHE_BYTES)
    searcher.conn.execute("INSERT INTO search_scope_revisions VALUES('codes', 1)")
    searcher.conn.commit()
    assert searcher._dense_retrieve([1., 0., 0.], 1)
    snapshot = capacity.capacity_snapshot(searcher._dense_cache_owner)
    assert snapshot['blocked'] is False and snapshot['budget_misses'] == 0
    assert native.BLOCK_ROWS <= snapshot['working_set_bytes'] <= native.BLOCK_ROWS + 8 * 1024


def test_capacity_observations_cannot_revive_a_retired_or_older_generation(native_text_searcher):
    owner = native_text_searcher._dense_cache_owner
    capacity.observe_working_set(owner, 100, 2)
    before = capacity.capacity_snapshot(owner)
    capacity.observe_working_set(owner, 999, 1)
    assert capacity.capacity_snapshot(owner) == before
    owner.retired = True
    capacity.observe_working_set(owner, 999, 3)
    assert capacity.capacity_snapshot(owner)['working_set_bytes'] is None


def test_a_fitting_scan_clears_blocked_and_the_miss_stays_counted(native_text_searcher, monkeypatch):
    searcher = native_text_searcher
    _put(searcher, 'a.md', 'budget text')
    monkeypatch.setattr(search_cache.DENSE_CACHE, 'capacity', 8)
    assert searcher._dense_retrieve([1., 0., 0.], 1)
    missed = capacity.capacity_snapshot(searcher._dense_cache_owner)
    assert missed['blocked'] is True and missed['budget_misses'] >= 1
    monkeypatch.setattr(search_cache.DENSE_CACHE, 'capacity', search_cache.DENSE_CACHE_BYTES)
    assert searcher._dense_retrieve([1., 0., 0.], 1)
    fitting = capacity.capacity_snapshot(searcher._dense_cache_owner)
    assert fitting['blocked'] is False, 'one oversized scan must not report every later query as reloading'
    assert fitting['budget_misses'] == missed['budget_misses']
    assert fitting['peak_working_set_bytes'] >= fitting['working_set_bytes'] > 0
    assert fitting['capacity_bytes'] == search_cache.DENSE_CACHE_BYTES


def test_combined_capacity_includes_the_keyword_reader_once(native_text_searcher, monkeypatch):
    searcher = native_text_searcher
    _put(searcher, 'budget.md', 'keyword reader budget')
    assert searcher._dense_retrieve([1., 0., 0.], 1)
    initial = capacity.capacity_snapshot(searcher._dense_cache_owner)['working_set_bytes']
    monkeypatch.setattr(search_cache.DENSE_CACHE, 'capacity', initial)
    with searcher.read_snapshot():
        *_, stages = searcher._first_stage([('keyword', [1., 0., 0.])], selection=ChunkSelection())
    snapshot = capacity.capacity_snapshot(searcher._dense_cache_owner)
    assert snapshot['working_set_bytes'] == stages['working_set_bytes'] > initial
    assert snapshot['blocked'] is True and snapshot['budget_misses'] == 1
