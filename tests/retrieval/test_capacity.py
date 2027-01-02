"""Capacity reporting distinguishes passed gates, unverified size, and an observed budget miss."""
from __future__ import annotations

from daecore.retrieval import capacity


def test_unmeasured_and_retired_searchers_do_not_publish_zero_usage(monkeypatch):
    from daecore.retrieval.capacity import capacity_snapshot, observe_working_set
    from daecore.retrieval.searcher import _DenseCacheOwner

    monkeypatch.setattr(capacity, 'VERIFIED_MAX_CHUNKS', 1_000_000)
    owner = _DenseCacheOwner()
    for source in (None, owner):
        result = capacity.assess_capacity(10, observation=capacity_snapshot(source))
        assert result.state == capacity.CAPACITY_UNVERIFIED
        assert result.working_set_bytes is result.peak_working_set_bytes is result.budget_misses is None
        assert 'not been measured' in result.notice
        assert result.capacity_bytes > 0
    observe_working_set(owner, 0, 1)
    measured = capacity.assess_capacity(0, observation=capacity_snapshot(owner))
    assert measured.state == capacity.CAPACITY_HEALTHY
    assert measured.working_set_bytes == measured.peak_working_set_bytes == measured.budget_misses == 0
    owner.retired = True
    assert capacity_snapshot(owner)['working_set_bytes'] is None


def test_unverified_above_every_passed_gate_is_informative_not_blocked(monkeypatch):
    monkeypatch.setattr(capacity, 'VERIFIED_MAX_CHUNKS', None)
    assessment = capacity.assess_capacity(12, observation={'blocked': False, 'working_set_bytes': 0, 'capacity_bytes': 8})
    assert assessment.state == capacity.CAPACITY_UNVERIFIED
    assert assessment.strategy == capacity.STRATEGY_ID
    assert 'no complete physical qualification' in assessment.notice
    assert assessment.as_dict()['verified_max_chunks'] is None


def test_populations_within_a_passed_physical_gate_are_healthy(monkeypatch):
    monkeypatch.setattr(capacity, 'VERIFIED_MAX_CHUNKS', 1_000_000)
    monkeypatch.setattr(capacity, 'DESIGN_MAX_CHUNKS', 10_000_000)
    healthy = capacity.assess_capacity(1_000_000, observation={'blocked': False, 'working_set_bytes': 1, 'capacity_bytes': 8})
    above = capacity.assess_capacity(1_000_001, observation={'blocked': False, 'working_set_bytes': 1, 'capacity_bytes': 8})
    assert healthy.state == capacity.CAPACITY_HEALTHY and healthy.notice is None
    assert above.state == capacity.CAPACITY_UNVERIFIED
    assert above.as_dict()['design_max_chunks'] == 10_000_000


def test_an_observed_budget_miss_is_blocked_regardless_of_size(monkeypatch):
    monkeypatch.setattr(capacity, 'VERIFIED_MAX_CHUNKS', 1_000_000)
    blocked = capacity.assess_capacity(5, observation={'blocked': True, 'working_set_bytes': 9, 'capacity_bytes': 8})
    assert blocked.state == capacity.CAPACITY_BLOCKED
    assert 'shared cache budget' in blocked.notice
    assert blocked.working_set_bytes == 9 and blocked.capacity_bytes == 8


def test_reported_cache_budget_covers_live_caches_and_leaves_working_room():
    from daecore.retrieval import candidate_cache, search_cache

    budget = capacity.assess_capacity(0).as_dict()['search_cache_budget']
    components = budget['components']
    assert components['dense'] == search_cache.DENSE_CACHE.capacity
    assert components['first_stage'] == candidate_cache.FIRST_STAGE.capacity
    assert components['rerank'] == candidate_cache.RERANK_SCORES.capacity
    assert components['activity'] == candidate_cache.ACTIVITY_BODIES.capacity
    assert budget['configured_bytes'] == sum(components.values())
    assert budget['configured_bytes'] <= budget['limit_bytes'] * 3 // 4
    assert budget['headroom_bytes'] == budget['limit_bytes'] - budget['configured_bytes']
