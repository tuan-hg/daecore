"""The implemented dense strategy and the capacity state it can honestly report.

One strategy serves every generation: per-scope sign-code discovery with a
float32 cosine rescore of a bounded compact-vector head (``retrieval.dense``). The two
capacity figures are reported only after their evidence gates pass and are
backed by the qualification receipts; neither is an ingestion limit.
``capacity_unverified`` informs above the complete physical gate while the
strategy still fits its budget; ``capacity_blocked`` names an observed
inability to fit vector codes, the keyword reader, eligibility masks and the accurate head in the search cache.
"""
from __future__ import annotations

from dataclasses import dataclass
from threading import Lock

from daecore.retrieval import search_cache

# The minimum-host envelope is 1.5 GiB and grows with available host memory.
# Codes for ten million 768-dimensional occurrences need about 0.97 GiB
# including identities; ranking remains independent of the cache ceiling.
STRATEGY_ID = 'sign-code-coarse-rescore'

# Largest complete physical gate passed and largest implemented capacity backed
# by component tests and projection. ``None`` until the respective gate passes;
# the private scale-strategy receipts bind any nonnull value.
VERIFIED_MAX_CHUNKS: int | None = None
DESIGN_MAX_CHUNKS: int | None = None
CAPACITY_HEALTHY = 'healthy'
CAPACITY_UNVERIFIED = 'capacity_unverified'
CAPACITY_BLOCKED = 'capacity_blocked'

_observations = Lock()


def capacity_snapshot(owner=None) -> dict:
    """The latest scanned working set against the live budget; blocked is observed, not inferred."""
    with _observations:
        observed = None if getattr(owner, 'retired', False) else getattr(owner, 'capacity', None)
        return {'blocked': None, 'working_set_bytes': None, 'peak_working_set_bytes': None, 'budget_misses': None,
                **(observed if isinstance(observed, dict) else {}), 'capacity_bytes': search_cache.DENSE_CACHE.capacity}


def observe_working_set(owner, touched_bytes: int, codes_epoch: int) -> None:
    """Record one query's scanned working set.

    ``blocked`` follows the latest scan: one oversized scan (every partition
    for one request) must not report every later query as reloading. The peak
    and the miss count within the code epoch keep that history; a full
    replacement resets them.
    """
    with _observations:
        seen = owner.capacity
        if owner.retired or seen.get('codes_epoch', -1) > codes_epoch:
            return
        if seen.get('codes_epoch') != codes_epoch:
            seen.update(codes_epoch=codes_epoch, working_set_bytes=0, peak_working_set_bytes=0,
                        budget_misses=0, blocked=False)
        blocked = touched_bytes > search_cache.DENSE_CACHE.capacity
        seen['working_set_bytes'] = touched_bytes
        seen['peak_working_set_bytes'] = max(seen['peak_working_set_bytes'], touched_bytes)
        seen['budget_misses'] += int(blocked)
        seen['blocked'] = blocked


@dataclass(frozen=True)
class CapacityAssessment:
    state: str
    strategy: str
    chunk_count: int
    verified_max_chunks: int | None
    design_max_chunks: int | None
    working_set_bytes: int | None
    capacity_bytes: int
    notice: str | None
    peak_working_set_bytes: int | None = None
    budget_misses: int | None = None

    def as_dict(self) -> dict:
        return {
            'state': self.state, 'strategy': self.strategy, 'chunk_count': self.chunk_count,
            'verified_max_chunks': self.verified_max_chunks, 'design_max_chunks': self.design_max_chunks,
            'working_set_bytes': self.working_set_bytes, 'capacity_bytes': self.capacity_bytes,
            'notice': self.notice,
            'peak_working_set_bytes': self.peak_working_set_bytes, 'budget_misses': self.budget_misses,
            'search_cache_budget': search_cache.search_cache_budget(),
        }


def assess_capacity(chunk_count: int, *, observation: dict | None = None) -> CapacityAssessment:
    """Report the served population against the passed gates and the live code budget."""
    if observation is None:
        observation = capacity_snapshot()
    working = observation.get('working_set_bytes')
    budget = int(observation.get('capacity_bytes', 0))
    if observation.get('blocked'):
        state, notice = CAPACITY_BLOCKED, (
            'the latest search exceeded the shared cache budget; queries of that shape '
            'reload partitions every time until the population or budget changes'
        )
    elif working is None:
        state, notice = CAPACITY_UNVERIFIED, (
            'the search working set has not been measured in this process; '
            'the configured cache budget is not a usage measurement'
        )
    elif VERIFIED_MAX_CHUNKS is None or chunk_count > VERIFIED_MAX_CHUNKS:
        state, notice = CAPACITY_UNVERIFIED, (
            'the current strategy has no complete physical qualification at this population; '
            'component measurements and projections do not establish end-to-end capacity'
        )
    else:
        state, notice = CAPACITY_HEALTHY, None
    return CapacityAssessment(
        state=state, strategy=STRATEGY_ID, chunk_count=int(chunk_count),
        verified_max_chunks=VERIFIED_MAX_CHUNKS, design_max_chunks=DESIGN_MAX_CHUNKS,
        working_set_bytes=working, capacity_bytes=budget, notice=notice,
        peak_working_set_bytes=observation.get('peak_working_set_bytes'),
        budget_misses=observation.get('budget_misses'),
    )


__all__ = [
    'CAPACITY_BLOCKED', 'CAPACITY_HEALTHY', 'CAPACITY_UNVERIFIED',
    'DESIGN_MAX_CHUNKS', 'STRATEGY_ID', 'VERIFIED_MAX_CHUNKS', 'CapacityAssessment', 'assess_capacity',
    'capacity_snapshot', 'observe_working_set',
]
