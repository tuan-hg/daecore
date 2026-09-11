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

from daecore.retrieval.dense import STRATEGY_ID

# Largest complete physical gate passed and largest implemented capacity backed
# by component tests and projection. ``None`` until the respective gate passes;
# the private scale-strategy receipts bind any nonnull value.
VERIFIED_MAX_CHUNKS: int | None = None
DESIGN_MAX_CHUNKS: int | None = None
CAPACITY_HEALTHY = 'healthy'
CAPACITY_UNVERIFIED = 'capacity_unverified'
CAPACITY_BLOCKED = 'capacity_blocked'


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
        from daecore.retrieval.resource_budget import search_cache_budget

        return {
            'state': self.state, 'strategy': self.strategy, 'chunk_count': self.chunk_count,
            'verified_max_chunks': self.verified_max_chunks, 'design_max_chunks': self.design_max_chunks,
            'working_set_bytes': self.working_set_bytes, 'capacity_bytes': self.capacity_bytes,
            'notice': self.notice,
            'peak_working_set_bytes': self.peak_working_set_bytes, 'budget_misses': self.budget_misses,
            'search_cache_budget': search_cache_budget(),
        }


def assess_capacity(chunk_count: int, *, observation: dict | None = None) -> CapacityAssessment:
    """Report the served population against the passed gates and the live code budget."""
    if observation is None:
        from daecore.retrieval.dense import capacity_snapshot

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
]
