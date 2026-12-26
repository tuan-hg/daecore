"""Channel specs and budget policy for single-pass recall fusion.

A recall draws from two structurally distinct channels of one index: corpus
rows (workspace-scoped) and projected store memory (installation-global).
Both rank on query/content relevance alone. They are separate because their
admission and retirement rules differ — not because they need separate
pipelines or compute allowances. This module carries the per-channel
membership and post-ranking policies through one fused pass and owns the
policy that cuts the fused order to one result budget.

Candidate generation forms one relevance-ordered union across corpus and
generated memory. The cross-encoder scores at most the first `RERANK_MAX`
candidates of that combined order. There is no per-channel rerank window or
scoring quota:
`channel` labels a result and selects the policy applied after scoring, but it
never grants rank priority or model capacity.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from daecore.retrieval.selection import ChunkSelection

# Each lane nominates its best texts for every query form, and only a nominated
# text can be reranked.
LANE_DEPTH = 50
# The most candidates one search reranks, twice what a slow device gets to. The
# relevance mappings are bound to it: after a change, refit them or check that
# their numbers still hold.
RERANK_MAX = 50

# Delivery follows one global order. A per-channel floor can evict highly
# ranked evidence for an arbitrarily weaker row merely to guarantee channel
# representation. The combined retrieval order therefore decides both which
# results are delivered and which candidates the cross-encoder scores.


@dataclass(frozen=True)
class RerankChannel:
    """Eligibility for one evidence class; it allocates no ranking slots."""

    name: str
    selection: ChunkSelection


class FusedSearchResults(dict[str, list[dict]]):
    """One ranking partitioned by presentation channel, with its qualification."""

    def __init__(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.calibration_binding = None
        self.memory_degradation = None
        self.rerank_degradation = None
        self.ranking_read = None
        self.memory_observations = {}
        self.stages = {}


def _shared_rank(item: dict) -> tuple[int, int]:
    for tier, field in enumerate(('fused_rank', 'hybrid_rank')):
        if item.get(field) is not None:
            return tier, item[field]
    return 2, 0


def shared_order(results_by_channel: dict[str, list[dict]]) -> list[dict]:
    """Reassemble the chosen order without comparing unlike scores.

    Reranked results carry fused_rank; fusion-only results use hybrid_rank.
    """
    entries = [item for items in results_by_channel.values() for item in items]
    return sorted(entries, key=_shared_rank)
