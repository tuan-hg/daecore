"""Channel specs and budget policy for single-pass recall fusion.

A recall draws from two structurally distinct channels of one index: corpus
rows (workspace-scoped, coordinate-ranked) and projected store memory
(installation-global, ranked on relevance alone). They are separate because
their admission and lifecycle rules differ — not because they need separate
pipelines. This module carries the per-channel retrieval parameters through a
single fused pass and owns the policy that cuts the fused order to one budget.

The channel guarantee lives in the SCORING WINDOW, not in the result list.
Corpus rows outnumber memory rows by roughly an order of magnitude, so a
relevance-only window would let volume starve memory candidates out of being
scored at all. Each channel therefore gets its own working window (computed by
the searcher's ordinary window formula) and the cross-encoder scores the union
in one batch, which is what puts both channels on one comparable scale.
Selection over that scale is relevance-first: `channel` labels a result, it
never ranks one.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# The conditional per-channel floor was RETIRED 2026-07-27. It guaranteed a
# channel presence in the RESULT LIST, which contradicts the two sentences
# above it: the channel guarantee belongs to the scoring window, and `channel`
# labels a result rather than ranking one. Nothing bounded the rank gap it
# would bridge — measured, it evicted corpus results ranked 4th and 5th for
# memory ranked 41st and 42nd — so it demoted better evidence to satisfy a
# quota. The volume asymmetry it was reaching for is already solved upstream by
# the per-channel scoring window, which guarantees memory is SCORED; what
# happens after that is an ordinary relevance comparison.


@dataclass(frozen=True)
class RerankChannel:
    """One channel's retrieval parameters for a fused pass.

    `rowids` is the channel's eligible membership set (already gated: corpus
    class + live state, or memory class + attention posture). `top_k` bounds
    what this channel may contribute before the fused budget applies; the
    remaining fields are the per-channel ranking policy that must survive
    fusion unchanged — memory passes `oci_config` disabled and threads no
    workspace priors, corpus passes both.

    ``top_k`` is the channel's downstream candidate/output depth. It may be
    wider than the recall budget to absorb reconstitution or live-store
    lifecycle attrition. ``rerank_top_k`` is the independent return-depth basis
    used to size the cross-encoder window; when omitted it defaults to
    ``top_k`` for callers that do not over-fetch.
    """

    name: str
    rowids: set[int]
    top_k: int
    dense_threshold: float | None = None
    oci_context: Any = None
    oci_config: Any = None
    local_workspace_ids: tuple[str, ...] | None = None
    foreign_floor: float | None = None
    rerank_top_k: int | None = None


class FusedSearchResults(dict[str, list[dict]]):
    """Per-channel results with adaptive-expansion telemetry.

    This is the mapping analogue of ``searcher.SearchResults``. Attribute
    storage is intentionally additive so ordinary dict callers and JSON
    handling keep their existing contract.
    """

    def __init__(
        self,
        *args: Any,
        expansion_metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.expansion_metadata = expansion_metadata


def _shared_rank(entry: tuple[str, dict]) -> tuple[int, float]:
    """Position in the one relevance order this recall actually established.

    Four tiers, because a recall does not always produce a single comparable
    order and pretending otherwise is how `channel` starts ranking results:

    0. `fused_rank` — the cross-encoder scored this row in the shared pass.
    1. `hybrid_rank` — the shared BM25+dense fusion order before channel
       admission. This keeps BM25-only rows comparable when they legitimately
       have no dense cosine.
    2. dense cosine — no shared hybrid rank is available (for example the
       dense-only paraphrase route or a secondary-variant-only row), but the
       dense lane runs ONCE over the whole index, so its score is comparable
       across channels by construction.
    3. no comparable signal — a lexical-fallback memory channel scores on
       token overlap plus strength, which shares no scale with a cosine or the
       indexed hybrid order. These sort last rather than being silently ranked
       against a different unit.
    """
    item = entry[1]
    rank = item.get('fused_rank')
    if rank is not None:
        return (0, float(rank))
    hybrid_rank = item.get('hybrid_rank')
    if hybrid_rank is not None:
        return (1, float(hybrid_rank))
    score = item.get('score')
    if isinstance(score, int | float) and item.get('score_kind') != 'lexical_overlap':
        return (2, -float(score))
    return (3, 0.0)


def _policy_ranked_pairs(
    results_by_channel: dict[str, list[dict]],
) -> list[tuple[str, dict]]:
    """Interleave channels without undoing policy already applied inside one.

    Cross-encoder rank (or dense score on an unscored path) determines which
    positions each channel earned in the shared order. Workspace/OCI policy
    may then permute *which row* occupies those positions inside the corpus
    channel. Pairing the channel's delivered order with its sorted shared
    positions preserves that permutation without changing the number or
    quality of slots the channel earned; ``channel`` itself never enters the
    rank key.
    """
    decorated: list[tuple[tuple[int, float], int, str, dict]] = []
    sequence = 0
    for name, items in results_by_channel.items():
        ranked_items = [
            item for item in items if not item.get('pending_projection')
        ]
        slots = sorted(_shared_rank((name, item)) for item in ranked_items)
        for item, slot in zip(ranked_items, slots, strict=True):
            decorated.append((slot, sequence, name, item))
            sequence += 1
    decorated.sort(key=lambda row: (row[0], row[1]))
    return [(name, item) for _slot, _seq, name, item in decorated]


def shared_order(results_by_channel: dict[str, list[dict]]) -> list[dict]:
    """The policy-preserving comparable order, without applying a budget."""
    return [item for _name, item in _policy_ranked_pairs(results_by_channel)]


def apply_fused_budget(
    results_by_channel: dict[str, list[dict]],
    *,
    budget: int,
) -> dict[str, list[dict]]:
    """Cut fused-ordered per-channel results to ONE budget, relevance-first.

    Selection is a plain relevance sort across channels on the shared order
    (see :func:`_shared_rank`). `channel` labels a result; it never ranks one,
    and no channel is owed a slot it did not earn.

    One reservation survives, and it is not about channels: rows carrying
    `pending_projection` are acknowledged writes that nothing has scored yet,
    because they are not in the index. A relevance-first cut would drop them
    every time, so a caller that just wrote a memory would not see it in the
    very next recall. They are reserved ahead of the cut, newest first, while
    budgets above one leave a slot available to comparable indexed evidence
    when any exists. This keeps read-your-write visibility without allowing a
    projection backlog to turn a normal shared window into unscored rows.
    """
    out: dict[str, list[dict]] = {name: [] for name in results_by_channel}
    if budget <= 0:
        return out

    flat: list[tuple[str, dict]] = [
        (name, item)
        for name, items in results_by_channel.items()
        for item in items
    ]
    ranked = _policy_ranked_pairs(results_by_channel)
    # Pending rows are an availability exception, not an alternate ranking
    # system. When comparable indexed evidence exists and the budget permits,
    # keep one slot for that order so an outbox backlog cannot turn the entire
    # recall into unscored writes. This is deliberately channel-neutral: the
    # ranked head may belong to corpus or memory. A pending-only recall still
    # uses the full window.
    pending_limit = budget if not ranked else max(1, budget - 1)
    pending = [
        pair for pair in flat if pair[1].get('pending_projection')
    ][-pending_limit:]
    kept = ranked[:max(0, budget - len(pending))] + pending
    for name, item in kept:
        out[name].append(item)
    return out
