"""Adaptive top-k expansion policy.

Off by default since 2026-09-04. The rerun repeats the whole pipeline, cross-encoder
included, and was measured not to change the delivered set. The flag stays until
the retrieval cutover removes the mechanism.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

FIBONACCI_LADDER = (3, 5, 8, 13, 21, 34, 55)

# Fallback zone vocabulary used when the caller does not pass a
# dynamically-discovered zone set. Kept narrow and well-known so the
# `insufficient_zone_coverage` trigger remains conservative — false
# positives (firing the trigger when no real zone-mismatch exists) cost
# one extra search hop; false negatives (missing a real mismatch) leave
# the caller on the smaller top_k. The trade-off favors silent quiescence
# over over-expansion. Searcher.hybrid_search overrides this with
# `SELECT DISTINCT source FROM chunks` at call time.
_FALLBACK_KNOWN_ZONES = frozenset(
    {"auth", "security", "storage", "memory", "retrieval", "observability", "cli", "setup"}
)


@dataclass(frozen=True)
class TopKDecision:
    top_k: int
    expanded: bool
    triggers: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class AdaptiveTopKPolicy:
    ladder: tuple[int, ...] = FIBONACCI_LADDER
    low_confidence_threshold: float = 0.55

    def enabled(self) -> bool:
        from daecore import envconf

        value = str(envconf.get("DAECORE_ADAPTIVE_TOPK")).strip().lower()
        return value in {"1", "on", "true", "yes"}

    def next_top_k(
        self,
        *,
        current_top_k: int,
        results: list[dict[str, Any]],
        query: str,
        expand_if_weak: bool = False,
        known_zones: frozenset[str] | set[str] | None = None,
    ) -> TopKDecision:
        if not self.enabled():
            return TopKDecision(current_top_k, False, [])
        triggers = self._triggers(
            results,
            query=query,
            expand_if_weak=expand_if_weak,
            known_zones=known_zones,
        )
        if not triggers:
            return TopKDecision(current_top_k, False, [])
        return TopKDecision(self._next_ladder_value(current_top_k), True, triggers)

    def _next_ladder_value(self, current: int) -> int:
        for value in self.ladder:
            if value > current:
                return value
        return self.ladder[-1]

    def _triggers(
        self,
        results: list[dict[str, Any]],
        *,
        query: str,
        expand_if_weak: bool,
        known_zones: frozenset[str] | set[str] | None = None,
    ) -> list[str]:
        triggers: list[str] = []
        if expand_if_weak:
            triggers.append("explicit_expand_if_weak")
        if not results:
            triggers.append("empty_results")
            return triggers
        # Retirement rule: low_confidence is the highest-volume trigger —
        # top-1 dense cosine < 0.55 is common for natural-question queries,
        # so every fire pays a second full pipeline pass. Retire it if, over
        # a 200+ recall window of queries.jsonl expansion records, fire-rate
        # exceeds 30% while expansion yield (new hits surviving into the
        # final top_k) stays under 5%.
        top_score = results[0].get("score")
        if isinstance(top_score, int | float) and top_score < self.low_confidence_threshold:
            triggers.append("low_confidence")
        # `low_diversity` and `hypothesis_dominance` were removed: they read
        # `zone`/`origin`/`standing`, which corpus result
        # rows never carry, so they were structurally dead on the only path
        # that evaluates this policy. They may re-enter once result rows
        # actually carry those coordinate columns — as new triggers with
        # their own retirement criteria, not by revert.
        query_zones = _mentioned_zones(query, known_zones=known_zones)
        result_zones = {str(item.get("zone")) for item in results if item.get("zone")}
        # Result-side zone evidence is REQUIRED: with zone-less results this
        # trigger previously fired whenever the query merely named >= 2
        # sources, re-running the whole search for nothing.
        if result_zones and len(query_zones) >= 2 and len(result_zones.intersection(query_zones)) <= 1:
            triggers.append("insufficient_zone_coverage")
        return triggers


def _mentioned_zones(
    query: str,
    *,
    known_zones: frozenset[str] | set[str] | None = None,
) -> set[str]:
    """Return query tokens that name a known zone.

    `known_zones` lets callers (`searcher.hybrid_search`) pass a
    dynamically-discovered zone set (e.g. `SELECT DISTINCT source FROM
    chunks` or `MemoryStore` zone vocabulary). When None the function
    falls back to a small built-in vocabulary so unit tests of the policy
    in isolation still classify common zone tokens correctly.
    """
    vocab = (
        frozenset(str(z).lower() for z in known_zones if z)
        if known_zones is not None
        else _FALLBACK_KNOWN_ZONES
    )
    tokens = set(re.findall(r"[a-zA-Z_]+", (query or "").lower()))
    return set(vocab.intersection(tokens))


__all__ = ["AdaptiveTopKPolicy", "FIBONACCI_LADDER", "TopKDecision"]
