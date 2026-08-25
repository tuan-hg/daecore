"""Coordinate-bias scorer for proactive Salience ranking.

Scope boundary: retrieval ranking no longer applies any coordinate bias — that
half was retired, and reactive recall now ranks on query/content relevance
alone. The scorer survives only for the proactive Salience surface
(``salience.engine`` → ``salience.infer``), which is why it lives here rather
than under ``retrieval``: keeping it there left a production layer holding code
whose sole consumer is unshipped. Nothing here is reachable from ``recall`` or
the fusion path, and its coefficients are fixed defaults — no config table
feeds them.

A pure, deterministic re-scorer that biases candidate memory records by their
typed coordinates (spatial zone + code anchors, temporal validity, causal
proximity) relative to a situation. It operates over ``MemoryRecord``s, which
carry the coordinate fields; search results are chunk-based and do not, so it
is applied by the caller after candidate records are loaded.

Scale handling: the canon formula ``alpha*cosine + beta*bm25 + ...`` assumes a
[0,1] base relevance, but production fuses with RRF (tiny ~0.01-0.03 scores) or
a reranker (a different scale). Rather than depend on the unknown base scale,
``apply_coordinate_bias`` min-max-normalizes the base score over the candidate
set to [0,1] before adding the coordinate terms, so the conservative canon
coefficients (gamma/delta/epsilon/zeta) carry their intended modest weight
regardless of how the base was produced.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from daecore.memory.schema import MemoryRecord


@dataclass(frozen=True)
class SpatialBiasConfig:
    """Coordinate-bias coefficients for the unshipped proactive scorer.

    Not an operator surface: the `[retrieval.spatial_bias]` table was retired
    with the rest of the Salience configuration, so these are fixed defaults
    the scorer reads. Reactive retrieval applies no coordinate bias; changing
    them never reorders `recall`.

    Conservative canon baseline. The search layer already produces the base
    relevance (alpha*cosine + beta*bm25); the coordinate-bias scorer normalizes
    that base to [0,1] and adds the spatial/anchor/temporal/causal terms on top.
    alpha/beta are retained for provenance/documentation only — the scorer
    consumes gamma/delta/epsilon/zeta.
    """
    alpha: float = 1.0
    beta: float = 0.5
    gamma: float = 0.2
    delta: float = 0.2
    epsilon: float = 0.1
    zeta: float = 0.1


# Temporal decay half-life (days) for records observed outside their validity
# window. A record one half-life past invalid_at scores 0.5 on the temporal
# axis; the bias never goes negative (out-of-window only attenuates the boost).
_TEMPORAL_HALFLIFE_DAYS = 30.0

_UNANCHORED = 'unanchored'


@dataclass(frozen=True)
class QueryContext:
    """The situation a Salience inference runs against.

    All fields default to the null/empty value; under the null-axis rule an
    absent field simply zeroes its coordinate term, so an empty context yields
    no bias and preserves the base ordering.
    """
    zone: str | None = None
    code_anchors: tuple[dict[str, Any], ...] = ()
    now: datetime | None = None
    causal_anchor_ids: tuple[str, ...] = ()


def _anchor_key(anchor: dict[str, Any]) -> tuple[Any, Any]:
    """Stable identity for a code anchor — pattern + symbol, not the AST hash
    (which drifts on edits that leave the anchor semantically the same)."""
    return (anchor.get('file_path_pattern'), anchor.get('symbol_name'))


def zone_match(ctx: QueryContext, record: MemoryRecord) -> float:
    """1.0 when both sides carry a concrete (non-'unanchored') zone and agree."""
    cz, rz = ctx.zone, record.zone
    if not cz or not rz or cz == _UNANCHORED or rz == _UNANCHORED:
        return 0.0
    return 1.0 if cz == rz else 0.0


def code_anchor_overlap(ctx: QueryContext, record: MemoryRecord) -> float:
    """Jaccard overlap of anchor identities; 0.0 when either side is empty."""
    if not ctx.code_anchors or not record.code_anchors:
        return 0.0
    cset = {_anchor_key(a) for a in ctx.code_anchors}
    rset = {_anchor_key(a) for a in record.code_anchors}
    union = cset | rset
    if not union:
        return 0.0
    return len(cset & rset) / len(union)


def temporal_validity_decay(ctx: QueryContext, record: MemoryRecord) -> float:
    """1.0 inside [valid_at, invalid_at]; exponential decay outside it.

    0.0 when the query has no clock or the record has no validity start (the
    null-axis rule — most conceptual records have null temporal coordinates).
    invalid_at=None means open-ended validity once valid_at has passed.
    """
    now, valid_at = ctx.now, record.valid_at
    if now is None or valid_at is None:
        return 0.0
    if now.tzinfo is None:
        # Records always carry tz-aware times; coerce a naive caller-supplied
        # clock to UTC so the comparisons below never raise on mixed awareness.
        now = now.replace(tzinfo=UTC)
    if now < valid_at:
        return _decay((valid_at - now).total_seconds() / 86400.0)
    invalid_at = record.invalid_at
    if invalid_at is not None and now > invalid_at:
        return _decay((now - invalid_at).total_seconds() / 86400.0)
    return 1.0


def _decay(days: float) -> float:
    # True half-life decay: the score halves every _TEMPORAL_HALFLIFE_DAYS, so a
    # record one half-life outside its validity window scores exactly 0.5,
    # matching this module's contract. _decay(0.0) == 1.0.
    return 0.5 ** (abs(days) / _TEMPORAL_HALFLIFE_DAYS)


def causal_proximity(ctx: QueryContext, record: MemoryRecord) -> float:
    """Fraction of the query's causal anchors referenced by the record.

    Refs are the record's linked memory ids plus any string-valued evidence
    references. 0.0 when either side is empty.
    """
    ids = ctx.causal_anchor_ids
    if not ids:
        return 0.0
    refs: set[str] = set(record.linked_memory_ids or [])
    for value in (record.evidence or {}).values():
        if isinstance(value, str):
            refs.add(value)
        elif isinstance(value, list | tuple):
            refs.update(v for v in value if isinstance(v, str))
    if not refs:
        return 0.0
    hits = sum(1 for cid in ids if cid in refs)
    return hits / len(ids)


def apply_coordinate_bias(
    scored_records: list[tuple[MemoryRecord, float]],
    ctx: QueryContext,
    coeffs: SpatialBiasConfig | None = None,
) -> list[tuple[MemoryRecord, float]]:
    """Re-rank ``(record, base_score)`` pairs by coordinate-biased score.

    The base score is min-max-normalized to [0,1] across the candidate set
    (so the coordinate coefficients keep their intended weight regardless of
    the base scale), then the spatial/anchor/temporal/causal terms are added.
    With an empty ``ctx`` every coordinate term is 0, so the result preserves
    the base ordering. Returns the pairs sorted by adjusted score, descending.
    """
    if not scored_records:
        return []
    if coeffs is None:
        coeffs = SpatialBiasConfig()
    bases = [base for _, base in scored_records]
    lo, hi = min(bases), max(bases)
    span = hi - lo
    rescored: list[tuple[MemoryRecord, float]] = []
    for record, base in scored_records:
        base_norm = 1.0 if span == 0 else (base - lo) / span
        bias = (
            coeffs.gamma * zone_match(ctx, record)
            + coeffs.delta * code_anchor_overlap(ctx, record)
            + coeffs.epsilon * temporal_validity_decay(ctx, record)
            + coeffs.zeta * causal_proximity(ctx, record)
        )
        rescored.append((record, base_norm + bias))
    rescored.sort(key=lambda pair: pair[1], reverse=True)
    return rescored


__all__ = [
    'QueryContext',
    'SpatialBiasConfig',
    'apply_coordinate_bias',
    'causal_proximity',
    'code_anchor_overlap',
    'temporal_validity_decay',
    'zone_match',
]
