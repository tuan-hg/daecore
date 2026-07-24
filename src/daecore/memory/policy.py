"""Shared generated-memory visibility and durability policy helpers."""
from __future__ import annotations

from daecore.memory.coordinates import Attention
from daecore.memory.schema import MemoryRecord, MemoryTier

MAX_HALF_LIFE_MULTIPLIER = 4.0

CONFLICT_SIGNAL_WEIGHTS: dict[str, float] = {
    'negation_asymmetry': 0.50,
    'antonym_pair': 0.55,
    'semantic_divergence': 0.50,
    'numeric_disagreement': 0.55,
    'supersession_marker': 0.30,
}

CONFLICT_FLAG_THRESHOLD = 0.50
CONFLICT_MIN_SHARED_TERMS = 3
SEMANTIC_DIVERGENCE_COSINE_THRESHOLD = 0.70


def max_half_life_hours(tier: MemoryTier) -> float:
    from daecore.memory.schema import TIER_DEFAULT_HALF_LIFE_HOURS

    return TIER_DEFAULT_HALF_LIFE_HOURS[tier] * MAX_HALF_LIFE_MULTIPLIER


def clamp_half_life(tier: MemoryTier, value: float) -> float:
    return max(1.0, min(float(value), max_half_life_hours(tier)))


def is_scanner_flagged(record: MemoryRecord) -> bool:
    """True if the content-safety scanner matched this record's body
    (``metadata.scanner_flagged``). A flagged body is withheld from EVERY
    agent-facing recall surface and surfaces only through the operator review
    path; ``scanner_unavailable`` (the scanner could not run) is a softer signal
    and is NOT gated here -- only a positive match is withheld."""
    return (getattr(record, 'metadata', None) or {}).get('scanner_flagged') is True


def is_activatable(record: MemoryRecord) -> bool:
    """Return whether ordinary lifecycle events may mutate ``record``."""

    return record.is_current and record.attention in {
        Attention.CANDIDATE,
        Attention.ESTABLISHED,
    }


def memory_context_filter_reason(
    record: MemoryRecord,
    *,
    include_candidates: bool = True,
    include_dormant: bool = False,
) -> str | None:
    """Return why a memory should be hidden from reactive agent context.

    Candidate attention is visible by default.  Callers that explicitly request
    ``include_candidates=False`` get an established-only view; overload remains
    a durability signal and never acts as a second, implicit candidate gate.
    """
    if not record.is_current:
        return 'retired_revision'
    if record.attention is Attention.DORMANT and not include_dormant:
        return 'dormant'
    if is_scanner_flagged(record):
        return 'scanner_flagged'
    if record.attention is Attention.CANDIDATE and not include_candidates:
        return 'candidate_filtered'
    return None
