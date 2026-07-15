"""Shared generated-memory lifecycle policy helpers."""
from __future__ import annotations

from daecore.memory.schema import MemoryRecord, MemoryState, MemoryTier

TERMINAL_STATES = {
    MemoryState.EXPIRED,
    MemoryState.ARCHIVED,
    MemoryState.SUPERSEDED,
    MemoryState.QUARANTINED,
}

ACTIVATABLE_STATES = {
    MemoryState.ACTIVE,
    MemoryState.CANDIDATE,
    MemoryState.DECAYED,
}

RETRIEVAL_STATES = {
    MemoryState.ACTIVE,
    MemoryState.CANDIDATE,
    MemoryState.DECAYED,
}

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


def memory_context_filter_reason(record: MemoryRecord, *, include_candidates: bool = False) -> str | None:
    """Return why a memory should be hidden from agent context, if any."""
    if record.state not in RETRIEVAL_STATES:
        return 'inactive_state'
    if is_scanner_flagged(record):
        return 'scanner_flagged'
    if record.metadata.get('overload') and not (
        record.validated_use_count or record.successful_use_count
    ):
        return 'overload'
    if (
        record.state == MemoryState.CANDIDATE
        and not include_candidates
        and not (record.validated_use_count or record.successful_use_count)
    ):
        return 'unvalidated_candidate'
    return None
