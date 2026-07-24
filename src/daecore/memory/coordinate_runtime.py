"""Permanent coordinate transition and strength policies."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from daecore.memory.coordinates import Attention, Origin, normalize_origin_subtype

PRODUCER_KINDS = frozenset({
    "agent_write",
    "cascade_discovery",
    "coactivation",
    "convention_discovery",
    "declared_source",
    "native_import",
})
ATTENTION_EVENT_TYPES = frozenset({
    "delivered_brief",
    "delivered_recall",
    "dormancy",
    "evidence_promoted",
    "operator_established",
    "operator_revival",
    "outcome_earned_revival",
})


class CoordinateRuntimeError(ValueError):
    """A coordinate producer or transition violates the current contract."""


@dataclass(frozen=True)
class AttentionEvent:
    event_type: str
    created_at: datetime
    promotion_eligible: bool = False
    operator_authorized: bool = False
    outcome_earned: bool = False


@dataclass(frozen=True)
class AttentionTransition:
    attention: str
    changed: bool
    promotion_eligible: bool
    no_credit_reason: str | None


@dataclass(frozen=True)
class StrengthTransition:
    strength: float
    facet_confidence: float | None


def stamp_origin(kind: str, *, producer: str | None = None) -> tuple[str, str | None]:
    """Return the immutable entry channel for one trusted producer."""

    if kind not in PRODUCER_KINDS:
        raise CoordinateRuntimeError(f"unknown coordinate producer kind {kind!r}")
    if kind == "declared_source":
        return Origin.DECLARED.value, None
    if kind == "cascade_discovery":
        return Origin.DISCOVERED.value, "cascade"
    if kind == "convention_discovery":
        return Origin.DISCOVERED.value, "convention"
    if kind == "coactivation":
        return Origin.DERIVED.value, "coactivation"
    if not str(producer or "").strip():
        raise CoordinateRuntimeError(f"{kind} requires a trusted producer identity")
    origin = Origin.AUTHORED if kind == "agent_write" else Origin.IMPORTED
    try:
        subtype = normalize_origin_subtype(
            origin,
            producer,
            allow_reserved=(origin is Origin.AUTHORED),
        )
    except ValueError as exc:
        raise CoordinateRuntimeError(str(exc)) from exc
    return origin.value, subtype


def correction_rights(*, origin: str, is_corpus: bool) -> tuple[bool, bool, bool]:
    """Return (supersede, merge, annotate) without conflating deny sets."""

    resolved = Origin(origin)
    if is_corpus:
        return False, False, False
    if resolved is Origin.IMPORTED:
        return False, False, True
    if resolved in {Origin.AUTHORED, Origin.DERIVED}:
        return True, True, True
    return False, False, False


def apply_attention_event(current: str, event: AttentionEvent) -> AttentionTransition:
    """The sole attention transition funnel.

    Receipt/query-policy producers are disabled for the structural coordinate
    runtime, so delivery remains observable but cannot establish a record.
    """

    try:
        attention = Attention(current)
    except ValueError as exc:
        raise CoordinateRuntimeError(f"unknown attention {current!r}") from exc
    if event.event_type not in ATTENTION_EVENT_TYPES:
        raise CoordinateRuntimeError(f"unknown attention event {event.event_type!r}")
    if event.event_type == "evidence_promoted":
        raise CoordinateRuntimeError("evidence_promoted has no launch producer")
    if event.event_type in {"delivered_recall", "delivered_brief"}:
        return AttentionTransition(
            attention=attention.value,
            changed=False,
            promotion_eligible=False,
            no_credit_reason="receipt_policy_disabled",
        )
    if event.event_type == "operator_established":
        if not event.operator_authorized:
            raise CoordinateRuntimeError(
                "operator establishment requires explicit operator authorization"
            )
        if attention is Attention.DORMANT:
            raise CoordinateRuntimeError(
                "dormant memory requires operator revival, not establishment"
            )
        return AttentionTransition(
            attention=Attention.ESTABLISHED.value,
            changed=attention is not Attention.ESTABLISHED,
            promotion_eligible=False,
            no_credit_reason=None,
        )
    if event.event_type == "operator_revival":
        if not event.operator_authorized:
            raise CoordinateRuntimeError(
                "operator revival requires explicit operator authorization"
            )
        if attention is not Attention.DORMANT:
            raise CoordinateRuntimeError("only dormant memory can be revived")
        return AttentionTransition(
            attention=Attention.ESTABLISHED.value,
            changed=True,
            promotion_eligible=False,
            no_credit_reason=None,
        )
    if event.event_type == "outcome_earned_revival":
        if not event.outcome_earned:
            raise CoordinateRuntimeError(
                "outcome-earned revival requires earned outcome evidence"
            )
        if attention is not Attention.DORMANT:
            raise CoordinateRuntimeError("only dormant memory can be revived")
        return AttentionTransition(
            attention=Attention.ESTABLISHED.value,
            changed=True,
            promotion_eligible=False,
            no_credit_reason=None,
        )
    if event.event_type == "dormancy":
        return AttentionTransition(
            attention=Attention.DORMANT.value,
            changed=attention is not Attention.DORMANT,
            promotion_eligible=False,
            no_credit_reason=None,
        )
    raise CoordinateRuntimeError(f"unsupported attention event {event.event_type!r}")


def apply_strength_event(
    *,
    strength: float,
    facet_confidence: float | None,
    event_type: str,
    operator_attributed: bool,
) -> StrengthTransition:
    """Apply explicit operator evidence without mutating classifier confidence."""

    if event_type not in {"operator_used", "operator_validated"}:
        raise CoordinateRuntimeError(f"unsupported strength event {event_type!r}")
    if not operator_attributed:
        raise CoordinateRuntimeError("operator strength events require operator attribution")
    delta = 0.15 if event_type == "operator_used" else 0.25
    return StrengthTransition(
        strength=min(1.0, max(0.0, float(strength)) + delta),
        facet_confidence=facet_confidence,
    )


__all__ = [
    "ATTENTION_EVENT_TYPES",
    "PRODUCER_KINDS",
    "AttentionEvent",
    "AttentionTransition",
    "StrengthTransition",
    "CoordinateRuntimeError",
    "apply_attention_event",
    "apply_strength_event",
    "correction_rights",
    "stamp_origin",
]
