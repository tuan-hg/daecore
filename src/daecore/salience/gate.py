"""Attention gate: the fail-closed firing barrier.

Inference is the sole firing model — there are no explicit operator rules.
Relevance alone never earns a fire. A candidate clears, in order: the pedigree
floor (fail-closed — provenance-bound trust, not content judgment, because the
pre-attentive surface is the highest-authority output and the prime indirect-
injection target), a relevance bar, content-hash novelty (dedup), a
context-pressure skip, a corroboration check that suppresses speculative nags on
anchorless turns, and the global per-session token budget. Corroboration runs
before the budget gate so a suppressed nag never consumes budget and starves a
higher-priority candidate.

When no candidate survives to FIRE, the gate may instead emit a NUDGE: a
generic, frequency-capped "utilize Daecore" adoption reminder (recall/remember
habit), gated by the per-session nudge cooldown. The nudge is not a
maybe-relevant memory — it is a fixed adoption prompt and a third outcome beside
FIRE and SKIP.

Pure: ``apply_gate`` reads ``SessionState`` and never mutates it. The engine
commits the returned deltas only when a survivor actually surfaces (or a nudge
renders), so a candidate the composer later truncates leaves no phantom
dedup/nudge mark. The hot path never invokes the mini-model.
"""
from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from daecore.memory.coordinates import EpistemicClass, ValidationStatus
from daecore.memory.schema import normalize_content, utc_now
from daecore.salience.candidate import SalienceCandidate
from daecore.salience.situation import SituationVector
from daecore.salience.stats import SessionState

# Fail-closed floor: only these provenance-bound classes push pre-attentively by
# default. Operator `manual-source` seeds resolve to CONFIRMED upstream, so
# they are covered. `observed_runtime` additionally requires evidence-promotion
# (see `_is_evidence_promoted`). `expertise_canonical` is intentionally NOT here:
# the locked floor enumerates only canonical / confirmed / promoted
# observed_runtime, and an ambiguous class defaults OUT of an injection barrier —
# it stays fully recall-able, just not pushed. Widen only behind an
# operator-write-channel check plus ratification.
_FLOOR_CLASSES = frozenset({
    EpistemicClass.CANONICAL.value,
    EpistemicClass.CONFIRMED.value,
})
_PROMOTABLE_CLASS = EpistemicClass.OBSERVED_RUNTIME.value


@dataclass(frozen=True)
class GateConfig:
    """Attention-gate thresholds. ``SalienceConfig`` maps onto this.

    ``relevance_threshold`` is APT-tunable; per-surface calibration (corpus
    cosine vs generated composite score may differ in scale) is deferred to the
    learning loop.
    """

    relevance_threshold: float = 0.30
    context_pressure_ratio: float = 0.60
    advisory_token_budget: int = 1500
    corroboration_min_signals: int = 2
    fire_unverified: bool = False
    chars_per_token: int = 4
    # Generic adoption-nudge frequency cap (seconds). When no candidate FIREs and
    # this many seconds have elapsed since the last nudge in the session, the gate
    # emits a NUDGE. 0 disables nudging entirely.
    nudge_cooldown_seconds: int = 0


@dataclass(frozen=True)
class GateDrop:
    candidate_id: str
    reason: str


@dataclass(frozen=True)
class GateResult:
    """Decision output.

    The engine commits from the composer's *rendered* set (the per-reminder cap
    can truncate the gate's survivors), re-deriving each delta with the shared
    ``_content_hash`` so decide and commit cannot drift on content normalization.
    ``shown_hashes`` / ``token_cost`` here are the gate's own view (inspection +
    tests), not the commit channel.

    ``nudge`` is set when no candidate FIREs and the adoption-nudge cooldown has
    elapsed: a third outcome beside FIRE (survivors) and SKIP. The engine renders
    the nudge text and commits the cooldown."""

    survivors: tuple[SalienceCandidate, ...] = ()
    token_cost: int = 0
    # content hashes of survivors — the session dedup commit-delta.
    shown_hashes: tuple[str, ...] = ()
    drops: tuple[GateDrop, ...] = ()
    skipped: bool = False
    skip_reason: str | None = None
    nudge: bool = False

    @property
    def fired_record_ids(self) -> tuple[str, ...]:
        return tuple(c.id for c in self.survivors)


def _content_hash(content: str) -> str:
    return hashlib.sha256(normalize_content(content).lower().encode('utf-8')).hexdigest()


def _estimate_tokens(content: str, chars_per_token: int) -> int:
    return max(1, len(normalize_content(content)) // max(1, chars_per_token))


def _is_evidence_promoted(candidate: SalienceCandidate) -> bool:
    return (
        candidate.validation_status == ValidationStatus.EMPIRICALLY_VALIDATED.value
        or bool(candidate.evidence)
    )


def _passes_floor(candidate: SalienceCandidate) -> bool:
    epistemic_class = candidate.epistemic_class
    if epistemic_class in _FLOOR_CLASSES:
        return True
    if epistemic_class == _PROMOTABLE_CLASS and _is_evidence_promoted(candidate):
        return True
    return False


def _context_pressure(situation: SituationVector) -> float:
    if situation.context_window_tokens <= 0:
        return 0.0
    return situation.estimated_used_tokens / situation.context_window_tokens


def _is_research_turn(situation: SituationVector) -> bool:
    """A turn with no concrete work anchor — exploring, not editing. The reflex's
    keyword list is gone; the principle (suppress speculative nags) survives as a
    structural signal: no recent edits, no code anchors, no anchored zone."""
    return (
        not situation.recent_edit_paths
        and not situation.code_anchors
        and situation.zone == 'unanchored'
    )


def _nudge_ready(session: SessionState, cfg: GateConfig, now: datetime) -> bool:
    """Whether the generic adoption nudge may surface this turn (cooldown elapsed)."""
    return (
        cfg.nudge_cooldown_seconds > 0
        and session.seconds_since_nudge(now) >= cfg.nudge_cooldown_seconds
    )


def apply_gate(
    candidates: Sequence[SalienceCandidate],
    situation: SituationVector,
    session: SessionState,
    cfg: GateConfig,
    *,
    now: datetime | None = None,
) -> GateResult:
    """Filter ranked candidates through the ordered attention gate.

    Reads ``session`` only; returns commit-deltas for the engine to apply on
    surface. Candidates are assumed already OCI-ranked (best first), so the
    budget is spent in priority order. When nothing FIREs, a NUDGE may be
    emitted instead (subject to the per-session nudge cooldown).
    """
    now = now or utc_now()

    # Context-pressure: a global skip. When the window is already loaded, adding
    # any pre-attentive packet risks pushing it over — defer the whole batch.
    # No nudge under pressure either: the window is already tight.
    if _context_pressure(situation) >= cfg.context_pressure_ratio:
        return GateResult(skipped=True, skip_reason='context_pressure_skip')

    research_turn = _is_research_turn(situation)
    # Corroboration strength: count candidates that clear floor + relevance AND
    # would survive dedup. A duplicate of an already-shown (or repeated-in-call)
    # candidate is the same signal, not independent corroboration — counting it
    # would inflate the strength and let a lone novel nag ride through on a
    # research turn.
    qualifying = 0
    precount_seen: set[str] = set()
    for candidate in candidates:
        if not (cfg.fire_unverified or _passes_floor(candidate)):
            continue
        if candidate.score < cfg.relevance_threshold:
            continue
        precount_hash = _content_hash(candidate.content)
        if session.was_shown(precount_hash) or precount_hash in precount_seen:
            continue
        precount_seen.add(precount_hash)
        qualifying += 1
    strong = qualifying >= cfg.corroboration_min_signals

    survivors: list[SalienceCandidate] = []
    drops: list[GateDrop] = []
    shown: list[str] = []
    local_seen: set[str] = set()
    call_cost = 0
    remaining = session.remaining_budget(cfg.advisory_token_budget)

    for candidate in candidates:
        # Pedigree floor (fail-closed). fire_unverified is the sole loosening.
        if not cfg.fire_unverified and not _passes_floor(candidate):
            drops.append(GateDrop(candidate.id, 'below_floor'))
            continue
        # DECISION (deliberate fail-open): with fire_unverified the floor is
        # bypassed and any class fires (still pedigree-tagged, so the agent sees
        # the lower provenance). This reopens the pre-attentive surface to
        # un-curated memory. It is operator opt-in only, default off, and raises
        # a persistent doctor signal when on. Loosening is the reversible-safe
        # direction — tightening an open floor later would retract content that
        # fired yesterday. The doctor signal is the daecore-native record of the
        # deviation; the published artifact carries no IDR/ADR registry to point
        # at.

        # Relevance threshold — only sufficiently-similar memory pushes.
        if candidate.score < cfg.relevance_threshold:
            drops.append(GateDrop(candidate.id, 'below_relevance'))
            continue

        # Novelty — content-hash dedup against already-shown + within-call dups.
        content_hash = _content_hash(candidate.content)
        if session.was_shown(content_hash) or content_hash in local_seen:
            drops.append(GateDrop(candidate.id, 'deduped'))
            continue

        # Corroboration — runs before the budget gate so a suppressed nag never
        # consumes budget and starves a higher-priority candidate via the break
        # below. Suppresses speculative nags on anchorless turns absent
        # corroboration.
        if research_turn and not strong:
            drops.append(GateDrop(candidate.id, 'corroboration_suppressed'))
            continue

        # Token budget — global per-session hard cap across the window. Spent in
        # priority order: once the best-remaining candidate does not fit, stop
        # rather than surface a lower-ranked one just because it is smaller.
        cost = _estimate_tokens(candidate.content, cfg.chars_per_token)
        if call_cost + cost > remaining:
            drops.append(GateDrop(candidate.id, 'budget_exhausted'))
            break

        survivors.append(candidate)
        call_cost += cost
        shown.append(content_hash)
        local_seen.add(content_hash)

    # No FIRE survivors → consider the generic adoption nudge. The nudge is a
    # fixed reminder (not one of the candidates), gated only by its own
    # per-session cooldown, so it never starves or competes with a real fire.
    nudge = not survivors and _nudge_ready(session, cfg, now)

    return GateResult(
        survivors=tuple(survivors),
        token_cost=call_cost,
        shown_hashes=tuple(shown),
        drops=tuple(drops),
        nudge=nudge,
    )


__all__ = ['GateConfig', 'GateDrop', 'GateResult', 'apply_gate']
