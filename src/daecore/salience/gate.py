"""Attention gate: the fail-closed firing barrier.

Inference is the sole firing model — there are no explicit operator rules.
Relevance alone never earns a fire. A candidate clears, in order: the pedigree
floor (fail-closed — provenance-bound trust, not content judgment, because the
pre-attentive surface is the highest-authority output and the prime indirect-
injection target), a relevance bar, content-hash novelty (dedup), a
context-pressure skip, a corroboration check that suppresses speculative nags on
anchorless turns, and the global per-session token budget (drip-released across
the session, not opened in full up front — see ``_available_budget``).
Corroboration runs before the budget gate so a suppressed nag never consumes
budget and starves a higher-priority candidate.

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

from daecore.memory.coordinates import ContentType, EpistemicClass, ValidationStatus
from daecore.memory.schema import normalize_content
from daecore.salience.candidate import SalienceCandidate
from daecore.salience.situation import SituationVector
from daecore.salience.stats import SessionState
from daecore.time_utils import utc_now

# Fail-closed floor: only these provenance-bound classes push pre-attentively.
# Operator-ratified widening (2026-06-24): admits durable agent-authored memory
# (the remember()/MCP-write class — the hard-won written traps and decisions)
# alongside operator-curated canonical / confirmed, plus imported MEMORY (native
# Claude/Codex memory imports) via the source-aware clause in `_passes_floor`.
# These written/imported memories were previously RETRIEVED by infer but dropped
# here, so salience effectively fired corpus-only.
#
# `imported` is NOT in this frozenset because the authority→epistemic_class bridge
# (memory/coordinates.py) maps BOTH native imported memory AND local-root corpus
# drafts (in-progress RFCs / design-canon) onto `imported`. They are separated by
# the candidate's surface tag — a memory record carries source='generated_memory',
# a corpus chunk 'canonical_corpus' — so `_passes_floor` admits the imported
# MEMORY and keeps the local-root corpus draft pull-only (local drafts never
# push pre-attentively; test_local_corpus_hit_is_outside_salience_floor).
#
# Still EXCLUDED: the synthetic classes (generated_synth / advisory_synth /
# derived_synthesis) — the prime indirect-injection laundering surface, pull-only —
# and the ambiguous `expertise_canonical`. `observed_runtime` requires evidence-
# promotion (see `_is_evidence_promoted`). The floor is the TRUST boundary only;
# content trust is the orthogonal Membrane boundary — a scanner-flagged record is
# withheld from firing upstream at infer, independent of class (neither boundary
# substitutes for the other). compose.py additionally frames every fired record as
# non-imperative "evidence, not instructions". Widen further only behind an
# operator-write-channel check plus ratification; loosening is the reversible-safe
# direction.
#
# In MemoryClass terms (the governance axis; single mapping in
# coordinates.memory_class_for_epistemic): the floor admits CORPUS (canonical-root
# chunks -> canonical) + WRITTEN records (agent_authored, confirmed, and evidence-
# promoted observed_runtime) + IMPORTED memory (via the source clause in
# _passes_floor). It EXCLUDES DERIVED (the *_synth classes) and local/imported-root
# CORPUS drafts.
_FLOOR_CLASSES = frozenset({
    EpistemicClass.CANONICAL.value,
    EpistemicClass.CONFIRMED.value,
    EpistemicClass.AGENT_AUTHORED.value,
})
_PROMOTABLE_CLASS = EpistemicClass.OBSERVED_RUNTIME.value
# A generated-memory record's surface tag (corpus chunks carry 'canonical_corpus').
# It is the discriminator that admits an imported MEMORY at the floor while keeping
# an imported-class local-root CORPUS draft out — both are epistemic_class=imported.
_MEMORY_RECORD_SOURCE = 'generated_memory'


@dataclass(frozen=True)
class GateConfig:
    """Attention-gate thresholds. ``SalienceConfig`` maps onto this.

    ``relevance_threshold`` is APT-tunable; per-surface calibration (corpus
    cosine vs generated composite score may differ in scale) is deferred to the
    learning loop.
    """

    relevance_threshold: float = 0.30
    # Observation-facet memory must clear a HIGHER bar to PUSH pre-attentively: it
    # is the residual/general-pool facet (no asserted trap/decision/constraint/
    # mechanism/procedure), the least-actionable, so it fires only when strongly
    # on-topic. Every other facet keeps `relevance_threshold`. Calibrate from the
    # fired_facets audit.
    observation_relevance_threshold: float = 0.50
    context_pressure_ratio: float = 0.85
    advisory_token_budget: int = 15000
    # The per-eval ceiling drips in rather than opening at `advisory_token_budget`
    # immediately — see `_available_budget`. `budget_drip_rate_tokens_per_eval=0`
    # with `budget_drip_floor_tokens >= advisory_token_budget` collapses to the
    # old flat-budget behavior.
    budget_drip_floor_tokens: int = 2000
    budget_drip_rate_tokens_per_eval: int = 100
    corroboration_min_signals: int = 2
    fire_unverified: bool = False
    chars_per_token: int = 4
    # Items per fire (top-K). A tight cap keeps each fire small so the window
    # budget spans more, well-distributed fires instead of a few greedy ones.
    max_fire_items: int = 3
    # Rate limit: fire at most once per this many evaluations (≈ tool calls), so a
    # window's budget is paced across the session rather than spent in a burst. 0
    # disables the rate limit.
    fire_min_gap_evals: int = 5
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
    # Imported MEMORY (a native Claude/Codex import — a generated-memory record)
    # clears the floor; an imported-class CORPUS chunk (a local-root draft) does
    # not. Both carry epistemic_class='imported'; the source tag separates them.
    if epistemic_class == EpistemicClass.IMPORTED.value and candidate.source == _MEMORY_RECORD_SOURCE:
        return True
    if epistemic_class == _PROMOTABLE_CLASS and _is_evidence_promoted(candidate):
        return True
    return False


def _below_relevance(score: float, threshold: float) -> bool:
    """Relevance gate, fail-CLOSED on NaN. A bare ``score < threshold`` lets a
    NaN-scored candidate ride through (``nan < x`` is False) — and the generated-
    memory channel carries no dense-cosine floor, so an uncalibrated/NaN composite
    score can reach the gate. ``not (score >= threshold)`` drops NaN instead of
    firing it (the floor widening makes more candidates reach this check)."""
    return not (score >= threshold)


def _threshold_for(candidate: SalienceCandidate, cfg: GateConfig) -> float:
    """The relevance bar this candidate must clear. Observation-facet memory uses
    the higher `observation_relevance_threshold` (the least-actionable residual
    facet); every other facet uses the base `relevance_threshold`."""
    if candidate.content_type == ContentType.OBSERVATION.value:
        return cfg.observation_relevance_threshold
    return cfg.relevance_threshold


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


def _available_budget(session: SessionState, cfg: GateConfig) -> int:
    """Remaining spend under the drip-released ceiling for this evaluation.

    The ceiling is ``min(advisory_token_budget, budget_drip_floor_tokens +
    budget_drip_rate_tokens_per_eval * evals_seen)`` — the flat total, approached
    gradually so a short session cannot spend the whole per-session budget on its
    first eligible fire. ``evals_seen`` already counts the current evaluation (the
    engine's ``record_eval`` runs before the gate reads it). Spend already made
    this window (``tokens_used``) is subtracted, floored at zero."""
    ceiling = min(
        cfg.advisory_token_budget,
        cfg.budget_drip_floor_tokens + cfg.budget_drip_rate_tokens_per_eval * session.evals_seen,
    )
    return max(0, ceiling - session.tokens_used)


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

    # Interim ruling: generated-memory proactive salience is MONITOR-ONLY.
    # The fixed relevance threshold was calibrated against nothing the memory
    # channel now carries — dense similarity, fused rank, and the lexical
    # fallback are different quantities, and none of them is a calibrated
    # P(relevant). Until the calibration on held judgments lands, every
    # generated-memory candidate is computed and recorded (the engine logs
    # its ranking/score identity) but never fires, never corroborates a
    # fire, never reserves budget, and never activates. `fire_unverified`
    # does not bypass this: it loosens the PEDIGREE floor, and this is a
    # score-calibration boundary, not a trust one. Reactive generated-memory
    # recall and healthy corpus salience continue unchanged.
    monitor_drops = tuple(
        GateDrop(candidate.id, 'monitor_only_uncalibrated')
        for candidate in candidates
        if candidate.source == 'generated_memory'
    )
    candidates = [c for c in candidates if c.source != 'generated_memory']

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
        if _below_relevance(candidate.score, _threshold_for(candidate, cfg)):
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
    remaining = _available_budget(session, cfg)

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

        # Relevance threshold — only sufficiently-similar memory pushes
        # (fail-closed on NaN; see _below_relevance).
        if _below_relevance(candidate.score, _threshold_for(candidate, cfg)):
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
        # Top-K cap: keep each fire to the strongest few. The candidates are
        # OCI-ranked best-first, so the first `max_fire_items` are the top picks.
        if cfg.max_fire_items > 0 and len(survivors) >= cfg.max_fire_items:
            break

    # Rate limit (distribution): if a fire WOULD happen but too few evaluations
    # have elapsed since the last fire, defer it — skip WITHOUT committing, so the
    # candidate can surface a few turns later instead of bursting the window's
    # budget up front. Gates only real fires; a survivor-less turn is unaffected.
    if (
        survivors
        and cfg.fire_min_gap_evals > 0
        and session.evals_since_fire() < cfg.fire_min_gap_evals
    ):
        return GateResult(
            skipped=True, skip_reason='rate_limited', drops=monitor_drops,
        )

    # No FIRE survivors → consider the generic adoption nudge. The nudge is a
    # fixed reminder (not one of the candidates), gated only by its own
    # per-session cooldown, so it never starves or competes with a real fire.
    nudge = not survivors and _nudge_ready(session, cfg, now)

    return GateResult(
        survivors=tuple(survivors),
        token_cost=call_cost,
        shown_hashes=tuple(shown),
        drops=(*monitor_drops, *drops),
        nudge=nudge,
    )


__all__ = ['GateConfig', 'GateDrop', 'GateResult', 'apply_gate']
