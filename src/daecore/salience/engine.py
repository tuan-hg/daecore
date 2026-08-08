"""Stage 5 — Engine: orchestrate the Salience pipeline end-to-end.

``SalienceEngine.evaluate(situation)`` runs Observe → Infer → Gate → Compose
and, ONLY when a reminder actually renders, commits the firing state: per-session
dedup + token budget + the adoption-nudge cooldown (in-memory, keyed by session).
The gate decides; the engine commits — and it commits exactly what the composer
renders (the per-reminder cap can truncate the gate's survivors), so a truncated
candidate leaves no phantom dedup mark. The hot path never invokes the
mini-model.

Inference is the sole firing model: there are no explicit operator rules.
Generated memory is installation-global, so candidates are not workspace-gated.
Both corpus rows and store-owned records carry the current origin coordinates;
the gate delegates working-set eligibility to the shared structural floor.

When nothing FIREs, the gate may emit a NUDGE: a generic, frequency-capped
"utilize Daecore" adoption reminder. The engine renders it and commits the
per-session nudge cooldown. Every outcome (FIRE / NUDGE / SKIP) is reported via
``SalienceResult.decision`` so the daemon can write the fire/nudge/skip audit
log without the firing modules taking an I/O dependency.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

from daecore.config.schema import SpatialBiasConfig
from daecore.salience.compose import (
    _DEFAULT_MAX_TOKENS,
    ComposedReminder,
    render,
    render_nudge,
)
from daecore.salience.gate import GateConfig, _available_budget, _content_hash, apply_gate
from daecore.salience.infer import RetrievalBackend, infer_candidates
from daecore.salience.situation import SituationVector
from daecore.salience.stats import SessionStateRegistry
from daecore.time_utils import utc_now


@dataclass(frozen=True)
class SalienceResult:
    """Outcome of one evaluation — the ``/salience/evaluate`` response shape."""

    system_reminder: str = ''
    fired_rule_ids: tuple[str, ...] = ()      # always empty (no explicit rules)
    fired_record_ids: tuple[str, ...] = ()    # inferred-memory fires that surfaced
    fired_content_types: tuple[str | None, ...] = ()   # content_type per surfaced record
    fired_standings: tuple[str, ...] = ()        # derived standing per surfaced record
    token_cost: int = 0                       # authoritative post-compose cost
    reasons: tuple[str, ...] = ()             # drop/skip reasons, for observability
    skipped: bool = False
    skip_reason: str | None = None
    decision: str = 'skip'                    # 'fire' | 'nudge' | 'skip' (audit)
    top_score: float | None = None            # best candidate score this turn
    # Set when the corpus channel `infer_candidates` retrieved from this turn
    # was fail-closed to empty because neither a request cwd nor the active
    # workspace pointer resolved — or the resolved workspace is disabled —
    # (see `DaemonRetrievalBackend.corpus_workspace_unresolved`), the same
    # condition the interactive recall tools annotate as
    # `corpus_workspace_unresolved`. Distinguishes "corpus legitimately had
    # no relevant hits" from "corpus channel was filtered to nothing", which
    # is otherwise invisible in this audit trail.
    corpus_workspace_unresolved: bool = False
    # Monitor-only stream: every generated-memory candidate computed this
    # turn, with its ranking/score identity — recorded but never rendered,
    # never budgeted, never activated. This is the calibration evidence the
    # future P(relevant) work reads; it is NOT a delivery record.
    monitor_candidates: tuple[dict, ...] = ()

    @property
    def fired(self) -> bool:
        return bool(self.system_reminder)

    @property
    def nudged(self) -> bool:
        return self.decision == 'nudge'


class SalienceEngine:
    """Orchestrates the inference firing pipeline.

    Holds the in-memory per-session state (the daemon is a singleton serving
    concurrent sessions). Inference is the sole firing model — there is no
    explicit-rule registry to cache or refresh. Generated memory is federated
    across workspaces, so candidates are not workspace-gated here; workspace
    attribution rides each candidate as provenance only.
    """

    def __init__(
        self,
        backend: RetrievalBackend,
        *,
        gate_config: GateConfig | None = None,
        coeffs: SpatialBiasConfig | None = None,
        on_fire: Callable[[SalienceResult, SituationVector], None] | None = None,
        per_reminder_tokens: int | None = None,
    ) -> None:
        self._backend = backend
        self._cfg = gate_config or GateConfig()
        self._coeffs = coeffs
        self._on_fire = on_fire
        self._per_reminder_tokens = per_reminder_tokens  # compose cap; None → compose default
        self._sessions = SessionStateRegistry()

    def reset_session(self, session_id: str | None) -> None:
        """Clear one session's firing window. The daemon calls this on a
        PreCompact boundary so the token budget, dedup memory, and nudge cooldown
        restart with the fresh context window (a missing session is a no-op)."""
        with self._sessions.lock_for(session_id):
            self._sessions.reset(session_id)

    def set_on_fire(self, on_fire: Callable[[SalienceResult, SituationVector], None] | None) -> None:
        """Wire (or rewire) the post-surface callback. The daemon sets this to
        dispatch the fire/nudge/skip audit sink; left None the engine surfaces
        silently — the firing modules carry no I/O coupling."""
        self._on_fire = on_fire

    def evaluate(self, situation: SituationVector, *, now: datetime | None = None) -> SalienceResult:
        now = now or utc_now()

        # ① Infer (both surfaces). No session access
        #    here, so this stays outside the per-session lock.
        candidates = infer_candidates(situation, self._backend, coeffs=self._coeffs)
        # Monitor-only stream: record every computed generated-memory
        # candidate with its score identity. The gate diverts these from
        # firing (monitor-only until P(relevant) is calibrated); the audit
        # sink persists this block so the calibration set accrues from real
        # traffic without any delivery side effect.
        monitor_candidates = tuple(
            {
                'memory_id': c.id,
                'score': c.score,
                'score_kind': c.score_kind,
                'content_type': c.content_type,
                'origin': c.origin,
                'origin_subtype': c.origin_subtype,
                'standing': c.standing,
                'attention': c.attention,
            }
            for c in candidates
            if c.source == 'generated_memory'
        )
        # Skip NaN: the generated-memory channel carries no dense floor, so an
        # uncalibrated composite can be NaN, and `max` over a NaN is undefined.
        # top_score is audit-only (gates nothing) — keep it honest regardless.
        top_score = max((c.score for c in candidates if not math.isnan(c.score)), default=None)
        # Corpus-channel audit signal: a `DaemonRetrievalBackend`-only capability
        # (getattr, not a Protocol method — see RetrievalBackend), read here so
        # every decision this turn (fire/nudge/skip) carries it regardless of
        # session state. A fake backend without it is simply never unresolved.
        _corpus_state_probe = getattr(self._backend, 'corpus_workspace_unresolved', None)
        corpus_unresolved = bool(_corpus_state_probe()) if _corpus_state_probe is not None else False

        # ②③④ Gate → compose → commit is a read-modify-write on the session's
        #     firing state (budget / dedup / nudge cooldown). Serialize it per
        #     session so two concurrent same-session evaluations cannot both
        #     observe the same remaining budget/cooldown and double-commit — the
        #     daemon serves /salience/evaluate off a thread pool.
        with self._sessions.lock_for(situation.session_id):
            session = self._sessions.get_or_create(situation.session_id)
            # Count this evaluation BEFORE the gate reads `evals_since_fire`, so the
            # rate limit paces fires by evaluations-since-last-fire (≈ tool calls).
            session.record_eval()

            # ② Gate (fail-closed pedigree floor + the rest). Reads session only.
            gate = apply_gate(candidates, situation, session, self._cfg, now=now)
            if gate.skipped or not gate.survivors:
                reasons = tuple(d.reason for d in gate.drops)
                if gate.skip_reason:
                    reasons = (*reasons, gate.skip_reason)
                # No FIRE — the gate may still authorize a generic adoption NUDGE.
                if gate.nudge:
                    result = self._commit_nudge(
                        situation, session, now, top_score, reasons, corpus_unresolved,
                        monitor_candidates,
                    )
                else:
                    return SalienceResult(
                        reasons=reasons,
                        skipped=gate.skipped,
                        skip_reason=gate.skip_reason,
                        decision='skip',
                        top_score=top_score,
                        corpus_workspace_unresolved=corpus_unresolved,
                        monitor_candidates=monitor_candidates,
                    )
            else:
                # ③ Compose — render the survivors, capturing EXACTLY what renders.
                #    The cap can truncate the tail of the gate's survivors, so commit
                #    only what renders. Bound by the session's REMAINING budget, not
                #    just the per-reminder cap: the gate reserves content-only tokens
                #    but the commit charges the whole rendered reminder (wrapper +
                #    prefixes), so compose must fit what the budget actually has left.
                #    A budget too small for the wrapper renders nothing; a bounded
                #    one-line-prefix residual can remain on what renders (advisory).
                cpt = self._cfg.chars_per_token  # one ratio for the compose cap + charge
                remaining = _available_budget(session, self._cfg)
                per_cap = _DEFAULT_MAX_TOKENS if self._per_reminder_tokens is None else self._per_reminder_tokens
                composed = render(gate.survivors, max_tokens=min(per_cap, remaining), chars_per_token=cpt)
                if not composed.text:
                    reasons = tuple(d.reason for d in gate.drops)
                    # Survivors existed but nothing fit the remaining budget.
                    if gate.survivors:
                        reasons = (*reasons, 'budget_exhausted')
                    return SalienceResult(
                        reasons=reasons, decision='skip', top_score=top_score,
                        corpus_workspace_unresolved=corpus_unresolved,
                        monitor_candidates=monitor_candidates,
                    )

                # Commit only the rendered candidates, only once they surface.
                result = self._commit(
                    composed, situation, session, now, top_score, corpus_unresolved,
                    monitor_candidates,
                )

        # on_fire is fire-and-forget (the daemon thread-wraps it) and touches no
        # session state — dispatch it outside the per-session lock. Fires on every
        # surfaced outcome (FIRE + NUDGE) so the audit sink sees both.
        if self._on_fire is not None:
            self._on_fire(result, situation)
        return result

    def _commit(
        self,
        composed: ComposedReminder,
        situation: SituationVector,
        session,
        now: datetime,
        top_score: float | None,
        corpus_workspace_unresolved: bool = False,
        monitor_candidates: tuple[dict, ...] = (),
    ) -> SalienceResult:
        fired_record_ids: list[str] = []
        fired_content_types: list[str | None] = []
        fired_standings: list[str] = []
        for candidate in composed.rendered:
            session.mark_shown(_content_hash(candidate.content))
            fired_record_ids.append(candidate.id)
            fired_content_types.append(candidate.content_type)
            fired_standings.append(candidate.standing)
        # Authoritative cost = the rendered reminder, not the gate's pre-estimate.
        token_cost = max(1, len(composed.text) // self._cfg.chars_per_token)
        session.consume_tokens(token_cost, zone=situation.zone)
        # Stamp this eval as the last fire so the rate limit paces the next one.
        session.record_fire()
        return SalienceResult(
            system_reminder=composed.text,
            fired_record_ids=tuple(fired_record_ids),
            fired_content_types=tuple(fired_content_types),
            fired_standings=tuple(fired_standings),
            token_cost=token_cost,
            decision='fire',
            top_score=top_score,
            corpus_workspace_unresolved=corpus_workspace_unresolved,
            monitor_candidates=monitor_candidates,
        )

    def _commit_nudge(
        self,
        situation: SituationVector,
        session,
        now: datetime,
        top_score: float | None,
        reasons: tuple[str, ...],
        corpus_workspace_unresolved: bool = False,
        monitor_candidates: tuple[dict, ...] = (),
    ) -> SalienceResult:
        """Render + commit the generic adoption nudge.

        Charges the budget like a fire and records the per-session nudge cooldown
        so the reminder cannot repeat within the window."""
        text = render_nudge()
        token_cost = max(1, len(text) // self._cfg.chars_per_token)
        session.consume_tokens(token_cost, zone=situation.zone)
        session.record_nudge(when=now)
        return SalienceResult(
            system_reminder=text,
            token_cost=token_cost,
            reasons=reasons,
            decision='nudge',
            top_score=top_score,
            corpus_workspace_unresolved=corpus_workspace_unresolved,
            monitor_candidates=monitor_candidates,
        )


__all__ = ['SalienceEngine', 'SalienceResult']
