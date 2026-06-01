"""Stage 5 — Engine: orchestrate the Salience pipeline end-to-end.

``SalienceEngine.evaluate(situation)`` runs Observe → Infer → Match → Gate →
Compose and, ONLY when a reminder actually renders, commits the firing state:
per-session fires / cooldown / dedup + token budget (in-memory, keyed by
session) and cross-session lifetime stats (the exempt-append channel). The gate
decides; the engine commits — and it commits exactly what the composer renders
(the per-reminder cap can truncate the gate's survivors), so a truncated
candidate leaves no phantom fire/dedup mark. The hot path never invokes the
mini-model.

Explicit operator rules and inferred candidates merge into one gated set, both
scoped to the engine's project (cross-project candidates are refused). A corpus
candidate's pedigree is bridged from its stored `authority` facet (RFC §5): a
canonical-root chunk is floor-eligible, a local/imported-root chunk maps to
`imported` and stays outside the floor — recall-able but never pushed
pre-attentively.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime

from daecore.config.schema import SpatialBiasConfig
from daecore.memory.schema import MemoryRecord, utc_now
from daecore.salience.candidate import SalienceCandidate
from daecore.salience.compose import _DEFAULT_MAX_TOKENS, ComposedReminder, render
from daecore.salience.gate import GateConfig, _content_hash, apply_gate
from daecore.salience.infer import RetrievalBackend, infer_candidates
from daecore.salience.matcher import match
from daecore.salience.rules import SalienceRule, SalienceRuleRegistry
from daecore.salience.situation import SituationVector
from daecore.salience.stats import RuleFireStats, SessionStateRegistry


@dataclass(frozen=True)
class SalienceResult:
    """Outcome of one evaluation — the ``/salience/evaluate`` response shape."""

    system_reminder: str = ''
    fired_rule_ids: tuple[str, ...] = ()      # explicit-rule fires that surfaced
    fired_record_ids: tuple[str, ...] = ()    # inferred-memory fires that surfaced
    token_cost: int = 0                       # authoritative post-compose cost
    reasons: tuple[str, ...] = ()             # drop/skip reasons, for observability
    skipped: bool = False
    skip_reason: str | None = None

    @property
    def fired(self) -> bool:
        return bool(self.system_reminder)


class SalienceEngine:
    """Orchestrates the firing pipeline for one project scope.

    Holds the in-memory per-session state (the daemon is a singleton serving
    concurrent sessions) and a cached explicit-rule registry — procedural rules
    are seed/operator-authored and change rarely, so they are loaded once and
    refreshed on demand rather than rebuilt per evaluation (the matcher runs on
    every host event under a tight budget).
    """

    def __init__(
        self,
        backend: RetrievalBackend,
        *,
        scope: str | None = None,
        gate_config: GateConfig | None = None,
        coeffs: SpatialBiasConfig | None = None,
        rule_stats: RuleFireStats | None = None,
        rules_provider: Callable[[], Iterable[MemoryRecord]] | None = None,
        on_fire: Callable[[SalienceResult, SituationVector], None] | None = None,
        per_reminder_tokens: int | None = None,
    ) -> None:
        self._backend = backend
        self._scope = scope
        self._cfg = gate_config or GateConfig()
        self._coeffs = coeffs
        self._rule_stats = rule_stats
        self._rules_provider = rules_provider
        self._on_fire = on_fire
        self._per_reminder_tokens = per_reminder_tokens  # compose cap; None → compose default
        self._sessions = SessionStateRegistry()
        self._registry: SalienceRuleRegistry | None = None

    # --- explicit-rule registry (cached, project-scoped) ---
    def _rules(self) -> list[SalienceRule]:
        if self._registry is None:
            records = list(self._rules_provider()) if self._rules_provider else []
            scoped = [rec for rec in records if self._in_scope(rec.scope)]
            self._registry = SalienceRuleRegistry(scoped)
        return self._registry.rules

    def refresh_rules(self) -> None:
        """Drop the cached registry so the next ``evaluate`` reloads. The daemon
        calls this on a procedural-record write (rule changes are rare)."""
        self._registry = None

    def reset_session(self, session_id: str | None) -> None:
        """Clear one session's firing window. The daemon calls this on a
        PreCompact boundary so the token budget and dedup memory restart with
        the fresh context window (a missing session is a no-op)."""
        with self._sessions.lock_for(session_id):
            self._sessions.reset(session_id)

    def set_on_fire(self, on_fire: Callable[[SalienceResult, SituationVector], None] | None) -> None:
        """Wire (or rewire) the post-fire callback. The daemon sets this to
        dispatch the SalienceReconciler on every fire; left None the engine
        fires silently — the firing modules carry no Bus/reconciler coupling."""
        self._on_fire = on_fire

    @property
    def scope(self) -> str | None:
        return self._scope

    @property
    def rule_stats(self) -> RuleFireStats | None:
        return self._rule_stats

    def rule_inventory(self) -> list[dict]:
        """Registered explicit rules as plain data for the reconciler —
        ``{rule_id, project_id, observed_at}`` — so the reconciler reads
        inventory without importing the SalienceRule / record types."""
        return [
            {
                'rule_id': rule.rule_id,
                'project_id': rule.project_id,
                'observed_at': getattr(rule.record, 'observed_at', None),
            }
            for rule in self._rules()
        ]

    def _in_scope(self, project_id: str | None) -> bool:
        # Fire only in the candidate's own project or as a global (None) rule;
        # cross-project content is refused. An unscoped engine accepts all.
        return project_id is None or self._scope is None or project_id == self._scope

    def evaluate(self, situation: SituationVector, *, now: datetime | None = None) -> SalienceResult:
        now = now or utc_now()

        # ① Infer (both surfaces) + ② explicit-rule matches, merged + scoped.
        #    No session access here, so this stays outside the per-session lock.
        inferred = infer_candidates(situation, self._backend, coeffs=self._coeffs)
        explicit = self._explicit_candidates(situation)
        candidates = [c for c in (*explicit, *inferred) if self._in_scope(c.project_id)]

        # ③④⑤ Gate → compose → commit is a read-modify-write on the session's
        #     firing state (budget / cooldown / fires / dedup). Serialize it per
        #     session so two concurrent same-session evaluations cannot both
        #     observe the same remaining budget/cooldown and double-commit — the
        #     daemon serves /salience/evaluate off a thread pool.
        with self._sessions.lock_for(situation.session_id):
            session = self._sessions.get_or_create(situation.session_id)

            # ③ Gate (fail-closed pedigree floor + the rest). Reads session only.
            gate = apply_gate(candidates, situation, session, self._cfg, now=now)
            if gate.skipped or not gate.survivors:
                reasons = tuple(d.reason for d in gate.drops)
                if gate.skip_reason:
                    reasons = (*reasons, gate.skip_reason)
                return SalienceResult(reasons=reasons, skipped=gate.skipped, skip_reason=gate.skip_reason)

            # ④ Compose — render the survivors, capturing EXACTLY what renders. The
            #    cap can truncate the tail of the gate's survivors, so commit only
            #    what renders. Bound by the session's REMAINING budget, not just the
            #    per-reminder cap: the gate reserves content-only tokens but the
            #    commit charges the whole rendered reminder (wrapper + prefixes), so
            #    compose must fit what the budget actually has left. A budget too
            #    small for the wrapper renders nothing; a bounded one-line-prefix
            #    residual can remain on what does render (the budget is advisory).
            cpt = self._cfg.chars_per_token  # one ratio for the compose cap + the charge
            remaining = session.remaining_budget(self._cfg.advisory_token_budget)
            per_cap = _DEFAULT_MAX_TOKENS if self._per_reminder_tokens is None else self._per_reminder_tokens
            composed = render(gate.survivors, max_tokens=min(per_cap, remaining), chars_per_token=cpt)
            if not composed.text:
                reasons = tuple(d.reason for d in gate.drops)
                # Survivors existed but nothing fit the remaining budget → budget-driven.
                if gate.survivors:
                    reasons = (*reasons, 'budget_exhausted')
                return SalienceResult(reasons=reasons)

            # Commit only the rendered candidates, only once they surface.
            result = self._commit(composed, situation, session, now)

        # on_fire is fire-and-forget (the daemon thread-wraps it) and touches no
        # session state — dispatch it outside the per-session lock.
        if self._on_fire is not None:
            self._on_fire(result, situation)
        return result

    def _explicit_candidates(self, situation: SituationVector) -> list[SalienceCandidate]:
        return [
            SalienceCandidate.from_record(
                rule.record,
                score=0.0,  # deterministic trigger; the gate bypasses relevance for explicit fires
                source='explicit',
                matched_trigger=rule.rule_id,
                cooldown_seconds=rule.trigger.cooldown_seconds,
                max_fires_per_session=rule.trigger.max_fires_per_session,
            )
            for rule in match(situation, self._rules())
        ]

    def _commit(
        self,
        composed: ComposedReminder,
        situation: SituationVector,
        session,
        now: datetime,
    ) -> SalienceResult:
        fired_rule_ids: list[str] = []
        fired_record_ids: list[str] = []
        for candidate in composed.rendered:
            if candidate.matched_trigger is not None:
                session.record_fire(candidate.id, when=now)
                if self._rule_stats is not None:
                    self._rule_stats.record_fire(candidate.id, candidate.project_id)
                fired_rule_ids.append(candidate.id)
            else:
                session.mark_shown(_content_hash(candidate.content))
                fired_record_ids.append(candidate.id)
        # Authoritative cost = the rendered reminder, not the gate's pre-estimate.
        token_cost = max(1, len(composed.text) // self._cfg.chars_per_token)
        session.consume_tokens(token_cost, zone=situation.zone)
        return SalienceResult(
            system_reminder=composed.text,
            fired_rule_ids=tuple(fired_rule_ids),
            fired_record_ids=tuple(fired_record_ids),
            token_cost=token_cost,
        )


__all__ = ['SalienceEngine', 'SalienceResult']
