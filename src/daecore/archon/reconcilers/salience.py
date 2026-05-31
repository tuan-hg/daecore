"""SalienceReconciler — drift + breach detection for the firing engine.

HYBRID cadence: the periodic sweep catches under-firing rules (registered but
never fired); the event-driven half — subscribed to ``salience.fired`` and
dispatched by the registry on every fire — re-checks the cross-project firing
invariant. It reads the engine's rule inventory + the daemon-only lifetime
fire-stats channel and never invokes the mini-model (the hot path stays
model-free, and so does its reconciliation).

Why HYBRID and not pure event-driven: an under-firing rule never fires, so
``salience.fired`` never emits for it — an event-only reconciler would never run
for exactly the rules under-fire is meant to catch. The periodic sweep covers
that; the event half covers the breach invariant the moment a fire occurs.

Under-fire is age-gated: a freshly-seeded rule legitimately has zero fires until
its trigger context occurs, so only rules older than the min-age window with
zero lifetime fires are flagged. That age floor is a v1 stand-in for the precise
per-rule feedback signal (sessions where the trigger context occurred but the
rule did not fire), which the periodic feedback loop supplies later. Misfire-rate
drift needs that same feedback signal and is left stubbed until then.
"""
from __future__ import annotations

from datetime import UTC, datetime, timedelta

from daecore.archon.reconcilers._base import (
    ReconcilerBase,
    ReconcilerCadence,
    ReconcilerEvaluation,
    ReconcilerState,
)
from daecore.memory.schema import utc_now

_UNDER_FIRE_MIN_AGE_DAYS = 7


def _coerce_dt(value) -> datetime | None:
    if isinstance(value, datetime):
        return value
    if isinstance(value, str) and value:
        try:
            return datetime.fromisoformat(value.replace('Z', '+00:00'))
        except ValueError:
            return None
    return None


def _scope_ok(project_id, scope) -> bool:
    """A fired rule must be global (no project) or in the engine's own project."""
    return not project_id or scope is None or project_id == scope


class SalienceReconciler(ReconcilerBase):
    reconciler_id = 'SalienceReconciler'
    catalog_categories = ('salience',)
    cadence = ReconcilerCadence.HYBRID
    subscribed_event = 'salience.fired'

    def __init__(self, *, min_age_days: int = _UNDER_FIRE_MIN_AGE_DAYS):
        self._engine = None
        self._min_age = timedelta(days=min_age_days)

    def attach_engine(self, engine) -> None:
        """Wire the live engine so evaluate() can read rule inventory + lifetime
        fire stats + the active scope. Without it evaluate() returns IN_SYNC —
        there is nothing to reconcile against."""
        self._engine = engine

    def evaluate(self) -> ReconcilerEvaluation:
        engine = self._engine
        if engine is None or engine.rule_stats is None:
            return self._evaluation(ReconcilerState.IN_SYNC, detail='engine not attached')

        scope = engine.scope
        stats = engine.rule_stats.all()

        # Cross-project breach. The engine refuses cross-project candidates at
        # fire time, so a fired rule whose project differs from the active scope
        # is a fail-closed *isolation* breach (not routine drift) — surface it
        # as the critical signal that survives Bus overflow.
        cross = [
            {'rule_id': s.get('rule_id'), 'project_id': s.get('project_id')}
            for s in stats
            if (s.get('fire_count_lifetime') or 0) > 0
            and not _scope_ok(s.get('project_id'), scope)
        ]
        if cross:
            return self._evaluation(
                ReconcilerState.BREACH_SIGNAL,
                drift_evidence={'cross_project_fires': cross, 'active_scope': scope},
                detail=f'{len(cross)} cross-project rule fire(s) — fail-closed isolation breached',
                project_id=scope,
            )

        # Under-fire: registered rules older than the min-age window that have
        # never fired. Age-gated so a fresh seed is not flagged before its
        # trigger context has had a chance to occur.
        fired_ids = {s.get('rule_id') for s in stats if (s.get('fire_count_lifetime') or 0) > 0}
        now = utc_now()
        under_firing: list[str] = []
        for rule in engine.rule_inventory():
            rid = rule.get('rule_id')
            if rid in fired_ids:
                continue
            observed = _coerce_dt(rule.get('observed_at'))
            if observed is None:
                continue  # cannot age-gate → do not flag (conservative)
            if observed.tzinfo is None:
                observed = observed.replace(tzinfo=UTC)
            if now - observed >= self._min_age:
                under_firing.append(rid)
        if under_firing:
            return self._evaluation(
                ReconcilerState.DRIFT_DETECTED,
                drift_evidence={'under_firing_rule_ids': sorted(under_firing)},
                detail=(
                    f'{len(under_firing)} rule(s) registered > {self._min_age.days}d ago '
                    f'have never fired — check trigger/scope'
                ),
                project_id=scope,
            )
        return self._evaluation(ReconcilerState.IN_SYNC)


__all__ = ['SalienceReconciler']
