"""Daemon-owned drift surfacing — the read-only half of package reconciliation.

``drift_state.py`` DETECTS (writes ``drift-state.json``); this pass keeps the
detected drift visible while the daemon runs. It never executes a migration:
every registered reconcile rule is an operator-owned rebuild or restamp whose
execution belongs to `daecore update` and the exact owner commands findings
name. One pass:

- reads the boot detection snapshot as a CHEAP GATE: no drifted rules ⇒
  return immediately (the common steady state pays only a tiny JSON read, not
  a store unseal);
- defers to an in-flight manual ``update`` (the update run owns the runtime
  mutation window; it surfaces any owed migration as a hint on exit);
- RE-PLANS LIVE through the shared planner (:mod:`daecore.reconcile`) — the
  snapshot's drifted list is only the trigger, never the authority: a rule
  converged by its owner command has its anchor updated and drops out of the
  live plan, while an unconverged rule keeps surfacing; and
- records the still-owed rules as a ``reconcile.deferred`` diagnostic event
  naming the operator-owned work.

A pass is pure reads plus one best-effort event append, so it needs no lock:
a concurrent owner command or second daemon changes nothing this pass could
corrupt, and the next cadence re-plans against whatever the owner committed.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ConvergenceResult:
    """Outcome of one drift-surfacing pass.

    ``status`` is ``clean`` (no drift — nothing owed), ``deferred``
    (update-in-flight — nothing assessed), or ``pending`` (the live plan
    still owes operator-owned migrations, named in ``pending``).
    """

    status: str
    pending: tuple[str, ...] = ()
    deferred: bool = False
    reason: str = ""


def _default_plan_drift(config, args):
    """Live re-plan: the reconcile rules whose stored anchor ≠ the package.

    Uses the shared eligible-by-subject, stored-vs-package planner so daemon
    surfacing and the explicit owner commands agree on identical plans. Every
    read is taken from the ONE resolved ``config`` the pass was handed (the
    daemon-global config it serves), never re-resolved from ``args`` — so
    eligibility and fingerprints assess the same index/store.
    """
    del args
    from daecore.reconcile import plan_current

    return plan_current(config)


def _default_update_in_flight() -> bool:
    from daecore.daemon.update import update_in_progress
    return update_in_progress()


def _emit(kind: str, level: str, **fields) -> None:
    """Record a drift-surfacing lifecycle event — best-effort."""
    try:
        from daecore.observability.event_log import append_daemon_event
        append_daemon_event(kind, level, **fields)
    except Exception:  # noqa: BLE001 — surfacing must survive a log-write hiccup
        pass


def run_convergence_pass(
    args,
    *,
    config=None,
    plan_drift=None,
    update_in_flight=None,
    snapshot_path=None,
    previous_pending=None,
) -> ConvergenceResult:
    """Run one daemon-owned drift-surfacing pass. See module docstring.

    Every collaborator is an injection seam with a production default so the
    lifecycle (gate, update interplay, live re-plan) is testable without a
    real index or daemon: ``plan_drift(config, args)`` returns the drifted
    rules still owed, and ``update_in_flight()`` gates the update interplay.
    ``previous_pending`` is the pending tuple the caller's last pass
    returned: an unchanged owed plan is still RETURNED but not re-recorded,
    so a migration the operator has not run yet surfaces once per change —
    not one identical diagnostic event per cadence tick for as long as the
    drift stands (the retired executor's backoff used to bound that noise).
    """
    from daecore.daemon.drift_state import read_snapshot

    _plan = plan_drift or _default_plan_drift
    _update_fresh = update_in_flight or _default_update_in_flight

    # Cheap gate: the boot pass detected nothing ⇒ nothing owed, avoiding
    # the store unseal a live re-plan costs. But an index-only snapshot
    # (every CLI dispatch preamble writes one) never probes the classifier axis,
    # so an empty drift list from one cannot vouch that the classifier is
    # current — only that the index axes are. Trust an empty list as "clean"
    # only when this snapshot actually probed the classifier axis; otherwise
    # fall through to the authoritative live re-plan below, which probes every
    # eligible axis and no-ops when the store carries no drift. (A non-empty
    # drift list always falls through, exactly as before.)
    snapshot = read_snapshot(snapshot_path)
    if snapshot is None:
        # A MISSING snapshot is UNKNOWN, not clean: the boot pass may have
        # detected real drift but failed to PERSIST it (a temp-file os.replace
        # over a reader-held snapshot can fail on Windows), and every downstream
        # consumer reads this file from disk. Trusting absence as "clean" would
        # announce drift (the event fired) yet silently stop reporting it.
        # Short-circuit to clean ONLY when nothing is installed to have
        # drifted; otherwise fall through to the authoritative live re-plan
        # below (it no-ops when the artifacts carry no real drift).
        # Eligibility is a pure path check — no store unseal — so the
        # genuinely-uninstalled case stays as cheap as an immediate return.
        if config is None:
            from daecore.cli.common import _load_config
            config = _load_config(args)
        from daecore.reconcile import subjects_on_disk
        if not subjects_on_disk(config):
            return ConvergenceResult(status="clean")
        drifted_for_events: tuple[str, ...] = ()
    else:
        classifier_axis_probed = 'classifier_version' in snapshot.axes_probed
        if not snapshot.drifted_rules and classifier_axis_probed:
            return ConvergenceResult(status="clean")
        drifted_for_events = snapshot.drifted_rules

    # An in-flight manual update owns reconcile ordering; defer to it.
    if _update_fresh():
        _emit(
            "reconcile.deferred", "info",
            reason="update-in-flight", rules=list(drifted_for_events),
        )
        return ConvergenceResult(status="deferred", deferred=True, reason="update-in-flight")

    if config is None:
        from daecore.cli.common import _load_config
        config = _load_config(args)

    planned = tuple(_plan(config, args))
    if not planned:
        return ConvergenceResult(status="clean")

    pending = tuple(rule.name for rule in planned)
    if pending != previous_pending:
        _emit(
            "reconcile.deferred", "info",
            reason="operator-only", rules=list(pending),
        )
    return ConvergenceResult(status="pending", pending=pending)


__all__ = [
    "ConvergenceResult",
    "run_convergence_pass",
]
