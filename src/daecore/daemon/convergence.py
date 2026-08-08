"""Daemon-owned reconciliation execution — the convergence half of drift.

``drift_state.py`` DETECTS (writes ``drift-state.json``); this module EXECUTES
the reconciliations that drift implies. Execution is the serve daemon's
concern alone — never a detached process, never synchronously in a CLI
preamble (a preamble only hints). One pass:

- reads the boot detection snapshot as a CHEAP GATE: no drifted rules ⇒
  return immediately (the common steady state pays only a tiny JSON read, not
  a store unseal);
- defers to an in-flight manual ``update`` (the update run owns the runtime
  mutation window; it surfaces any owed migration as a hint on exit);
- takes the shared ``reconcile.lock`` (a held-handle OS lock, pid-liveness
  authority, no TTL — see :mod:`daecore.daemon.filelock`) so a second entrant
  (an owning migration command or another daemon) SKIPS with a
  ``reconcile.deferred`` event rather than queueing;
- RE-PLANS LIVE under the lock (stored-vs-package fingerprints through the
  shared drift planner) — the snapshot's drifted list is only the trigger, never
  the authority: a rule converged earlier this lifetime has its anchor updated
  and drops out of the live plan (never re-run), while a FAILED rule still
  drifts (anchor-on-success) and re-fires once its backoff elapses;
- runs each planned rule that is eligible under the per-rule backoff, checking
  the drain guard BETWEEN rules so a drain request finishes the current
  (idempotent, re-runnable) rule and abandons the rest;
- persists per-rule retry/backoff state to its own single-writer file so a
  transient failure retries with exponential backoff and a rule failing
  ``RULE_FAILURE_ATTEMPTS_CAP`` times stops auto-firing (and surfaces as a
  doctor FAIL) until its owning command converges it. Auto-execution, the
  backoff store, and that FAIL escalation apply only to ``cost='cheap'``
  rules — every rule registered today is ``expensive``, so all three are
  currently dormant by design: an expensive migration is never run
  unattended, only surfaced as a doctor WARN naming the owner command.

``reconcile.lock`` is the true mutex. The ``update.lock`` check is a
best-effort first line (on Windows a genuinely-held ``update.lock`` may read
as not-fresh — the mandatory-byte-range-lock trap — so the interplay can
no-op there; the lock still serializes the two). A run force-killed mid-rule
(drain force-close, crash) is safe: the reconcile commands anchor-on-success
only and the index is generational, so a half-done rule leaves the old anchor
and old served generation intact and re-fires next pass, and the held-handle
lock frees on process exit with no stale TTL to wait out.
"""
from __future__ import annotations

from dataclasses import dataclass

from daecore.daemon.drift_state import (
    _utcnow_iso,
    clear_rule_failure,
    read_rule_failures,
    read_snapshot,
    record_rule_failure,
    rule_is_eligible,
    write_rule_failures,
)
from daecore.daemon.filelock import acquire_held_lock

RECONCILE_LOCK_FILENAME = "reconcile.lock"

# In-process latch for retry/backoff records that could not be written to disk
# (disk full, ACL). The convergence executor runs on ONE dedicated daemon
# thread, so a plain module dict is a safe single-writer fallback: while the
# failures file can't be persisted, these records keep a failed rule backed off
# ACROSS passes (the slow 300s loop) instead of re-firing an expensive rebuild
# every pass. A rule is dropped once its state is durably persisted or cleared.
_unpersisted_failures: dict[str, dict] = {}


def reconcile_lock_path(home_dir=None):
    """Path of the shared reconcile lock under the resolved home."""
    from daecore.paths import home
    return (home_dir or home()) / RECONCILE_LOCK_FILENAME


@dataclass(frozen=True)
class ConvergenceResult:
    """Outcome of one convergence pass.

    ``status`` is ``clean`` (no boot drift — nothing attempted), ``deferred``
    (update-in-flight or lock held — nothing attempted), ``ran`` (≥1 rule
    reconciled), or ``noop`` (drift gated in, but the live plan was empty or
    every rule was backing off / capped).
    """

    status: str
    ran: tuple[str, ...] = ()
    failed: tuple[str, ...] = ()
    skipped: tuple[str, ...] = ()
    deferred: bool = False
    reason: str = ""


def _default_plan_drift(config, args):
    """Live re-plan: the reconcile rules whose stored anchor ≠ the package.

    Uses the shared eligible-by-subject, stored-vs-package planner so daemon
    policy and the explicit owner commands converge on identical plans. Every
    read is taken from the ONE resolved ``config`` the
    pass was handed (the daemon-global config it serves), never re-resolved from
    ``args`` — so eligibility and fingerprints assess the same index/store, and
    the executor reconciles that same one.
    """
    from daecore.cli.drift_commands import (
        _eligible_rules,
        _package_fingerprints,
        _stored_fingerprints_for,
    )
    from daecore.cli.drift_planner import plan_reconciliations

    rules = _eligible_rules(config)
    stored = _stored_fingerprints_for(config)
    package = _package_fingerprints(rules, config)
    return tuple(plan_reconciliations(stored, package, rules=rules))


def _default_run_rule(rule, args, config) -> int:
    from daecore.cli.drift_commands import _run_rule
    return _run_rule(rule, args, config)


def _default_update_in_flight() -> bool:
    from daecore.daemon.auto_update import _manual_update_lock_is_fresh
    return _manual_update_lock_is_fresh()


def _default_drain_active() -> bool:
    """True while the daemon is still accepting work (drain not started).

    A convergence pass keeps going only while ACTIVE; once a drain begins the
    loop finishes the current rule and abandons the rest.
    """
    try:
        from daecore.daemon.drain import DrainState, get_controller
        return get_controller().state == DrainState.ACTIVE
    except Exception:  # noqa: BLE001 — absent controller ⇒ not draining, proceed
        return True


def _emit(kind: str, level: str, **fields) -> None:
    """Record a convergence lifecycle event — best-effort."""
    try:
        from daecore.observability.event_log import append_daemon_event
        append_daemon_event(kind, level, **fields)
    except Exception:  # noqa: BLE001 — execution must survive a log-write hiccup
        pass


def run_convergence_pass(
    args,
    *,
    config=None,
    plan_drift=None,
    run_rule=None,
    update_in_flight=None,
    drain_active=None,
    lock_path=None,
    failures_path=None,
    snapshot_path=None,
    now_iso=None,
) -> ConvergenceResult:
    """Run one daemon-owned reconciliation pass. See module docstring.

    Every collaborator is an injection seam with a production default so the
    lifecycle (gate, dedup, update interplay, backoff, drain) is testable
    without a real index, network, or daemon: ``plan_drift(config, args)``
    returns the drifted rules to converge, ``run_rule(rule, args)`` executes
    one, ``update_in_flight()`` gates the update interplay, ``drain_active()``
    gates the drain guard, and ``now_iso()`` stamps backoff deadlines.
    """
    _plan = plan_drift or _default_plan_drift
    _update_fresh = update_in_flight or _default_update_in_flight
    _drain_ok = drain_active or _default_drain_active
    _now = now_iso or _utcnow_iso

    # Cheap gate: the boot pass detected nothing ⇒ nothing to converge, avoiding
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
        # announce drift (the event fired) yet silently never converge it. Short-
        # circuit to clean ONLY when nothing is installed to have drifted;
        # otherwise fall through to the authoritative live re-plan below (it
        # no-ops when the artifacts carry no real drift). Eligibility is a pure
        # path check — no store unseal — so the genuinely-uninstalled case stays
        # as cheap as the old immediate return.
        if config is None:
            from daecore.cli.common import _load_config
            config = _load_config(args)
        from daecore.cli.drift_commands import _eligible_rules
        if not _eligible_rules(config):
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

    # The shared mutex. A second entrant defers — it never queues.
    lock = acquire_held_lock(lock_path or reconcile_lock_path())
    if lock is None:
        _emit(
            "reconcile.deferred", "info",
            reason="lock-held", rules=list(drifted_for_events),
        )
        return ConvergenceResult(status="deferred", deferred=True, reason="lock-held")

    try:
        if config is None:
            from daecore.cli.common import _load_config
            config = _load_config(args)

        # The rule executor: an injected seam (tests) or the default bound to THIS
        # pass's resolved config, so every rule command reconciles the exact
        # index/store the pass planned against — never one a workspace-launch env
        # would redirect it to.
        _run = run_rule or (lambda rule, args: _default_run_rule(rule, args, config))

        # Auto-heal policy: background convergence auto-runs CHEAP rules
        # only, and only when [update].auto_reconcile is on (default). EXPENSIVE
        # rebuilds (schema / embedder re-index) ALWAYS stay operator-triggered — the
        # drift is still detected + surfaced (snapshot + doctor + the event below),
        # never a silent, unrequested background rebuild.
        auto_reconcile = getattr(getattr(config, 'update', None), 'auto_reconcile', True)
    except BaseException:
        lock.release()
        raise

    ran: list[str] = []
    failed: list[str] = []
    skipped: list[str] = []
    deferred_to_operator: list[str] = []
    try:
        failures = read_rule_failures(failures_path)
        if _unpersisted_failures:
            # Records a prior pass couldn't persist to disk. The in-process latch
            # is AUTHORITATIVE for any rule it carries: it exists precisely
            # because that rule's on-disk row could not be updated, so the disk
            # row is stale by definition. (The reverse precedence let a stale
            # disk attempt-count overwrite the latch every pass, so backoff never
            # advanced and the retry cap never tripped — an expensive rule could
            # re-fire forever.) Overlay the latch ON TOP of the disk read; a rule
            # leaves the latch only on a confirmed persist or a clean run.
            failures = {**failures, **_unpersisted_failures}
        planned = tuple(_plan(config, args))
        # Reconcile the in-process latch with reality: drop entries for rules
        # that have since CONVERGED (no longer in the live plan — e.g. its
        # owning command ran the rule and updated the on-disk anchor while
        # this latch still held its old failure). A converged rule's
        # backoff/cap is moot, and an owner's disk-based clear can't reach
        # this in-memory latch, so a stale cap here would keep the rule
        # operator-only if it re-drifts this daemon lifetime. Pruning lets
        # any re-drift start fresh.
        if _unpersisted_failures:
            _planned_names = {r.name for r in planned}
            for _stale in [n for n in _unpersisted_failures if n not in _planned_names]:
                _unpersisted_failures.pop(_stale, None)
        for idx, rule in enumerate(planned):
            # Drain guard: a drain that began while a prior rule ran stops
            # here — the current rule already finished; the rest are abandoned
            # (they re-fire next pass; rules are idempotent).
            if not _drain_ok():
                skipped.extend(
                    r.name for r in planned[idx:] if r.name not in ran
                )
                break
            if not auto_reconcile or rule.cost != 'cheap':
                # Operator-only: an expensive rebuild (or any rule when
                # auto_reconcile is off) is never auto-run here. Detection has
                # already surfaced it; the operator runs the exact owner command
                # named by the planner.
                skipped.append(rule.name)
                deferred_to_operator.append(rule.name)
                continue
            if not rule_is_eligible(failures, rule.name):
                # Backing off, or past the retry cap awaiting an operator.
                skipped.append(rule.name)
                continue
            try:
                rc = _run(rule, args)
            except Exception as exc:  # noqa: BLE001 — one rule's crash never
                # aborts the pass; record backoff, surface, move on. The
                # anchor stays owned by the command, so a re-run re-attempts.
                failures = record_rule_failure(failures, rule.name, exc, now_iso=_now())
                persisted = write_rule_failures(failures, failures_path)
                _emit(
                    "reconcile.rule_failed", "warn",
                    rule=rule.name, attempts=failures[rule.name]["attempts"],
                    error=str(exc),
                )
                failed.append(rule.name)
                if persisted:
                    _unpersisted_failures.pop(rule.name, None)
                else:
                    # Couldn't persist backoff. Keep it in the in-process latch
                    # so this rule stays backed off ACROSS passes (the file-based
                    # cap can't protect it here) and surface the fault; the pass
                    # continues with the remaining rules.
                    _unpersisted_failures[rule.name] = failures[rule.name]
                    _emit(
                        "reconcile.state_write_failed", "error", rule=rule.name,
                        detail="could not persist retry/backoff state; latched "
                               "in-process to keep the rule backed off",
                    )
                continue
            if rc != 0:
                failures = record_rule_failure(
                    failures, rule.name, f"exit {rc}", now_iso=_now(),
                )
                persisted = write_rule_failures(failures, failures_path)
                _emit(
                    "reconcile.rule_failed", "warn",
                    rule=rule.name, attempts=failures[rule.name]["attempts"],
                    error=f"exit {rc}",
                )
                failed.append(rule.name)
                if persisted:
                    _unpersisted_failures.pop(rule.name, None)
                else:
                    # Couldn't persist backoff. Keep it in the in-process latch
                    # so this rule stays backed off ACROSS passes (the file-based
                    # cap can't protect it here) and surface the fault; the pass
                    # continues with the remaining rules.
                    _unpersisted_failures[rule.name] = failures[rule.name]
                    _emit(
                        "reconcile.state_write_failed", "error", rule=rule.name,
                        detail="could not persist retry/backoff state; latched "
                               "in-process to keep the rule backed off",
                    )
                continue
            # Clean run — clear any prior backoff record durably.
            if rule.name in failures:
                failures = clear_rule_failure(failures, rule.name)
                write_rule_failures(failures, failures_path)
                _unpersisted_failures.pop(rule.name, None)
            ran.append(rule.name)
    finally:
        lock.release()

    if deferred_to_operator:
        _emit(
            "reconcile.deferred", "info",
            reason="operator-only", rules=deferred_to_operator,
        )

    return ConvergenceResult(
        status="ran" if ran else "noop",
        ran=tuple(ran),
        failed=tuple(failed),
        skipped=tuple(skipped),
    )


__all__ = [
    "ConvergenceResult",
    "RECONCILE_LOCK_FILENAME",
    "reconcile_lock_path",
    "run_convergence_pass",
]
