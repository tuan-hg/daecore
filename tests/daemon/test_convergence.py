"""Daemon-owned convergence executor — lifecycle contract.

Drives the real ``reconcile.lock`` + real snapshot/failure files under a tmp
``DAECORE_HOME``; only the expensive/external collaborators (``plan_drift``,
``run_rule``, ``update_in_flight``, ``drain_active``) are faked. Covers: clean
gate, cheap-only auto-heal (expensive rules operator-deferred), clean run +
clear, defer-to-update, lock dedup, failure→backoff persistence, retry cap,
unpersistable-backoff in-process latch, drain interruption,
recovery-clears-backoff, converged rule drops out of the live plan.
"""
from __future__ import annotations

import argparse
import json

import pytest

from daecore.cli.update_reconcile import RECONCILE_RULES, ReconcileRule
from daecore.daemon import convergence as cv
from daecore.daemon.drift_state import (
    RULE_FAILURE_ATTEMPTS_CAP,
    DriftSnapshot,
    drift_state_path,
    read_rule_failures,
    rule_failures_path,
    write_rule_failures,
    write_snapshot,
)
from daecore.daemon.filelock import acquire_held_lock, lock_is_fresh

pytestmark = pytest.mark.usefixtures("control_plane_authority")

_ARGS = argparse.Namespace(config=None)
_RULES_BY_NAME = {r.name: r for r in RECONCILE_RULES}
_TEST_CHEAP_CLASSIFIER = ReconcileRule(
    name="classifier",
    meta_key="classifier_version",
    package_fp=lambda config=None: "pkg",
    command=["test-classifier"],
    cost="cheap",
    order=1,
    subject="store",
)


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    return tmp_path


@pytest.fixture(autouse=True)
def _reset_latch():
    """Isolate the module-level unpersisted-failure latch between tests."""
    cv._unpersisted_failures.clear()
    yield
    cv._unpersisted_failures.clear()


def _cheap_rules(*names):
    """A plan_drift seam returning fake CHEAP rules (so the cheap-only auto-heal
    gate runs them). Production store-wide restamps are deliberately expensive,
    so executor mechanics use synthetic cheap rules."""
    rules = tuple(
        ReconcileRule(
            name=n, meta_key=f'{n}_key', package_fp=lambda config=None: 'pkg',
            command=[n], cost='cheap', order=0,
        )
        for n in names
    )
    return lambda _config, _args: rules


def _write_drift(rules):
    """Seed the boot detection snapshot — the executor's cheap gate."""
    write_snapshot(DriftSnapshot(
        captured_at="2026-07-12T00:00:00+00:00", source="daemon",
        drifted_rules=tuple(rules),
    ), drift_state_path())


def _plan(*names):
    """A live-re-plan seam with a synthetic cheap classifier rule."""
    return lambda _config, _args: tuple(
        _TEST_CHEAP_CLASSIFIER if name == "classifier" else _RULES_BY_NAME[name]
        for name in names
    )


def test_production_classifier_restamp_is_operator_controlled() -> None:
    assert _RULES_BY_NAME["classifier"].cost == "expensive"


def _events():
    path = drift_state_path().parent / "daemon_events.jsonl"
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _ok(_rule, _args):
    return 0


def test_clean_when_no_drift(home):
    res = cv.run_convergence_pass(_ARGS, plan_drift=_plan("schema"), run_rule=_ok)
    assert res.status == "clean"  # no snapshot ⇒ gate closed, no store unseal
    assert res.ran == ()


def test_missing_snapshot_with_eligible_artifacts_replans_not_clean(home, monkeypatch):
    # A MISSING snapshot is UNKNOWN, not clean: capture() may have DETECTED real
    # drift but failed to PERSIST it (an os.replace over a reader-held file can
    # fail on Windows), and every consumer reads the snapshot from disk. Trusting
    # absence as "clean" would announce drift yet silently never converge it —
    # convergence disabled for the daemon lifetime. With artifacts present
    # (eligible rules), the pass falls through to the authoritative live re-plan
    # and converges. NO snapshot file is written here (the failed-persist case).
    from daecore.cli import reconcile_commands
    monkeypatch.setattr(
        reconcile_commands, '_eligible_rules',
        lambda _config: (_RULES_BY_NAME['classifier'],),  # artifacts present
    )
    calls = []
    res = cv.run_convergence_pass(
        _ARGS, config=argparse.Namespace(update=None), plan_drift=_plan('classifier'),
        run_rule=lambda r, a: calls.append(r.name) or 0,
        update_in_flight=lambda: False, drain_active=lambda: True,
    )
    assert res.status == "ran"          # the OLD code returned "clean" here
    assert res.ran == ("classifier",)
    assert calls == ["classifier"]


def test_missing_snapshot_no_artifacts_stays_clean(home, monkeypatch):
    # The complement: a MISSING snapshot with nothing installed to have drifted
    # (no eligible rules) still short-circuits to clean — no needless live
    # re-plan / store unseal on a genuinely uninstalled home.
    from daecore.cli import reconcile_commands
    monkeypatch.setattr(reconcile_commands, '_eligible_rules', lambda _config: ())
    res = cv.run_convergence_pass(
        _ARGS, config=argparse.Namespace(update=None), plan_drift=_plan('classifier'),
        run_rule=_ok, update_in_flight=lambda: False, drain_active=lambda: True,
    )
    assert res.status == "clean"
    assert res.ran == ()


def test_capture_emits_write_failed_event_when_drift_persist_fails(home, monkeypatch):
    # The capture-side half of the same persistence-failure contract: when a pass
    # DETECTS drift but write_snapshot() fails, capture() must not read as a
    # silently-successful detection. It emits a loud `reconcile.snapshot_write_
    # failed` alongside `reconcile.drift_detected`, so the lost on-disk record is
    # observable (the executor above independently re-plans, so drift still
    # converges).
    from daecore.cli import reconcile_commands, update_reconcile
    from daecore.daemon import auto_update
    from daecore.daemon import drift_state as ds

    fake = ReconcileRule(
        name='schema', meta_key='schema_version',
        package_fp=lambda config=None: 'pkg', command=['reconcile'],
        cost='cheap', order=0, subject='index',
    )
    monkeypatch.setattr(reconcile_commands, '_eligible_rules', lambda _c: (fake,))
    monkeypatch.setattr(
        reconcile_commands, '_index_fingerprints',
        lambda _c: ({'schema_version': None, 'embedder_model': None}, None, False),
    )
    monkeypatch.setattr(reconcile_commands, '_package_fingerprints', lambda _r, _c=None: {})
    monkeypatch.setattr(update_reconcile, 'plan_reconciliations', lambda a, p, *, rules: rules)
    monkeypatch.setattr(auto_update, 'detect_seed_drift', lambda environ=None: None)
    # The persist fails — the exact fault the finding is about.
    monkeypatch.setattr(ds, 'write_snapshot', lambda snapshot, path=None: False)

    snap = ds.capture(argparse.Namespace(), source='daemon', include_store_axis=False, environ={})

    assert snap is not None and snap.drifted_rules == ('schema',)
    kinds = [e['kind'] for e in _events()]
    assert 'reconcile.drift_detected' in kinds
    assert 'reconcile.snapshot_write_failed' in kinds  # the new observability event


def test_runs_drifted_cheap_rule_and_leaves_no_failure(home):
    _write_drift(["classifier"])
    calls = []
    res = cv.run_convergence_pass(
        _ARGS, plan_drift=_plan("classifier"),
        run_rule=lambda r, a: calls.append(r.name) or 0,
        update_in_flight=lambda: False, drain_active=lambda: True,
    )
    assert res.status == "ran"
    assert res.ran == ("classifier",)
    assert calls == ["classifier"]
    assert read_rule_failures() == {}


def test_defers_to_in_flight_update(home):
    _write_drift(["schema"])
    calls = []
    res = cv.run_convergence_pass(
        _ARGS, plan_drift=_plan("schema"),
        run_rule=lambda r, a: calls.append(r.name) or 0,
        update_in_flight=lambda: True,
    )
    assert res.status == "deferred"
    assert res.reason == "update-in-flight"
    assert calls == []  # never ran a rule while an update holds ordering
    assert any(e["kind"] == "reconcile.deferred" for e in _events())


def test_second_entrant_defers_on_held_lock(home):
    _write_drift(["schema"])
    calls = []
    held = acquire_held_lock(cv.reconcile_lock_path())  # simulate a peer holding it
    assert held is not None
    try:
        res = cv.run_convergence_pass(
            _ARGS, plan_drift=_plan("schema"),
            run_rule=lambda r, a: calls.append(r.name) or 0,
            update_in_flight=lambda: False,
        )
    finally:
        held.release()
    assert res.status == "deferred"
    assert res.reason == "lock-held"
    assert calls == []  # never queues — skips
    assert any(e["kind"] == "reconcile.deferred" and e["reason"] == "lock-held" for e in _events())


def test_config_load_failure_releases_reconcile_lock(home, monkeypatch):
    _write_drift(["classifier"])
    from daecore.cli import common as cli_common

    def _fail_config(_args):
        raise RuntimeError("config unreadable")

    monkeypatch.setattr(cli_common, "_load_config", _fail_config)
    with pytest.raises(RuntimeError, match="config unreadable"):
        cv.run_convergence_pass(
            _ARGS,
            plan_drift=_plan("classifier"),
            run_rule=_ok,
            update_in_flight=lambda: False,
        )

    assert not lock_is_fresh(cv.reconcile_lock_path())
    recovered = acquire_held_lock(cv.reconcile_lock_path())
    assert recovered is not None
    recovered.release()


def test_failure_records_backoff_then_next_pass_skips(home):
    _write_drift(["classifier"])
    calls = []

    def _fail(rule, _args):
        calls.append(rule.name)
        return 1

    # Stamp the failure far in the future so the backoff deadline is
    # unambiguously unelapsed against the real wall clock `rule_is_eligible`
    # reads — the point under test is "still within backoff", not a race.
    future = lambda: "2099-01-01T00:00:00+00:00"  # noqa: E731
    res1 = cv.run_convergence_pass(
        _ARGS, plan_drift=_plan("classifier"), run_rule=_fail,
        update_in_flight=lambda: False, drain_active=lambda: True,
        now_iso=future,
    )
    assert res1.failed == ("classifier",)
    failures = read_rule_failures()
    assert failures["classifier"]["attempts"] == 1
    assert "next_eligible_at" in failures["classifier"]
    assert any(e["kind"] == "reconcile.rule_failed" and e["attempts"] == 1 for e in _events())

    # Immediately again: backoff not elapsed → rule is skipped, not re-run.
    res2 = cv.run_convergence_pass(
        _ARGS, plan_drift=_plan("classifier"), run_rule=_fail,
        update_in_flight=lambda: False, drain_active=lambda: True,
        now_iso=future,
    )
    assert res2.skipped == ("classifier",)
    assert calls == ["classifier"]  # ran exactly once across both passes


def test_retry_cap_stops_autofire_until_operator_clears(home):
    _write_drift(["classifier"])
    # Pre-seed a capped record whose backoff has already elapsed: still NOT
    # eligible, because the retry cap gates it regardless of the clock.
    write_rule_failures({"classifier": {
        "attempts": RULE_FAILURE_ATTEMPTS_CAP, "last_error": "x",
        "next_eligible_at": "2000-01-01T00:00:00+00:00",
    }}, rule_failures_path())
    calls = []
    res = cv.run_convergence_pass(
        _ARGS, plan_drift=_plan("classifier"),
        run_rule=lambda r, a: calls.append(r.name) or 0,
        update_in_flight=lambda: False, drain_active=lambda: True,
    )
    assert res.skipped == ("classifier",)
    assert calls == []  # capped — an operator reconcile must clear it first


def test_drain_interrupts_between_rules(home):
    # Three fake CHEAP rules so the cost gate runs them and the drain guard is
    # what interrupts (the real registry has only one cheap rule).
    _write_drift(["a", "b", "c"])
    calls = []
    res = cv.run_convergence_pass(
        _ARGS, plan_drift=_cheap_rules("a", "b", "c"),
        run_rule=lambda r, a: calls.append(r.name) or 0,
        update_in_flight=lambda: False,
        drain_active=lambda: len(calls) < 1,  # ACTIVE until the first rule runs
    )
    assert calls == ["a"]  # current rule finished; the rest abandoned
    assert res.ran == ("a",)
    assert set(res.skipped) == {"b", "c"}


def test_success_clears_prior_backoff(home):
    _write_drift(["classifier"])
    write_rule_failures({"classifier": {
        "attempts": 2, "last_error": "x",
        "next_eligible_at": "2000-01-01T00:00:00+00:00",  # elapsed → eligible again
    }}, rule_failures_path())
    res = cv.run_convergence_pass(
        _ARGS, plan_drift=_plan("classifier"), run_rule=_ok,
        update_in_flight=lambda: False, drain_active=lambda: True,
    )
    assert res.ran == ("classifier",)
    assert read_rule_failures() == {}  # recovery erased the backoff record


def test_converged_rule_drops_out_of_live_plan(home):
    # The snapshot gate says schema drifted (boot), but the live re-plan finds
    # nothing (already converged this lifetime) — so nothing is re-run.
    _write_drift(["schema"])
    calls = []
    res = cv.run_convergence_pass(
        _ARGS, plan_drift=lambda _c, _a: (),  # live plan clean
        run_rule=lambda r, a: calls.append(r.name) or 0,
        update_in_flight=lambda: False, drain_active=lambda: True,
    )
    assert res.status == "noop"
    assert res.ran == ()
    assert calls == []  # anchor already matches — never re-run a converged rule


def test_index_only_snapshot_does_not_mask_classifier_drift(home):
    # A CLI dispatch preamble writes an index-only snapshot: the index axes are
    # clean (empty drift list) and the classifier axis is UNPROBED. The cheap
    # gate must not read that as "clean" — it must fall through to the live
    # re-plan, which is authoritative for the classifier axis.
    write_snapshot(DriftSnapshot(
        captured_at="2026-07-12T00:00:00+00:00", source="cli",
        drifted_rules=(), axes_probed=("schema_version", "embedder_model"),
    ), drift_state_path())
    calls = []
    res = cv.run_convergence_pass(
        _ARGS, plan_drift=_plan("classifier"),  # live re-plan finds classifier drift
        run_rule=lambda r, a: calls.append(r.name) or 0,
        update_in_flight=lambda: False, drain_active=lambda: True,
    )
    assert res.status == "ran"
    assert res.ran == ("classifier",)
    assert calls == ["classifier"]  # NOT masked by the index-only snapshot


def test_full_snapshot_with_no_drift_stays_the_cheap_gate(home):
    # A daemon full snapshot that probed every axis and found nothing keeps the
    # gate cheap: no lock, no live re-plan, no store unseal.
    write_snapshot(DriftSnapshot(
        captured_at="2026-07-12T00:00:00+00:00", source="daemon",
        drifted_rules=(),
        axes_probed=("schema_version", "embedder_model", "classifier_version"),
    ), drift_state_path())
    calls = []
    res = cv.run_convergence_pass(
        _ARGS, plan_drift=_plan("classifier"),  # would run — but the gate short-circuits first
        run_rule=lambda r, a: calls.append(r.name) or 0,
        update_in_flight=lambda: False, drain_active=lambda: True,
    )
    assert res.status == "clean"
    assert calls == []  # cheap gate held; the live re-plan was never consulted


def test_unpersistable_backoff_latches_across_passes(home, monkeypatch):
    # If the retry file can't be written, backoff must still hold ACROSS passes
    # via the in-process latch — otherwise the 300s loop re-fires the failed rule
    # every pass. Uses the cheap classifier rule (the only kind auto-run) so the
    # cost gate doesn't pre-skip it.
    _write_drift(["classifier"])
    monkeypatch.setattr(cv, "write_rule_failures", lambda *a, **k: False)
    calls = []
    future = lambda: "2099-01-01T00:00:00+00:00"  # noqa: E731
    res1 = cv.run_convergence_pass(
        _ARGS, plan_drift=_plan("classifier"),
        run_rule=lambda r, a: calls.append(r.name) or 1,  # fails
        update_in_flight=lambda: False, drain_active=lambda: True, now_iso=future,
    )
    assert res1.failed == ("classifier",)
    assert cv._unpersisted_failures.get("classifier", {}).get("attempts") == 1
    assert any(e["kind"] == "reconcile.state_write_failed" for e in _events())

    # Pass 2: the file is STILL unwritable, but the in-process latch backs the
    # rule off — it must NOT re-run.
    res2 = cv.run_convergence_pass(
        _ARGS, plan_drift=_plan("classifier"),
        run_rule=lambda r, a: calls.append(r.name) or 1,
        update_in_flight=lambda: False, drain_active=lambda: True, now_iso=future,
    )
    assert res2.skipped == ("classifier",)
    assert calls == ["classifier"]  # ran once across both passes despite unpersistable state


def test_expensive_rules_are_operator_only_not_auto_run(home):
    # Auto-heal policy: the daemon auto-runs cheap rules only; an expensive schema /
    # embedder rebuild is detected but deferred to an operator `reconcile`.
    _write_drift(["schema", "embedder"])
    calls = []
    res = cv.run_convergence_pass(
        _ARGS, plan_drift=_plan("schema", "embedder"),
        run_rule=lambda r, a: calls.append(r.name) or 0,
        update_in_flight=lambda: False, drain_active=lambda: True,
    )
    assert calls == []  # never auto-ran an expensive rebuild
    assert res.ran == ()
    assert set(res.skipped) == {"schema", "embedder"}
    assert any(
        e["kind"] == "reconcile.deferred" and e.get("reason") == "operator-only"
        for e in _events()
    )


def test_auto_reconcile_off_defers_even_cheap_rules(home):
    # [update].auto_reconcile = false disables background convergence entirely:
    # even the cheap classifier rule waits for an explicit operator reconcile.
    from types import SimpleNamespace
    _write_drift(["classifier"])
    cfg = SimpleNamespace(update=SimpleNamespace(auto_reconcile=False))
    calls = []
    res = cv.run_convergence_pass(
        _ARGS, config=cfg, plan_drift=_plan("classifier"),
        run_rule=lambda r, a: calls.append(r.name) or 0,
        update_in_flight=lambda: False, drain_active=lambda: True,
    )
    assert calls == []  # nothing auto-ran
    assert set(res.skipped) == {"classifier"}


def test_stale_disk_row_does_not_override_latch(home, monkeypatch):
    # Regression: a readable-but-STALE on-disk failure row must not win
    # precedence over the in-process latch. The latch exists precisely because
    # writes are failing, so the disk row is frozen at its seeded count. If disk
    # won, every pass would reload that stale count, backoff would never advance,
    # the retry cap would never trip, and the rule would re-fire forever.
    cap = RULE_FAILURE_ATTEMPTS_CAP
    initial = 2
    # A pre-existing disk row: elapsed deadline (eligible), attempts below cap.
    write_rule_failures({"classifier": {
        "attempts": initial, "last_error": "seed",
        "next_eligible_at": "2000-01-01T00:00:00+00:00",
    }}, rule_failures_path())
    # From here on persistence fails — every increment lands only in the latch.
    monkeypatch.setattr(cv, "write_rule_failures", lambda *a, **k: False)
    _write_drift(["classifier"])
    calls = []
    # Stamp new deadlines in the PAST so backoff is always elapsed and only the
    # cap (not the clock) can gate the rule.
    past = lambda: "2000-01-01T00:00:00+00:00"  # noqa: E731
    last = None
    for _ in range(cap + 2):
        last = cv.run_convergence_pass(
            _ARGS, plan_drift=_plan("classifier"),
            run_rule=lambda r, a: calls.append(r.name) or 1,  # always fails
            update_in_flight=lambda: False, drain_active=lambda: True, now_iso=past,
        )
    # Latch drove the count from `initial` up to the cap, then GATED the rule: it
    # ran a bounded (cap - initial) times, NOT once per pass. Under the old
    # disk-wins precedence len(calls) would be cap + 2 (re-fired every pass).
    assert len(calls) == cap - initial
    assert cv._unpersisted_failures["classifier"]["attempts"] == cap
    assert last.skipped == ("classifier",)  # capped → skipped on the tail passes


def test_latch_entry_pruned_once_rule_converges(home, monkeypatch):
    # A cheap rule capped ONLY in the in-process latch (persistence kept failing)
    # can't be cleared by an operator `reconcile` (which clears DISK state). So
    # once the rule converges out of the live plan, the daemon must prune the
    # stale latch entry itself, or a later re-drift would stay gated
    # operator-only until restart.
    _write_drift(["classifier"])
    monkeypatch.setattr(cv, "write_rule_failures", lambda *a, **k: False)
    future = lambda: "2099-01-01T00:00:00+00:00"  # noqa: E731
    # Pass 1: the rule fails and can't persist → latched.
    cv.run_convergence_pass(
        _ARGS, plan_drift=_plan("classifier"),
        run_rule=lambda r, a: 1,
        update_in_flight=lambda: False, drain_active=lambda: True, now_iso=future,
    )
    assert "classifier" in cv._unpersisted_failures
    # Pass 2: the rule has since CONVERGED — the live plan no longer contains it
    # (an operator reconcile updated the anchor). The stale latch entry must be
    # pruned so a future re-drift starts fresh rather than inheriting the cap.
    cv.run_convergence_pass(
        _ARGS, plan_drift=lambda _c, _a: (),
        run_rule=lambda r, a: 0,
        update_in_flight=lambda: False, drain_active=lambda: True, now_iso=future,
    )
    assert "classifier" not in cv._unpersisted_failures
