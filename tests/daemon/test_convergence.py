"""Daemon-owned drift surfacing — lifecycle contract.

Drives the real snapshot file under a tmp ``DAECORE_HOME``; only the
external collaborators (``plan_drift``, ``update_in_flight``) are faked.
Covers: the cheap snapshot gate, the missing-snapshot live re-plan,
defer-to-update, operator-only surfacing of a pending plan, the axis rule
that keeps an index-only snapshot from masking classifier drift, and the
removal of every in-daemon execution and retry seam.
"""
from __future__ import annotations

import argparse
import inspect
import json

import pytest

from daecore.daemon import convergence as cv
from daecore.daemon.drift_state import (
    DriftSnapshot,
    drift_state_path,
    write_snapshot,
)
from daecore.reconcile import RECONCILE_RULES, ReconcileRule

pytestmark = pytest.mark.usefixtures("control_plane_authority")

_ARGS = argparse.Namespace(config=None)
_RULES_BY_NAME = {r.name: r for r in RECONCILE_RULES}


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    return tmp_path


def _write_drift(rules, *, axes_probed=("schema_version", "embedder_model", "classifier_version")):
    """Seed the boot detection snapshot — the pass's cheap gate."""
    write_snapshot(DriftSnapshot(
        captured_at="2026-07-12T00:00:00+00:00", source="daemon",
        drifted_rules=tuple(rules), axes_probed=tuple(axes_probed),
    ), drift_state_path())


def _plan(*names):
    return lambda _config, _args: tuple(_RULES_BY_NAME[name] for name in names)


def _events():
    path = drift_state_path().parent / "daemon_events.jsonl"
    if not path.exists():
        return []
    return [
        json.loads(ln)
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]


def test_clean_when_no_drift(home):
    res = cv.run_convergence_pass(_ARGS, plan_drift=_plan("schema"))
    assert res.status == "clean"  # no snapshot ⇒ gate closed, no store unseal
    assert res.pending == ()


def test_uninstalled_configuration_inspection_does_not_create_a_home(home, monkeypatch):
    target = home / 'uninstalled'
    monkeypatch.setenv('DAECORE_HOME', str(target))

    assert cv.run_convergence_pass(_ARGS).status == 'clean'
    assert not target.exists()


def test_existing_state_without_configuration_is_not_reported_clean(home):
    from daecore.config.authority import AuthorityMissingError

    witness = home / 'index.db'
    witness.write_bytes(b'existing index witness')
    with pytest.raises(AuthorityMissingError):
        cv.run_convergence_pass(_ARGS)
    assert witness.read_bytes() == b'existing index witness'
    assert not (home / 'daecore.toml').exists()


def test_missing_snapshot_with_eligible_artifacts_replans_not_clean(home, monkeypatch):
    # A MISSING snapshot is UNKNOWN, not clean: capture() may have DETECTED real
    # drift but failed to PERSIST it (an os.replace over a reader-held file can
    # fail on Windows), and every consumer reads the snapshot from disk. Trusting
    # absence as "clean" would announce drift yet silently stop reporting it.
    # With artifacts present (eligible rules), the pass falls through to the
    # authoritative live re-plan and keeps the owed migration visible.
    import daecore.reconcile as reconcile_mod

    monkeypatch.setattr(reconcile_mod, 'subjects_on_disk', lambda _config: frozenset({'store'}))
    monkeypatch.setattr(
        reconcile_mod, 'eligible_rules',
        lambda _config, _rules=None: (_RULES_BY_NAME['classifier'],),  # artifacts present
    )
    res = cv.run_convergence_pass(
        _ARGS, config=argparse.Namespace(),
        plan_drift=_plan('classifier'),
        update_in_flight=lambda: False,
    )
    assert res.status == "pending"
    assert res.pending == ("classifier",)


def test_missing_snapshot_no_artifacts_stays_clean(home, monkeypatch):
    # The complement: a MISSING snapshot with nothing installed to have drifted
    # (no eligible rules) still short-circuits to clean — no needless live
    # re-plan / store unseal on a genuinely uninstalled home.
    import daecore.reconcile as reconcile_mod

    monkeypatch.setattr(reconcile_mod, 'subjects_on_disk', lambda _config: frozenset())
    res = cv.run_convergence_pass(
        _ARGS, config=argparse.Namespace(),
        plan_drift=_plan('classifier'),
        update_in_flight=lambda: False,
    )
    assert res.status == "clean"
    assert res.pending == ()


def test_capture_emits_write_failed_event_when_drift_persist_fails(home, monkeypatch):
    # The capture-side half of the persistence-failure contract: when a pass
    # DETECTS drift but write_snapshot() fails, capture() must not read as a
    # silently-successful detection. It emits a loud `reconcile.snapshot_write_
    # failed` alongside `reconcile.drift_detected`, so the lost on-disk record is
    # observable (the surfacing pass above independently re-plans, so the drift
    # is still reported).
    import daecore.reconcile as reconcile_mod
    from daecore.daemon import drift_state as ds

    fake = ReconcileRule(
        name='schema', meta_key='schema_version',
        package_fp=lambda config=None: 'pkg', command=['refresh', '--all'],
        order=0, subject='index',
    )
    monkeypatch.setattr(reconcile_mod, 'eligible_rules', lambda _c, _rules=None: (fake,))
    monkeypatch.setattr(
        reconcile_mod, 'index_fingerprints',
        lambda _c: ({'schema_version': None, 'embedder_model': None}, None, False),
    )
    monkeypatch.setattr(reconcile_mod, 'package_fingerprints', lambda _r, _c=None: {})
    monkeypatch.setattr(
        reconcile_mod, 'plan_reconciliations', lambda a, p, *, rules: rules,
    )
    monkeypatch.setattr('daecore.daemon.runtime.detect_seed_drift', lambda environ=None: None)
    # The persist fails — the exact fault the finding is about.
    monkeypatch.setattr(ds, 'write_snapshot', lambda snapshot, path=None: False)

    snap = ds.capture(
        argparse.Namespace(), source='daemon', include_store_axis=False, environ={},
    )

    assert snap is not None and snap.drifted_rules == ('schema',)
    kinds = [e['kind'] for e in _events()]
    assert 'reconcile.drift_detected' in kinds
    assert 'reconcile.snapshot_write_failed' in kinds


def test_defers_to_in_flight_update(home):
    _write_drift(["schema"])
    plans = []
    res = cv.run_convergence_pass(
        _ARGS,
        plan_drift=lambda _c, _a: plans.append('planned') or (),
        update_in_flight=lambda: True,
    )
    assert res.status == "deferred"
    assert res.reason == "update-in-flight"
    assert plans == []  # never re-plans while an update holds ordering
    assert any(e["kind"] == "reconcile.deferred" for e in _events())


def test_pending_plan_surfaces_operator_only_event(home):
    _write_drift(["schema"])
    res = cv.run_convergence_pass(
        _ARGS, config=argparse.Namespace(),
        plan_drift=_plan("schema", "classifier"),
        update_in_flight=lambda: False,
    )
    assert res.status == "pending"
    assert res.pending == ("schema", "classifier")
    deferred = [e for e in _events() if e["kind"] == "reconcile.deferred"]
    assert deferred and deferred[-1]["reason"] == "operator-only"
    assert deferred[-1]["rules"] == ["schema", "classifier"]


def test_unchanged_pending_plan_is_returned_but_not_re_recorded(home):
    # The cadence loop hands back the previous pass's pending tuple; an
    # identical owed plan must not append one more identical diagnostic
    # event per tick, while a CHANGED plan records again.
    _write_drift(["schema"])
    first = cv.run_convergence_pass(
        _ARGS, config=argparse.Namespace(),
        plan_drift=_plan("schema"),
        update_in_flight=lambda: False,
    )
    assert first.status == "pending"
    repeat = cv.run_convergence_pass(
        _ARGS, config=argparse.Namespace(),
        plan_drift=_plan("schema"),
        update_in_flight=lambda: False,
        previous_pending=first.pending,
    )
    assert repeat.pending == ("schema",)  # still visible to the caller
    deferred = [e for e in _events() if e["kind"] == "reconcile.deferred"]
    assert len(deferred) == 1  # the repeat added nothing
    changed = cv.run_convergence_pass(
        _ARGS, config=argparse.Namespace(),
        plan_drift=_plan("schema", "classifier"),
        update_in_flight=lambda: False,
        previous_pending=repeat.pending,
    )
    assert changed.pending == ("schema", "classifier")
    deferred = [e for e in _events() if e["kind"] == "reconcile.deferred"]
    assert len(deferred) == 2
    assert deferred[-1]["rules"] == ["schema", "classifier"]


def test_converged_rule_drops_out_of_the_live_plan(home):
    # The snapshot is only the trigger: a rule whose owner command already
    # converged its anchor no longer appears in the live plan, so nothing is
    # reported for it.
    _write_drift(["schema"])
    res = cv.run_convergence_pass(
        _ARGS, config=argparse.Namespace(),
        plan_drift=lambda _c, _a: (),
        update_in_flight=lambda: False,
    )
    assert res.status == "clean"
    assert res.pending == ()


def test_index_only_snapshot_does_not_mask_classifier_drift(home):
    # A CLI-preamble snapshot never probes the classifier axis, so its empty
    # drift list cannot vouch for the store side; the pass must fall through
    # to the live re-plan.
    _write_drift((), axes_probed=("schema_version", "embedder_model"))
    res = cv.run_convergence_pass(
        _ARGS, config=argparse.Namespace(),
        plan_drift=_plan("classifier"),
        update_in_flight=lambda: False,
    )
    assert res.status == "pending"
    assert res.pending == ("classifier",)


def test_full_snapshot_with_no_drift_stays_the_cheap_gate(home):
    _write_drift(())
    plans = []
    res = cv.run_convergence_pass(
        _ARGS,
        plan_drift=lambda _c, _a: plans.append('planned') or (),
        update_in_flight=lambda: False,
    )
    assert res.status == "clean"
    assert plans == []  # the gate answered; no store unseal


def test_pass_owns_no_execution_or_retry_state(home):
    # The dormant auto-reconcile machinery is gone: the pass takes no rule
    # executor, and a pending pass leaves no lock or retry-state file behind
    # — its only side effect is the diagnostic event.
    params = inspect.signature(cv.run_convergence_pass).parameters
    assert 'run_rule' not in params
    assert 'failures_path' not in params
    _write_drift(["schema"])
    cv.run_convergence_pass(
        _ARGS, config=argparse.Namespace(),
        plan_drift=_plan("schema"),
        update_in_flight=lambda: False,
    )
    leftovers = {
        p.name
        for p in drift_state_path().parent.iterdir()
        if p.name not in (
            'drift-state.json',
            'daemon_events.jsonl',
            # The event log's own writer-serialization lock, not pass state.
            '.daemon_events.jsonl.lock',
        )
    }
    assert leftovers == set()
