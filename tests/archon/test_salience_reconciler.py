"""SalienceReconciler — under-fire DRIFT, cross-project BREACH, event dispatch.

HYBRID cadence: periodic under-fire + event-driven cross-project breach via the
registry's ``salience.fired`` dispatch. The reconciliation path is model-free
(asserted structurally — no embedder/searcher/mini-model import).
"""
from __future__ import annotations

import inspect
from datetime import timedelta

from daecore.archon.reconcilers import build_default_registry
from daecore.archon.reconcilers._base import ReconcilerCadence, ReconcilerState
from daecore.archon.reconcilers.salience import SalienceReconciler
from daecore.memory.schema import utc_now


class _FakeStats:
    def __init__(self, rows):
        self._rows = rows

    def all(self):
        return list(self._rows)


class _FakeEngine:
    def __init__(self, *, scope, stats_rows, inventory):
        self.scope = scope
        self.rule_stats = _FakeStats(stats_rows)
        self._inventory = inventory

    def rule_inventory(self):
        return list(self._inventory)


def _aged(days):
    return (utc_now() - timedelta(days=days)).isoformat().replace('+00:00', 'Z')


def _attach(**kw):
    r = SalienceReconciler()
    r.attach_engine(_FakeEngine(**kw))
    return r


def test_unattached_engine_is_in_sync():
    assert SalienceReconciler().evaluate().state == ReconcilerState.IN_SYNC


def test_cadence_is_hybrid_and_subscribes_to_fire():
    r = SalienceReconciler()
    assert r.cadence == ReconcilerCadence.HYBRID
    assert r.subscribed_event == 'salience.fired'


def test_cross_project_fire_is_breach():
    r = _attach(
        scope='proj-A',
        stats_rows=[{'rule_id': 'r1', 'project_id': 'proj-B', 'fire_count_lifetime': 3}],
        inventory=[],
    )
    ev = r.evaluate()
    assert ev.state == ReconcilerState.BREACH_SIGNAL
    assert ev.drift_evidence['cross_project_fires'][0]['rule_id'] == 'r1'
    assert ev.is_doctor_visible()


def test_global_and_in_scope_fires_are_not_breach():
    r = _attach(
        scope='proj-A',
        stats_rows=[
            {'rule_id': 'g', 'project_id': '', 'fire_count_lifetime': 2},        # global
            {'rule_id': 'a', 'project_id': 'proj-A', 'fire_count_lifetime': 5},  # in-scope
        ],
        inventory=[],
    )
    assert r.evaluate().state == ReconcilerState.IN_SYNC


def test_old_never_fired_rule_is_under_fire_drift():
    r = _attach(
        scope='proj-A',
        stats_rows=[],
        inventory=[{'rule_id': 'stale', 'project_id': 'proj-A', 'observed_at': _aged(30)}],
    )
    ev = r.evaluate()
    assert ev.state == ReconcilerState.DRIFT_DETECTED
    assert ev.drift_evidence['under_firing_rule_ids'] == ['stale']


def test_fresh_never_fired_rule_is_not_flagged():
    r = _attach(
        scope='proj-A',
        stats_rows=[],
        inventory=[{'rule_id': 'fresh', 'project_id': 'proj-A', 'observed_at': _aged(1)}],
    )
    assert r.evaluate().state == ReconcilerState.IN_SYNC


def test_fired_rule_is_not_under_fire():
    r = _attach(
        scope='proj-A',
        stats_rows=[{'rule_id': 'r', 'project_id': 'proj-A', 'fire_count_lifetime': 1}],
        inventory=[{'rule_id': 'r', 'project_id': 'proj-A', 'observed_at': _aged(30)}],
    )
    assert r.evaluate().state == ReconcilerState.IN_SYNC


def test_missing_observed_at_is_not_flagged():
    # Can't age-gate a rule with no timestamp → conservative, don't flag.
    r = _attach(
        scope='proj-A', stats_rows=[],
        inventory=[{'rule_id': 'x', 'project_id': 'proj-A', 'observed_at': None}],
    )
    assert r.evaluate().state == ReconcilerState.IN_SYNC


def test_breach_precedes_under_fire():
    # When both conditions hold, the critical isolation breach wins.
    r = _attach(
        scope='proj-A',
        stats_rows=[{'rule_id': 'b', 'project_id': 'proj-B', 'fire_count_lifetime': 1}],
        inventory=[{'rule_id': 'stale', 'project_id': 'proj-A', 'observed_at': _aged(30)}],
    )
    assert r.evaluate().state == ReconcilerState.BREACH_SIGNAL


def test_reconciliation_path_is_model_free():
    # The mini-model-free invariant extends to reconciliation: no embedder /
    # searcher / mini-model surface is imported by the reconciler module.
    src = inspect.getsource(__import__('daecore.archon.reconcilers.salience', fromlist=['x']))
    for token in ('make_embedder', 'SemanticSearcher', 'onnxruntime', 'transformers', '_embed', '_get_model'):
        assert token not in src, f'reconciler must not reference {token}'


def test_dispatch_event_triggers_only_subscribers():
    reg = build_default_registry()
    evs = reg.dispatch_event('salience.fired')
    assert [e.reconciler_id for e in evs] == ['SalienceReconciler']


def test_periodic_reconcilers_not_double_evaluated_by_event():
    reg = build_default_registry()
    before = len(reg.recent_evaluations())
    reg.dispatch_event('salience.fired')   # only the 1 subscriber
    mid = len(reg.recent_evaluations())
    assert mid - before == 1
    reg.evaluate_all()                      # the full sweep evaluates all 9
    assert len(reg.recent_evaluations()) - mid == 9


def test_unknown_event_dispatches_nothing():
    assert build_default_registry().dispatch_event('archon.nonexistent') == []
