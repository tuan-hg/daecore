"""`reconcile-drift` doctor check — severity ladder (S4c).

OK / SKIP / WARN (drift present) / FAIL (auto-reconcile hit the retry cap).
The readers are mocked at their source modules so the severity logic is
exercised without a real index or store.
"""
from __future__ import annotations

from unittest import mock

from daecore.cli import reconcile_commands as rc
from daecore.cli import update_reconcile as ur
from daecore.daemon import drift_state as ds
from daecore.doctor.checks import _check_reconcile_drift

_ELIGIBLE = tuple(
    ur.ReconcileRule(
        name=n, meta_key=f'{n}_key', package_fp=lambda config=None: 'pkg',
        command=['x'], cost='cheap', order=0,
    )
    for n in ('schema', 'embedder', 'classifier')
)


def _run(*, eligible=_ELIGIBLE, drifted=(), failures=None):
    drifted_rules = [r for r in _ELIGIBLE if r.name in drifted]
    with mock.patch.object(rc, '_eligible_rules', return_value=eligible), \
         mock.patch.object(
             rc, '_index_fingerprints',
             return_value=({'schema_version': None, 'embedder_model': None}, None, True),
         ), \
         mock.patch.object(rc, '_store_classifier_version', return_value=None), \
         mock.patch.object(ur, 'plan_reconciliations', return_value=drifted_rules), \
         mock.patch.object(ds, 'read_rule_failures', return_value=failures or {}):
        return _check_reconcile_drift(object())


def test_skip_when_nothing_installed():
    assert _run(eligible=()).status == 'SKIP'


def test_ok_when_no_drift():
    assert _run(drifted=()).status == 'OK'


def test_warn_on_unconverged_drift():
    finding = _run(drifted=('schema',), failures={})
    assert finding.status == 'WARN'
    assert 'schema' in finding.message


def test_warn_while_below_retry_cap():
    # Failing but not yet capped: still WARN — auto-reconcile is still trying.
    finding = _run(drifted=('schema',), failures={'schema': {'attempts': 2}})
    assert finding.status == 'WARN'


def test_fail_when_auto_reconcile_hit_the_cap():
    finding = _run(
        drifted=('schema',),
        failures={'schema': {'attempts': ds.RULE_FAILURE_ATTEMPTS_CAP}},
    )
    assert finding.status == 'FAIL'
    assert 'gave up' in finding.message
    assert 'schema' in finding.message
