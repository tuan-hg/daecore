"""`pending-migrations` doctor check — severity ladder.

OK / SKIP / WARN (drift present) / FAIL (auto-reconcile hit the retry cap).
The readers are mocked at their source modules so the severity logic is
exercised without a real index or store.
"""
from __future__ import annotations

from unittest import mock

from daecore.cli import drift_commands as rc
from daecore.cli import drift_planner as ur
from daecore.daemon import drift_state as ds
from daecore.doctor.checks import _check_pending_migrations

_ELIGIBLE = tuple(
    ur.ReconcileRule(
        name=n, meta_key=f'{n}_key', package_fp=lambda config=None: 'pkg',
        command=['x'], cost='cheap', order=0,
    )
    for n in ('schema', 'embedder', 'classifier')
)


def _run(*, eligible=_ELIGIBLE, drifted=(), failures=None):
    drifted_rules = [r for r in eligible if r.name in drifted]
    with mock.patch.object(rc, '_eligible_rules', return_value=eligible), \
         mock.patch.object(
             rc, '_index_fingerprints',
             return_value=({'schema_version': None, 'embedder_model': None}, None, True),
         ), \
         mock.patch.object(rc, '_store_classifier_version', return_value=None), \
         mock.patch.object(ur, 'plan_reconciliations', return_value=drifted_rules), \
         mock.patch.object(ds, 'read_rule_failures', return_value=failures or {}):
        return _check_pending_migrations(object())


def test_skip_when_nothing_installed():
    finding = _run(eligible=())
    assert finding.name == 'pending-migrations'
    assert finding.status == 'SKIP'


def test_ok_when_no_drift():
    assert _run(drifted=()).status == 'OK'


def test_warn_on_unconverged_drift():
    finding = _run(drifted=('schema',), failures={})
    assert finding.status == 'WARN'
    assert 'schema' in finding.message
    assert finding.payload['rules'] == ['schema']
    assert finding.payload['commands'] == ['daecore x']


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
    assert 'earlier background attempts failed' in finding.message
    assert 'schema' in finding.message


def test_operator_only_migration_never_claims_background_retry_failure():
    expensive_schema = ur.ReconcileRule(
        name='schema', meta_key='schema_key',
        package_fp=lambda config=None: 'pkg',
        command=['refresh', '--all'], cost='expensive', order=0,
    )
    finding = _run(
        eligible=(expensive_schema,),
        drifted=('schema',),
        failures={'schema': {'attempts': ds.RULE_FAILURE_ATTEMPTS_CAP}},
    )

    assert finding.status == 'WARN'
    assert 'background attempts failed' not in finding.message
    assert finding.payload['retry_capped'] == []
