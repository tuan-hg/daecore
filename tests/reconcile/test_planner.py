"""Pure planner tests for the reconcile registry.

Verification hooks for the diff→rules mapping: ordering, dedup, the
missing-anchor fail-safe, and purity."""
from __future__ import annotations

from daecore.reconcile import RECONCILE_RULES, plan_reconciliations
from daecore.storage.index.schema import SCHEMA_VERSION

CURRENT_SCHEMA = str(SCHEMA_VERSION)
NON_CURRENT_SCHEMA = str(SCHEMA_VERSION - 1)


def test_no_diff_plans_nothing():
    stored = {rule.meta_key: f'{rule.name}-v1' for rule in RECONCILE_RULES}
    package = dict(stored)
    assert plan_reconciliations(stored, package) == []


def test_one_diff_yields_exactly_its_mapped_rule():
    stored = {rule.meta_key: f'{rule.name}-v1' for rule in RECONCILE_RULES}
    package = {**stored, 'embedder_fingerprint': 'embedder-v2'}
    plan = plan_reconciliations(stored, package)
    assert [r.name for r in plan] == ['embedder']
    assert plan[0].command == ['refresh', '--all']


def test_schema_and_embedder_diff_dedupes_to_one_refresh():
    stored = {'schema_version': NON_CURRENT_SCHEMA, 'embedder_fingerprint': 'old-model'}
    package = {'schema_version': CURRENT_SCHEMA, 'embedder_fingerprint': 'new-model'}
    plan = plan_reconciliations(stored, package)
    assert len(plan) == 1
    assert plan[0].command == ['refresh', '--all']
    assert plan[0].name == 'schema'  # first-declared survivor of the command-tuple dedup


def test_missing_stored_fingerprint_counts_as_mismatch():
    # A fresh/never-anchored index (empty stored dict) plans every rule it's
    # eligible for -- a missing anchor must never read as "current". Every
    # rule maps to ['refresh', '--all'], so they dedup to the first-declared.
    plan = plan_reconciliations({}, {'schema_version': CURRENT_SCHEMA, 'embedder_fingerprint': 'gte'})
    assert [r.name for r in plan] == ['schema']


def test_distinct_commands_keep_registry_order():
    from daecore.reconcile import ReconcileRule

    later = ReconcileRule(name='a-later', meta_key='later', package_fp=lambda: 'new', command=['later'])
    earlier = ReconcileRule(name='z-earlier', meta_key='earlier', package_fp=lambda: 'new', command=['earlier'])
    plan = plan_reconciliations({}, {'later': 'new', 'earlier': 'new'}, rules=(earlier, later))
    assert [r.name for r in plan] == ['z-earlier', 'a-later']


def test_plan_reconciliations_has_no_side_effects_and_uses_default_registry():
    # Calling twice with the same inputs is stable (pure function).
    stored = {'schema_version': '1', 'embedder_fingerprint': 'a'}
    package = {'schema_version': '2', 'embedder_fingerprint': 'b'}
    first = plan_reconciliations(stored, package)
    second = plan_reconciliations(stored, package)
    assert [r.name for r in first] == [r.name for r in second]
    assert first[0].name in {r.name for r in RECONCILE_RULES}
