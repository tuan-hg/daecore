"""Pure planner tests for the reconcile registry.

Verification hooks for the diff→rules mapping: ordering, dedup, the
missing-anchor fail-safe, and purity."""
from __future__ import annotations

from daecore.reconcile import RECONCILE_RULES, plan_reconciliations
from daecore.storage.index.schema import SCHEMA_VERSION

CURRENT_SCHEMA = str(SCHEMA_VERSION)
NON_CURRENT_SCHEMA = str(SCHEMA_VERSION - 1)


def test_no_diff_plans_nothing():
    stored = {'schema_version': CURRENT_SCHEMA, 'embedder_fingerprint': 'gte', 'classifier_version': 'v1'}
    package = dict(stored)
    assert plan_reconciliations(stored, package) == []


def test_two_diffs_yield_exactly_the_mapped_rules():
    stored = {'schema_version': CURRENT_SCHEMA, 'embedder_fingerprint': 'gte', 'classifier_version': 'v1'}
    package = {'schema_version': CURRENT_SCHEMA, 'embedder_fingerprint': 'gte', 'classifier_version': 'v2'}
    plan = plan_reconciliations(stored, package)
    assert [r.name for r in plan] == ['classifier']
    assert plan[0].command == ['memory', 'reclassify']


def test_schema_and_classifier_diff_orders_refresh_before_reclassify():
    stored = {'schema_version': NON_CURRENT_SCHEMA, 'embedder_fingerprint': 'gte', 'classifier_version': 'v1'}
    package = {'schema_version': CURRENT_SCHEMA, 'embedder_fingerprint': 'gte', 'classifier_version': 'v2'}
    plan = plan_reconciliations(stored, package)
    assert [r.name for r in plan] == ['schema', 'classifier']
    assert [r.order for r in plan] == sorted(r.order for r in plan)  # refresh (0) before reclassify (1)


def test_schema_and_embedder_diff_dedupes_to_one_refresh():
    stored = {'schema_version': NON_CURRENT_SCHEMA, 'embedder_fingerprint': 'old-model', 'classifier_version': 'v1'}
    package = {'schema_version': CURRENT_SCHEMA, 'embedder_fingerprint': 'new-model', 'classifier_version': 'v1'}
    plan = plan_reconciliations(stored, package)
    assert len(plan) == 1
    assert plan[0].command == ['refresh', '--all']
    assert plan[0].name == 'schema'  # first-declared survivor of the command-tuple dedup


def test_missing_stored_fingerprint_counts_as_mismatch():
    # A fresh/never-anchored store (empty stored dict) plans every rule it's
    # eligible for -- a missing anchor must never read as "current".
    plan = plan_reconciliations({}, {'schema_version': CURRENT_SCHEMA, 'embedder_fingerprint': 'gte', 'classifier_version': 'v1'})
    # schema+embedder both mismatch and dedup to one ['refresh', '--all']
    # rule (schema, first-declared); classifier survives separately.
    assert {r.name for r in plan} == {'schema', 'classifier'}
    assert len(plan) == 2


def test_plan_reconciliations_has_no_side_effects_and_uses_default_registry():
    # Calling twice with the same inputs is stable (pure function).
    stored = {'schema_version': '1', 'embedder_fingerprint': 'a', 'classifier_version': 'x'}
    package = {'schema_version': '2', 'embedder_fingerprint': 'b', 'classifier_version': 'y'}
    first = plan_reconciliations(stored, package)
    second = plan_reconciliations(stored, package)
    assert [r.name for r in first] == [r.name for r in second]
    assert first[0].name in {r.name for r in RECONCILE_RULES}


def test_unknown_rule_subject_is_refused_at_construction():
    # An unknown subject would slip past the absence-is-not-drift filter and
    # plan against a home with nothing to converge; construction fails first.
    import pytest

    from daecore.reconcile import ReconcileRule

    with pytest.raises(ValueError, match="unknown subject 'stores'"):
        ReconcileRule(
            name='future', meta_key='future_key', package_fp=lambda: 'pkg',
            command=['refresh', '--all'], order=0, subject='stores',
        )


def test_every_registered_rule_declares_a_known_subject():
    from daecore.reconcile import RECONCILE_RULES

    assert all(rule.subject in ('index', 'store', 'facets') for rule in RECONCILE_RULES)
