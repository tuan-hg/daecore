"""Reachability contract for managed-model repair recipes."""
from __future__ import annotations

from daecore.assurance.repair.builtin import build_builtin_repair_registry


def test_accelerator_repair_matches_the_provider_findings_it_can_repair() -> None:
    registry = build_builtin_repair_registry()
    expected = {
        'runtime_provider_unavailable',
        'runtime_provider_shadowed',
        'runtime_provider_execution_failed',
        'acceleration_not_active',
        'profile_activation_unfinished', 'profile_state_invalid',
        'profile_suspect_degraded',
    }
    binding = registry.require('models.accelerator.promote')
    assert binding.recipe.predicate.reason_codes == expected
    for reason in expected:
        matches = registry.matching(
            issue_key='models.acceleration:installation',
            health_id='models.acceleration.health',
            reason_code=reason,
            scope_ref='installation',
        )
        assert [item.recipe.recipe_id for item in matches] == ['models.accelerator.promote']
