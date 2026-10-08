"""What classifier transition installed state owes, read without locks or models.

The plan, its machine payload, the reconcile obligation and the memory reads it
needs; ``daecore.daemon.classifier_transition`` previews, executes and recovers it.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass


@dataclass(frozen=True)
class ClassifierTransitionPlan:
    """One classifier transition already owed by installed state."""

    current_version: str | None
    target_version: str
    journal_id: str
    reason: str = 'version_transition'
    memory_stamp_debt: int = 0


def classifier_transition_payload(
    plan: ClassifierTransitionPlan,
    *,
    disposition: str,
    transition_state: str,
    dry_run: bool,
    resumable: bool,
    **details,
) -> dict:
    """One discriminated machine result shared by preview and execution."""
    return {
        'disposition': disposition,
        'transition_state': transition_state,
        'journal_id': plan.journal_id,
        'current_version': plan.current_version,
        'target_version': plan.target_version,
        'reason': plan.reason,
        'memory_stamp_debt': plan.memory_stamp_debt,
        'dry_run': dry_run,
        'resumable': resumable,
        **details,
    }


def owed_classifier_transition(config) -> ClassifierTransitionPlan | None:
    """Return the classifier obligation detected by the reconcile authority."""
    from daecore.reconcile import (
        RECONCILE_RULES,
        eligible_rules,
        package_fingerprints,
        plan_reconciliations,
        stored_fingerprints_for,
    )

    classifier_rule = next(rule for rule in RECONCILE_RULES if rule.name == 'classifier')
    rules = eligible_rules(config, (classifier_rule,))
    stored = stored_fingerprints_for(config)
    packaged = package_fingerprints(rules, config)
    version_owed = classifier_rule in plan_reconciliations(
        stored, packaged, rules=rules,
    )
    memory_stamp_debt = 0 if version_owed else _memory_stamp_debt(config)
    if not version_owed and not memory_stamp_debt:
        return None
    current = stored.get(classifier_rule.meta_key)
    target = packaged[classifier_rule.meta_key]
    if target is None:
        raise ValueError('the packaged classifier has no durable version')
    reason = 'version_transition' if version_owed else 'memory_stamp_debt'
    # Anchors can be split by interruption after either commit. They are
    # observations, not the identity of the obligation recovery must finish.
    journal_material = f'{target}:{reason}'
    journal_id = 'classifier-' + hashlib.sha256(
        journal_material.encode('utf-8')
    ).hexdigest()[:16]
    return ClassifierTransitionPlan(
        current,
        target,
        journal_id,
        reason=reason,
        memory_stamp_debt=memory_stamp_debt,
    )


def _memory_stamp_debt(config) -> int:
    """Count readable records that lack a complete classifier stamp.

    This is a read-only recovery gate for stores written while the classifier
    was unavailable before incomplete writes began invalidating the global
    anchor atomically. Malformed unheld payloads count as debt because the
    apply path must isolate them before it can publish convergence.
    """
    from daecore.memory.facet_restamp import needs_facet_restamp
    from daecore.memory.store import MemoryStore, StoreNotProvisionedError

    try:
        store = MemoryStore(config, create=False, recovery_ro=True)
    except StoreNotProvisionedError:
        return 0
    try:
        preview = store.backend.preview_record_population()
        return preview.records_requiring_hold + sum(
            1 for record in preview.records if needs_facet_restamp(record)
        )
    finally:
        store.close()


def existing_transition_store(config, *, recovery_ro: bool = False):
    """A corpus-only transition never creates a phantom memory authority."""
    from daecore.memory.store import MemoryStore, StoreNotProvisionedError

    try:
        return MemoryStore(config, create=False, recovery_ro=recovery_ro)
    except StoreNotProvisionedError:
        return None


__all__ = [
    'ClassifierTransitionPlan',
    'classifier_transition_payload',
    'existing_transition_store',
    'owed_classifier_transition',
]
