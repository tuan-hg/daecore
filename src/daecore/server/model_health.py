"""Each model's live state, from one producer for every health and status reader.

Configured placement says where a model should run; this process's evidence
says what ran. A model is degraded while it fails on a configured route, its
reranker is suspended, it is latched suspect, or a worker serving one of its
routes, or the model itself there, holds a fault a fresh session or worker has
not cleared; that recovery appears with it. Reading this runs no model, builds nothing and
starts no recovery.
"""
from __future__ import annotations

from typing import Any

_GROUPS = {'embedder': ('corpus_embedding', 'query_embedding'),
           'reranker': ('reranking',),
           'classifier': ('bulk_classification',)}


def _recovery(state: dict[str, Any], scope: str) -> dict[str, Any]:
    wait = state['retry_after_seconds']
    return {'scope': scope,
            'phase': 'recovering' if state['owner_active'] else 'waiting' if wait > 0 else 'next_use',
            'failure_code': state['failure']['code'],
            'failed_recoveries': state['failed_recoveries'],
            'retry_after_seconds': round(wait, 3)}


def model_states(*, rerank_degradation=None) -> tuple[dict[str, dict], list[dict]]:
    """Every model's health entry, and the notices naming why any is not ready."""
    from daecore.inference.failures import accelerator_message
    from daecore.inference.profile import ModelRole, active_profile, effective_suspect
    from daecore.inference.role_health import ROLE_HEALTH
    from daecore.inference.sessions.accelerator_worker import recovery_snapshot
    from daecore.model_ids import CLASSIFIER_MODEL_ID

    active = active_profile()
    suspect = effective_suspect(active) or {}
    workers = {}
    models, notices, named = {}, [], set()

    def worker_recovery(provider):
        """The open fault of the worker serving ``provider``, read once per reply."""
        if provider not in workers:
            state = recovery_snapshot(provider)
            workers[provider] = None if state['failure'] is None else _recovery(state, 'worker')
        return workers[provider]

    def name(code, message):
        if (code, message) not in named:
            named.add((code, message))
            notices.append({'code': str(code), 'message': str(message)})

    if active.provenance == 'corrupt' or suspect:
        notices.append({'code': 'execution_profile_degraded',
                        'message': active.detail or 'A model provider is marked degraded.',
                        'action': 'Run daecore doctor for the affected provider and repair.'})
    for group, roles in _GROUPS.items():
        placements = [active.profile.placement(ModelRole(role)) for role in roles]
        served = [placement for placement in placements if placement.served]
        evidence = {placement.role.value: ROLE_HEALTH.evidence(placement.role) for placement in placements}
        failures = [(placement.role.value, failure) for placement in served
                    if (failure := evidence[placement.role.value].failure_on(placement.provider)) is not None]
        entry = {
            # Named as status names it; the profile keys the classifier by its bundle.
            'model': CLASSIFIER_MODEL_ID if group == 'classifier' else placements[0].model_id,
            'configured_routes': {placement.role.value: placement.provider for placement in placements},
            'serving_routes': {role: evidence[role].served_by for role in roles},
        }
        # Each route reads the worker that runs it: its configured provider's,
        # and a fallback tier's when one served instead.
        routes = dict.fromkeys((evidence[placement.role.value].model, provider) for placement in served
                               for provider in (placement.provider, evidence[placement.role.value].served_by)
                               if provider is not None)
        # A worker-wide fault holds every model that worker serves.
        recovery, recovery_provider = next(((fault, provider) for provider in dict.fromkeys(p for _m, p in routes)
                                            if (fault := worker_recovery(provider)) is not None), (None, None))
        if recovery is None:
            # A model's own fault, which its next fresh session retries.
            for model, provider in routes:
                if model is not None and (own := recovery_snapshot(provider, model)['model']) is not None:
                    recovery, recovery_provider = _recovery(own, 'model'), provider
                    break
        live_rerank = rerank_degradation if group == 'reranker' else None
        if not served:
            state = 'disabled'
        elif recovery is not None and recovery['phase'] == 'recovering':
            state = 'recovering'
        elif (any(role in suspect for role in roles) or failures or recovery is not None
              or live_rerank is not None):
            state = 'degraded'
        else:
            state = 'ready'
        entry['state'] = state
        if failures:
            route, failure = max(failures, key=lambda pair: pair[1].at)
            entry['failure'] = {'route': route, 'code': failure.code, 'provider': failure.provider}
            name(failure.code, failure.message)
        if recovery is not None:
            entry['recovery'] = dict(recovery)
            name(recovery['failure_code'], accelerator_message(recovery['failure_code'], recovery_provider))
        if live_rerank is not None:
            name(live_rerank.code, live_rerank.message)
        models[group] = entry
    return models, notices


__all__ = ['model_states']
