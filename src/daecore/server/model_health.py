"""Each model's live state, from one producer for every health and status reader.

Configured placement says where a model should run; this process's evidence
says what ran. A model is degraded while it fails on a configured route, its
reranker is suspended, it is latched suspect, or a worker serving one of its
routes, or the model itself there, holds a fault a fresh session or worker has
not cleared; that recovery appears with it. A model whose recall route has not
served its first inference yet is warming. Reading this runs no model, builds
nothing and starts no recovery.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

_GROUPS = {'embedder': ('corpus_embedding', 'query_embedding'),
           'reranker': ('reranking',),
           'classifier': ('bulk_classification',)}


@dataclass(frozen=True, slots=True)
class ModelServing:
    """What serves recall now, as the serving context observes it without building or waiting.

    ``query_primed`` is whether the configured query view has served;
    ``query_fallback`` is the (realization, provider) of an approved fallback
    serving in its place, or None; ``reranker_cold`` is whether the reranker
    has yet to serve, None with no index open; ``rerank_fallback`` is the
    (realization, provider) of an approved fallback ranking in the configured
    reranker's place, or None; ``rerank_pace`` is the serving reranker's
    recent pace against its reference time, or None before it has one.
    """

    query_primed: bool
    query_fallback: tuple[str, str] | None
    reranker_cold: bool | None
    rerank_degradation: Any
    rerank_fallback: tuple[str, str] | None
    rerank_pace: float | None = None
    rerank_scorer: str | None = None


def _recovery(state: dict[str, Any], scope: str, provider: str) -> dict[str, Any]:
    from daecore.inference.hardware import CPU_PROVIDER

    wait = state['retry_after_seconds']
    return {'worker': 'cpu' if provider == CPU_PROVIDER else 'gpu',
            'scope': scope,
            'phase': 'recovering' if state['owner_active'] else 'waiting' if wait > 0 else 'next_use',
            'failure_code': state['failure']['code'],
            'failed_recoveries': state['failed_recoveries'],
            'retry_after_ms': round(wait * 1000)}


def _session(identity) -> dict[str, Any] | None:
    return None if identity is None else {'id': identity[0], 'worker_generation': identity[1]}


def _outcomes(evidence, calendar) -> dict[str, Any]:
    """A role's latest success and its latest standing failure on any provider, as people read them."""
    from daecore.time_utils import shown_epoch

    success = evidence.success
    failure = max(evidence.failures, key=lambda item: item.at, default=None)
    return {
        'success': None if success is None else {
            'provider': success.provider, 'realization': success.realization,
            'at': shown_epoch(success.wall, calendar), 'session': _session(success.session)},
        'failure': None if failure is None else {
            'provider': failure.provider, 'code': failure.code,
            'at': shown_epoch(failure.wall, calendar), 'session': _session(failure.session)},
    }


def model_states(serving: ModelServing) -> tuple[dict[str, dict], list[dict]]:
    """Every model's health entry, and the notices naming why any is not ready."""
    from daecore.classifier.installation import visible
    from daecore.inference.failures import accelerator_message
    from daecore.inference.profile import ModelRole, active_profile, effective_suspect
    from daecore.inference.role_health import ROLE_HEALTH
    from daecore.inference.sessions.model_worker import recovery_snapshot
    from daecore.model_ids import CLASSIFIER_MODEL_ID
    from daecore.time_utils import calendar as process_calendar

    active = active_profile()
    suspect = effective_suspect(active) or {}
    calendar = process_calendar()
    workers = {}
    models, notices, named = {}, [], set()

    def worker_recovery(provider):
        """The open fault of the worker serving ``provider``, read once per reply."""
        if provider not in workers:
            state = recovery_snapshot(provider)
            workers[provider] = None if state['failure'] is None else _recovery(state, 'worker', provider)
        return workers[provider]

    def name(code, message):
        if (code, message) not in named:
            named.add((code, message))
            notices.append({'code': str(code), 'message': str(message)})

    if active.provenance == 'corrupt' or suspect:
        notices.append({'code': 'execution_profile_degraded',
                        'message': active.detail or 'A model provider is marked degraded.',
                        'action': 'Run daecore doctor for the affected provider and repair.'})
    # The optional classifier is reported only once installed, so nothing reveals it otherwise.
    classifier_shown = visible()
    for group, roles in _GROUPS.items():
        if group == 'classifier' and not classifier_shown:
            continue
        placements = [active.profile.placement(ModelRole(role)) for role in roles]
        evidence = {placement.role.value: ROLE_HEALTH.evidence(placement.role) for placement in placements}
        failures = [(placement.role.value, failure) for placement in placements
                    if (failure := evidence[placement.role.value].failure_on(placement.provider)) is not None]
        serving_by = {role: evidence[role].success.provider if evidence[role].success else None for role in roles}
        entry = {
            # Named as status names it; the profile keys the classifier by its bundle.
            'model': CLASSIFIER_MODEL_ID if group == 'classifier' else placements[0].model_id,
            'configured_routes': {placement.role.value: placement.provider for placement in placements},
            'serving_routes': serving_by,
            'configured_realizations': {placement.role.value: placement.realization for placement in placements},
            'serving_realizations': {role: evidence[role].success.realization if evidence[role].success else None
                                     for role in roles},
            'outcomes': {role: _outcomes(evidence[role], calendar) for role in roles},
        }
        # Each route reads the worker that runs it: its configured provider's,
        # and a fallback tier's when one served instead.
        routes = dict.fromkeys((evidence[placement.role.value].model_on(provider), provider)
                               for placement in placements
                               for provider in (placement.provider, serving_by[placement.role.value])
                               if provider is not None)
        # A route whose worker, or whose model on it, holds an open fault cannot serve now.
        held = {provider for model, provider in routes
                if worker_recovery(provider) is not None
                or (model is not None and recovery_snapshot(provider, model)['model'] is not None)}
        # A worker-wide fault holds every model that worker serves.
        recovery, recovery_provider = next(((fault, provider) for provider in dict.fromkeys(p for _m, p in routes)
                                            if (fault := worker_recovery(provider)) is not None), (None, None))
        if recovery is None:
            # A model's own fault, which its next fresh session retries.
            for model, provider in routes:
                if model is not None and (own := recovery_snapshot(provider, model)['model']) is not None:
                    recovery, recovery_provider = _recovery(own, 'model', provider), provider
                    break
        live_rerank = serving.rerank_degradation if group == 'reranker' else None
        if recovery is not None and recovery['phase'] == 'recovering':
            state = 'recovering'
        elif (any(role in suspect for role in roles) or failures or recovery is not None
              or live_rerank is not None):
            state = 'degraded'
        elif ((group == 'embedder' and not serving.query_primed and serving.query_fallback is None)
              or (group == 'reranker' and serving.reranker_cold)):
            state = 'warming'
        else:
            state = 'ready'
        entry['state'] = state
        if group == 'embedder':
            entry['semantic_retrieval'] = _semantic_retrieval(serving, evidence['query_embedding'],
                                                              placements[1].provider, held)
        elif group == 'reranker':
            entry['calibrated_reranking'] = _calibrated_reranking(serving, evidence['reranking'],
                                                                  placements[0].provider, state, held)
            if serving.rerank_pace is not None:
                entry['pace'] = round(serving.rerank_pace, 3)
            if (state == 'ready' and entry['calibrated_reranking'] is True and serving.rerank_fallback is None
                    and serving.rerank_scorer is not None):
                entry['scorer'] = serving.rerank_scorer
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


def _calibrated_reranking(serving: ModelServing, evidence, configured: str, state: str,
                          held: set[str]) -> bool | None:
    """Whether a recall now ranks completely on a realization read by its own relevance mapping.

    True while an approved fallback that has served ranks in the configured
    route's place with no failure of its own since and no open fault on its
    worker (``held`` names the providers with one). Otherwise false while the
    reranker is recovering or degraded, true once the configured route has
    served, and None before it has.
    """
    fallback = serving.rerank_fallback
    if fallback is not None and evidence.failure_on(fallback[1]) is None and fallback[1] not in held:
        return True
    if state in {'recovering', 'degraded'}:
        return False
    return True if evidence.success is not None and evidence.success.provider == configured else None


def _semantic_retrieval(serving: ModelServing, evidence, configured: str, held: set[str]) -> bool | None:
    """Whether a recall now embeds its query on an approved view that is serving.

    False while the configured query route holds a failure or an open fault
    on its worker (``held`` names the providers with one) and no approved
    fallback serves in its place: approved by the served index, primed, with
    no failure of its own since and its own worker free of an open fault.
    None before any query view has served.
    """
    fallback = serving.query_fallback
    if fallback is not None and evidence.failure_on(fallback[1]) is None and fallback[1] not in held:
        return True
    if evidence.failure_on(configured) is not None or configured in held:
        return False
    return True if serving.query_primed else None


__all__ = ['ModelServing', 'model_states']
