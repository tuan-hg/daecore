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

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from itertools import chain
from typing import Any

from daecore.server.health_report.problems import problem_notice

_GROUPS = {'embedder': ('corpus_embedding', 'query_embedding'),
           'reranker': ('reranking',)}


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


class _Faults:
    """The open faults of the workers and models recall routes use, each worker read once per reply."""

    def __init__(self) -> None:
        self._workers: dict[str, dict[str, Any] | None] = {}

    def worker(self, provider: str) -> dict[str, Any] | None:
        """The fault holding every model the worker serving ``provider`` runs."""
        from daecore.inference.sessions.model_worker import recovery_snapshot

        if provider not in self._workers:
            state = recovery_snapshot(provider)
            self._workers[provider] = None if state['failure'] is None else _recovery(state, 'worker', provider)
        return self._workers[provider]

    def model(self, model: str | None, provider: str) -> dict[str, Any] | None:
        """A model's own fault, which its next fresh session retries."""
        from daecore.inference.sessions.model_worker import recovery_snapshot

        own = None if model is None else recovery_snapshot(provider, model)['model']
        return None if own is None else _recovery(own, 'model', provider)

    def first(self, routes) -> tuple[dict[str, Any], str] | tuple[None, None]:
        """The recovery a model waits on, with its provider: a worker's fault comes before the model's own."""
        waiting = chain(((self.worker(provider), provider) for _model, provider in routes),
                        ((self.model(model, provider), provider) for model, provider in routes))
        return next(((fault, provider) for fault, provider in waiting if fault is not None), (None, None))


@dataclass(frozen=True, slots=True)
class _Model:
    """One model: where its roles are configured to run and what this process saw run there."""

    placements: tuple[Any, ...]
    evidence: Mapping[str, Any]

    @property
    def served(self) -> dict[str, Any]:
        """Each role's latest success, or None."""
        return {role: seen.success for role, seen in self.evidence.items()}

    @property
    def failures(self) -> list[tuple[str, Any]]:
        """Each role with a standing failure on its configured provider."""
        return [(placement.role.value, failure) for placement in self.placements
                if (failure := self.evidence[placement.role.value].failure_on(placement.provider)) is not None]

    @property
    def routes(self) -> dict[tuple[str | None, str], None]:
        """Every (model, provider) that runs a role: its configured one, and a fallback's when one served instead."""
        return dict.fromkeys(self._running())

    def _running(self) -> Iterator[tuple[str | None, str]]:
        for placement in self.placements:
            seen = self.evidence[placement.role.value]
            for provider in (placement.provider, seen.success.provider if seen.success else None):
                if provider is not None:
                    yield seen.model_on(provider), provider

    def described(self, calendar) -> dict[str, Any]:
        return {
            'model': self.placements[0].model_id,
            'configured_routes': {placement.role.value: placement.provider for placement in self.placements},
            'serving_routes': {role: success.provider if success else None for role, success in self.served.items()},
            'configured_realizations': {placement.role.value: placement.realization for placement in self.placements},
            'serving_realizations': {role: success.realization if success else None
                                     for role, success in self.served.items()},
            'outcomes': {role: _outcomes(seen, calendar) for role, seen in self.evidence.items()},
        }


def model_states(serving: ModelServing) -> tuple[dict[str, dict], list[dict]]:
    """Every model's health entry, and the notices naming why any is not ready."""
    from daecore.inference.profile import ModelRole, active_profile
    from daecore.inference.role_health import ROLE_HEALTH

    active, faults = active_profile(), _Faults()
    models, notices = {}, []
    if active.provenance == 'corrupt' or active.suspect:
        notices.append(problem_notice('execution_profile_degraded', message=active.detail))
    for group, roles in _GROUPS.items():
        placements = tuple(active.profile.placement(ModelRole(role)) for role in roles)
        model = _Model(placements, {placement.role.value: ROLE_HEALTH.evidence(placement.role) for placement in placements})
        suspect = any(role in (active.suspect or {}) for role in roles)
        models[group], named = _entry(group, model, serving, faults, suspect=suspect)
        notices.extend(notice for notice in named if notice not in notices)
    return models, notices


def _entry(group: str, model: _Model, serving: ModelServing, faults: _Faults, *, suspect: bool) -> tuple[dict, list[dict]]:
    """One model's health entry and the notices for what it fails on, waits on or lost."""
    from daecore.time_utils import calendar

    entry, routes, failures = model.described(calendar()), model.routes, model.failures
    recovery, recovering_on = faults.first(routes)
    lost = serving.rerank_degradation if group == 'reranker' else None
    entry['state'] = state = _state(group, serving, recovery, degraded=suspect or bool(failures) or lost is not None)
    # A route whose worker, or whose model on it, holds an open fault cannot serve now.
    held = {provider for name, provider in routes
            if faults.worker(provider) is not None or faults.model(name, provider) is not None}
    if group == 'embedder':
        entry['semantic_retrieval'] = _semantic_retrieval(serving, model.evidence['query_embedding'],
                                                          model.placements[1].provider, held)
    else:
        entry |= _reranking(serving, model, state, held)
    if failures:
        route, failure = max(failures, key=lambda pair: pair[1].at)
        entry['failure'] = {'route': route, 'code': failure.code, 'provider': failure.provider}
    if recovery is not None:
        entry['recovery'] = dict(recovery)
    return entry, _named(failures, recovery, recovering_on, lost)


def _state(group: str, serving: ModelServing, recovery: dict | None, *, degraded: bool) -> str:
    if recovery is not None and recovery['phase'] == 'recovering':
        return 'recovering'
    if degraded or recovery is not None:
        return 'degraded'
    unserved = (serving.reranker_cold if group == 'reranker'
                else not serving.query_primed and serving.query_fallback is None)
    return 'warming' if unserved else 'ready'


def _named(failures, recovery: dict | None, provider: str | None, lost) -> list[dict]:
    """A notice for the latest standing failure, the open recovery and a reranker serving nothing now."""
    from daecore.inference.failures import accelerator_message

    causes = []
    if failures:
        latest = max(failures, key=lambda pair: pair[1].at)[1]
        causes.append((latest.code, latest.message))
    if recovery is not None:
        causes.append((recovery['failure_code'], accelerator_message(recovery['failure_code'], provider)))
    if lost is not None:
        causes.append((lost.code, lost.message))
    return [{'code': str(code), 'message': str(message)} for code, message in dict.fromkeys(causes)]


def _reranking(serving: ModelServing, model: _Model, state: str, held: set[str]) -> dict[str, Any]:
    """The reranker's own fields: whether it ranks as calibrated, its pace and the graph a CUDA worker uses."""
    fields: dict[str, Any] = {'calibrated_reranking': _calibrated_reranking(serving, model, state, held)}
    if serving.rerank_pace is not None:
        fields['pace'] = round(serving.rerank_pace, 3)
    settled = state == 'ready' and fields['calibrated_reranking'] is True and serving.rerank_fallback is None
    if settled and serving.rerank_scorer is not None:
        fields['scorer'] = serving.rerank_scorer
    return fields


def _serves(fallback: tuple[str, str] | None, evidence, held: set[str]) -> bool:
    """Whether an approved fallback runs in the configured route's place: no failure of its own since it last
    served, and no open fault on its worker (``held`` names the providers with one)."""
    return fallback is not None and evidence.failure_on(fallback[1]) is None and fallback[1] not in held


def _calibrated_reranking(serving: ModelServing, model: _Model, state: str, held: set[str]) -> bool | None:
    """Whether a recall now ranks completely on a realization read by its own relevance mapping.

    True while an approved fallback serves. Otherwise false while the reranker is recovering or degraded,
    true once the configured route has served, and None before it has.
    """
    evidence = model.evidence['reranking']
    if _serves(serving.rerank_fallback, evidence, held):
        return True
    if state in {'recovering', 'degraded'}:
        return False
    served = evidence.success is not None and evidence.success.provider == model.placements[0].provider
    return True if served else None


def _semantic_retrieval(serving: ModelServing, evidence, configured: str, held: set[str]) -> bool | None:
    """Whether a recall now embeds its query on an approved view that is serving.

    False while the configured query route holds a failure or an open fault on its worker and no approved
    fallback serves. None before any query view has served.
    """
    if _serves(serving.query_fallback, evidence, held):
        return True
    if evidence.failure_on(configured) is not None or configured in held:
        return False
    return True if serving.query_primed else None


__all__ = ['ModelServing', 'model_states']
