"""Which device the models run on and how each one is doing."""
from __future__ import annotations

import re

from daecore import term
from daecore.runtime_contracts import (
    CPU_PROVIDER,
    provider_label,
    runtime_install_plan,
    runtime_modes,
)

# Each model's jobs in the execution profile, and their short names on screen.
_MODEL_JOBS = {'embedder': ('corpus_embedding', 'query_embedding'), 'reranker': ('reranking',)}
_JOBS = {'corpus_embedding': 'corpus', 'query_embedding': 'queries', 'reranking': 'reranking'}
# Execution profiles that place models on a GPU, and where each runtime provider runs.
GPU_MODES = {mode for mode in runtime_modes() if runtime_install_plan(mode).provider != CPU_PROVIDER}


def _placement(jobs, mode=None) -> str:
    """Where a model runs: one place when all its jobs agree, otherwise each job's."""
    def place(provider):
        if not provider or provider == CPU_PROVIDER:
            return 'CPU' if provider else None
        return f'GPU ({provider_label(provider, mode=mode)})'

    places = {place(provider) for _job, provider in jobs}
    if len(places) == 1:
        place = places.pop()
        return f'on {place}' if place else 'placement unavailable'
    return '; '.join(f'{_JOBS[job]} on {place(provider)}' if provider
                     else f'{_JOBS[job]} placement unavailable' for job, provider in jobs)


def compute_label(snapshot, dot) -> str:
    """The device models run on and how many are ready; -v names each model."""
    daemon = snapshot.daemon
    mode = (daemon.execution_profile or {}).get('mode')
    compute = mode.upper() if mode else 'unavailable'
    if mode in GPU_MODES and daemon.device:
        device = re.sub(r'^GPU \d+: ', '', daemon.device).partition(' (UUID:')[0]
        compute = f'{device} {dot} {compute}'
    from daecore.daemon.status import not_serving_models

    live = ', '.join(not_serving_models(daemon.models))
    live = f' {dot} {live}' if live else ''
    models = snapshot.models
    if models is None:
        return f'{compute} {dot} model status unavailable{live}'
    # Unverified bytes still serve, as the serving posture counts them.
    ready = sum(role['state'] in {'ready', 'unverified'} for role in models.roles)
    if ready == len(models.roles):
        return f"{compute} {dot} {term.count(ready, 'model')} ready{live}"
    return (f"{compute} {dot} {ready:,} of {term.count(len(models.roles), 'model')} ready"
            + (f' {dot} {models.detail}' if models.detail else '') + live)


def render_models(snapshot, dot, stream):
    """Each local model's identity, state and where it runs."""
    labels = {'embedder': 'Embedding', 'reranker': 'Reranking'}
    profile = snapshot.daemon.execution_profile or {}
    rows = []
    for model in snapshot.models.roles:
        jobs = [(job, ((profile.get('roles') or {}).get(job) or {}).get('provider')) for job in _MODEL_JOBS[model['role']]]
        rows.append((labels[model['role']],
                     f"{model.get('model_id') or 'identity unavailable'} {dot} {model['state']} {dot} "
                     f"{_placement(jobs, profile.get('mode'))}"))
    term.panel('Local models', rows, stream=stream)
