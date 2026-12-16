"""A real reranker lifetime serving a test's own session, loaded through the ordinary placement and factory."""
from __future__ import annotations

from daecore.inference.profile import ModelRole, profile_for_mode
from daecore.retrieval.reranking import RerankerLifetime


class RerankerSession:
    """A test reranker session's identity, as the serving lifetime reads it besides its scores."""

    provider = 'CPUExecutionProvider'
    scorer = None
    realization = None  # built by no registered factory
    weights_path = None  # no worker session, so no model recovery to report

    def measured_pace(self):
        return None  # no timed batches, so no pace for status to compare


def serving_reranker(monkeypatch, session, model_id: str | None = None) -> RerankerLifetime:
    """Load ``session`` as a CUDA profile would: placement serves reranking, the providers are its chain, and the
    factory returns the session."""
    placement = profile_for_mode('cuda').placement
    monkeypatch.setattr('daecore.inference.profile.placement', placement)
    monkeypatch.setattr('daecore.inference.providers.rerank_providers',
                        lambda: list(placement(ModelRole.RERANKING).provider_chain))
    monkeypatch.setattr('daecore.inference.roles.lora_reranker.make_reranker', lambda **_kwargs: session)
    lifetime = RerankerLifetime(model_id)
    lifetime.prepare()
    return lifetime
