"""Model warmup helpers shared by CLI and doctor remediation."""
from __future__ import annotations

import os


def _quiet_hub_noise() -> None:
    """Silence huggingface_hub's Windows symlink warning during downloads.

    Without Developer Mode the hub falls back to a copy-based cache; that is
    an acceptable degradation, not something every install transcript needs a
    twelve-line lecture about. `setdefault` keeps any explicit user override.
    The unauthenticated-rate-limit hint is left alone — it is actionable.
    """
    os.environ.setdefault('HF_HUB_DISABLE_SYMLINKS_WARNING', '1')


def warm_embedder(model_id: str) -> None:
    """Pre-download or initialise the configured embedder model."""
    _quiet_hub_noise()
    if model_id.startswith('daecore/'):
        from daecore.inference.lora_embedder import LoraOnnxEmbedder
        LoraOnnxEmbedder()
        return

    from fastembed import TextEmbedding
    TextEmbedding(model_id)


def warm_reranker(model_id: str) -> None:
    """Pre-download or initialise the configured reranker model."""
    _quiet_hub_noise()
    if model_id.startswith('daecore/'):
        from daecore.inference.lora_reranker import make_reranker
        make_reranker(model_id=model_id)
        return

    from fastembed.rerank.cross_encoder import TextCrossEncoder
    TextCrossEncoder(model_id)


def warm_models(config) -> None:
    """Warm the resolved embedder and reranker from a loaded config."""
    from daecore import storage

    embedder = config.embedder_model
    reranker = config.reranker_model
    storage._check_model_allowed(
        embedder, storage.ALLOWED_EMBEDDER_MODELS, 'embedder',
    )
    storage._check_model_allowed(
        reranker, storage.ALLOWED_RERANKER_MODELS, 'reranker',
    )
    warm_embedder(embedder)
    warm_reranker(reranker)
