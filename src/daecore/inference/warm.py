"""Model warmup helpers shared by CLI and doctor remediation."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path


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

    from daecore.inference.model_registry import register_embed_model
    specific_path = register_embed_model(model_id)
    kwargs = {'specific_model_path': specific_path} if specific_path else {}
    TextEmbedding(model_id, **kwargs)


def warm_reranker(model_id: str) -> None:
    """Pre-download or initialise the configured reranker model."""
    _quiet_hub_noise()
    if model_id.startswith('daecore/'):
        from daecore.inference.lora_reranker import make_reranker
        from daecore.inference.providers import rerank_providers
        # Warm the session shape the searcher actually serves from. Omitting
        # providers builds a CPU session (LoraOnnxReranker defaults to CPU),
        # so the GPU-first session the searcher constructs would still pay its
        # full cold-start cost on the first live query.
        make_reranker(model_id=model_id, providers=rerank_providers())
        return

    from fastembed.rerank.cross_encoder import TextCrossEncoder
    TextCrossEncoder(model_id)


def warm_classifier(config) -> None:  # noqa: ARG001 — config kept for symmetry/future use
    """Stage the comprehension-classifier bundle from its public HF repo.

    Best-effort and self-contained: a network or checksum failure quiets and
    returns rather than raising, so a classifier that cannot be staged simply
    leaves callers in the pre-classifier deterministic-stamping mode (the
    classifier is opt-in/fail-soft by design). Mirrors `warm_reranker`'s shape;
    `_ensure_classifier_staged` already quiets HF hub noise and writes no
    sentinel on failure, so re-running `warm` retries cleanly."""
    _quiet_hub_noise()
    try:
        from daecore.inference.comprehension_classifier import (
            _ensure_classifier_staged,
        )
        _ensure_classifier_staged()
    except Exception:  # noqa: BLE001 — staging is best-effort; never fail warm
        return


def warm_models(config) -> None:
    """Warm the resolved embedder and reranker from a loaded config, then
    best-effort stage the comprehension-classifier bundle."""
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
    warm_classifier(config)


def model_cache_candidates(name: str) -> list[Path]:
    """Candidate on-disk locations for a Hugging Face / fastembed model bundle.

    Heuristic across both cache roots — existence of any one means the model is
    available locally and a re-download is unnecessary. This is the single
    source of truth for the probe; ``daecore.doctor.checks`` delegates here.
    """
    name_dash = name.replace('/', '--')
    name_path = name.replace('/', os.sep)
    hf_home = os.environ.get('HF_HOME') or os.environ.get('HUGGINGFACE_HUB_CACHE')
    hf_cache = Path(hf_home).expanduser() if hf_home else Path.home() / '.cache' / 'huggingface'
    fastembed_env = os.environ.get('FASTEMBED_CACHE_PATH')
    fastembed_cache = (
        Path(fastembed_env).expanduser()
        if fastembed_env
        else Path(tempfile.gettempdir()) / 'fastembed_cache'
    )
    leaf = name.rsplit('/', 1)[-1]
    return [
        hf_cache / 'hub' / f'models--{name_dash}',
        hf_cache / 'fastembed_cache' / name_path,
        hf_cache / name_path,
        fastembed_cache / f'models--{name_dash}',
        fastembed_cache / name_path,
        fastembed_cache / f'fast-{leaf}',
    ]


def _lora_bundle_dir(role: str) -> Path | None:
    """Resolve the LoRA bundle directory for ``role`` ('embedder'|'reranker')
    with the SAME rules the loaders use, so the warm-skip presence check can
    never disagree with what the runtime will actually open."""
    try:
        if role == 'reranker':
            from daecore.inference.lora_reranker import _resolve_default_onnx_dir
        else:
            from daecore.inference.lora_embedder import _resolve_default_onnx_dir
        return Path(_resolve_default_onnx_dir())
    except Exception:  # noqa: BLE001 — an unresolvable bundle is simply "not present"
        return None


def _model_present(name: str, *, lora_dir: Path | None = None) -> bool:
    """True when the model bundle is already available locally.

    LoRA bundles (``daecore/``) are operator-pinned local directories: require
    the resolved bundle to actually hold the loader's anchor file
    (``tokenizer.json``), so a deleted/moved bundle can't be skipped on the
    strength of a stale marker. Everything else must resolve in a local
    HF/fastembed cache root."""
    if name.startswith('daecore/'):
        return bool(lora_dir) and (Path(lora_dir) / 'tokenizer.json').is_file()
    return any(c.exists() for c in model_cache_candidates(name))


def _warm_marker_path() -> Path:
    from daecore.paths import home
    return home() / 'warm-state.json'


def _read_warm_marker() -> dict:
    try:
        return json.loads(_warm_marker_path().read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def models_already_warm(embedder: str, reranker: str) -> bool:
    """True when a prior warm recorded these EXACT model ids AND both bundles
    are still present locally — re-warming would only redo finished work.

    The recorded ids are the version key: change the configured embedder or
    reranker and the marker no longer matches, so the new bundle warms. Missing
    cache (cleared by the user) also fails the check, so a stale marker can
    never skip a genuinely-needed download."""
    marker = _read_warm_marker()
    if marker.get('embedder') != embedder or marker.get('reranker') != reranker:
        return False
    emb_dir = _lora_bundle_dir('embedder') if embedder.startswith('daecore/') else None
    rer_dir = _lora_bundle_dir('reranker') if reranker.startswith('daecore/') else None
    return _model_present(embedder, lora_dir=emb_dir) and _model_present(reranker, lora_dir=rer_dir)


def record_warm(embedder: str, reranker: str) -> None:
    """Record the warmed model ids so the next warm can skip. Best-effort: a
    marker write failure only forfeits the next skip, never fails the warm."""
    try:
        path = _warm_marker_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({'embedder': embedder, 'reranker': reranker}),
            encoding='utf-8',
        )
    except OSError:
        pass
