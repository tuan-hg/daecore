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
    """Stage, initialise, and execute the configured reranker serving shape."""
    _quiet_hub_noise()
    if model_id.startswith('daecore/'):
        from daecore.inference.lora_reranker import make_reranker
        from daecore.inference.providers import rerank_providers
        # Warm the session shape the searcher actually serves from. Omitting
        # providers builds a CPU session (LoraOnnxReranker defaults to CPU),
        # so the GPU-first session the searcher constructs would still pay its
        # full cold-start cost on the first live query.
        instance = make_reranker(
            model_id=model_id,
            providers=rerank_providers(),
        )
        batch_size = int(getattr(instance, 'batch_size', 16))
        warmup_inputs = getattr(instance, 'warmup_inputs', None)
        if callable(warmup_inputs):
            query, passages = warmup_inputs(batch_size=batch_size)
        else:
            query = 'warmup retrieval query'
            passages = [
                'Warmup context passage for local retrieval inference.'
                for _ in range(batch_size)
            ]
        scores = list(instance.rerank(query, passages, batch_size=batch_size))
        import math

        if len(scores) != len(passages) or not all(
            math.isfinite(score) for score in scores
        ):
            raise RuntimeError('reranker warmup returned invalid scores')
        return

    from fastembed.rerank.cross_encoder import TextCrossEncoder
    TextCrossEncoder(model_id)


def warm_classifier(config) -> None:  # noqa: ARG001 — config kept for symmetry/future use
    """Stage the classifier bundle from its public HF repo.

    Best-effort and self-contained: a network or checksum failure quiets and
    returns rather than raising, so a classifier that cannot be staged simply
    leaves callers in the pre-classifier deterministic-stamping mode (the
    classifier is opt-in/fail-soft by design). Mirrors `warm_reranker`'s shape;
    `_ensure_classifier_staged` already quiets HF hub noise and writes no
    sentinel on failure, so re-running `warm` retries cleanly."""
    _quiet_hub_noise()
    try:
        from daecore.inference.classifier import (
            _ensure_classifier_staged,
        )
        _ensure_classifier_staged()
    except Exception:  # noqa: BLE001 — staging is best-effort; never fail warm
        return


def warm_models(config) -> bool:
    """Warm the resolved embedder and reranker from a loaded config, then
    best-effort stage the classifier bundle."""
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
    reranker_available = True
    try:
        warm_reranker(reranker)
    except Exception as exc:
        if getattr(exc, 'degradation_code', None) != (
            'reranker-provider-unavailable'
        ):
            raise
        import sys

        from daecore.term import emit_line

        reranker_available = False
        emit_line(
            f'daecore: reranker skipped ({exc}); search will serve fusion-only',
            stream=sys.stderr,
        )
    warm_classifier(config)
    return reranker_available


def model_cache_candidates(name: str) -> list[Path]:
    """Candidate on-disk locations for a Hugging Face / fastembed model bundle.

    Heuristic across both cache roots — existence of any one means the model is
    available locally and a re-download is unnecessary. This is the single
    source of truth for the assurance repair probe.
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


def _reranker_present(name: str, bundle_dir: Path | None) -> bool:
    """Check the exact registered bundle identity when one exists."""

    if not name.startswith('daecore/') or bundle_dir is None:
        return _model_present(name, lora_dir=bundle_dir)
    from daecore.config.loader import installation_lora_dir

    if installation_lora_dir('reranker'):
        return _model_present(name, lora_dir=bundle_dir)
    from daecore.inference.lora_reranker import (
        RERANK_BUNDLE_SPECS,
        RerankerProviderUnavailable,
        _bundle_staged_ok,
        _select_serving_realization,
    )
    from daecore.inference.providers import rerank_providers

    spec = RERANK_BUNDLE_SPECS.get(name)
    if spec is None:
        return _model_present(name, lora_dir=bundle_dir)
    try:
        active_spec = _select_serving_realization(spec, rerank_providers())
    except RerankerProviderUnavailable:
        return False
    return _bundle_staged_ok(bundle_dir, active_spec)


def _embedder_present(name: str) -> bool:
    """Check registered stage identity before falling back to cache presence."""
    from daecore.inference.model_registry import (
        _staged_dir,
        _staged_ok,
        get_embed_spec,
    )

    spec = get_embed_spec(name)
    if spec is not None:
        return _staged_ok(_staged_dir(name), spec)
    bundle_dir = _lora_bundle_dir('embedder') if name.startswith('daecore/') else None
    return _model_present(name, lora_dir=bundle_dir)


def _bundle_marker_identity(name: str, role: str) -> str | None:
    """Resolved local bundle path whose warm execution the marker represents."""
    if role == 'embedder':
        from daecore.inference.model_registry import _staged_dir, get_embed_spec

        if get_embed_spec(name) is not None:
            path = _staged_dir(name)
        elif name.startswith('daecore/'):
            path = _lora_bundle_dir(role)
        else:
            return None
    elif name.startswith('daecore/'):
        path = _lora_bundle_dir(role)
    else:
        return None
    if path is None:
        return None
    return os.path.normcase(str(Path(path).resolve(strict=False)))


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
    if marker.get('embedder_bundle') != _bundle_marker_identity(
        embedder,
        'embedder',
    ):
        return False
    if marker.get('reranker_bundle') != _bundle_marker_identity(
        reranker,
        'reranker',
    ):
        return False
    rer_dir = _lora_bundle_dir('reranker') if reranker.startswith('daecore/') else None
    return _embedder_present(embedder) and _reranker_present(
        reranker,
        rer_dir,
    )


def record_warm(embedder: str, reranker: str) -> None:
    """Record the warmed model ids so the next warm can skip. Best-effort: a
    marker write failure only forfeits the next skip, never fails the warm."""
    try:
        path = _warm_marker_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({
                'embedder': embedder,
                'embedder_bundle': _bundle_marker_identity(
                    embedder,
                    'embedder',
                ),
                'reranker': reranker,
                'reranker_bundle': _bundle_marker_identity(
                    reranker,
                    'reranker',
                ),
            }),
            encoding='utf-8',
        )
    except OSError:
        pass
