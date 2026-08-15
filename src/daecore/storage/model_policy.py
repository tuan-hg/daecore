"""Embedder and reranker model identity plus the vetted-model allow-list.

Single source of truth for which embedding and reranker models the runtime
resolves, the embedding dimension each embedder produces, and which model
ids may be fetched without the explicit arbitrary-model opt-in.
"""
from daecore import envconf

# Single source of truth for the embedder.
#
# Default ships a fastembed-servable model so a fresh checkout works without
# any local bundle: `Alibaba-NLP/gte-modernbert-base` (768-dim, Apache-2.0,
# prefix-free CLS encoder; registered + staged by `inference.model_registry`).
#
# To opt-in to a custom LoRA fine-tune produced outside the shipped CLI, set
# `[embedder] model = "daecore/<your-bundle-name>"` in the configuration
# authority. The bundle must be present at `<repo_root>/models/<name>/` or
# at the `[embedder].lora_dir` path. Any model id starting with `daecore/`
# routes through `lora_embedder.LoraOnnxEmbedder`; everything else through
# fastembed. Corpus-facing consumers resolve the CONFIGURED model from
# `Config.embedder_model`; this constant is the packaged default for
# config-free surfaces (the retired env overrides no longer participate).
DEFAULT_EMBED_MODEL = 'Alibaba-NLP/gte-modernbert-base'
EMBED_MODEL = DEFAULT_EMBED_MODEL


# The default (gte-modernbert-base) and the bge-base family are 768d. bge-large
# variants are 1024d. bge-small is 384d. Keep this map in sync with the embedder
# specs in ``inference.model_registry`` (drift-guarded by its tests).
_DIM_BY_MODEL_PREFIX = {
    'Alibaba-NLP/gte-modernbert-base': 768,
    'daecore/bge-base-': 768,
    'BAAI/bge-base-': 768,
    'BAAI/bge-large-': 1024,
    'BAAI/bge-small-': 384,
    'mixedbread-ai/mxbai-embed-large': 1024,
}


def infer_embed_dim(model: str) -> int:
    """Look up the embedding dim for a model id.

    Public helper so callers (indexer, searcher) can compute the correct
    dim after resolving the model id from `Config.embedder_model` rather
    than the env-time `EMBED_MODEL` constant.
    """
    for prefix, dim in _DIM_BY_MODEL_PREFIX.items():
        if model.startswith(prefix):
            return dim
    # Conservative fallback — fastembed will surface the real dim once loaded.
    return 768


EMBED_DIM = infer_embed_dim(EMBED_MODEL)
EMBED_QUERY_PREFIX = ''  # gte-modernbert-base (default) and bge v1.5 are prefix-free

# Cross-encoder reranker.
#
# Default ships the gte-reranker-modernbert base (FP16 ONNX, torch-free),
# staged on first use from a pinned, checksum-verified HF revision and served
# on CUDA. Search retains fused order when CUDA is unavailable. A fine-tuned
# bundle hot-swaps in via `[reranker].lora_dir` (or a `daecore/<name>` id)
# with no code change.
#
# Override with your own reranker by setting `[reranker] model =
# "daecore/<your-bundle-name>"` in the configuration authority. The bundle
# must live at `<repo_root>/models/<name>/` or at the `[reranker].lora_dir`
# path. `daecore/`-prefixed ids route through `LoraOnnxReranker`; everything
# else through `fastembed.TextCrossEncoder`.
DEFAULT_RERANKER_MODEL = 'daecore/gte-reranker-modernbert'
RERANKER_MODEL = DEFAULT_RERANKER_MODEL

# Vetted-by-default model id allow-list. Anything outside this list
# requires `DAECORE_ALLOW_ARBITRARY_MODELS=1`. A typo'd or typo-squatted
# HF repo id would otherwise silently download a malicious ONNX bundle
# and run it. `daecore/*` ids are always allowed because they route
# through `LoraOnnxEmbedder` / `LoraOnnxReranker`: either a local
# `[embedder].lora_dir`/`[reranker].lora_dir` bundle, or an off-the-shelf
# bundle staged on first use from a pinned, checksum-verified HF revision
# (see lora_reranker).
ALLOWED_EMBEDDER_MODELS = frozenset({
    'Alibaba-NLP/gte-modernbert-base',
    'BAAI/bge-base-en-v1.5',
    'BAAI/bge-large-en-v1.5',
    'BAAI/bge-small-en-v1.5',
    'mixedbread-ai/mxbai-embed-large-v1',
})
# Keep this to the intersection of "FastEmbed TextCrossEncoder can load it"
# and "license is safe as a default-allow-listed remote download." Notably:
# - `BAAI/bge-reranker-v2-m3` is Apache-2.0 but not FastEmbed-supported yet.
# - `jinaai/jina-reranker-v2-base-multilingual` is FastEmbed-supported but
#   CC-BY-NC-4.0, so users must opt in with DAECORE_ALLOW_ARBITRARY_MODELS=1.
ALLOWED_RERANKER_MODELS = frozenset({
    'Xenova/ms-marco-MiniLM-L-6-v2',
    'Xenova/ms-marco-MiniLM-L-12-v2',
    'BAAI/bge-reranker-base',
    'jinaai/jina-reranker-v1-tiny-en',
    'jinaai/jina-reranker-v1-turbo-en',
})


def model_is_allowed(model_id: str, allowed: frozenset[str]) -> bool:
    """Return the runtime allow-list verdict for one configured model id."""
    return bool(envconf.get('DAECORE_ALLOW_ARBITRARY_MODELS')) or (
        model_id.startswith('daecore/') or model_id in allowed
    )


def _check_model_allowed(model_id: str, allowed: frozenset, kind: str) -> None:
    """Enforce the model allow-list. Raises ValueError on violation.

    Bypassed entirely when `DAECORE_ALLOW_ARBITRARY_MODELS=1`. Local
    `daecore/*` ids are always allowed (they don't hit a remote registry).
    """
    if model_is_allowed(model_id, allowed):
        return
    raise ValueError(
        f"{kind} model {model_id!r} is not in the vetted allow-list. "
        f"Allowed: {sorted(allowed)}. To opt out (e.g. for a private "
        f"or freshly-released model), set DAECORE_ALLOW_ARBITRARY_MODELS=1 "
        f"— this disables the typo-squat / supply-chain guard."
    )
