"""Production embedder registry — register and stage non-native ONNX encoders.

fastembed serves its own native models by id, but daecore's default embedder is
a standard ONNX encoder that fastembed does not ship in its registry
(`gte-modernbert-base`). Such a model needs two things before
`TextEmbedding(id)` can load it:

  1. Registration via ``add_custom_model`` (pooling / normalization / ONNX file
     / HF source) so fastembed knows how to build it.
  2. A local copy whose tokenizer carries a *finite* truncation length.
     ModernBERT ships ``model_max_length`` = HF's "very large integer" sentinel
     (~1e30) and no ``max_length`` key; fastembed feeds that straight into the
     Rust tokenizer's ``enable_truncation`` and it overflows. fastembed exposes
     no length override, so the files are staged to a local directory with the
     sentinel clamped, and loaded via ``specific_model_path``.

`daecore/`-prefixed ids are served by ``LoraOnnxEmbedder`` instead and never
reach this module; fastembed-native ids (e.g. ``BAAI/bge-base-en-v1.5``) have no
spec here and load straight from fastembed.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import warnings
from dataclasses import dataclass
from pathlib import Path

from daecore import envconf
from daecore.inference.sequence_budget import DENSE_SEQUENCE_BUDGET
from daecore.paths import models_home


@dataclass(frozen=True)
class EmbedModelSpec:
    """What fastembed needs to register + serve a custom ONNX encoder, plus the
    query prefix the searcher must apply (empty for prefix-free models)."""

    model_id: str
    dim: int
    hf_repo: str
    onnx_file: str
    pooling: str = "CLS"  # 'CLS' | 'MEAN' | 'DISABLED'
    normalize: bool = True
    # Conservative floor, NOT the shared ModernBERT budget: BERT-family
    # encoders (absolute position embeddings) cap natively at 512. A new
    # spec that omits this field must land on the safe value, never on
    # DENSE_SEQUENCE_BUDGET (1024) by silent inheritance -- only a
    # ModernBERT-family spec (rotary position embeddings) should opt into
    # 1024, and it must do so EXPLICITLY (see the gte-modernbert-base entry
    # below).
    max_seq_len: int = 512
    query_prefix: str = ""
    license: str = ""


# Custom ONNX encoders daecore can serve as the configured embedder. A model
# that is neither here nor in fastembed's native registry cannot be served — the
# allow-list (``storage.ALLOWED_EMBEDDER_MODELS``) keeps that from happening
# silently. Dim here MUST match ``storage._DIM_BY_MODEL_PREFIX`` (drift-guarded
# by ``tests/inference/test_model_registry.py``).
EMBED_MODEL_SPECS: dict[str, EmbedModelSpec] = {
    # Universal default embedder: ModernBERT CLS encoder, prefix-free, 768-dim.
    # int8 keeps the per-user first-run download ~150 MB (vs ~596 MB fp32);
    # the int8↔fp32 retrieval parity is gated before shipping.
    "Alibaba-NLP/gte-modernbert-base": EmbedModelSpec(
        model_id="Alibaba-NLP/gte-modernbert-base",
        dim=768,
        hf_repo="Alibaba-NLP/gte-modernbert-base",
        onnx_file="onnx/model_int8.onnx",
        pooling="CLS",
        normalize=True,
        # EXPLICIT opt-in (never the dataclass default -- see
        # EmbedModelSpec.max_seq_len): ModernBERT's rotary position
        # embeddings generalize past 512, so this is the one spec allowed
        # to use the larger shared budget. Shared with the reranker's
        # truncation window -- see
        # daecore.inference.sequence_budget.DENSE_SEQUENCE_BUDGET.
        max_seq_len=DENSE_SEQUENCE_BUDGET,
        query_prefix="",
        license="Apache-2.0",
    ),
}

# Files fastembed's ``specific_model_path`` loader requires alongside the ONNX
# graph (config + the three tokenizer files).
_REQUIRED_STAGE_FILES: tuple[str, ...] = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
)

_STAGE_SENTINEL = ".staged-ok"

# Serializes concurrent stagers (e.g. the warmup thread and a first-build
# thread both racing the same cold model). A DEDICATED lock — never the daemon's
# singleton/rebuild locks — so it can be held across the download without
# stalling the bind or request paths.
_STAGE_LOCK = threading.Lock()


def get_embed_spec(model_id: str) -> EmbedModelSpec | None:
    return EMBED_MODEL_SPECS.get(model_id)


def _staged_dir(model_id: str) -> Path:
    return models_home() / "staged" / model_id.replace("/", "--")


def _clamp_tokenizer_max_length(tc_path: Path, cap: int) -> None:
    """Rewrite ``tokenizer_config.json`` so fastembed reads a finite truncation
    length. No-op when the existing value is already a finite number ≤ cap
    (int OR float — some tokenizers ship e.g. 512.0; only an overflow sentinel
    or an over-cap value gets clamped, never a legitimate smaller length)."""
    tc = json.loads(tc_path.read_text(encoding="utf-8"))
    cur = tc.get("model_max_length")
    if not isinstance(cur, int | float) or isinstance(cur, bool) or cur > cap:
        tc["model_max_length"] = cap
        tc_path.write_text(json.dumps(tc), encoding="utf-8")


def _staged_ok(dest: Path, spec: EmbedModelSpec) -> bool:
    """True when ``dest`` holds a COMPLETE staged bundle at the spec's cap.

    Requires the ONNX graph AND every file the ``specific_model_path`` loader
    needs (``_REQUIRED_STAGE_FILES``) AND the sentinel (written LAST, after a
    verified download + clamp, recording the cap). Checking the sentinel alone
    is not enough: a partial/interrupted ``snapshot_download`` that wrote the
    ONNX + sentinel but dropped a tokenizer/config file would otherwise be
    trusted forever, failing every warm/refresh/search until the cache is
    hand-deleted. The sentinel proves "staging is complete"; the file set proves "the
    bundle is whole"."""
    sentinel = dest / _STAGE_SENTINEL
    if not (
        sentinel.is_file()
        and sentinel.read_text(encoding="utf-8").strip() == str(spec.max_seq_len)
    ):
        return False
    return all(
        (dest / f).is_file() for f in (spec.onnx_file, *_REQUIRED_STAGE_FILES)
    )


def _stage_model(spec: EmbedModelSpec) -> Path:
    """Download the spec's ONNX + tokenizer files locally and clamp the
    tokenizer truncation length. Idempotent and concurrency-safe: a staged dir
    whose sentinel records the same cap is reused without a re-download, and the
    download itself is serialized by ``_STAGE_LOCK`` so two threads racing a
    cold model can't write the same dir concurrently."""
    dest = _staged_dir(spec.model_id)
    if _staged_ok(dest, spec):  # fast path, no lock
        return dest
    if envconf.get('DAECORE_MODELS_READ_ONLY'):
        raise RuntimeError(
            f'model bundle is missing or incomplete in read-only model home: {dest}'
        )

    with _STAGE_LOCK:
        # Double-checked: a sibling thread may have staged while this thread waited.
        if _staged_ok(dest, spec):
            return dest
        try:
            from huggingface_hub import snapshot_download
        except ImportError as e:  # pragma: no cover - huggingface_hub is a fastembed dep
            raise RuntimeError(
                "huggingface_hub is required to stage the embedder model"
            ) from e

        _quiet_hf_download()
        with warnings.catch_warnings():
            # The symlink/unauthenticated warnings are warnings.warn() calls;
            # silence them so a staging run on an undrained pipe (daemon warmup
            # thread) can't flood the buffer and block the bind path.
            warnings.simplefilter("ignore")
            snapshot_download(
                spec.hf_repo,
                local_dir=str(dest),
                allow_patterns=[spec.onnx_file, *_REQUIRED_STAGE_FILES],
            )
        _clamp_tokenizer_max_length(dest / "tokenizer_config.json", spec.max_seq_len)
        # Validate the FULL required set landed before writing the sentinel.
        # A snapshot that silently dropped a file (HF repo layout change,
        # interrupted/partial download) must NOT be marked ready — the sentinel
        # is the only signal _staged_ok trusts, so an unguarded write would
        # cache an unusable bundle permanently.
        missing = [
            f for f in (spec.onnx_file, *_REQUIRED_STAGE_FILES)
            if not (dest / f).is_file()
        ]
        if missing:
            raise RuntimeError(
                f"staging {spec.model_id} is incomplete — snapshot_download did "
                f"not produce {missing}; refusing to mark the bundle ready"
            )
        (dest / _STAGE_SENTINEL).write_text(str(spec.max_seq_len), encoding="utf-8")
    return dest


def _quiet_hf_download() -> None:
    """Suppress huggingface_hub's stderr chatter (progress bars, telemetry,
    symlink + unauthenticated-request warnings). Staging can run on the daemon
    warmup thread whose stderr is an undrained pipe; unbounded chatter fills the
    OS buffer and blocks the daemon's bind path. Also keeps install/daemon
    transcripts clean. setdefault preserves any explicit operator override."""
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    try:
        from huggingface_hub.utils import disable_progress_bars
        disable_progress_bars()
    except Exception:  # noqa: BLE001 — best-effort quieting, never fail staging
        pass
    logging.getLogger("huggingface_hub").setLevel(logging.ERROR)


def _register_custom(spec: EmbedModelSpec) -> None:
    """Idempotent ``add_custom_model`` — fastembed raises if a model id is
    registered twice, so register only when not already known."""
    from fastembed import TextEmbedding
    from fastembed.common.model_description import ModelSource, PoolingType

    if any(spec.model_id == m["model"] for m in TextEmbedding.list_supported_models()):
        return
    pooling = {
        "CLS": PoolingType.CLS,
        "MEAN": PoolingType.MEAN,
        "DISABLED": PoolingType.DISABLED,
    }[spec.pooling]
    TextEmbedding.add_custom_model(
        model=spec.model_id,
        pooling=pooling,
        normalization=spec.normalize,
        sources=ModelSource(hf=spec.hf_repo),
        dim=spec.dim,
        model_file=spec.onnx_file,
        license=spec.license,
    )


def register_embed_model(model_id: str) -> str | None:
    """Make ``model_id`` loadable by fastembed; return the ``specific_model_path``
    to load it from, or ``None`` when fastembed resolves the id on its own.

    - ``daecore/``-prefixed → ``None`` (served by ``LoraOnnxEmbedder``).
    - no spec → ``None`` (assumed fastembed-native; the loader errors clearly if
      not).
    - spec'd custom encoder → register (idempotent) + stage, return the staged
      dir for ``TextEmbedding(model_id, specific_model_path=...)``.
    """
    if model_id.startswith("daecore/"):
        return None
    spec = get_embed_spec(model_id)
    if spec is None:
        return None
    _register_custom(spec)
    return str(_stage_model(spec))
