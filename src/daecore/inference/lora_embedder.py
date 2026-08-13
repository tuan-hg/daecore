"""LoRA-tuned `bge-base-en-v1.5` embedder, served from a local ONNX bundle.

Loads a peft-tuned `bge-base-en-v1.5` exported to ONNX and exposes the
same `.embed(texts, batch_size, parallel)` generator surface as
`fastembed.TextEmbedding`, so the indexer / searcher / server treat
both as interchangeable behind `make_embedder()`. This module bypasses fastembed's
custom-model loader because `fastembed.add_custom_model()` rejects
`file://` URLs for ONNX weights, which is a common shape for local
bundles.

Pooling: CLS token (bge family convention), then L2-normalize. No query
prefix — `bge-base-en-v1.5` is prefix-free per its v1.5 release notes.

Tokenization uses the lightweight Rust `tokenizers` library directly,
NOT `transformers.AutoTokenizer`. The latter pulls 4454 files / 102 MB
through the venv on import and was measured at 21+ minutes cold-start
on a synced-folder Windows venv (vs. ~70 ms for `tokenizers`).
Bit-identical input_ids / attention_mask / token_type_ids on n=86 corpus
chunks across both BERT-style ([PAD] id=0) and RoBERTa-style (<pad>
id=1) bundles, by reading the pad config from `tokenizer.json` itself.
"""
# Status: DORMANT — no active LoRA bundles ship by default. Wiring is
# retained for opt-in via ``[embedder] model = "daecore/<name>"``; the
# default install routes through fastembed (``Alibaba-NLP/gte-modernbert-base``).
# Retrieval research did not produce a quality lift over fastembed on
# the daecore eval corpora, so no production caller exercises this path.
from __future__ import annotations

# Default location of the exported LoRA ONNX bundle.
#
# Resolution order:
#   1. `[embedder].lora_dir` in the configuration authority (power users
#      and bring-your-own bundles).
#   2. `<repo_root>/models/bge-base-lora/` — the source-tree convention.
#      The wheel doesn't ship a bundle, so OSS users without the setting
#      (or without the directory) see a clear "path not found" error
#      directing them to one of the two options.
#
# Resolving from `Path(__file__).parent` would point at the installed
# package directory, where users won't drop their bundles. Walk upward
# for a source checkout; installed wheels fall back to the runtime model
# directory so the error message points users at the right location.
import json as _json
import sys as _sys
import time as _time
from pathlib import Path

from daecore import envconf
from daecore.inference._locked_session import LockedSession
from daecore.observability import profile_io as _profile_io
from daecore.paths import models_home


def _emit_init(stage: str, dt_ms: float | None = None) -> None:
    """LoRA embedder-init profile line; same dual-sink shape as
    `server._profile`. File sink always; stderr gated on
    `DAECORE_PROFILE_WARMUP=1`. Prefix `embed_init.lora.` mirrors
    `rerank_init.lora.` so traces grep apart cleanly.
    """
    if dt_ms is None:
        line = f"daecore profile: embed_init.lora.{stage}"
    else:
        line = f"daecore profile: embed_init.lora.{stage} {dt_ms:.1f}ms"
    _profile_io.profile_write(line)
    if bool(envconf.get('DAECORE_PROFILE_WARMUP')):
        print(line, file=_sys.stderr)


def _source_tree_models_dir() -> Path:
    """Return `<repo>/models` for source checkouts, else the runtime models dir."""
    if envconf.get('DAECORE_MODELS_HOME'):
        return models_home()
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file() and (parent / "src" / "daecore").is_dir():
            return parent / "models"
    return models_home()


def _resolve_default_onnx_dir() -> Path:
    """Bundle dir resolution. Order:

    1. `[embedder].lora_dir` in the configuration authority (operator
       override; the retired `DAECORE_LORA_ONNX_DIR` env no longer
       participates).
    2. `~/.daecore/models/bge-base-lora/` — canonical runtime location
       for pipx-installed daecore (matches the runtime data dir at
       `~/.daecore/`).
    3. `<repo_root>/models/bge-base-lora/` — source-tree convention.

    Returning the path even when it doesn't exist preserves the prior
    behaviour of deferring the "path not found" error to `__init__`,
    where the missing `tokenizer.json` gives a clearer trace.
    """
    from daecore.config.loader import installation_lora_dir

    explicit = installation_lora_dir('embedder')
    if explicit:
        return Path(explicit)
    runtime = models_home() / "bge-base-lora"
    if runtime.is_dir():
        return runtime
    return _source_tree_models_dir() / "bge-base-lora"


# Logical model id used as the `storage.EMBED_MODEL` cache key. Any id
# starting with `daecore/` routes through this module; everything else
# falls back to fastembed.
LORA_MODEL_ID = "daecore/bge-base-lora"
LORA_EMBED_DIM = 768


class LoraOnnxEmbedder:
    """fastembed-shaped wrapper around a local ONNX model + HF tokenizer."""

    def __init__(
        self,
        onnx_dir: str | Path | None = None,
        providers=None,
        intra_op_threads: int | None = None,
    ):
        # Trust-boundary note: `onnx_dir` is loaded as a tokenizer + ONNX
        # bundle. The directory must come from a trusted source — it's
        # typically `[embedder].lora_dir`, set by the user in their own
        # configuration authority. Tokenizer files are JSON only (no unsafe deserialization),
        # but a malicious `tokenizer.json` could still trigger a parser
        # bug in the Rust tokenizers library. Don't point this at
        # third-party directories you didn't produce or vet.
        t = _time.perf_counter()
        import onnxruntime as ort
        from tokenizers import Tokenizer
        _emit_init('imports', (_time.perf_counter() - t) * 1000)

        self.onnx_dir = str(
            Path(onnx_dir) if onnx_dir else _resolve_default_onnx_dir()
        )
        t = _time.perf_counter()
        # Bare Rust tokenizers — no transformers dependency. Bit-identical
        # to `AutoTokenizer.from_pretrained(...).__call__(...)` on n=86
        # corpus chunks when padding/truncation are configured from the
        # bundle's own `tokenizer.json` metadata (handles BERT [PAD] id=0
        # and RoBERTa <pad> id=1 without hard-coding either).
        tokenizer_json = f"{self.onnx_dir}/tokenizer.json"
        self.tokenizer = Tokenizer.from_file(tokenizer_json)
        with open(tokenizer_json, encoding='utf-8') as f:
            tj = _json.load(f)
        padding_meta = tj.get('padding') or {}
        pad_id = padding_meta.get('pad_id', 0)
        pad_token = padding_meta.get('pad_token', '[PAD]')
        self.tokenizer.enable_truncation(max_length=512)
        self.tokenizer.enable_padding(pad_id=pad_id, pad_token=pad_token)
        _emit_init('tokenizer', (_time.perf_counter() - t) * 1000)
        t = _time.perf_counter()
        # Prefer the int8 quantized weights when present — 4x smaller, ~2x faster
        # on CPU, with negligible retrieval accuracy loss (mirroring lora_reranker).
        int8_path = Path(self.onnx_dir) / "model_int8.onnx"
        fp32_path = Path(self.onnx_dir) / "model.onnx"
        weights_path = int8_path if int8_path.exists() else fp32_path
        self.weights_path = str(weights_path)
        from daecore.inference.providers import resident_session_options
        self.session = LockedSession(ort.InferenceSession(
            self.weights_path,
            sess_options=resident_session_options(intra_op_threads=intra_op_threads),
            providers=providers or ["CPUExecutionProvider"],
        ))
        _emit_init('session_create', (_time.perf_counter() - t) * 1000)
        self.input_names = {i.name for i in self.session.get_inputs()}

    def embed(self, texts, batch_size: int = 32, parallel: int = 1):
        import numpy as np

        for i in range(0, len(texts), batch_size):
            batch = list(texts[i:i + batch_size])
            # `encode_batch` honours `enable_padding` + `enable_truncation`
            # configured at construction; each Encoding has same-length
            # `.ids` / `.attention_mask` / `.type_ids` lists, so they
            # stack into a rectangular np array without manual padding.
            encs = self.tokenizer.encode_batch(batch)
            input_ids = np.array([e.ids for e in encs], dtype=np.int64)
            attention_mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
            feeds = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            }
            if "token_type_ids" in self.input_names:
                feeds["token_type_ids"] = np.array(
                    [e.type_ids for e in encs], dtype=np.int64,
                )
            outputs = self.session.run(None, feeds)
            cls = outputs[0][:, 0, :]
            norms = np.linalg.norm(cls, axis=1, keepdims=True)
            cls = cls / np.maximum(norms, 1e-12)
            # Scrub NaN / Inf — one bad chunk's vector poisons cosine
            # search globally because `vec_chunks` rejects neither, but
            # cosine distance against NaN returns NaN, ranking that
            # chunk best on every query. `nan_to_num` replaces with 0.0
            # which makes cosine similarity 0 (orthogonal — never
            # preferred).
            cls = np.nan_to_num(cls, nan=0.0, posinf=0.0, neginf=0.0)
            yield from cls


def is_lora_model(model_id: str) -> bool:
    return model_id.startswith("daecore/")
